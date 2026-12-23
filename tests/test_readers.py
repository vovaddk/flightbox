from __future__ import annotations

import struct
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from flightbox.errors import DamagedLogError, LogError
from flightbox.model import EventKind, FlightLog, FloatArray, Vehicle
from flightbox.readers import read_log
from flightbox.readers.quiet import silenced
from flightbox.synth import dataflash as dataflash_writer
from flightbox.synth import ulog as ulog_writer
from flightbox.synth.dataflash import write_dataflash
from flightbox.synth.faults import Fault
from flightbox.synth.simulate import Flight, Scenario, simulate
from flightbox.synth.ulog import write_ulog
from tests.helpers import read_bytes

type Topics = dict[str, list[ulog_writer.Field]]


@pytest.fixture(params=["dataflash", "ulog"])
def log(request: pytest.FixtureRequest, tmp_path: Path) -> FlightLog:
    return read_bytes(tmp_path, request.getfixturevalue(request.param))


def _close(t: FloatArray, values: FloatArray, truth: FloatArray, tolerance: float) -> None:
    """Compare at the sample times of the log. The truth has 10 samples per second."""
    index = np.round(t * 10).astype(int)
    np.testing.assert_allclose(values, truth[index], atol=tolerance)


def test_every_signal_comes_back_in_model_units(log: FlightLog, flight: Flight) -> None:
    (battery,) = log.batteries
    _close(battery.t, battery.voltage, flight.voltage, 1e-3)
    _close(battery.t, battery.current, flight.current, 1e-3)
    _close(battery.t, battery.consumed_mah, flight.consumed_mah, 1e-2)
    assert battery.cells == 6

    assert log.attitude is not None
    _close(log.attitude.t, log.attitude.roll, flight.roll, 2e-4)
    _close(log.attitude.t, log.attitude.pitch, flight.pitch, 2e-4)
    _close(log.attitude.t, np.cos(log.attitude.yaw), np.cos(flight.yaw), 3e-4)
    _close(log.attitude.t, np.sin(log.attitude.yaw), np.sin(flight.yaw), 3e-4)

    assert log.motors is not None and log.motors.count == 4
    in_air = (log.motors.t > 13) & (log.motors.t < 110)
    _close(log.motors.t[in_air], log.motors.output[in_air], flight.motors, 1e-3)

    (compass,) = log.compasses
    _close(compass.t, compass.field, flight.mag, 6e-4)  # DataFlash rounds to 1 mG

    assert log.gnss_yaw is not None
    _close(log.gnss_yaw.t, log.gnss_yaw.sigma, flight.gsf_sigma, 1e-5)
    _close(log.gnss_yaw.t, np.sin(log.gnss_yaw.yaw), np.sin(flight.gsf_yaw), 1e-5)

    (gnss,) = log.gnss
    first = round(gnss.t[0] * 10)
    _close(gnss.t, gnss.north, flight.north - flight.north[first], 0.02)
    _close(gnss.t, gnss.east, flight.east - flight.east[first], 0.02)
    _close(gnss.t, gnss.altitude, flight.altitude - flight.altitude[first], 0.02)
    _close(gnss.t, gnss.velocity_north, flight.velocity_north, 0.01)
    _close(gnss.t, gnss.velocity_east, flight.velocity_east, 0.01)
    _close(gnss.t, gnss.hdop, flight.hdop, 0.006)
    _close(gnss.t, gnss.satellites, flight.satellites, 0)

    assert log.ekf is not None
    for column, name in enumerate(("velocity", "position", "height", "compass")):
        _close(log.ekf.t, getattr(log.ekf, name), flight.ekf[:, column], 0.006)

    assert log.declination == pytest.approx(np.radians(6.0))
    assert log.vehicle is Vehicle.MULTIROTOR


def test_flight_times(log: FlightLog) -> None:
    (armed,), (airborne,) = log.armed, log.airborne
    assert (armed.start, armed.end) == pytest.approx((8.0, 116.0), abs=0.11)
    assert (airborne.start, airborne.end) == pytest.approx((12.0, 114.0), abs=0.11)
    assert log.duration == pytest.approx(119.9, abs=0.01)


def test_vibration_axes_and_clips(dataflash: bytes, flight: Flight, tmp_path: Path) -> None:
    (track,) = read_bytes(tmp_path, dataflash).vibration
    assert track.axes is not None
    _close(track.t, track.axes, flight.vibration, 1e-4)
    _close(track.t, track.clips, flight.clips, 0)


def test_absolute_position_does_not_survive(tmp_path: Path) -> None:
    moved = simulate(Scenario(seed=3, duration=100.0))
    offset = 1_000_000.0  # metres from the origin
    moved.north += offset
    for write in (write_dataflash, write_ulog):
        (gnss,) = read_bytes(tmp_path, write(moved)).gnss
        assert np.nanmax(np.abs(gnss.north)) < 2000


def test_radio_failsafe_is_an_event_with_an_end(tmp_path: Path) -> None:
    scenario = Scenario(seed=4, duration=120.0, faults={Fault.RADIO_LOSS: 8.0})
    for write in (write_dataflash, write_ulog):
        log = read_bytes(tmp_path, write(simulate(scenario)))
        begin, end = (e for e in log.events if e.kind is EventKind.FAILSAFE and e.t > 8)
        assert begin.source == end.source == "radio"
        assert begin.active and not end.active
        assert end.t - begin.t == pytest.approx(8.0, abs=0.2)


def test_gsf_yaw_unit_is_taken_from_the_log(
    flight: Flight, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Some ArduPilot releases log XKY0 in radians. The format message says which."""
    kind, fmt, columns, _, multipliers = dataflash_writer.MESSAGES["XKY0"]
    monkeypatch.setitem(
        dataflash_writer.MESSAGES, "XKY0", (kind, fmt, columns, "s#rr", multipliers)
    )
    monkeypatch.setitem(dataflash_writer.UNITS, "r", "rad")
    log = read_bytes(tmp_path, write_dataflash(flight))
    assert log.gnss_yaw is not None
    written = np.degrees(flight.gsf_sigma)  # these numbers now mean radians
    index = np.round(log.gnss_yaw.t * 10).astype(int)
    good = np.isfinite(log.gnss_yaw.sigma)
    np.testing.assert_allclose(log.gnss_yaw.sigma[good], written[index][good], rtol=1e-5)


def _with_topics(
    flight: Flight, monkeypatch: pytest.MonkeyPatch, change: Callable[[Topics], object]
) -> bytes:
    """Write a ULog with other fields than the current release has."""
    original = ulog_writer._topics  # pyright: ignore[reportPrivateUsage]

    def changed(f: Flight, start: datetime) -> Topics:
        topics = original(f, start)
        change(topics)
        return topics

    monkeypatch.setattr(ulog_writer, "_topics", changed)
    return write_ulog(flight)


def test_px4_1_12_fields(flight: Flight, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Integer coordinates in 1e-7 degrees, millimetres, and another vibration unit."""

    def older(topics: Topics) -> None:
        gps = {name: (kind, name, values) for kind, name, values in topics.pop("sensor_gps")}
        _, _, latitude = gps.pop("latitude_deg")
        _, _, longitude = gps.pop("longitude_deg")
        _, _, altitude = gps.pop("altitude_msl_m")
        topics["vehicle_gps_position"] = [
            ("int32_t", "lat", latitude * 1e7),
            ("int32_t", "lon", longitude * 1e7),
            ("int32_t", "alt", altitude * 1e3),
            *gps.values(),
        ]

    monkeypatch.setattr(ulog_writer, "SOFTWARE_VERSION", 0x010C03FF)
    log = read_bytes(tmp_path, _with_topics(flight, monkeypatch, older))
    (gnss,) = log.gnss
    first = round(gnss.t[0] * 10)
    _close(gnss.t, gnss.north, flight.north - flight.north[first], 0.03)
    _close(gnss.t, gnss.altitude, flight.altitude - flight.altitude[first], 0.03)
    assert log.firmware_version == (1, 12, 3)
    assert not log.vibration[0].level_is_comparable


def test_px4_without_landing_detector_uses_the_motors(
    flight: Flight, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _with_topics(flight, monkeypatch, lambda t: t.pop("vehicle_land_detected"))
    log = read_bytes(tmp_path, content)
    (airborne,) = log.airborne
    assert (airborne.start, airborne.end) == pytest.approx((12.0, 114.0), abs=2.0)
    assert any("estimated from the motors" in note for note in log.notes)


def _dataflash_with(flight: Flight, monkeypatch: pytest.MonkeyPatch, **parameters: float) -> bytes:
    monkeypatch.setattr(dataflash_writer, "PARAMETERS", dataflash_writer.PARAMETERS | parameters)
    return write_dataflash(flight)


def test_old_dataflash_messages(flight: Flight, tmp_path: Path) -> None:
    """Up to 4.0: BAT2 for the second battery, XKF9 for the second core."""
    content = write_dataflash(flight)
    log = read_bytes(tmp_path, _renamed(content, b"BAT\0", b"BAT2"))
    assert [b.instance for b in log.batteries] == [1]
    log = read_bytes(tmp_path, _renamed(content, b"XKF4", b"XKF9"))
    assert log.ekf is not None


def _renamed(content: bytes, old: bytes, new: bytes) -> bytes:
    """Change a name in the format definitions, which are at the start."""
    assert content.count(old, 0, 4000) >= 1
    return content[:4000].replace(old, new) + content[4000:]


def test_plane_uses_its_own_flying_estimate(flight: Flight, tmp_path: Path) -> None:
    """ArduPlane has no landing events. EV becomes STAT with the estimate in the same place."""
    content = _renamed(write_dataflash(flight), b"EV\0\0", b"STAT")
    content = _renamed(content, b"TimeUS,Id\0\0\0\0\0\0", b"TimeUS,isFlying")
    # 28 (took off) and 18 (landed) become 1 and 0. 10 and 11 stay and are ignored.
    kind = dataflash_writer.MESSAGES["EV"][0]
    head = b"\xa3\x95" + bytes((kind,))
    parts = content.split(head)
    parts[1:] = [p[:8] + {28: b"\1", 18: b"\0"}.get(p[8], p[8:9]) + p[9:] for p in parts[1:]]
    log = read_bytes(tmp_path, head.join(parts))
    (airborne,) = log.airborne
    assert (airborne.start, airborne.end) == pytest.approx((12.0, 114.0), abs=0.11)


def test_tricopter_tail_servo_is_not_a_motor(
    flight: Flight, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _dataflash_with(
        flight, monkeypatch, FRAME_CLASS=7, SERVO3_FUNCTION=39, SERVO4_FUNCTION=36
    )
    log = read_bytes(tmp_path, content)
    assert log.motors is not None
    assert log.motors.numbers == (1, 2, 4)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_parameters_that_are_not_numbers(
    bad: float, flight: Flight, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _dataflash_with(flight, monkeypatch, SERVO5_FUNCTION=bad, FRAME_CLASS=bad)
    assert read_bytes(tmp_path, content).motors is not None


def test_two_errors_in_the_same_microsecond(flight: Flight, tmp_path: Path) -> None:
    encode = dataflash_writer._encode  # pyright: ignore[reportPrivateUsage]
    us = dataflash_writer.BOOT_US + 50_000_000
    content = write_dataflash(flight) + encode("ERR", us, 5, 1) + encode("ERR", us, 6, 1)
    sources = {e.source for e in read_bytes(tmp_path, content).events if e.t == 50}
    assert sources == {"radio", "battery"}


def test_cells_from_parameter_and_from_the_user(
    flight: Flight, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _dataflash_with(flight, monkeypatch, MOT_BAT_VOLT_MAX=29.4)
    assert read_bytes(tmp_path, content).batteries[0].cells == 7
    log = read_log(tmp_path / "log.bin", cells=8)
    assert (log.batteries[0].cells, log.batteries[0].cells_source) == (8, "given by you")


def test_disabled_compass_is_left_out(
    flight: Flight, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert read_bytes(tmp_path, _dataflash_with(flight, monkeypatch, COMPASS_USE=0)).compasses == ()


# --- Damaged and hostile files ---


@pytest.mark.parametrize("name", ["dataflash", "ulog"])
def test_truncated_log(name: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    content: bytes = request.getfixturevalue(name)
    cut = content[: len(content) // 2 + 1]
    with pytest.raises(DamagedLogError, match=r"log\.bin: .*(truncated|cut off).*"):
        read_bytes(tmp_path, cut)
    log = read_bytes(tmp_path, cut, allow_damaged=True)
    assert log.damaged
    assert 50 < log.duration < 70


@pytest.mark.parametrize("name", ["dataflash", "ulog"])
def test_corrupt_middle(name: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    content = bytearray(request.getfixturevalue(name))
    middle = len(content) // 2
    content[middle : middle + 4000] = bytes(4000)
    with pytest.raises(DamagedLogError):
        read_bytes(tmp_path, bytes(content))
    assert read_bytes(tmp_path, bytes(content), allow_damaged=True).damaged


@pytest.mark.parametrize(
    ("content", "message"), [(b"", "empty"), (b"hello world", "neither"), (b"\xa3\x95", "log.bin")]
)
def test_not_a_log(content: bytes, message: str, tmp_path: Path) -> None:
    with pytest.raises(LogError, match=message):
        read_bytes(tmp_path, content)


def test_missing_file_and_folder(tmp_path: Path) -> None:
    with pytest.raises(LogError, match=r"nope\.bin"):
        read_log(tmp_path / "nope.bin")
    with pytest.raises(LogError):
        read_log(tmp_path)


def _ulog_message(kind: str, body: bytes) -> bytes:
    return struct.pack("<HB", len(body), ord(kind)) + body


def test_ulog_format_bomb_is_refused_quickly(tmp_path: Path) -> None:
    """Six nested types of 60000 elements each would expand to 10**28 fields."""
    content = b"\x55\x4c\x6f\x67\x01\x12\x35\x01" + bytes(8) + _ulog_message("B", bytes(40))
    for level in range(6):
        content += _ulog_message("F", f"t{level}:t{level + 1}[60000] a;".encode())
    content += _ulog_message("F", b"t6:uint64_t timestamp;")
    content += _ulog_message("A", struct.pack("<BH", 0, 0) + b"t0")
    with pytest.raises(LogError, match="refused"):
        read_bytes(tmp_path, content, allow_damaged=True)


ULOG_START = b"\x55\x4c\x6f\x67\x01\x12\x35\x01" + bytes(8)
SUBSCRIBE = struct.pack("<BH", 0, 0)
BOMB = [f"t{level}:t{level + 1}[60000] a;".encode() for level in range(6)]


@pytest.mark.parametrize(
    "size", ["+60000", "6_0000", "00000060000", "\u0666\u0660\u0660\u0660\u0660"]
)
def test_ulog_array_size_is_read_like_the_parser_reads_it(tmp_path: Path, size: str) -> None:
    content = ULOG_START + _ulog_message("B", bytes(40))
    for level in range(6):
        content += _ulog_message("F", f"t{level}:t{level + 1}[{size}] a;".encode())
    content += _ulog_message("F", b"t6:uint64_t timestamp;") + _ulog_message("A", SUBSCRIBE + b"t0")
    with pytest.raises(LogError, match="refused"):
        read_bytes(tmp_path, content, allow_damaged=True)


def test_ulog_format_bomb_cannot_be_disarmed_later_in_the_file(tmp_path: Path) -> None:
    """The parser ignores definitions after the first subscription."""
    content = ULOG_START + _ulog_message("B", bytes(40))
    for definition in [*BOMB, b"t6:uint64_t timestamp;"]:
        content += _ulog_message("F", definition)
    content += _ulog_message("A", SUBSCRIBE + b"t0") + _ulog_message("F", b"t0:uint64_t timestamp;")
    with pytest.raises(LogError, match="refused"):
        read_bytes(tmp_path, content, allow_damaged=True)


def test_ulog_format_bomb_inside_another_message_is_refused(tmp_path: Path) -> None:
    """The flags can point the parser at any byte, also into the middle of a message."""
    start = ULOG_START
    definitions = b"".join(_ulog_message("F", d) for d in [*BOMB, b"t6:uint64_t timestamp;"])
    end = _ulog_message("L", bytes(9))
    hidden_at = len(start) + 3 + 40 + len(definitions) + len(end) + 3
    flags = bytes(8) + b"\x01" + bytes(7) + struct.pack("<3Q", hidden_at, 0, 0)
    hidden = _ulog_message("A", SUBSCRIBE + b"t0")
    content = start + _ulog_message("B", flags) + definitions + end + _ulog_message("I", hidden)
    with pytest.raises(LogError, match="refused"):
        read_bytes(tmp_path, content, allow_damaged=True)


@pytest.mark.parametrize(
    "definitions",
    [
        pytest.param([*BOMB, b"t6:"], id="nested types without a single field"),
        pytest.param([b"t0:t0 a;"], id="a type that contains itself"),
        pytest.param([b"t0:uint8_t[19000] " + b"n" * 60000 + b";"], id="very long names"),
    ],
)
def test_ulog_other_ways_to_expand_are_refused(tmp_path: Path, definitions: list[bytes]) -> None:
    content = ULOG_START + _ulog_message("B", bytes(40))
    for definition in definitions:
        content += _ulog_message("F", definition)
    content += _ulog_message("A", SUBSCRIBE + b"t0")
    with pytest.raises(LogError, match="refused"):
        read_bytes(tmp_path, content, allow_damaged=True)


def test_ulog_many_subscriptions_to_a_long_broken_format_are_refused(tmp_path: Path) -> None:
    """Each one fails at the first unknown type, but only after its long definition was read."""
    content = (
        ULOG_START + _ulog_message("B", bytes(40)) + _ulog_message("F", b"t0:" + b"e x;" * 16000)
    )
    content += _ulog_message("A", SUBSCRIBE + b"t0") * 100
    with pytest.raises(LogError, match="refused"):
        read_bytes(tmp_path, content, allow_damaged=True)


def test_parser_output_is_discarded(capsys: pytest.CaptureFixture[str]) -> None:
    with silenced():
        print("noise")
        print("noise", file=sys.stderr)
    assert capsys.readouterr() == ("", "")


def test_dataflash_message_of_length_zero_does_not_hang(tmp_path: Path) -> None:
    head = b"\xa3\x95\x80"
    layout = struct.Struct("<BB4s16s64s")
    content = head + layout.pack(0x80, 89, b"FMT", b"BBnNZ", b"Type,Length,Name,Format,Columns")
    content += head + layout.pack(1, 0, b"ZERO", b"", b"") + b"\xa3\x95\x01" * 300
    for allow_damaged in (False, True):
        with pytest.raises(LogError, match=r"log\.bin"):
            read_bytes(tmp_path, content, allow_damaged=allow_damaged)


def test_missing_ardupilot_parser_is_explained(
    dataflash: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "pymavlink.DFReader", None)
    monkeypatch.delitem(sys.modules, "flightbox.readers.ardupilot", raising=False)
    with pytest.raises(LogError, match=r"flightbox\[ardupilot\]"):
        read_bytes(tmp_path, dataflash)
