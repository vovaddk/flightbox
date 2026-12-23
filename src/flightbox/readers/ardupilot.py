"""ArduPilot DataFlash ``.bin`` reader, on top of pymavlink.

This is the only module that imports pymavlink. The package is an optional extra because of
its licence, see the README.

Field meanings and units come from the ``LogStructure.h`` files in the ArduPilot source.
pymavlink already applies the scaling that is part of the field format, such as centi-units.
"""

from __future__ import annotations

import contextlib
import io
import math
import re
from array import array
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from flightbox.errors import DamagedLogError, LogError
from flightbox.model import (
    AttitudeTrack,
    BatteryTrack,
    EkfTrack,
    Event,
    EventKind,
    Firmware,
    FixType,
    FlightLog,
    FloatArray,
    GnssTrack,
    GnssYawTrack,
    Interval,
    MagTrack,
    MotorTrack,
    Vehicle,
    VibrationTrack,
)
from flightbox.readers.table import (
    Clock,
    Table,
    airborne_from_motors,
    intervals_from_switches,
    local_position,
    resolve_cells,
    rows_where,
)

GPS_EPOCH = datetime(1980, 1, 6, tzinfo=UTC)
GPS_UTC_LEAP_SECONDS = 18
HEADER_BYTES = 3
BLOCK_PADDING = 528
"""Block-based logs may end with this much unused page space (value used by pymavlink)."""

NUMERIC = (
    "ARM", "ATT", "BAT", *(f"BAT{n}" for n in range(2, 10)), "EV", "ERR", "GPS", "GPS2",
    "MAG", "MAG2", "MAG3", "NKF4", "NKF9", "NKY0", "RCOU", "STAT", "UBX1", "VER", "VIBE",
    "XKF4", "XKF9", "XKY0",
)  # fmt: skip
TEXT = ("MODE", "MSG", "PARM")

TRICOPTER, TAIL_SERVO = 7, 39
"""FRAME_CLASS, and the output function that is motor 7 on other frames."""
CELL_FULL = 4.2

EV_ARMED, EV_DISARMED, EV_LANDED, EV_NOT_LANDED = 10, 11, 18, 28

# LogErrorSubsystem in AP_Logger.h: number -> (source, label, critical)
FAILSAFE_SUBSYSTEMS: dict[int, tuple[str, str, bool]] = {
    2: ("radio", "Radio receiver stopped sending", False),
    3: ("compass", "Compass unhealthy", True),
    5: ("radio", "Radio failsafe", False),
    6: ("battery", "Battery failsafe", True),
    8: ("gcs", "Ground station link failsafe", False),
    9: ("fence", "Fence breach", False),
    11: ("gnss", "GPS glitch", False),
    12: ("crash", "Crash or loss of control detected", True),
    16: ("ekf", "EKF check: bad variance", True),
    17: ("ekf", "EKF failsafe", True),
    18: ("barometer", "Barometer unhealthy", True),
    19: ("cpu", "CPU load watchdog", True),
    23: ("terrain", "Terrain data failsafe", False),
    25: ("thrust", "Thrust loss detected", True),
    29: ("vibration", "Vibration failsafe", True),
    30: ("internal", "Autopilot internal error", True),
    31: ("deadreckoning", "Dead reckoning failsafe", True),
}


class _Rows:
    """Everything the reader needs, copied out of pymavlink objects."""

    def __init__(self) -> None:
        self.numeric: dict[str, dict[str, array[float]]] = {}
        self.units: dict[tuple[str, str], str] = {}
        self.parameters: dict[str, float] = {}
        self.messages: list[tuple[float, str]] = []
        self.modes: list[tuple[float, str]] = []
        self.has_errors = False
        """The log defines the message that reports failsafes, even if none happened."""

    def columns(self, name: str) -> dict[str, FloatArray]:
        found = self.numeric.get(name, {})
        length = len(found.get("TimeUS", ()))
        return {
            key: np.array(values, dtype=np.float64)
            for key, values in found.items()
            if len(values) == length
        }


def read_ardupilot(path: Path, sha256: str, allow_damaged: bool) -> FlightLog:
    rows, problem = _extract(path)
    if problem and not allow_damaged:
        raise DamagedLogError(f"{path.name}: {problem}")
    return _build(path.name, sha256, rows, problem)


class _Formats(dict[int, Any]):
    """Message definitions without impossible lengths.

    A message is at least its 3 byte header. pymavlink steps forward by the length that the
    file declares, so a declared length of 0 would keep it in the same place forever.
    """

    def __setitem__(self, kind: int, definition: Any) -> None:
        if definition.len >= HEADER_BYTES:
            super().__setitem__(kind, definition)


def _reader_class() -> Any:
    try:
        from pymavlink.DFReader import DFReader_binary  # noqa: PLC0415
    except ImportError as error:
        raise LogError(
            "reading ArduPilot logs needs pymavlink: pip install 'flightbox[ardupilot]'"
        ) from error

    class Reader(DFReader_binary):
        def init_arrays(self, progress_callback: Any = None) -> None:
            self.formats = _Formats(self.formats)
            super().init_arrays(progress_callback)  # pyright: ignore[reportUnknownMemberType]

        def init_arrays_fast(self, progress_callback: Any = None) -> None:
            """Index in Python: hardly slower, and no compiled code sees untrusted bytes."""
            self.init_arrays(progress_callback)

    return Reader


def _extract(path: Path) -> tuple[_Rows, str | None]:
    reader_class = _reader_class()

    # pymavlink reports corruption by printing; its text is replaced by our own check below.
    noise = io.StringIO()
    # Created in two steps, so that the file can be closed when __init__ fails half-way.
    reader = reader_class.__new__(reader_class)
    with contextlib.redirect_stdout(noise), contextlib.redirect_stderr(noise):
        try:
            reader.__init__(str(path), zero_time_base=True)
            problem = _structural_problem(reader)
            rows = _collect(reader)
        except Exception as error:
            raise DamagedLogError(
                f"{path.name}: not a readable DataFlash log ({type(error).__name__})"
            ) from error
        finally:
            for name in ("data_map", "filehandle"):
                if (handle := getattr(reader, name, None)) is not None:
                    handle.close()
    return rows, problem


def _structural_problem(reader: Any) -> str | None:
    """Account for every byte: messages must be contiguous and end at the end of the file."""
    size: int = reader.data_len
    used = 0
    end = 0
    for kind, offsets in enumerate(reader.offsets):
        if len(offsets) == 0:
            continue
        message = reader.formats.get(kind)
        if message is None:
            continue
        used += len(offsets) * message.len
        end = max(end, int(offsets[-1]) + message.len)
    if used == 0:
        return "the file contains no DataFlash messages"
    if end > size:
        return f"the log is truncated: the last message is cut off at byte {size}"
    gap = end - used
    if gap != 0:
        return f"the log is corrupt: about {abs(gap)} bytes do not belong to any message"
    tail = bytes(reader.data_map[end:size])
    if tail.strip(b"\x00\xff") or len(tail) >= BLOCK_PADDING:
        return f"the log is truncated or corrupt: unreadable data after byte {end}"
    return None


def _collect(reader: Any) -> _Rows:
    rows = _Rows()
    rows.has_errors = "ERR" in reader.name_to_id
    wanted = [*NUMERIC, *TEXT]
    while (message := reader.recv_match(type=wanted, strict=True)) is not None:
        name: str = message.get_type()
        stamp = getattr(message, "TimeUS", None)
        if name == "PARM":
            value = getattr(message, "Value", None)
            if isinstance(value, int | float) and math.isfinite(value):
                rows.parameters[str(message.Name)] = float(value)
            continue
        if not isinstance(stamp, int | float):
            continue
        if name == "MSG":
            rows.messages.append((float(stamp), str(getattr(message, "Message", ""))))
        elif name == "MODE":
            rows.modes.append((float(stamp), str(reader.flightmode)))
        else:
            table = rows.numeric.setdefault(name, {})
            for column in message.fmt.columns:
                value = getattr(message, column)
                if isinstance(value, int | float):
                    table.setdefault(column, array("d")).append(float(value))
                if (name, column) not in rows.units:
                    rows.units[name, column] = str(message.fmt.get_unit(column))
    return rows


def _build(name: str, sha256: str, rows: _Rows, problem: str | None) -> FlightLog:
    clock = Clock.from_timestamps([rows.columns(n).get("TimeUS", np.empty(0)) for n in NUMERIC])
    if clock is None:
        raise LogError(f"{name}: the log has no timestamped flight data")

    notes: list[str] = [problem] if problem else []
    split = _Splitter(rows, clock)
    vehicle, version = _identity(rows)
    motors = _motors(split, rows.parameters, vehicle, notes)
    events = _events(split, rows, clock)
    armed = _armed(split, clock)
    if not armed:
        notes.append("The log has no arming event, the whole log is treated as armed.")
        armed = [Interval(0.0, clock.duration)]
    airborne = _airborne(split, clock)
    if not airborne and motors is not None:
        airborne = airborne_from_motors(motors, armed)
        if airborne:
            notes.append("No takeoff or landing event, flight time is estimated from the motors.")

    return FlightLog(
        name=name,
        sha256=sha256,
        firmware=Firmware.ARDUPILOT,
        firmware_version=version,
        vehicle=vehicle,
        start_utc=_start_utc(split, clock),
        duration=clock.duration,
        armed=tuple(armed),
        airborne=tuple(airborne),
        vibration=_vibration(split),
        batteries=_batteries(split, rows.parameters, notes),
        motors=motors,
        attitude=_attitude(split),
        compasses=_compasses(split, rows.parameters),
        gnss_yaw=_gnss_yaw(split, rows, notes),
        gnss=_gnss(split),
        ekf=_ekf(split),
        declination=_declination(rows.parameters),
        events=events,
        notes=tuple(notes),
        damaged=problem is not None,
        failsafes_logged=rows.has_errors,
    )


class _Splitter:
    """Tables per sensor instance. Old firmware used MAG2, GPS2 instead of an index field."""

    def __init__(self, rows: _Rows, clock: Clock) -> None:
        self._rows = rows
        self._clock = clock

    def one(self, name: str, *, every_row: bool = False) -> Table | None:
        columns = self._rows.columns(name)
        if "TimeUS" not in columns:
            return None
        table = Table(columns["TimeUS"], columns, self._clock, every_row=every_row)
        return table if len(table) else None

    def by_instance(self, name: str, *index_fields: str) -> dict[int, Table]:
        columns = self._rows.columns(name)
        if "TimeUS" not in columns:
            return {}
        index = next((columns[f] for f in index_fields if f in columns), None)
        if index is None:
            table = self.one(name)
            return {0: table} if table else {}
        result: dict[int, Table] = {}
        for value in np.unique(index[np.isfinite(index)])[:16]:
            part = rows_where(columns, index == value)
            table = Table(part["TimeUS"], part, self._clock)
            if len(table):
                result[int(value)] = table
        return result

    def numbered(self, name: str, *index_fields: str) -> dict[int, Table]:
        result = self.by_instance(name, *index_fields)
        for number in range(2, 10):
            table = self.one(f"{name}{number}")
            if table is not None:
                result.setdefault(number - 1, table)
        return result


def _identity(rows: _Rows) -> tuple[Vehicle, tuple[int, int, int] | None]:
    text = " ".join(message for _, message in rows.messages[:50])
    vehicle = Vehicle.UNKNOWN
    if "Copter" in text:
        vehicle = Vehicle.MULTIROTOR
    elif re.search(r"ArduPlane|Rover|ArduSub|Blimp|AntennaTracker", text):
        vehicle = Vehicle.OTHER
    build = rows.columns("VER").get("BU")
    if build is not None and build.size:
        vehicle = Vehicle.MULTIROTOR if build[0] == 2 else Vehicle.OTHER
    match = re.search(r"V(\d+)\.(\d+)\.(\d+)", text)
    version = (int(match[1]), int(match[2]), int(match[3])) if match else None
    return vehicle, version


def _start_utc(split: _Splitter, clock: Clock) -> datetime | None:
    table = split.numbered("GPS", "I").get(0)
    if table is None:
        return None
    week = table.column("GWk", 1000, 5000)
    millis = table.column("GMS", 0, 7 * 86_400_000)
    valid = np.flatnonzero(np.isfinite(week) & np.isfinite(millis))
    if valid.size == 0:
        return None
    i = int(valid[0])
    seconds = float(millis[i]) / 1e3 - GPS_UTC_LEAP_SECONDS - float(table.t[i])
    return GPS_EPOCH + timedelta(weeks=float(week[i]), seconds=seconds)


def _switches(table: Table | None, column: str, on: int, off: int) -> list[tuple[float, bool]]:
    if table is None:
        return []
    values = table.column(column, 0, 255)
    return [(float(t), v == on) for t, v in zip(table.t, values, strict=True) if v in (on, off)]


def _armed(split: _Splitter, clock: Clock) -> list[Interval]:
    switches = _switches(split.one("ARM"), "ArmState", 1, 0)
    if not switches:
        switches = _switches(split.one("EV", every_row=True), "Id", EV_ARMED, EV_DISARMED)
    return intervals_from_switches(switches, clock.duration)


def _airborne(split: _Splitter, clock: Clock) -> list[Interval]:
    switches = _switches(split.one("EV", every_row=True), "Id", EV_NOT_LANDED, EV_LANDED)
    if not switches:  # planes have no such events, but log their own estimate
        switches = _switches(split.one("STAT"), "isFlying", 1, 0)
    return intervals_from_switches(switches, clock.duration)


def _vibration(split: _Splitter) -> tuple[VibrationTrack, ...]:
    tracks: list[VibrationTrack] = []
    for imu, table in split.by_instance("VIBE", "IMU").items():
        axes = np.stack([table.column(f"Vibe{a}", 0, 1000) for a in "XYZ"], axis=1)
        good = np.isfinite(axes).all(axis=1)
        if not good.any():
            continue
        # Up to 4.0 one message holds the counters of three IMUs: keep the worst one.
        names = ("Clip",) if table.has("Clip") else ("Clip0", "Clip1", "Clip2")
        clips = np.max([np.nan_to_num(table.column(n, 0, 2**32)) for n in names], axis=0)
        tracks.append(
            VibrationTrack(
                t=table.t[good],
                imu=imu,
                level=axes[good].max(axis=1),
                axes=axes[good],
                clips=clips[good],
            )
        )
    return tuple(tracks)


def _batteries(
    split: _Splitter, parameters: dict[str, float], notes: list[str]
) -> tuple[BatteryTrack, ...]:
    # There is no parameter for the cell count. This one is set to 4.2 V per cell, or 0 if unused.
    full = parameters.get("MOT_BAT_VOLT_MAX", 0.0)
    tracks: list[BatteryTrack] = []
    for instance, table in split.numbered("BAT", "Inst", "Instance").items():
        voltage = table.column("Volt", 1.0, 1000)
        good = np.isfinite(voltage)
        if not good.any():
            continue
        current = table.column("Curr", -50, 2000)
        if not np.nan_to_num(current).any():
            current = np.full(len(table), np.nan)  # a monitor without a current sensor logs zeros
        configured = round(full / CELL_FULL) if instance == 0 else 0
        cells, source = resolve_cells(
            instance, [(configured, "from MOT_BAT_VOLT_MAX")], voltage, notes
        )
        tracks.append(
            BatteryTrack(
                t=table.t[good],
                instance=instance,
                voltage=voltage[good],
                current=current[good],
                consumed_mah=table.column("CurrTot", 0, 1e6)[good],
                cells=cells,
                cells_source=source,
            )
        )
    return tuple(tracks)


def motor_channels(parameters: dict[str, float]) -> dict[int, int]:
    """Output channel of each motor, from SERVOn_FUNCTION (33-40 is motor 1-8, 82-85 is 9-12)."""
    numbers = {function: function - 32 for function in range(33, 41)}
    numbers |= {function: function - 73 for function in range(82, 86)}
    if parameters.get("FRAME_CLASS") == TRICOPTER:
        del numbers[TAIL_SERVO]
    found: dict[int, int] = {}
    for channel in range(1, 15):
        function = int(parameters.get(f"SERVO{channel}_FUNCTION", 0))
        if function in numbers:
            found.setdefault(numbers[function], channel)
    return dict(sorted(found.items()))


def _motors(
    split: _Splitter, parameters: dict[str, float], vehicle: Vehicle, notes: list[str]
) -> MotorTrack | None:
    table = split.one("RCOU")
    if table is None or vehicle is not Vehicle.MULTIROTOR:
        return None
    channels = motor_channels(parameters)
    if len(channels) < 3:
        notes.append("The log does not say which outputs drive motors (SERVOn_FUNCTION).")
        return None
    low = parameters.get("MOT_PWM_MIN", 1000.0)
    high = parameters.get("MOT_PWM_MAX", 2000.0)
    if not 500 <= low < high <= 2500:
        low, high = 1000.0, 2000.0
        notes.append("MOT_PWM_MIN/MAX are not usable, assumed 1000 to 2000 us.")
    pwm = np.stack([table.column(f"C{c}", 0, 3000) for c in channels.values()], axis=1)
    good = np.isfinite(pwm).all(axis=1)
    if not good.any():
        return None
    output = np.clip((pwm[good] - low) / (high - low), 0.0, 1.0)
    spin_max = parameters.get("MOT_SPIN_MAX", 0.95)
    return MotorTrack(
        t=table.t[good],
        output=output,
        max_output=spin_max if 0.5 <= spin_max <= 1.0 else 0.95,
        numbers=tuple(channels),
    )


def _attitude(split: _Splitter) -> AttitudeTrack | None:
    table = split.one("ATT")
    if table is None:
        return None
    radians = math.pi / 180
    roll = table.column("Roll", -math.pi, math.pi, radians)
    pitch = table.column("Pitch", -math.pi, math.pi, radians)
    yaw = table.column("Yaw", -2 * math.pi, 2 * math.pi, radians)
    good = np.isfinite(roll) & np.isfinite(pitch) & np.isfinite(yaw)
    if not good.any():
        return None
    return AttitudeTrack(t=table.t[good], roll=roll[good], pitch=pitch[good], yaw=yaw[good])


def _compasses(split: _Splitter, parameters: dict[str, float]) -> tuple[MagTrack, ...]:
    tracks: list[MagTrack] = []
    for instance, table in split.numbered("MAG", "I").items():
        # A compass that is switched off is often the one inside the autopilot, near the wires.
        if parameters.get(f"COMPASS_USE{instance + 1 if instance else ''}", 1.0) == 0:
            continue
        field = np.stack([table.column(f"Mag{a}", -20, 20, 1e-3) for a in "XYZ"], axis=1)
        good = np.isfinite(field).all(axis=1) & (np.abs(field).max(axis=1) > 0)
        if good.any():
            tracks.append(MagTrack(t=table.t[good], instance=instance, field=field[good]))
    return tuple(tracks)


def _gnss_yaw(split: _Splitter, rows: _Rows, notes: list[str]) -> GnssYawTrack | None:
    for name in ("XKY0", "NKY0"):
        tables = split.by_instance(name, "C")
        if not tables:
            continue
        table = tables[min(tables)]
        # Radians up to about 4.1, degrees later: only the unit in the log itself is reliable.
        unit = rows.units.get((name, "YC"), "")
        if unit.startswith("deg"):
            scale = math.pi / 180
        elif unit == "rad":
            scale = 1.0
        else:
            notes.append(f"{name} has no unit information, compass heading is not checked.")
            return None
        yaw = table.column("YC", -2 * math.pi - 0.1, 2 * math.pi + 0.1, scale)
        sigma = table.column("YCS", 0, 10, scale)
        good = np.isfinite(yaw) & np.isfinite(sigma)
        if good.any():
            return GnssYawTrack(t=table.t[good], yaw=yaw[good], sigma=sigma[good])
    return None


def _gnss(split: _Splitter) -> tuple[GnssTrack, ...]:
    tracks: list[GnssTrack] = []
    jamming = split.by_instance("UBX1", "Instance")
    for instance, table in split.numbered("GPS", "I").items():
        fix = np.minimum(np.nan_to_num(table.column("Status", 0, 20)), FixType.FIX_3D)
        fix = np.where(fix < FixType.FIX_2D, float(FixType.NONE), fix)
        north, east, altitude = local_position(
            table.column("Lat", -90, 90),
            table.column("Lng", -180, 180),
            table.column("Alt", -1000, 50_000),
            fix >= FixType.FIX_3D,
        )
        speed = table.column("Spd", 0, 500)
        course = table.column("GCrs", -2 * math.pi, 2 * math.pi, math.pi / 180)
        tracks.append(
            GnssTrack(
                t=table.t,
                instance=instance,
                fix=fix,
                satellites=table.column("NSats", 0, 200),
                hdop=table.column("HDop", 0, 100),
                north=north,
                east=east,
                altitude=altitude,
                velocity_north=speed * np.cos(course),
                velocity_east=speed * np.sin(course),
                jamming_indicator=_hold(jamming.get(instance), "jamInd", table.t),
                receiver_alarm=np.zeros(len(table), dtype=np.bool_),
            )
        )
    return tuple(tracks)


def _hold(table: Table | None, column: str, t: FloatArray) -> FloatArray:
    """The latest value of a slower message at each time in ``t``."""
    if table is None:
        return np.full(t.size, np.nan)
    values = table.column(column, 0, 255)
    index = np.searchsorted(table.t, t, side="right") - 1
    return np.where(index >= 0, values[np.maximum(index, 0)], np.nan)


def _ekf(split: _Splitter) -> EkfTrack | None:
    for name in ("XKF4", "NKF4"):
        tables = split.by_instance(name, "C")
        second = split.one(name.replace("4", "9"))  # core 1 up to 4.0
        if second is not None:
            tables.setdefault(1, second)
        if not tables:
            continue
        table = tables[_primary_core(tables)]

        def ratio(column: str, source: Table = table) -> FloatArray:
            return source.column(column, 0, 1e9)

        return EkfTrack(
            t=table.t,
            velocity=ratio("SV"),
            position=ratio("SP"),
            height=ratio("SH"),
            compass=ratio("SM"),
        )
    return None


def _primary_core(tables: dict[int, Table]) -> int:
    """The core that was in control most of the time, from the PI field."""
    votes = np.concatenate([t.column("PI", 0, 10) for t in tables.values()])
    votes = votes[np.isfinite(votes)]
    if votes.size:
        numbers, counts = np.unique(votes, return_counts=True)
        winner = int(numbers[int(np.argmax(counts))])
        if winner in tables:
            return winner
    return min(tables)


def _declination(parameters: dict[str, float]) -> float | None:
    """COMPASS_DEC is in radians; exactly 0 means that it was never set."""
    value = parameters.get("COMPASS_DEC", 0.0)
    return value if value != 0 and abs(value) <= math.pi else None


def _events(split: _Splitter, rows: _Rows, clock: Clock) -> tuple[Event, ...]:
    events: list[Event] = []
    in_log: Callable[[float], bool] = clock.contains
    for stamp, mode in rows.modes:
        if in_log(stamp):
            events.append(Event(clock.seconds(stamp), EventKind.MODE, "mode", mode))
    for stamp, text in rows.messages:
        if in_log(stamp) and text.startswith(("Potential Thrust Loss", "Yaw Imbalance")):
            events.append(Event(clock.seconds(stamp), EventKind.INFO, "autopilot", text))
    for interval in _armed(split, clock):
        events.append(Event(interval.start, EventKind.ARMING, "arming", "Armed"))
        if interval.end < clock.duration:
            events.append(Event(interval.end, EventKind.ARMING, "arming", "Disarmed", False))
    errors = split.one("ERR", every_row=True)
    if errors is not None:
        subsystem = errors.column("Subsys", 0, 255)
        code = errors.column("ECode", 0, 255)
        for t, number, value in zip(errors.t, subsystem, code, strict=True):
            known = FAILSAFE_SUBSYSTEMS.get(int(np.nan_to_num(number)))
            if known is not None and np.isfinite(value):
                source, label, critical = known
                events.append(
                    Event(float(t), EventKind.FAILSAFE, source, label, bool(value != 0), critical)
                )
    return tuple(sorted(events, key=lambda e: e.t))
