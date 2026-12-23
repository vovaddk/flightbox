"""Mistakes found by an independent review and with real logs, one test for each."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from flightbox.fleet import Fleet, open_fleet
from flightbox.model import FixType, FlightLog, FloatArray, GnssTrack, Interval, Track
from flightbox.readers.table import guess_cells, resolve_cells
from flightbox.rules import ALL_CHECKS
from flightbox.rules.signals import coverage, interpolate, within
from tests import helpers as h


def _keep[T: Track](track: T, keep: np.ndarray, t: FloatArray | None = None) -> T:
    """The same track with fewer samples."""
    changes: dict[str, Any] = {}
    for f in dataclasses.fields(track):
        value = getattr(track, f.name)
        if isinstance(value, np.ndarray):
            changes[f.name] = value[keep]
    if t is not None:
        changes["t"] = t[keep]
    return dataclasses.replace(track, **changes)


def _once_per_second(track: GnssTrack | Any) -> Any:
    """1 Hz with a few milliseconds of jitter, the default rate of slow PX4 topics."""
    rng = np.random.default_rng(1)
    return _keep(track, np.arange(h.N) % 10 == 0, h.T + rng.uniform(0, 0.005, h.N))


def test_slow_topics_are_not_split_into_single_samples() -> None:
    shaking = _once_per_second(h.vibration(h.flat(80)))
    assert h.found(h.diagnose_with(vibration=(shaking,)))["vibration.level"] == "critical"
    lost = _once_per_second(h.gnss(fix=h.during(50, 110, FixType.NONE, FixType.FIX_3D)))
    (finding,) = h.diagnose_with(gnss=(lost,)).findings
    assert finding.end - finding.start == pytest.approx(60, abs=1.1)


@pytest.mark.parametrize("rows_after_loss", [False, True])
def test_receiver_that_dies_in_flight(rows_after_loss: bool) -> None:
    """ArduPilot then writes one row without a fix every 4 s, or nothing at all."""
    track = h.gnss(fix=np.where(h.T < 50, 3.0, 0.0))
    keep = h.T < 50
    if rows_after_loss:
        keep |= np.arange(h.N) % 40 == 0
    (finding,) = h.diagnose_with(gnss=(_keep(track, keep),)).findings
    assert (finding.check, finding.severity.value) == ("gnss.degraded", "critical")
    assert finding.start == pytest.approx(50, abs=0.2)
    assert finding.end == pytest.approx(h.AIR.end, abs=2.1)


NAN = h.flat(np.nan)
NO_DATA: list[tuple[str, dict[str, Any]]] = [
    ("ekf.innovation", {"ekf": h.ekf(velocity=NAN, position=NAN, height=NAN, compass=NAN)}),
    ("gnss.degraded", {"gnss": (h.gnss(hdop=NAN),)}),
    ("gnss.degraded", {"gnss": (h.gnss(satellites=NAN),)}),
    ("gnss.interference", {"gnss": (h.gnss(velocity_north=NAN),)}),
    ("gnss.interference", {"gnss": (h.gnss(jamming_indicator=NAN),)}),
    ("vibration.level", {"vibration": (_keep(h.vibration(h.flat(10)), h.T < 40),)}),
    ("vibration.clipping", {"vibration": (_keep(h.vibration(h.flat(10)), h.T < 40),)}),
    ("battery.low_voltage", {"batteries": (_keep(h.battery(h.flat(23), h.flat(9)), h.T < 40),)}),
    ("motors.saturation", {"motors": _keep(h.motors(0.4, 0.4, 0.4, 0.4), h.T < 40)}),
    ("compass.heading", {"gnss_yaw": _keep(h.gsf(h.flat(0)), h.T < 40)}),
    ("compass.heading", {"declination": None}),
    ("compass.interference", {"compasses": (_keep(h.compass(h.flat(0)), h.T < 40),)}),
    ("failsafe.event", {"failsafes_logged": False}),
]


@pytest.mark.parametrize(("check", "changes"), NO_DATA)
def test_a_check_without_enough_data_never_passes(check: str, changes: dict[str, Any]) -> None:
    diagnosis = h.diagnose_with(**changes)
    assert check in diagnosis.skipped
    assert check not in diagnosis.passed


def test_isolated_spikes_are_not_one_long_event() -> None:
    spikes = np.where(np.arange(h.N) % 9 == 0, 35.0, 10.0)
    assert "vibration.level" not in h.found(h.diagnose_with(vibration=(h.vibration(spikes),)))


def test_clipping_on_the_ground_between_two_flights() -> None:
    clips = np.where(h.T > 70, 150.0, 0.0)
    two = (Interval(10, 60), Interval(80, 130))
    diagnosis = h.diagnose_with(airborne=two, vibration=(h.vibration(h.flat(10), clips),))
    assert diagnosis.metrics["clips"] == 0


def test_every_compass_is_checked() -> None:
    turned = dataclasses.replace(h.compass(h.flat(np.radians(60))), instance=1)
    (finding,) = h.diagnose_with(compasses=(h.compass(h.flat(0)), turned)).findings
    assert finding.check == "compass.heading"
    assert "Compass 1" in finding.summary


def test_hole_in_the_reference_yaw_is_not_a_compass_error() -> None:
    yaw = np.radians(h.during(50, 90, 90, 0))
    reference = _keep(h.gsf(yaw), (h.T < 48) | (h.T > 92))
    diagnosis = h.diagnose_with(
        attitude=h.attitude(yaw), compasses=(h.compass(yaw),), gnss_yaw=reference
    )
    assert "compass.heading" not in h.found(diagnosis)


def test_very_high_velocity_ratio_alone_is_an_ekf_failsafe() -> None:
    track = h.ekf(velocity=h.during(50, 60, 1.7, 0.1))
    assert h.found(h.diagnose_with(ekf=track))["ekf.innovation"] == "critical"


@pytest.mark.parametrize(
    ("pack_voltage", "cells"),
    [
        (25.2, [6]),
        (26.1, [6]),  # LiHV
        (50.4, [12]),
        (46.2, [12]),
        (42.0, [10, 12]),  # full 10S or empty 12S
        (21.0, [5, 6]),
        (0.5, []),
    ],
)
def test_cell_count_is_only_guessed_when_it_is_clear(pack_voltage: float, cells: list[int]) -> None:
    assert guess_cells(np.full(100, pack_voltage)) == cells


def test_coverage() -> None:
    t = np.arange(0, 100, 1.003)
    everything = np.ones(t.size, dtype=np.bool_)
    assert coverage(t, everything, [Interval(10, 90)]) == pytest.approx(1, abs=0.01)
    assert coverage(t, t < 50, [Interval(10, 90)]) == pytest.approx(0.5, abs=0.02)
    assert coverage(t, everything, []) == 0


def test_interpolation_stops_at_a_hole() -> None:
    known, values = np.array([0.0, 1.0, 9.0, 10.0]), np.array([0.0, 1.0, 9.0, 10.0])
    out = interpolate(np.array([0.5, 1.0, 5.0, 9.5]), known, values, max_gap=3)
    assert out[[0, 1, 3]] == pytest.approx([0.5, 1, 9.5])
    assert np.isnan(out[2])


def test_undated_flight_keeps_its_place(tmp_path: Any) -> None:
    from datetime import UTC, datetime  # noqa: PLC0415

    def add(fleet: Fleet, number: int, day: int | None) -> None:
        start = datetime(2026, 1, day, tzinfo=UTC) if day else None
        log: FlightLog = dataclasses.replace(
            h.healthy(), sha256=f"{number:064d}", name=str(number), start_utc=start
        )
        fleet.add(dataclasses.replace(h.diagnose_with(), log=log), "A", None)

    with open_fleet(tmp_path / "f.sqlite", create=True) as fleet:
        for number, day in ((1, None), (2, 5), (3, None), (4, 9), (5, 7)):
            add(fleet, number, day)
        assert [f.name for f in fleet.flights()] == ["1", "2", "3", "5", "4"]


def test_all_checks_run_on_the_healthy_reference() -> None:
    assert set(h.diagnose_with().passed) == set(ALL_CHECKS)


# Found with real logs from the PX4 and ArduPilot projects.


def test_hole_in_the_whole_log_is_not_a_dead_receiver() -> None:
    keep = (h.T < 40) | (h.T > 100)
    log = h.healthy()
    assert log.motors is not None
    assert log.attitude is not None
    diagnosis = h.diagnose_with(
        gnss=(_keep(h.gnss(), keep),),
        vibration=tuple(_keep(v, keep) for v in log.vibration),
        batteries=tuple(_keep(b, keep) for b in log.batteries),
        motors=_keep(log.motors, keep),
        attitude=_keep(log.attitude, keep),
    )
    assert "gnss.degraded" not in h.found(diagnosis)
    assert "gnss.degraded" in diagnosis.skipped


def test_two_lost_messages_of_a_slow_topic_are_not_a_dead_receiver() -> None:
    once = np.arange(h.N) % 10 == 0
    track = _keep(h.gnss(), once & ~((h.T > 49.5) & (h.T < 51.5)))
    assert np.diff(track.t).max() == pytest.approx(3.0)
    assert "gnss.degraded" not in h.found(h.diagnose_with(gnss=(track,)))


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ([(1, "from the log"), (6, "from BAT1_N_CELLS")], (6, "from BAT1_N_CELLS")),
        ([(1, "from the log")], (6, "assumed from voltage")),
        ([(6, "from the log"), (4, "from BAT1_N_CELLS")], (6, "from the log")),
    ],
)
def test_cell_count_that_does_not_fit_the_voltage(
    configured: list[tuple[float, str]], expected: tuple[int, str]
) -> None:
    notes: list[str] = []
    assert resolve_cells(0, configured, np.full(100, 25.0), notes) == expected
    assert any("do not fit" in n for n in notes) == (configured[0][0] == 1)


def test_compass_baseline_from_a_log_that_starts_at_arming() -> None:
    """Twice per second, and only a few seconds between arming and takeoff."""
    slow = (np.arange(h.N) % 5 == 0) & within(h.T, [Interval(h.AIR.start - 4, h.AIR.end)])
    track = _keep(h.compass(h.flat(0), h.flying(0.9, 0.5)), slow)
    diagnosis = h.diagnose_with(compasses=(track,), motors=h.motors(*[h.flying(0.4, 0.0)] * 4))
    assert h.found(diagnosis)["compass.interference"] == "critical"


def test_summary_names_the_pair_that_fights_yaw() -> None:
    (finding,) = h.diagnose_with(motors=h.motors(0.27, 0.28, 0.53, 0.55)).findings
    assert "Motors 3 and 4 both work harder than 1 and 2." in finding.summary
