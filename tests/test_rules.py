from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from flightbox.model import Event, EventKind, Firmware, FixType, Vehicle
from flightbox.rules import ALL_CHECKS
from flightbox.rules.battery import fit_resistance
from flightbox.rules.compass import tilt_compensated_heading
from flightbox.rules.gnss import unexplained_steps
from tests import helpers as h


def test_healthy_flight_has_no_findings_and_every_check_ran() -> None:
    diagnosis = h.diagnose_with()
    assert diagnosis.findings == ()
    assert diagnosis.skipped == {}
    assert set(diagnosis.passed) == set(ALL_CHECKS)
    assert diagnosis.verdict == "ok"


def test_log_without_flight_is_not_reported_as_healthy() -> None:
    diagnosis = h.diagnose_with(airborne=())
    assert diagnosis.verdict == "unknown"
    assert set(diagnosis.skipped) == set(ALL_CHECKS)


def test_missing_data_is_reported_as_skipped() -> None:
    diagnosis = h.diagnose_with(
        vibration=(), batteries=(), motors=None, compasses=(), gnss=(), ekf=None
    )
    assert set(diagnosis.passed) == {"failsafe.event", "failsafe.log_end"}
    assert all(diagnosis.skipped.values())


# --- Vibration ---


@pytest.mark.parametrize(
    ("firmware", "level", "expected"),
    [
        (Firmware.ARDUPILOT, 29, None),
        (Firmware.ARDUPILOT, 31, "warning"),
        (Firmware.ARDUPILOT, 61, "critical"),
        (Firmware.PX4, 4.8, None),
        (Firmware.PX4, 5.0, "warning"),
        (Firmware.PX4, 10.0, "critical"),
    ],
)
def test_vibration_uses_the_limits_of_the_firmware(
    firmware: Firmware, level: float, expected: str | None
) -> None:
    diagnosis = h.diagnose_with(firmware=firmware, vibration=(h.vibration(h.flat(level)),))
    assert h.found(diagnosis).get("vibration.level") == expected


def test_short_vibration_and_touchdown_are_ignored() -> None:
    level = h.during(50, 52, 80, 10) + h.during(129, 132, 80, 0)
    assert "vibration.level" not in h.found(h.diagnose_with(vibration=(h.vibration(level),)))


def test_old_px4_vibration_metric_is_not_judged() -> None:
    track = h.vibration(h.flat(50), level_is_comparable=False)
    diagnosis = h.diagnose_with(firmware=Firmware.PX4, vibration=(track,))
    assert "vibration.level" in diagnosis.skipped


def test_vertical_vibration_points_to_propellers() -> None:
    axes = np.stack([h.flat(10), h.flat(10), h.flat(40)], axis=1)
    diagnosis = h.diagnose_with(vibration=(h.vibration(h.flat(40), axes=axes),))
    assert "Mostly vertical" in diagnosis.findings[0].advice


@pytest.mark.parametrize(
    ("clips", "expected"),
    [
        (h.during(50, 51, 1, 0) * 9, None),
        (np.where(h.T > 60, 150.0, 0.0), "warning"),
        (np.floor(h.T) * 5, "critical"),
    ],
)
def test_clipping(clips: np.ndarray, expected: str | None) -> None:
    diagnosis = h.diagnose_with(vibration=(h.vibration(h.flat(10), clips),))
    assert h.found(diagnosis).get("vibration.clipping") == expected


# --- Battery ---


@pytest.mark.parametrize(("cell", "expected"), [(3.6, None), (3.4, "warning"), (3.2, "critical")])
def test_cell_voltage(cell: float, expected: str | None) -> None:
    track = h.battery(h.during(60, 70, cell * 6, 23), h.flat(20))
    assert h.found(h.diagnose_with(batteries=(track,))).get("battery.low_voltage") == expected


def test_low_voltage_on_the_ground_is_not_a_finding() -> None:
    track = h.battery(h.during(131, 140, 18, 23), h.flat(20))
    assert "battery.low_voltage" not in h.found(h.diagnose_with(batteries=(track,)))


@pytest.mark.parametrize("true_ohms", [0.02, 0.06, 0.18])
def test_resistance_is_recovered_despite_discharge_and_noise(true_ohms: float) -> None:
    rng = np.random.default_rng(0)
    current = 25 + 5 * np.sin(h.T) + rng.normal(0, 1, h.N)
    voltage = 25 - 0.02 * h.T - 1e-4 * h.T**2 - true_ohms * current + rng.normal(0, 0.02, h.N)
    assert fit_resistance(h.T, voltage, current) == pytest.approx(true_ohms, rel=0.05)


@pytest.mark.parametrize(
    ("per_cell", "expected"), [(0.005, None), (0.015, "warning"), (0.025, "critical")]
)
def test_resistance_is_judged_per_cell(per_cell: float, expected: str | None) -> None:
    current = 25 + 5 * np.sin(h.T)
    track = h.battery(26 - per_cell * 6 * current, current)
    diagnosis = h.diagnose_with(batteries=(track,))
    assert h.found(diagnosis).get("battery.resistance") == expected
    assert diagnosis.metrics["cell_resistance"] == pytest.approx(per_cell * 1000, rel=0.02)


def test_steady_load_and_unknown_cells_are_skipped() -> None:
    steady = h.diagnose_with(batteries=(h.battery(h.flat(23), h.flat(20)),))
    assert "too steady" in steady.skipped["battery.resistance"]
    unknown = h.diagnose_with(batteries=(h.battery(h.flat(23), h.flat(20), cells=None),))
    assert "battery.low_voltage" in unknown.skipped


# --- Motors ---


@pytest.mark.parametrize(
    ("output", "expected"), [(0.45, None), (0.48, "warning"), (0.55, "critical")]
)
def test_motor_imbalance(output: float, expected: str | None) -> None:
    diagnosis = h.diagnose_with(motors=h.motors(0.4, 0.4, output, 0.4))
    assert h.found(diagnosis).get("motors.imbalance") == expected
    if expected:
        assert "Motor 3" in diagnosis.findings[0].summary


def test_yaw_pair_gets_its_own_advice() -> None:
    diagnosis = h.diagnose_with(motors=h.motors(0.5, 0.5, 0.35, 0.35))
    assert "constant yaw" in diagnosis.findings[0].advice


def test_imbalance_needs_hover() -> None:
    moving = h.gnss(velocity_north=h.flat(8), north=8 * h.T)
    diagnosis = h.diagnose_with(motors=h.motors(0.4, 0.4, 0.6, 0.4), gnss=(moving,))
    assert "motors.imbalance" in diagnosis.skipped


@pytest.mark.parametrize(
    ("seconds", "expected"), [(0.5, None), (2.0, "warning"), (6.0, "critical")]
)
def test_saturation_counts_against_the_configured_maximum(
    seconds: float, expected: str | None
) -> None:
    full = h.during(60, 60 + seconds, 0.95, 0.4)
    track = h.motors(0.4, full, 0.4, 0.4, max_output=0.95)
    assert h.found(h.diagnose_with(motors=track)).get("motors.saturation") == expected


def test_fixed_wing_is_skipped_with_the_right_reason() -> None:
    diagnosis = h.diagnose_with(motors=None, vehicle=Vehicle.OTHER)
    assert diagnosis.skipped["motors.imbalance"] == "not a multirotor"


# --- Compass ---


def test_tilt_compensation_against_rotation_matrices() -> None:
    """Rotate a field pointing to magnetic north into the body with textbook matrices."""
    rng = np.random.default_rng(3)
    for roll, pitch, yaw in rng.uniform([-0.8, -0.8, -3.1], [0.8, 0.8, 3.1], (50, 3)):
        cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        to_body = (
            np.array([[1, 0, 0], [0, cr, sr], [0, -sr, cr]])
            @ np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
            @ np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]])
        )
        body = to_body @ np.array([0.2, 0.0, 0.45])
        heading = tilt_compensated_heading(body[None, :], np.array([roll]), np.array([pitch]))
        assert heading[0] == pytest.approx(yaw, abs=1e-9)


@pytest.mark.parametrize(
    ("degrees", "expected"), [(15, None), (30, "warning"), (-30, "warning"), (170, "critical")]
)
def test_compass_heading(degrees: float, expected: str | None) -> None:
    yaw = np.radians(h.T * 5) % (2 * np.pi) - np.pi  # turns through the +-180 degree seam
    diagnosis = h.diagnose_with(
        attitude=h.attitude(yaw),
        gnss_yaw=h.gsf(yaw),
        compasses=(h.compass(yaw + np.radians(degrees)),),
    )
    assert h.found(diagnosis).get("compass.heading") == expected


def test_declination_is_added_to_the_magnetic_heading() -> None:
    declination = np.radians(25)
    track = (h.compass(h.flat(-declination)),)  # true north, seen by a correct compass
    assert "compass.heading" not in h.found(
        h.diagnose_with(compasses=track, declination=declination)
    )
    assert "compass.heading" in h.found(h.diagnose_with(compasses=track, declination=0.0))


def test_uncertain_reference_cannot_accuse_the_compass() -> None:
    changes = {"compasses": (h.compass(h.flat(np.radians(30))),)}
    assert "compass.heading" in h.found(h.diagnose_with(gnss_yaw=h.gsf(h.flat(0), 5), **changes))
    noisy = h.diagnose_with(gnss_yaw=h.gsf(h.flat(0), 14), **changes)
    assert "compass.heading" not in h.found(noisy)
    useless = h.diagnose_with(gnss_yaw=h.gsf(h.flat(0), 40), **changes)
    assert "compass.heading" in useless.skipped


@pytest.mark.parametrize(
    ("factor", "expected"), [(1.25, None), (1.4, "warning"), (0.6, "warning"), (1.7, "critical")]
)
def test_magnetic_interference(factor: float, expected: str | None) -> None:
    track = h.compass(h.flat(0), h.flying(factor, 1.0))
    assert h.found(h.diagnose_with(compasses=(track,))).get("compass.interference") == expected


# --- GNSS ---


def test_few_satellites_alone_are_fine_but_not_with_poor_geometry() -> None:
    few = h.during(50, 60, 9, 20)
    assert "gnss.degraded" not in h.found(h.diagnose_with(gnss=(h.gnss(satellites=few),)))
    poor = h.gnss(satellites=few, hdop=h.during(50, 60, 1.7, 0.7))
    assert h.found(h.diagnose_with(gnss=(poor,)))["gnss.degraded"] == "warning"


def test_lost_fix_is_critical() -> None:
    track = h.gnss(fix=h.during(50, 53, FixType.NONE, FixType.FIX_3D))
    assert h.found(h.diagnose_with(gnss=(track,)))["gnss.degraded"] == "critical"


def test_jamming_indicator() -> None:
    def result(level: float) -> str | None:
        track = h.gnss(jamming_indicator=h.during(50, 60, level, 15))
        return h.found(h.diagnose_with(gnss=(track,))).get("gnss.interference")

    assert result(75) is None
    assert result(90) == "warning"


def test_position_jump_is_seen_but_fast_flight_is_not() -> None:
    fast = h.gnss(north=30 * h.T, velocity_north=h.flat(30))
    assert "gnss.interference" not in h.found(h.diagnose_with(gnss=(fast,)))
    jump = h.gnss(north=30 * h.T + h.during(60, 200, 15, 0), velocity_north=h.flat(30))
    assert h.found(h.diagnose_with(gnss=(jump,)))["gnss.interference"] == "critical"


def test_steps_across_a_gap_are_not_compared() -> None:
    track = h.gnss(north=h.during(60, 200, 50, 0))
    keep = (h.T < 58) | (h.T > 62)
    cut = {
        f.name: getattr(track, f.name)[keep]
        for f in dataclasses.fields(track)
        if f.name != "instance"
    }
    assert unexplained_steps(dataclasses.replace(track, **cut)).max() == 0


# --- EKF ---


def test_ekf_needs_two_votes_for_critical() -> None:
    high = h.during(50, 55, 0.9, 0.1)
    assert "ekf.innovation" not in h.found(h.diagnose_with(ekf=h.ekf(velocity=high)))
    two = h.diagnose_with(ekf=h.ekf(velocity=high, position=high))
    assert h.found(two)["ekf.innovation"] == "critical"
    # Height has no vote in the failsafe of ArduPilot.
    assert "ekf.innovation" not in h.found(h.diagnose_with(ekf=h.ekf(velocity=high, height=high)))


def test_single_rejected_sensor_is_a_warning() -> None:
    diagnosis = h.diagnose_with(ekf=h.ekf(height=h.during(50, 55, 1.4, 0.1)))
    assert h.found(diagnosis)["ekf.innovation"] == "warning"
    assert "height" in diagnosis.findings[0].summary


# --- Failsafes ---


def _failsafe(t: float, *, active: bool = True, critical: bool = False) -> Event:
    return Event(t, EventKind.FAILSAFE, "radio", "Radio failsafe", active, critical)


def test_failsafe_lasts_until_it_clears() -> None:
    diagnosis = h.diagnose_with(events=(_failsafe(50), _failsafe(62, active=False)))
    (finding,) = diagnosis.findings
    assert (finding.check, finding.start, finding.end) == ("failsafe.event", 50, 62)


def test_failsafe_on_the_bench_is_ignored() -> None:
    events = (_failsafe(1), _failsafe(3, active=False))
    assert h.diagnose_with(events=events).findings == ()


def test_log_that_ends_in_the_air() -> None:
    cut = h.diagnose_with(duration=130.0)
    assert h.found(cut)["failsafe.log_end"] == "critical"
    assert cut.verdict == "ground"
