"""Compass against GNSS, and magnetic interference from the power system.

Ground course is not heading: a multirotor can fly sideways. The comparison therefore uses
the yaw that both EKFs estimate from IMU and GNSS velocity alone (the Gaussian sum filter,
XKY0 in ArduPilot and yaw_estimator_status in PX4). It never sees the compass, so it is an
independent witness. It only becomes accurate after the aircraft has accelerated, which is
what its sigma tells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flightbox.model import FlightLog, FloatArray, MagTrack, MotorTrack
from flightbox.rules.base import Evidence, Finding, RuleResult, Severity
from flightbox.rules.signals import (
    coverage,
    interpolate,
    interpolate_angle,
    smooth_angle,
    sustained,
    too_little,
    total,
    within,
    wrap,
)
from flightbox.thresholds import CompassLimits, Thresholds

MIN_SAMPLES = 20
MIN_IDLE_SAMPLES = 5
"""PX4 starts the log at arming and writes the compass twice per second, so there are few."""
IDLE_OUTPUT = 0.05
MAX_YAW_GAP = 3.0
"""Seconds between two GNSS yaw samples that may still be joined by a straight line."""
MIN_COMPARED = 0.5
"""Share of the flight with an accurate GNSS yaw that is needed to call the compass good."""


def check_compass(log: FlightLog, thresholds: Thresholds) -> RuleResult:
    result = RuleResult()
    if not log.compasses:
        reason = "no compass messages in the log"
        result.skipped = {"compass.heading": reason, "compass.interference": reason}
        return result
    if log.attitude is None or log.gnss_yaw is None:
        result.skipped["compass.heading"] = "no attitude or no GNSS-derived yaw in the log"
    else:
        _worst(result, [_heading(log, c, thresholds.compass, result) for c in log.compasses])

    if log.motors is None:
        result.skipped["compass.interference"] = "no motor outputs to compare with"
    else:
        motors, limits = log.motors, thresholds.compass
        _worst(result, [_interference(log, c, motors, limits, result) for c in log.compasses])
    return result


def _worst(result: RuleResult, findings: list[Finding | None]) -> None:
    """One finding per check: several compasses usually suffer from the same cause."""
    present = [f for f in findings if f is not None]
    if present:
        result.findings.append(
            max(present, key=lambda f: (f.severity is Severity.CRITICAL, f.evidence[0].value))
        )


def tilt_compensated_heading(field: FloatArray, roll: FloatArray, pitch: FloatArray) -> FloatArray:
    """Magnetic heading in radians from a body-frame field (forward, right, down)."""
    x, y, z = field.T
    level_x = (
        x * np.cos(pitch) + y * np.sin(roll) * np.sin(pitch) + z * np.cos(roll) * np.sin(pitch)
    )
    level_y = y * np.cos(roll) - z * np.sin(roll)
    return np.arctan2(-level_y, level_x)


@dataclass(frozen=True, slots=True)
class HeadingError:
    t: FloatArray
    degrees: FloatArray
    """Compass minus GNSS yaw, smoothed over 2 s."""
    sigma_degrees: FloatArray
    """Uncertainty of the GNSS yaw."""


def heading_error(log: FlightLog, compass: MagTrack, limits: CompassLimits) -> HeadingError | None:
    """Compare compass and GNSS yaw wherever the GNSS yaw is accurate enough.

    Without a known declination the median difference is removed.
    """
    attitude, reference = log.attitude, log.gnss_yaw
    if attitude is None or reference is None:
        return None
    t = compass.t
    roll = interpolate_angle(t, attitude.t, attitude.roll)
    pitch = interpolate(t, attitude.t, attitude.pitch)
    sigma = np.degrees(interpolate(t, reference.t, reference.sigma, MAX_YAW_GAP))
    yaw = interpolate_angle(t, reference.t, reference.yaw, MAX_YAW_GAP)
    difference = tilt_compensated_heading(compass.field, roll, pitch) - yaw
    usable = within(t, log.airborne, 2.0) & (sigma < limits.yaw_sigma_limit.value)
    usable &= np.isfinite(difference)
    if usable.sum() < MIN_SAMPLES:
        return None
    t, difference = t[usable], difference[usable]
    if log.declination is not None:
        error = wrap(difference + log.declination)
    else:
        offset = np.arctan2(np.median(np.sin(difference)), np.median(np.cos(difference)))
        error = wrap(difference - offset)
    return HeadingError(t, np.degrees(smooth_angle(t, error, 2.0)), sigma[usable])


def _heading(
    log: FlightLog, compass: MagTrack, limits: CompassLimits, result: RuleResult
) -> Finding | None:
    error = heading_error(log, compass, limits)
    if error is None:
        result.skipped["compass.heading"] = "the GNSS yaw never became accurate in this flight"
        return None
    compared = coverage(error.t, np.ones(error.t.size, dtype=np.bool_), log.airborne, 2.0)
    if compared < MIN_COMPARED:
        result.skipped["compass.heading"] = (
            f"the GNSS yaw was only accurate for {compared:.0%} of the flight"
        )
    elif log.declination is None:
        result.skipped["compass.heading"] = (
            "declination is not in the log, so only a changing error could be ruled out"
        )
    remark = (
        ""
        if log.declination is not None
        else " Declination is not in the log, so a constant error cannot be seen."
    )
    t, size = error.t, np.abs(error.degrees)
    if compass is log.compasses[0]:
        result.metrics["heading_error_p95"] = float(np.percentile(size, 95))

    hold = limits.heading_sustain.value
    certain = size > limits.yaw_sigma_factor.value * error.sigma_degrees
    off = sustained(t, certain & (size > limits.heading_warning.value), hold)
    if not off:
        return None
    far_off = sustained(t, certain & (size > limits.heading_critical.value), hold)
    limit = limits.heading_critical if far_off else limits.heading_warning
    return Finding(
        check="compass.heading",
        severity=Severity.CRITICAL if far_off else Severity.WARNING,
        title="Compass disagrees with GNSS",
        summary=(
            f"Compass {compass.instance} was more than {limit.value:g}° away from the yaw derived "
            f"from GNSS velocity for {total(far_off or off):.0f} s.{remark}"
        ),
        intervals=off,
        evidence=(
            Evidence("Largest heading error", float(size.max()), "deg", limit),
            Evidence("Time above warning level", total(off), "s", limits.heading_sustain),
        ),
        advice=(
            "Check that the compass is mounted firmly and in the configured orientation, "
            "away from power wires and magnets. Then calibrate it outdoors."
        ),
    )


def _interference(
    log: FlightLog,
    compass: MagTrack,
    motors: MotorTrack,
    limits: CompassLimits,
    result: RuleResult,
) -> Finding | None:
    strength = np.linalg.norm(compass.field, axis=1)
    throttle = interpolate(compass.t, motors.t, motors.output.mean(axis=1))
    # Some logs start without motor messages; those samples are before arming.
    before_arming = compass.t < log.armed[0].start
    idle = (np.nan_to_num(throttle) < IDLE_OUTPUT) & (before_arming | np.isfinite(throttle))
    flying = within(compass.t, log.airborne, 2.0)
    if idle.sum() < MIN_IDLE_SAMPLES or flying.sum() < MIN_SAMPLES:
        result.skipped["compass.interference"] = "too few compass samples with the motors stopped"
        return None
    quiet = float(np.median(strength[idle]))
    loaded = float(np.median(strength[flying]))
    change = abs(loaded / quiet - 1.0)
    if compass is log.compasses[0]:
        result.metrics["mag_interference"] = change
    if change <= limits.interference_warning.value:
        share = coverage(compass.t, np.isfinite(strength), log.airborne)
        if (reason := too_little(share, "compass samples")) is not None:
            result.skipped["compass.interference"] = reason
        return None
    critical = change > limits.interference_critical.value
    return Finding(
        check="compass.interference",
        severity=Severity.CRITICAL if critical else Severity.WARNING,
        title="Magnetic interference from the power system",
        summary=(
            f"The field at compass {compass.instance} changed by {change:.0%} "
            "when the motors were running."
        ),
        intervals=log.airborne,
        evidence=(
            Evidence(
                "Change of field strength",
                change,
                "share",
                limits.interference_critical if critical else limits.interference_warning,
            ),
            Evidence("Field with motors stopped", quiet, "G"),
            Evidence("Field in flight", loaded, "G"),
        ),
        advice=(
            "Move the compass away from battery and ESC wires, twist the power wires, then "
            "calibrate the compass and its motor compensation."
        ),
    )
