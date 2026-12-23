"""Vibration level and accelerometer clipping.

High vibration makes the EKF drift, because the accelerometer average is no longer the true
acceleration. Clipping is worse: the sensor reached its range and the peak is lost.
"""

from __future__ import annotations

import numpy as np

from flightbox.model import Firmware, FlightLog, Interval, VibrationTrack
from flightbox.rules.base import Evidence, Finding, RuleResult, Severity
from flightbox.rules.signals import coverage, sustained, too_little, total, within
from flightbox.thresholds import Thresholds, VibrationLimits

LANDING_TRIM = 2.0
"""Seconds left out after takeoff and before landing: touchdown always shakes the frame."""
CLIP_WINDOW = 10.0


def check_vibration(log: FlightLog, thresholds: Thresholds) -> RuleResult:
    limits = thresholds.vibration
    result = RuleResult()
    if not log.vibration:
        reason = "no VIBE or vehicle_imu_status messages in the log"
        result.skipped = {"vibration.level": reason, "vibration.clipping": reason}
        return result

    levels = [f for t in log.vibration if (f := _level(log, t, limits, result)) is not None]
    clips = [f for t in log.vibration if (f := _clipping(log, t, limits, result)) is not None]
    # One complete IMU is enough, because all of them feel the same shaking.
    share = max(
        coverage(v.t, np.isfinite(v.level), log.airborne, LANDING_TRIM) for v in log.vibration
    )
    if (reason := too_little(share, "vibration samples")) is not None:
        result.skipped = {"vibration.level": reason, "vibration.clipping": reason} | result.skipped
    # Several IMUs feel the same shaking: report the worst one, not three copies.
    for group in (levels, clips):
        if group:
            result.findings.append(
                max(group, key=lambda f: (f.severity is Severity.CRITICAL, f.evidence[0].value))
            )
    return result


def _level(
    log: FlightLog, track: VibrationTrack, limits: VibrationLimits, result: RuleResult
) -> Finding | None:
    if not track.level_is_comparable:
        result.skipped["vibration.level"] = "PX4 before 1.13 logs this metric in another unit"
        return None
    flying = within(track.t, log.airborne, LANDING_TRIM)
    if not flying.any():
        result.skipped["vibration.level"] = "no vibration samples in flight"
        return None
    is_ardupilot = log.firmware is Firmware.ARDUPILOT
    warning = limits.ardupilot_warning if is_ardupilot else limits.px4_warning
    critical = limits.ardupilot_critical if is_ardupilot else limits.px4_critical

    typical = float(np.percentile(track.level[flying], 95))
    result.metrics["vibration_p95"] = max(result.metrics.get("vibration_p95", 0.0), typical)

    hold = limits.sustain.value
    high = sustained(track.t, flying & (track.level > warning.value), hold)
    if not high:
        return None
    very_high = sustained(track.t, flying & (track.level > critical.value), hold)
    peak = float(track.level[flying].max())
    limit = critical if very_high else warning
    return Finding(
        check="vibration.level",
        severity=Severity.CRITICAL if very_high else Severity.WARNING,
        title="High vibration",
        summary=(
            f"IMU {track.imu} was above {limit.value:g} m/s² "
            f"for {total(very_high or high):.0f} s of the flight."
        ),
        intervals=high,
        evidence=(
            Evidence("Peak level", peak, "m/s^2", limit),
            Evidence("95th percentile in flight", typical, "m/s^2", warning),
            Evidence("Time above warning level", total(high), "s", limits.sustain),
        ),
        advice=_advice(track, high),
    )


def _advice(track: VibrationTrack, when: tuple[Interval, ...]) -> str:
    """Axis hints as given in the ArduPilot vibration guide."""
    base = "Check propellers for damage and balance, motor bearings and loose screws."
    if track.axes is None:
        return base + " Then check the mounting of the flight controller."
    x, y, z = np.median(track.axes[within(track.t, when)], axis=0)
    if z > 1.5 * max(x, y):
        return (
            "Mostly vertical: check for a bent propeller blade and vertical play in the motor "
            "shafts, then propeller balance."
        )
    if max(x, y) > 1.5 * min(x, y) and min(x, y) < 0.5 * track.level.max():
        return (
            "Mostly along one horizontal axis: check the mounting of the flight controller, for "
            "example a cable that pulls on it, then propellers and motors."
        )
    return base


def _clipping(
    log: FlightLog, track: VibrationTrack, limits: VibrationLimits, result: RuleResult
) -> Finding | None:
    flying = within(track.t, log.airborne, LANDING_TRIM)
    if flying.sum() < 2:
        result.skipped["vibration.clipping"] = "no vibration samples in flight"
        return None
    # Both ends of a step must be in the same flight: clips on the ground in between are normal.
    # The counter only grows; a smaller value means that the sensor restarted.
    in_flight = np.zeros(track.t.size - 1, dtype=np.bool_)
    for interval in log.airborne:
        inside = within(track.t, [interval], LANDING_TRIM)
        in_flight |= inside[:-1] & inside[1:]
    steps = np.where(in_flight, np.maximum(np.diff(track.clips), 0.0), 0.0)
    count = float(steps.sum())
    result.metrics["clips"] = max(result.metrics.get("clips", 0.0), count)
    if count <= limits.clips_warning.value:
        return None
    moments = track.t[1:][steps > 0]
    windows = np.unique((moments - log.airborne[0].start) // CLIP_WINDOW)
    regular = windows.size >= limits.clip_windows_critical.value
    return Finding(
        check="vibration.clipping",
        severity=Severity.CRITICAL if regular else Severity.WARNING,
        title="Accelerometer clipping",
        summary=(
            f"IMU {track.imu} hit the end of its range {count:.0f} times in flight"
            + (", again and again through the flight." if regular else ".")
        ),
        intervals=(Interval(float(moments[0]), float(moments[-1])),),
        evidence=(
            Evidence("Clipping events in flight", count, "count", limits.clips_warning),
            Evidence(
                "10 s windows with clipping",
                float(windows.size),
                "count",
                limits.clip_windows_critical,
            ),
        ),
        advice=(
            "Do not fly before this is fixed: altitude and position estimates can fail. Check "
            "that nothing hits the flight controller, then its damping, propellers and motors."
        ),
    )
