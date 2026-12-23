"""Differences between motors in hover, and motors that ran out of thrust.

In a steady hover every motor of a balanced multirotor works about equally hard. A motor
that has to work harder carries more weight or gives less thrust per command.

ArduPilot logs the output after its thrust curve and PX4 before it, so the same fault gives
somewhat different percentages.
"""

from __future__ import annotations

import numpy as np

from flightbox.model import BoolArray, FlightLog, FloatArray, Interval, MotorTrack, Vehicle
from flightbox.rules.base import Evidence, Finding, RuleResult, Severity
from flightbox.rules.signals import coverage, interpolate, sustained, too_little, total, within
from flightbox.thresholds import MotorLimits, Thresholds

EDGE_TRIM = 3.0
MIN_HOVER_SECONDS = 10.0


def check_motors(log: FlightLog, thresholds: Thresholds) -> RuleResult:
    result = RuleResult()
    track = log.motors
    if track is None:
        reason = (
            "not a multirotor"
            if log.vehicle is Vehicle.OTHER
            else "no motor outputs in the log, or unknown which outputs drive motors"
        )
        result.skipped = {"motors.imbalance": reason, "motors.saturation": reason}
        return result
    _imbalance(log, track, thresholds.motors, result)
    _saturation(log, track, thresholds.motors, result)
    return result


def _hover(log: FlightLog, track: MotorTrack, limits: MotorLimits) -> BoolArray:
    mask = within(track.t, log.airborne, EDGE_TRIM)
    if log.attitude is not None:
        a = log.attitude
        tilt = np.arccos(np.clip(np.cos(a.roll) * np.cos(a.pitch), -1.0, 1.0))
        mask &= interpolate(track.t, a.t, tilt) < np.radians(limits.hover_tilt.value)
    if log.gnss:
        g = log.gnss[0]
        speed = interpolate(track.t, g.t, np.hypot(g.velocity_north, g.velocity_east))
        mask &= ~(speed > limits.hover_speed.value)
    return mask


def _imbalance(log: FlightLog, track: MotorTrack, limits: MotorLimits, result: RuleResult) -> None:
    hover = sustained(track.t, _hover(log, track, limits), 1.0)
    if total(hover) < MIN_HOVER_SECONDS:
        result.skipped["motors.imbalance"] = (
            f"less than {MIN_HOVER_SECONDS:g} s of hover in the flight"
        )
        return
    mean = track.output[within(track.t, hover)].mean(axis=0)
    typical = float(np.median(mean))
    if typical <= 0.02:
        result.skipped["motors.imbalance"] = "motors were idle in hover"
        return
    deviation = mean / typical - 1.0
    worst = int(np.argmax(np.abs(deviation)))
    size = float(abs(deviation[worst]))
    names = track.numbers
    result.metrics["motor_imbalance"] = size
    if size <= limits.imbalance_warning.value:
        return
    critical = size > limits.imbalance_critical.value
    direction = "harder" if deviation[worst] > 0 else "less"
    pair = ""
    if _fights_yaw(deviation):
        high, low = (names[:2], names[2:])[:: 1 if deviation[0] > deviation[2] else -1]
        pair = f" Motors {high[0]} and {high[1]} both work harder than {low[0]} and {low[1]}."
    result.findings.append(
        Finding(
            check="motors.imbalance",
            severity=Severity.CRITICAL if critical else Severity.WARNING,
            title="Uneven motor load in hover",
            summary=(
                f"Motor {names[worst]} worked {size:.0%} {direction} than the typical motor "
                f"over {total(hover):.0f} s of hover.{pair}"
            ),
            intervals=hover,
            evidence=(
                Evidence(
                    f"Motor {names[worst]} against the median",
                    float(deviation[worst]),
                    "share",
                    limits.imbalance_critical if critical else limits.imbalance_warning,
                ),
                *(
                    Evidence(f"Motor {n} mean", float(m), "share")
                    for n, m in zip(names, mean, strict=True)
                ),
            ),
            advice=_advice(deviation, worst, names[worst]),
        )
    )


def _fights_yaw(deviation: FloatArray) -> bool:
    """Both motors of one spin direction work harder than the other two.

    In the standard X order of both autopilots motors 1 and 2 spin one way, 3 and 4 the other.
    """
    if deviation.size != 4:
        return False
    first, second = deviation[:2].mean(), deviation[2:].mean()
    rest = np.abs(np.concatenate((deviation[:2] - first, deviation[2:] - second))).max()
    return bool(abs(first - second) / 2 > 2 * rest)


def _advice(deviation: FloatArray, worst: int, number: int) -> str:
    if _fights_yaw(deviation):
        return (
            "The two motors of one spin direction work harder than the other two, so the "
            "aircraft fights a constant yaw. Check for a twisted arm or a motor that is not "
            "vertical. This assumes the standard motor order for an X frame."
        )
    if deviation[worst] > 0:
        return (
            f"Check motor {number}: propeller damage or wrong type, bearing drag, ESC. If its "
            "neighbour is high too, check the centre of gravity."
        )
    return (
        f"Motor {number} carries less than the others. Check the centre of gravity first, "
        "then the opposite motor."
    )


def _saturation(log: FlightLog, track: MotorTrack, limits: MotorLimits, result: RuleResult) -> None:
    flying = within(track.t, log.airborne)
    if not flying.any():
        result.skipped["motors.saturation"] = "no motor samples in flight"
        return
    share = coverage(track.t, np.ones(track.t.size, dtype=np.bool_), log.airborne)
    if (reason := too_little(share, "motor samples")) is not None:
        result.skipped["motors.saturation"] = reason
    ceiling = limits.saturation_level.value * track.max_output
    found: list[tuple[int, tuple[Interval, ...]]] = []
    for motor in range(track.count):
        at_limit = flying & (track.output[:, motor] >= ceiling)
        when = sustained(track.t, at_limit, limits.saturation_sustain.value, max_gap=0.3)
        if when:
            found.append((motor, when))
    longest = max((total(when) for _, when in found), default=0.0)
    result.metrics["motor_saturation_s"] = longest
    if not found:
        return
    motor, when = max(found, key=lambda item: total(item[1]))
    critical = longest >= limits.saturation_critical.value
    result.findings.append(
        Finding(
            check="motors.saturation",
            severity=Severity.CRITICAL if critical else Severity.WARNING,
            title="Motor at full output",
            summary=(
                f"Motor {track.numbers[motor]} was at its limit for {longest:.1f} s"
                + (f", {len(found)} motors were affected." if len(found) > 1 else ".")
            ),
            intervals=when,
            evidence=(
                Evidence(
                    f"Motor {track.numbers[motor]} time at full output",
                    longest,
                    "s",
                    limits.saturation_critical if critical else limits.saturation_sustain,
                ),
                Evidence("Output counted as full", ceiling, "share", limits.saturation_level),
            ),
            advice=(
                "With a motor at its limit the autopilot cannot hold attitude. One motor: check "
                "its propeller, bearings and ESC. All motors: the aircraft is too heavy or the "
                "battery too weak for this flight."
            ),
        )
    )
