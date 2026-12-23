"""How well the sensors agreed with the state estimate."""

from __future__ import annotations

import numpy as np

from flightbox.model import Firmware, FlightLog
from flightbox.rules.base import Evidence, Finding, RuleResult, Severity
from flightbox.rules.signals import coverage, sustained, too_little, total, within
from flightbox.thresholds import Thresholds

ADVICE = {
    "velocity": "Look for vibration findings first, then GNSS reception.",
    "position": "Look for GNSS findings first, then vibration.",
    "height": "Check the barometer for airflow and light leaks, then vibration.",
    "compass": "Look for compass findings, then calibrate the compass.",
}


def check_ekf(log: FlightLog, thresholds: Thresholds) -> RuleResult:
    limits = thresholds.ekf
    result = RuleResult()
    track = log.ekf
    if track is None:
        result.skipped["ekf.innovation"] = "no EKF status messages in the log"
        return result
    flying = within(track.t, log.airborne)
    if not flying.any():
        result.skipped["ekf.innovation"] = "no EKF samples in flight"
        return result

    ratios = {
        "velocity": track.velocity,
        "position": track.position,
        "height": track.height,
        "compass": track.compass,
    }
    for name, values in ratios.items():
        share = coverage(track.t, np.isfinite(values), log.airborne)
        if (reason := too_little(share, f"{name} test ratios")) is not None:
            result.skipped["ekf.innovation"] = reason
    clean = {name: np.nan_to_num(values) for name, values in ratios.items()}
    peaks = {name: float(values[flying].max()) for name, values in clean.items()}
    worst = max(peaks, key=lambda name: peaks[name])
    result.metrics["ekf_ratio_p95"] = max(
        float(np.percentile(values[flying], 95)) for values in clean.values()
    )

    level = limits.failsafe_ratio.value
    votes = np.zeros(track.t.size)
    for name in ("velocity", "position", "compass"):
        votes += clean[name] >= level
    if log.firmware is Firmware.ARDUPILOT:
        # Velocity alone is enough at twice the level, unless optical flow works (ekf_check.cpp).
        votes += clean["velocity"] >= 2 * level
    failsafe = sustained(track.t, flying & (votes >= 2), limits.failsafe_sustain.value)
    rejected = {
        name: when
        for name, values in clean.items()
        if (
            when := sustained(
                track.t,
                flying & (values > limits.rejected_ratio.value),
                limits.rejected_sustain.value,
            )
        )
    }
    if not failsafe and not rejected:
        return result

    if failsafe:
        summary = (
            f"Velocity, position or compass disagreed strongly with the estimate for "
            f"{total(failsafe):.0f} s. ArduPilot triggers its EKF failsafe at this level."
        )
        intervals = failsafe
    else:
        worst = max(rejected, key=lambda name: total(rejected[name]))
        intervals = rejected[worst]
        summary = f"The EKF rejected {worst} measurements for {total(intervals):.0f} s."
    result.findings.append(
        Finding(
            check="ekf.innovation",
            severity=Severity.CRITICAL if failsafe else Severity.WARNING,
            title="State estimate unreliable" if failsafe else "EKF rejected a sensor",
            summary=summary,
            intervals=intervals,
            evidence=tuple(
                Evidence(
                    f"Peak {name} ratio",
                    peaks[name],
                    "ratio",
                    limits.failsafe_ratio if failsafe else limits.rejected_ratio,
                )
                for name in ratios
            ),
            advice=ADVICE[worst],
        )
    )
    return result
