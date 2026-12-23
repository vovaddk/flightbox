"""The list of rules, and the function that runs them all."""

from __future__ import annotations

from dataclasses import dataclass

from flightbox.model import FlightLog
from flightbox.rules.base import Evidence, Finding, Rule, RuleResult, Severity
from flightbox.rules.battery import check_battery
from flightbox.rules.compass import check_compass
from flightbox.rules.ekf import check_ekf
from flightbox.rules.failsafe import check_failsafes
from flightbox.rules.gnss import check_gnss
from flightbox.rules.motors import check_motors
from flightbox.rules.vibration import check_vibration
from flightbox.thresholds import Thresholds

__all__ = ["RULES", "Diagnosis", "Evidence", "Finding", "RuleResult", "Severity", "diagnose"]

RULES = (
    Rule("vibration", "Vibration", ("vibration.level", "vibration.clipping"), check_vibration),
    Rule("battery", "Battery", ("battery.low_voltage", "battery.resistance"), check_battery),
    Rule("motors", "Motors", ("motors.imbalance", "motors.saturation"), check_motors),
    Rule("compass", "Compass", ("compass.heading", "compass.interference"), check_compass),
    Rule("gnss", "GNSS", ("gnss.degraded", "gnss.interference"), check_gnss),
    Rule("ekf", "EKF", ("ekf.innovation",), check_ekf),
    Rule("failsafe", "Failsafes", ("failsafe.event", "failsafe.log_end"), check_failsafes),
)
ALL_CHECKS = tuple(check for rule in RULES for check in rule.checks)


@dataclass(frozen=True, slots=True)
class Diagnosis:
    log: FlightLog
    findings: tuple[Finding, ...]
    skipped: dict[str, str]
    metrics: dict[str, float]

    @property
    def passed(self) -> tuple[str, ...]:
        """Checks that ran and found nothing."""
        found = {f.check for f in self.findings}
        return tuple(c for c in ALL_CHECKS if c not in found and c not in self.skipped)

    @property
    def verdict(self) -> str:
        if any(f.severity is Severity.CRITICAL for f in self.findings):
            return "ground"
        if self.findings:
            return "inspect"
        return "unknown" if len(self.skipped) == len(ALL_CHECKS) else "ok"


def diagnose(log: FlightLog, thresholds: Thresholds) -> Diagnosis:
    """Run every rule. Critical findings come first, then the order in time."""
    findings: list[Finding] = []
    skipped: dict[str, str] = {}
    metrics: dict[str, float] = {}
    if not log.airborne:
        skipped = dict.fromkeys(ALL_CHECKS, "no takeoff found in this log")
        return Diagnosis(log, (), skipped, metrics)
    for rule in RULES:
        result = rule.run(log, thresholds)
        findings += result.findings
        skipped |= result.skipped
        metrics |= result.metrics
    # With several batteries or receivers one may be skipped while another has a finding.
    found = {f.check for f in findings}
    skipped = {check: reason for check, reason in skipped.items() if check not in found}
    findings.sort(key=lambda f: (f.severity is not Severity.CRITICAL, f.start))
    return Diagnosis(log, tuple(findings), skipped, metrics)
