"""What a rule returns."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

from flightbox.model import FlightLog, Interval
from flightbox.thresholds import Threshold, Thresholds


class Severity(StrEnum):
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class Evidence:
    """A measured value, and the threshold it was compared with."""

    name: str
    value: float
    unit: str
    limit: Threshold | None = None


@dataclass(frozen=True, slots=True)
class Finding:
    check: str
    """Stable identifier, for example ``vibration.level``."""
    severity: Severity
    title: str
    summary: str
    intervals: tuple[Interval, ...]
    """When the condition was met. Never empty."""
    evidence: tuple[Evidence, ...]
    advice: str
    """What to inspect on the aircraft."""

    @property
    def start(self) -> float:
        return self.intervals[0].start

    @property
    def end(self) -> float:
        return self.intervals[-1].end


@dataclass(slots=True)
class RuleResult:
    findings: list[Finding] = field(default_factory=list[Finding])
    skipped: dict[str, str] = field(default_factory=dict[str, str])
    """Checks that could not run, with the reason. Silence must not look like health."""
    metrics: dict[str, float] = field(default_factory=dict[str, float])
    """Numbers for the fleet history, recorded for healthy flights too."""


type RuleFunction = Callable[[FlightLog, Thresholds], RuleResult]


@dataclass(frozen=True, slots=True)
class Rule:
    id: str
    title: str
    checks: tuple[str, ...]
    run: RuleFunction
