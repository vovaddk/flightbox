"""The machine-readable result."""

from __future__ import annotations

from typing import Any

from flightbox import __version__
from flightbox.model import Interval
from flightbox.rules import Diagnosis, Evidence, Finding

FORMAT_VERSION = 1


def to_dict(diagnosis: Diagnosis) -> dict[str, Any]:
    log = diagnosis.log
    return {
        "format": FORMAT_VERSION,
        "flightbox": __version__,
        "log": {
            "name": log.name,
            "sha256": log.sha256,
            "firmware": log.firmware.value,
            "firmware_version": version_text(log.firmware_version),
            "vehicle": log.vehicle.value,
            "start_utc": log.start_utc.isoformat() if log.start_utc else None,
            "duration_s": round(log.duration, 3),
            "flight_time_s": round(log.flight_time, 3),
            "damaged": log.damaged,
            "notes": list(log.notes),
        },
        "verdict": diagnosis.verdict,
        "findings": [_finding(f) for f in diagnosis.findings],
        "passed": list(diagnosis.passed),
        "skipped": diagnosis.skipped,
        "metrics": {k: round(v, 6) for k, v in diagnosis.metrics.items()},
    }


def version_text(version: tuple[int, int, int] | None) -> str | None:
    return ".".join(map(str, version)) if version else None


def _finding(finding: Finding) -> dict[str, Any]:
    return {
        "check": finding.check,
        "severity": finding.severity.value,
        "title": finding.title,
        "summary": finding.summary,
        "intervals_s": [_interval(i) for i in finding.intervals],
        "evidence": [_evidence(e) for e in finding.evidence],
        "advice": finding.advice,
    }


def _interval(interval: Interval) -> list[float]:
    return [round(interval.start, 3), round(interval.end, 3)]


def _evidence(evidence: Evidence) -> dict[str, Any]:
    limit = evidence.limit
    return {
        "name": evidence.name,
        "value": round(evidence.value, 6),
        "unit": evidence.unit,
        "limit": None
        if limit is None
        else {
            "value": limit.value,
            "unit": limit.unit,
            "basis": limit.basis,
            "source": limit.source,
        },
    }
