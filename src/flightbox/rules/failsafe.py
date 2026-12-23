"""Failsafes that the autopilot reported, and logs that stop in the air."""

from __future__ import annotations

from flightbox.model import Event, EventKind, FlightLog, Interval
from flightbox.rules.base import Evidence, Finding, RuleResult, Severity
from flightbox.rules.signals import total
from flightbox.thresholds import Thresholds

ADVICE = {
    "radio": "Check receiver, antennas and failsafe setup, then do a range test.",
    "gcs": "Check the telemetry radio and its antenna.",
    "battery": "See the battery findings. Check that the failsafe levels suit this pack.",
    "gnss": "See the GNSS findings.",
    "ekf": "See the EKF, vibration, GNSS and compass findings for the cause.",
    "crash": "Inspect the whole airframe before the next flight.",
    "thrust": "Check propellers, motors and ESCs. See the motor findings.",
    "vibration": "See the vibration findings. Check propellers and motors.",
    "fence": "Check the fence settings and the flight plan.",
}
MARGIN = 1.0
"""Failsafes often disarm the aircraft, so the event may come just after disarming."""


def check_failsafes(log: FlightLog, _: Thresholds) -> RuleResult:
    result = RuleResult()
    by_source: dict[str, list[Event]] = {}
    for event in log.events:
        if event.kind is EventKind.FAILSAFE:
            by_source.setdefault(event.source, []).append(event)
    count = 0
    for source, events in by_source.items():
        when, active = _active_periods(events, log)
        if not when:
            continue
        count += len(when)
        labels = ", ".join(dict.fromkeys(e.label for e in active))
        critical = any(e.critical for e in active)
        result.findings.append(
            Finding(
                check="failsafe.event",
                severity=Severity.CRITICAL if critical else Severity.WARNING,
                title=active[0].label,
                summary=(
                    f"The autopilot reported it {_times(len(when))}, "
                    f"active for {total(when):.0f} s in all. Messages: {labels}."
                ),
                intervals=when,
                evidence=(
                    Evidence("Times triggered", float(len(when)), "count"),
                    Evidence("Total time active", total(when), "s"),
                ),
                advice=ADVICE.get(source, "Look up this event in the autopilot documentation."),
            )
        )
    if not log.failsafes_logged:
        result.skipped["failsafe.event"] = "the log has no messages that report failsafes"
    result.metrics["failsafes"] = float(count)
    _log_end(log, result)
    return result


def _times(count: int) -> str:
    return "once" if count == 1 else f"{count} times"


def _active_periods(
    events: list[Event], log: FlightLog
) -> tuple[tuple[Interval, ...], list[Event]]:
    """From each trigger to its clear event. Triggers on the bench, disarmed, do not count."""
    periods: list[Interval] = []
    counted: list[Event] = []
    begin: Event | None = None
    for event in events:
        armed = any(i.start - MARGIN <= event.t <= i.end + MARGIN for i in log.armed)
        if event.active and armed:
            counted.append(event)
            begin = begin or event
        elif not event.active and begin is not None:
            periods.append(Interval(begin.t, event.t))
            begin = None
    if begin is not None:
        periods.append(Interval(begin.t, log.duration))
    return tuple(periods), counted


def _log_end(log: FlightLog, result: RuleResult) -> None:
    """A log that stops in the air usually means that the autopilot lost power."""
    if not log.airborne or log.airborne[-1].end < log.duration - 0.5:
        return
    last = log.airborne[-1]
    result.findings.append(
        Finding(
            check="failsafe.log_end",
            severity=Severity.CRITICAL,
            title="Log ends in flight",
            summary="The last sample is from the air. There is no landing in the log.",
            intervals=(Interval(max(last.start, last.end - 5.0), last.end),),
            evidence=(Evidence("Flight time until the log stops", last.duration, "s"),),
            advice=(
                "Usually a loss of power: check the battery plug, power module and its cable. "
                "It can also be a full or failing SD card."
            ),
        )
    )
