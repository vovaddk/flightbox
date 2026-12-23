"""Weak GNSS reception and signs of interference.

The two are separate checks on purpose. Few satellites are usually trees or buildings.
A high jamming indicator or a position that jumps is something else, but a log alone cannot
tell a jammer from the aircraft's own USB 3 cable. The finding therefore says "suspected".
"""

from __future__ import annotations

import numpy as np

from flightbox.model import BoolArray, FixType, FlightLog, FloatArray, GnssTrack, Interval, Track
from flightbox.rules.base import Evidence, Finding, RuleResult, Severity
from flightbox.rules.signals import (
    MIN_COVERAGE,
    coverage,
    longest_step,
    sustained,
    too_little,
    total,
    typical_step,
    within,
)
from flightbox.thresholds import GnssLimits, Thresholds

MAX_STEP = 1.5
"""Longest time between two positions that can still be compared, in seconds."""
MIN_SILENCE = 2.0
"""A receiver that sends nothing for longer than this, while other sensors do, is lost."""


def check_gnss(log: FlightLog, thresholds: Thresholds) -> RuleResult:
    result = RuleResult()
    receivers = [
        g for g in log.gnss if within(g.t, log.airborne).any() or (g.fix >= FixType.FIX_3D).any()
    ]
    if not receivers:
        reason = "no GNSS samples in flight"
        result.skipped = {"gnss.degraded": reason, "gnss.interference": reason}
        return result
    for track in receivers:
        _degraded(log, track, thresholds.gnss, result, primary=track is receivers[0])
        _interference(log, track, thresholds.gnss, result)
    return result


def _silences(log: FlightLog, track: GnssTrack) -> tuple[Interval, ...]:
    """Holes in the messages of a receiver while another sensor kept being logged.

    A log can lose everything for a while, for example when the SD card is too slow. That says
    nothing about the receiver.
    ArduPilot writes a row without a fix only every 4 s once a receiver stops answering.
    """
    others: list[Track] = [*log.vibration, *log.batteries]
    others += [x for x in (log.attitude, log.motors) if x is not None]
    limit = max(MIN_SILENCE, longest_step(track.t))
    found: list[Interval] = []
    for flight in log.airborne:
        inside = track.t[within(track.t, [flight])]
        edges = np.concatenate(([flight.start], inside, [flight.end]))
        for i in np.flatnonzero(np.diff(edges) > limit):
            hole = Interval(float(edges[i]), float(edges[i + 1]))
            if any(_kept_logging(x.t, hole) for x in others):
                found.append(hole)
    return tuple(found)


def _kept_logging(t: FloatArray, hole: Interval) -> bool:
    samples = int(within(t, [hole]).sum())
    return samples * typical_step(t) >= MIN_COVERAGE * hole.duration


def _share(log: FlightLog, track: GnssTrack, valid: BoolArray) -> float:
    return coverage(track.t, valid, log.airborne)


def _degraded(
    log: FlightLog, track: GnssTrack, limits: GnssLimits, result: RuleResult, *, primary: bool
) -> None:
    flying = within(track.t, log.airborne)
    has_fix = track.fix >= FixType.FIX_3D
    few = track.satellites < limits.satellites_warning.value
    weak = track.hdop > limits.hdop_warning.value
    weak |= few & (track.hdop > limits.hdop_with_few_satellites.value)
    hdop = track.hdop[flying & np.isfinite(track.hdop)]
    satellites = track.satellites[flying & np.isfinite(track.satellites)]
    if primary and hdop.size:
        result.metrics["hdop_p95"] = float(np.percentile(hdop, 95))

    no_fix = sustained(track.t, flying & ~has_fix, limits.fix_loss.value)
    lost = _merge((*no_fix, *_silences(log, track)))
    poor = sustained(track.t, flying & (weak | ~has_fix), limits.sustain.value)
    if not lost and not poor:
        for valid, what in (
            (np.isfinite(track.hdop), "HDOP values"),
            (np.isfinite(track.satellites), "satellite counts"),
        ):
            if (reason := too_little(_share(log, track, valid), what)) is not None:
                result.skipped["gnss.degraded"] = reason
        return
    evidence: list[Evidence] = []
    if hdop.size:
        evidence.append(Evidence("Highest HDOP", float(hdop.max()), "ratio", limits.hdop_warning))
    if satellites.size:
        evidence.append(
            Evidence(
                "Fewest satellites", float(satellites.min()), "count", limits.satellites_warning
            )
        )
    if lost:
        evidence.append(Evidence("Time without 3D fix", total(lost), "s", limits.fix_loss))
    result.findings.append(
        Finding(
            check="gnss.degraded",
            severity=Severity.CRITICAL if lost else Severity.WARNING,
            title="GNSS fix lost in flight" if lost else "Weak GNSS reception",
            summary=(
                f"Receiver {track.instance} had no 3D fix, or sent nothing, "
                f"for {total(lost):.0f} s in the air."
                if lost
                else f"Receiver {track.instance} had poor geometry for {total(poor):.0f} s."
            ),
            intervals=_merge((*lost, *poor)),
            evidence=tuple(evidence),
            advice=(
                "Check the antenna, its cable and ground plane, and that nothing covers it. "
                "Compare with another flight at the same place before replacing parts."
            ),
        )
    )


def _merge(intervals: tuple[Interval, ...]) -> tuple[Interval, ...]:
    merged: list[Interval] = []
    for i in sorted(intervals, key=lambda i: i.start):
        if merged and i.start <= merged[-1].end:
            merged[-1] = Interval(merged[-1].start, max(merged[-1].end, i.end))
        else:
            merged.append(i)
    return tuple(merged)


def unexplained_steps(track: GnssTrack) -> FloatArray:
    """Metres between each position and where the reported velocity should have led to.

    The first element is 0. Steps across a gap or without a 3D fix are 0 as well.
    """
    dt = np.diff(track.t)
    expected_north = (track.velocity_north[:-1] + track.velocity_north[1:]) / 2 * dt
    expected_east = (track.velocity_east[:-1] + track.velocity_east[1:]) / 2 * dt
    miss = np.hypot(np.diff(track.north) - expected_north, np.diff(track.east) - expected_east)
    has_fix = track.fix >= FixType.FIX_3D
    comparable = has_fix[:-1] & has_fix[1:] & (dt <= MAX_STEP) & np.isfinite(miss)
    return np.concatenate(([0.0], np.where(comparable, miss, 0.0)))


def _interference(log: FlightLog, track: GnssTrack, limits: GnssLimits, result: RuleResult) -> None:
    flying = within(track.t, log.airborne)
    hold = limits.jamming_sustain.value
    jammed = sustained(
        track.t, flying & (track.jamming_indicator >= limits.jamming_indicator.value), hold
    )
    alarm = sustained(track.t, flying & track.receiver_alarm, hold)
    steps = np.where(flying, unexplained_steps(track), 0.0)
    jumps = np.flatnonzero(steps > limits.position_jump.value)
    if not (jammed or alarm or jumps.size):
        moving = np.isfinite(track.north) & np.isfinite(track.velocity_north)
        positions = too_little(_share(log, track, moving), "positions with velocity")
        jamming = too_little(_share(log, track, np.isfinite(track.jamming_indicator)), "jamming")
        if positions is not None:
            result.skipped["gnss.interference"] = positions
        elif jamming is not None:
            result.skipped["gnss.interference"] = (
                "no jamming indicator in the log, only position jumps were ruled out"
            )
        return

    intervals = [*jammed, *alarm]
    intervals += [Interval(float(track.t[i - 1]), float(track.t[i])) for i in jumps]
    signs: list[str] = []
    evidence: list[Evidence] = []
    if jammed:
        peak = float(np.nanmax(track.jamming_indicator[flying]))
        signs.append("the jamming indicator was high")
        evidence.append(
            Evidence("Highest jamming indicator", peak, "count", limits.jamming_indicator)
        )
    if alarm:
        signs.append("the receiver reported jamming or spoofing")
        evidence.append(
            Evidence("Time with receiver alarm", total(alarm), "s", limits.jamming_sustain)
        )
    if jumps.size:
        signs.append("the position jumped without matching velocity")
        evidence.append(
            Evidence("Largest position jump", float(steps.max()), "m", limits.position_jump)
        )
    merged = _merge(tuple(intervals))
    near = within(track.t, [Interval(i.start - 2, i.end + 2) for i in merged])
    lost_fix = bool((near & flying & (track.fix < FixType.FIX_3D)).any())
    critical = bool(alarm) or bool(jumps.size) or lost_fix
    result.findings.append(
        Finding(
            check="gnss.interference",
            severity=Severity.CRITICAL if critical else Severity.WARNING,
            title="GNSS interference suspected",
            summary=f"Receiver {track.instance}: {' and '.join(signs)}.",
            intervals=merged,
            evidence=tuple(evidence),
            advice=(
                "First rule out the aircraft itself: USB 3 devices, video transmitters and power "
                "converters near the antenna. If a ground test is clean, the source was outside."
            ),
        )
    )
