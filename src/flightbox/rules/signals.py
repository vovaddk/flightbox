"""Small time-series helpers shared by the rules."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from flightbox.model import BoolArray, FloatArray, Interval

MAX_HOLD = 5.0
"""Even for a very slow message, a sample says nothing about more than this many seconds."""
MIN_COVERAGE = 0.8
"""A check needs data for this share of the flight before it can count as passed."""


def within(t: FloatArray, intervals: Sequence[Interval], trim: float = 0.0) -> BoolArray:
    """Samples inside any interval, leaving out ``trim`` seconds at both ends of each."""
    mask = np.zeros(t.size, dtype=np.bool_)
    for i in intervals:
        mask |= (t >= i.start + trim) & (t <= i.end - trim)
    return mask


def typical_step(t: FloatArray) -> float:
    """Median time between samples. PX4 logs some topics only once per second."""
    return float(np.median(np.diff(t))) if t.size > 1 else 1.0


def longest_step(t: FloatArray, at_least: float = 1.0) -> float:
    """Neighbouring samples further apart than this have a hole in the log between them."""
    return max(at_least, min(3.5 * typical_step(t), MAX_HOLD))


def sustained(
    t: FloatArray, condition: BoolArray, min_duration: float, max_gap: float = 1.0
) -> tuple[Interval, ...]:
    """Periods where the condition holds for at least ``min_duration`` seconds.

    A sample only counts when the condition holds for most of the samples around it, so single
    spikes do not add up to a long event. Interruptions up to ``max_gap``, or two missing
    samples of a slow message, are bridged. A longer hole in the log splits the event, because
    nothing is known about it. Each sample stands for the time until the next one.
    """
    if not condition.any():
        return ()
    step = typical_step(t)
    share = moving_mean(t, condition.astype(np.float64), max(max_gap, 3 * step))
    hits = np.flatnonzero(condition & (share >= 0.5 - 1e-9))
    if hits.size == 0:
        return ()
    breaks = np.flatnonzero(np.diff(t[hits]) > longest_step(t, max_gap)) + 1
    following = np.append(t[1:], t[-1])
    found: list[Interval] = []
    for run in np.split(hits, breaks):
        last = int(run[-1])
        end = min(float(following[last]), float(t[last]) + step)
        found.append(Interval(float(t[run[0]]), end))
    return tuple(i for i in found if i.duration >= min_duration - 1e-6)


def coverage(
    t: FloatArray, valid: BoolArray, intervals: Sequence[Interval], trim: float = 0.0
) -> float:
    """Share of the intervals for which there are valid samples, 0 to 1."""
    step, longest = typical_step(t), longest_step(t)
    wanted = covered = 0.0
    for i in intervals:
        start, end = i.start + trim, i.end - trim
        if end <= start:
            continue
        wanted += end - start
        times = t[valid & (t >= start) & (t <= end)]
        if times.size:
            gaps = np.diff(times)
            covered += float(np.where(gaps <= longest, gaps, step).sum())
            covered += min(float(times[0]) - start, step) + min(end - float(times[-1]), step)
    return min(covered / wanted, 1.0) if wanted > 0 else 0.0


def too_little(share: float, what: str) -> str | None:
    """Reason to skip a check. A check without data must not look like a passed one."""
    if share >= MIN_COVERAGE:
        return None
    if share == 0:
        return f"no {what} in flight"
    return f"{what} for only {share:.0%} of the flight"


def total(intervals: Sequence[Interval]) -> float:
    return sum(i.duration for i in intervals)


def interpolate(
    t: FloatArray, source_t: FloatArray, values: FloatArray, max_gap: float = np.inf
) -> FloatArray:
    """Linear interpolation that ignores NaN samples.

    NaN outside the source range, and between source samples more than ``max_gap`` apart.
    """
    good = np.isfinite(values)
    if not good.any():
        return np.full(t.size, np.nan)
    known = source_t[good]
    result = np.interp(t, known, values[good], left=np.nan, right=np.nan)
    after = np.clip(np.searchsorted(known, t, side="left"), 0, known.size - 1)
    before = np.clip(np.searchsorted(known, t, side="right") - 1, 0, known.size - 1)
    return np.where(known[after] - known[before] <= max_gap, result, np.nan)


def interpolate_angle(
    t: FloatArray, source_t: FloatArray, angle: FloatArray, max_gap: float = np.inf
) -> FloatArray:
    """Interpolate on the unit circle, so 359 to 1 degree passes through 0."""
    return np.arctan2(
        interpolate(t, source_t, np.sin(angle), max_gap),
        interpolate(t, source_t, np.cos(angle), max_gap),
    )


def wrap(angle: FloatArray) -> FloatArray:
    """To the range -pi to pi."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def moving_mean(t: FloatArray, values: FloatArray, window: float) -> FloatArray:
    """Centred mean over ``window`` seconds. The values must be finite."""
    cumulative = np.concatenate(([0.0], np.cumsum(values)))
    first = np.searchsorted(t, t - window / 2, side="left")
    last = np.searchsorted(t, t + window / 2, side="right")
    return (cumulative[last] - cumulative[first]) / (last - first)


def smooth_angle(t: FloatArray, angle: FloatArray, window: float) -> FloatArray:
    return np.arctan2(moving_mean(t, np.sin(angle), window), moving_mean(t, np.cos(angle), window))
