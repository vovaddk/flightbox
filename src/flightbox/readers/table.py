"""Shared conversion helpers: raw columns in, clean typed columns out.

A damaged log can contain any bit pattern, so every column is read with the range that is
physically possible for it. Values outside become NaN instead of a wild finding.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from flightbox.model import BoolArray, FloatArray, Interval, MotorTrack

EARTH_RADIUS_M = 6_371_000.0
MAX_LOG_SECONDS = 24 * 3600.0
"""Timestamps further than this from the rest of the log are treated as corruption."""
USUAL_CELL_COUNTS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24)


@dataclass(frozen=True, slots=True)
class Clock:
    """Turns autopilot microseconds into seconds from the start of the log."""

    start_us: float
    end_us: float

    @classmethod
    def from_timestamps(cls, stamps: Sequence[FloatArray]) -> Clock | None:
        filled = [s for s in stamps if s.size]
        if not filled:
            return None
        merged = np.concatenate(filled)
        merged = merged[np.isfinite(merged)]
        if merged.size == 0:
            return None
        # A real timestamp, not the average of the two in the middle: with one corrupt stamp of
        # two, that average would be far from both.
        middle = float(np.quantile(merged, 0.5, method="lower"))
        near = merged[np.abs(merged - middle) <= MAX_LOG_SECONDS * 1e6]
        return cls(float(near.min()), float(near.max()))

    @property
    def duration(self) -> float:
        return (self.end_us - self.start_us) / 1e6

    def seconds(self, stamp_us: float) -> float:
        return (stamp_us - self.start_us) / 1e6

    def contains(self, stamp_us: float) -> bool:
        return self.start_us <= stamp_us <= self.end_us


class Table:
    """Rows of one message type with a clean, strictly increasing time axis."""

    def __init__(
        self,
        time_us: FloatArray,
        columns: Mapping[str, FloatArray],
        clock: Clock,
        *,
        every_row: bool = False,
    ):
        """``every_row`` keeps rows with equal times: two events can share a microsecond."""
        inside = np.isfinite(time_us) & (time_us >= clock.start_us) & (time_us <= clock.end_us)
        kept = np.flatnonzero(inside)
        if every_row:
            order = np.argsort(time_us[kept], kind="stable")
        else:
            _, order = np.unique(time_us[kept], return_index=True)
        self._rows: NDArray[np.intp] = kept[order]
        self._columns = columns
        self.t: FloatArray = (time_us[self._rows] - clock.start_us) / 1e6

    def __len__(self) -> int:
        return int(self._rows.size)

    def has(self, name: str) -> bool:
        return name in self._columns

    def column(self, name: str, low: float, high: float, scale: float = 1.0) -> FloatArray:
        """Values in model units; missing columns and impossible values are NaN."""
        if name not in self._columns:
            return np.full(len(self), np.nan)
        raw = self._columns[name][self._rows].astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            values = raw * scale
            return np.where((values >= low) & (values <= high), values, np.nan)

    def flags(self, name: str) -> BoolArray:
        if name not in self._columns:
            return np.zeros(len(self), dtype=np.bool_)
        return np.nan_to_num(self._columns[name][self._rows]) != 0


def rows_where(columns: Mapping[str, FloatArray], keep: BoolArray) -> dict[str, FloatArray]:
    return {name: values[keep] for name, values in columns.items()}


def local_position(
    latitude: FloatArray, longitude: FloatArray, altitude: FloatArray, has_fix: BoolArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Degrees to metres from the first valid fix (flat-earth, fine for a few tens of km)."""
    valid = has_fix & np.isfinite(latitude) & np.isfinite(longitude)
    empty = np.full(latitude.size, np.nan)
    if not valid.any():
        return empty, empty.copy(), empty.copy()
    first = int(np.argmax(valid))
    lat0, lon0 = float(latitude[first]), float(longitude[first])
    metres_per_degree = np.pi * EARTH_RADIUS_M / 180.0
    d_lon = (longitude - lon0 + 180.0) % 360.0 - 180.0
    north = (latitude - lat0) * metres_per_degree
    east = d_lon * metres_per_degree * np.cos(np.radians(lat0))
    return (
        np.where(valid, north, np.nan),
        np.where(valid, east, np.nan),
        np.where(valid, altitude - altitude[first], np.nan),
    )


def intervals_from_switches(switches: Sequence[tuple[float, bool]], end: float) -> list[Interval]:
    """On/off changes to intervals. A state that is still on closes at the end of the log."""
    result: list[Interval] = []
    since: float | None = None
    for t, is_on in sorted(switches, key=lambda s: s[0]):
        if is_on and since is None:
            since = t
        elif not is_on and since is not None:
            if t > since:
                result.append(Interval(since, t))
            since = None
    if since is not None and end > since:
        result.append(Interval(since, end))
    return result


def intervals_from_mask(t: FloatArray, mask: BoolArray) -> list[Interval]:
    """Runs of True samples. Each run lasts until the next sample after it."""
    if t.size == 0:
        return []
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(np.int8)))
    starts, stops = edges[::2], edges[1::2]
    last = t.size - 1
    return [
        Interval(float(t[a]), float(t[min(b, last)]))
        for a, b in zip(starts, stops, strict=True)
        if t[min(b, last)] > t[a]
    ]


def airborne_from_motors(motors: MotorTrack, armed: Sequence[Interval]) -> list[Interval]:
    """Fallback when the log has no landing detector: motors above idle while armed."""
    spinning = np.nan_to_num(motors.output).mean(axis=1) > 0.2
    allowed = np.zeros(motors.t.size, dtype=np.bool_)
    for i in armed:
        allowed |= (motors.t >= i.start) & (motors.t <= i.end)
    return [i for i in intervals_from_mask(motors.t, spinning & allowed) if i.duration >= 3.0]


POSSIBLE_CELL = (2.5, 4.6)
"""Highest voltage per cell, in volts, that a configured cell count may lead to."""


def _highest(voltage: FloatArray) -> float | None:
    finite = voltage[np.isfinite(voltage)]
    return float(np.percentile(finite, 99)) if finite.size else None


def guess_cells(voltage: FloatArray) -> list[int]:
    """Usual cell counts that would put the highest voltage between 3.4 and 4.4 V per cell.

    More than one answer means that the voltage alone cannot tell: 42 V is a full 10S pack or
    an empty 12S pack, and a wrong guess would hide exactly the pack that was drained.
    """
    highest = _highest(voltage)
    if highest is None:
        return []
    return [n for n in USUAL_CELL_COUNTS if 3.4 <= highest / n <= 4.4]


def resolve_cells(
    battery: int, configured: Sequence[tuple[float, str]], voltage: FloatArray, notes: list[str]
) -> tuple[int | None, str]:
    """Cell count and where it comes from.

    ``configured`` holds counts and their sources, best first. A value of 0 means "not set". A
    count that does not fit the voltage is a wrong setting: real logs contain 23 V with 1 cell.
    """
    highest = _highest(voltage)
    for value, source in configured:
        if not 1 <= value <= 50:
            continue
        cells = round(value)
        if highest is None or POSSIBLE_CELL[0] <= highest / cells <= POSSIBLE_CELL[1]:
            return cells, source
        notes.append(
            f"Battery {battery}: {cells} cells {source} do not fit {highest:.1f} V, ignored."
        )
    options = guess_cells(voltage)
    if len(options) == 1:
        notes.append(
            f"Battery {battery}: assumed {options[0]} cells from its highest voltage. "
            "Use --cells if that is wrong."
        )
        return options[0], "assumed from voltage"
    if options:
        counts = " or ".join(str(n) for n in options)
        notes.append(f"Battery {battery}: {counts} cells are possible. Use --cells to tell.")
    return None, "unknown"
