"""Turn tracks into the data that report.js draws."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np

from flightbox.fleet import History, Trend
from flightbox.model import EventKind, Firmware, FlightLog, FloatArray, Interval
from flightbox.rules import Diagnosis
from flightbox.rules.compass import heading_error
from flightbox.thresholds import Threshold, Thresholds

MAX_BUCKETS = 700

type Json = dict[str, Any]


def downsample(t: FloatArray, values: FloatArray) -> tuple[list[float], list[float | None]]:
    """Keep the lowest and highest sample of each time bucket, so no peak disappears.

    A hole in the log becomes a None, which breaks the line.
    """
    good = np.isfinite(values)
    t, values = t[good], values[good]
    if t.size == 0:
        return [], []
    if t.size > 2 * MAX_BUCKETS:
        bucket = np.floor((t - t[0]) / (t[-1] - t[0]) * MAX_BUCKETS)
        starts = [0, *(np.flatnonzero(np.diff(bucket)) + 1).tolist(), t.size]
        keep = {0, t.size - 1}
        for start, stop in pairwise(starts):
            part = values[start:stop]
            keep |= {start + int(part.argmin()), start + int(part.argmax())}
        index = np.array(sorted(keep))
        t, values = t[index], values[index]
    steps = np.diff(t)
    hole = max(1.5, 6 * float(np.median(steps))) if steps.size else 0.0
    out_t: list[float] = [round(float(t[0]), 2)]
    out_v: list[float | None] = [_short(values[0])]
    for step, time, value in zip(steps, t[1:], values[1:], strict=True):
        if step > hole:
            out_t.append(round(float(time - step / 2), 2))
            out_v.append(None)
        out_t.append(round(float(time), 2))
        out_v.append(_short(value))
    return out_t, out_v


def _short(value: float) -> float:
    return float(f"{value:.4g}")


def _series(name: str, t: FloatArray, values: FloatArray) -> Json:
    out_t, out_v = downsample(t, values)
    return {"name": name, "t": out_t, "v": out_v}


def _limit(name: str, limit: Threshold, scale: float = 1.0) -> Json:
    return {"name": name, "value": limit.value * scale}


def _chart(title: str, unit: str, checks: str, series: list[Json], *limits: Json) -> Json:
    return {
        "title": title,
        "unit": unit,
        "checks": checks.split(),
        "series": [s for s in series if s["t"]],
        "limits": list(limits),
    }


def flight_payload(diagnosis: Diagnosis, thresholds: Thresholds) -> Json:
    log = diagnosis.log
    charts = [
        *_motion(log, thresholds),
        *_power(log, thresholds),
        *_compass(log, thresholds),
        *_gnss(log, thresholds),
        *_ekf(log, thresholds),
    ]
    return {
        "kind": "flight",
        "groups": [
            {
                "id": "flight",
                "domain": [0.0, round(log.duration, 2)],
                "lanes": _lanes(diagnosis),
                "charts": [c for c in charts if c["series"]],
            }
        ],
    }


def _motion(log: FlightLog, thresholds: Thresholds) -> list[Json]:
    v = thresholds.vibration
    ardupilot = log.firmware is Firmware.ARDUPILOT
    comparable = all(track.level_is_comparable for track in log.vibration)
    limits = [
        _limit("Warning", v.ardupilot_warning if ardupilot else v.px4_warning),
        _limit("Critical", v.ardupilot_critical if ardupilot else v.px4_critical),
    ]
    return [
        _chart(
            "Altitude above start",
            "m",
            "failsafe.log_end",
            [_series(f"Receiver {g.instance}", g.t, g.altitude) for g in log.gnss[:3]],
        ),
        _chart(
            "Vibration",
            "m/s²" if comparable else "firmware unit",
            "vibration.level vibration.clipping",
            [_series(f"IMU {x.imu}", x.t, x.level) for x in log.vibration[:4]],
            *(limits if comparable else []),
        ),
    ]


def _power(log: FlightLog, thresholds: Thresholds) -> list[Json]:
    b, charts = thresholds.battery, list[Json]()
    known = [track for track in log.batteries if track.cells]
    if known:
        charts.append(
            _chart(
                "Cell voltage",
                "V",
                "battery.low_voltage battery.resistance",
                [
                    _series(f"Battery {x.instance}", x.t, x.voltage / (x.cells or 1))
                    for x in known[:4]
                ],
                _limit("Warning", b.cell_voltage_warning),
                _limit("Critical", b.cell_voltage_critical),
            )
        )
    charts.append(
        _chart(
            "Battery current",
            "A",
            "battery.resistance",
            [_series(f"Battery {x.instance}", x.t, x.current) for x in log.batteries[:4]],
        )
    )
    if log.motors is not None:
        m = log.motors
        full = thresholds.motors.saturation_level.value * m.max_output * 100
        # Eight lines in one chart cannot be told apart, so four motors per chart.
        for first in range(0, m.count, 4):
            last = min(first + 4, m.count)
            name = (
                "Motor output"
                if m.count <= 4
                else f"Motor output {m.numbers[first]} to {m.numbers[last - 1]}"
            )
            charts.append(
                _chart(
                    name,
                    "%",
                    "motors.imbalance motors.saturation",
                    [
                        _series(f"Motor {m.numbers[i]}", m.t, m.output[:, i] * 100)
                        for i in range(first, last)
                    ],
                    {"name": "Full", "value": full},
                )
            )
    return charts


def _compass(log: FlightLog, thresholds: Thresholds) -> list[Json]:
    c, charts = thresholds.compass, list[Json]()
    errors = [(x.instance, heading_error(log, x, c)) for x in log.compasses[:4]]
    lines = [
        _series(f"Compass {instance}", error.t, np.abs(error.degrees))
        for instance, error in errors
        if error is not None
    ]
    if lines:
        charts.append(
            _chart(
                "Compass error against GNSS yaw",
                "°",
                "compass.heading",
                lines,
                _limit("Warning", c.heading_warning),
                _limit("Critical", c.heading_critical),
            )
        )
    charts.append(
        _chart(
            "Magnetic field strength",
            "G",
            "compass.interference",
            [
                _series(f"Compass {x.instance}", x.t, np.linalg.norm(x.field, axis=1))
                for x in log.compasses[:4]
            ],
        )
    )
    return charts


def _gnss(log: FlightLog, thresholds: Thresholds) -> list[Json]:
    g, receivers = thresholds.gnss, log.gnss[:4]
    return [
        _chart(
            "Satellites used",
            "",
            "gnss.degraded",
            [_series(f"Receiver {x.instance}", x.t, x.satellites) for x in receivers],
            _limit("Few", g.satellites_warning),
        ),
        _chart(
            "HDOP",
            "",
            "gnss.degraded",
            [_series(f"Receiver {x.instance}", x.t, x.hdop) for x in receivers],
            _limit("Warning", g.hdop_warning),
        ),
        _chart(
            "Jamming indicator",
            "",
            "gnss.interference",
            [_series(f"Receiver {x.instance}", x.t, x.jamming_indicator) for x in receivers],
            _limit("Warning", g.jamming_indicator),
        ),
    ]


def _ekf(log: FlightLog, thresholds: Thresholds) -> list[Json]:
    e = log.ekf
    if e is None:
        return []
    return [
        _chart(
            "EKF test ratios",
            "",
            "ekf.innovation",
            [
                _series("Velocity", e.t, e.velocity),
                _series("Position", e.t, e.position),
                _series("Height", e.t, e.height),
                _series("Compass", e.t, e.compass),
            ],
            _limit("Failsafe", thresholds.ekf.failsafe_ratio),
            _limit("Rejected", thresholds.ekf.rejected_ratio),
        )
    ]


def _lanes(diagnosis: Diagnosis) -> list[Json]:
    log = diagnosis.log
    modes = [e for e in log.events if e.kind is EventKind.MODE]
    ends = [*(e.t for e in modes), log.duration][1:]
    lanes: list[Json] = [
        _lane("In the air", "state", [(i, "In the air") for i in log.airborne]),
        _lane(
            "Flight mode",
            "mode",
            [(Interval(e.t, end), e.label) for e, end in zip(modes, ends, strict=True)],
        ),
    ]
    lanes += [
        _lane(f.title, f.severity.value, [(i, f.title) for i in f.intervals], f.check)
        for f in diagnosis.findings
    ]
    return [lane for lane in lanes if lane["bars"]]


def _lane(
    name: str, style: str, bars: list[tuple[Interval, str]], check: str | None = None
) -> Json:
    return {
        "name": name,
        "style": style,
        "check": check,
        "bars": [
            {"start": round(i.start, 2), "end": round(i.end, 2), "label": label}
            for i, label in bars
        ],
    }


def fleet_payload(histories: list[History]) -> Json:
    groups: list[Json] = []
    for number, history in enumerate(histories):
        groups.append(
            {
                "id": f"group-{number}",
                "domain": [1, max(len(history.flights), 2)],
                "lanes": [],
                "charts": [_trend_chart(trend) for trend in history.trends],
            }
        )
    return {"kind": "fleet", "groups": groups}


def _trend_chart(trend: Trend) -> Json:
    percent = trend.unit == "share"
    scale = 100.0 if percent else 1.0
    return {
        "title": trend.title,
        "unit": "%" if percent else display_unit(trend.unit),
        "checks": [],
        "series": [
            {
                "name": trend.title,
                "t": list(trend.flights),
                "v": [_short(v * scale) for v in trend.values],
            }
        ],
        "limits": [_limit("Warning", trend.limit, scale)],
    }


def display_unit(unit: str) -> str:
    return {
        "m/s^2": "m/s²", "mOhm/cell": "mΩ per cell", "deg": "°", "count": "", "ratio": "",
    }.get(unit, unit)  # fmt: skip
