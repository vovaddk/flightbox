"""History of flights per airframe and battery, kept in one SQLite file.

Only numbers and findings are stored, never the raw log or a position.
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flightbox.errors import FleetError
from flightbox.model import Firmware
from flightbox.rules import Diagnosis
from flightbox.thresholds import Threshold, Thresholds

APPLICATION_ID = 0x46424F58  # "FBOX": tells our files from other SQLite databases
SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE flight (
    id INTEGER PRIMARY KEY,
    sha256 TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    airframe TEXT NOT NULL,
    battery TEXT,
    firmware TEXT NOT NULL,
    start_utc TEXT,
    flight_time REAL NOT NULL,
    verdict TEXT NOT NULL,
    damaged INTEGER NOT NULL
) STRICT;
CREATE TABLE metric (
    flight_id INTEGER NOT NULL REFERENCES flight (id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (flight_id, name)
) STRICT;
CREATE TABLE finding (
    flight_id INTEGER NOT NULL REFERENCES flight (id) ON DELETE CASCADE,
    check_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL
) STRICT;
"""
MIN_TREND_FLIGHTS = 6
TREND_P_VALUE = 0.01
MAX_PROJECTION = 100


@dataclass(frozen=True, slots=True)
class FlightRow:
    id: int
    name: str
    airframe: str
    battery: str | None
    firmware: Firmware
    start_utc: str | None
    flight_time: float
    verdict: str
    damaged: bool
    metrics: dict[str, float]
    findings: tuple[tuple[str, str, str], ...]
    """(severity, title, summary)"""


@dataclass(frozen=True, slots=True)
class Trend:
    metric: str
    title: str
    unit: str
    flights: tuple[int, ...]
    """Position of each value in the history of this airframe or battery, from 1."""
    values: tuple[float, ...]
    limit: Threshold
    slope: float
    """Median change per flight."""
    worsening: bool
    """The change is towards the limit and too steady to be chance."""
    over_limit: bool
    flights_to_limit: int | None


@dataclass(frozen=True, slots=True)
class History:
    kind: str
    """"airframe" or "battery"."""
    id: str
    flights: tuple[FlightRow, ...]
    trends: tuple[Trend, ...]


class Fleet:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._db = connection

    def add(self, diagnosis: Diagnosis, airframe: str, battery: str | None) -> bool:
        """Store one flight. Returns False if this exact log is already known."""
        log = diagnosis.log
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO flight (sha256, name, airframe, battery, firmware, start_utc,"
                " flight_time, verdict, damaged) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (sha256) DO NOTHING",
                (
                    log.sha256,
                    log.name,
                    airframe,
                    battery,
                    log.firmware.value,
                    log.start_utc.isoformat() if log.start_utc else None,
                    log.flight_time,
                    diagnosis.verdict,
                    int(log.damaged),
                ),
            )
            if cursor.rowcount == 0:
                return False
            flight_id = cursor.lastrowid
            self._db.executemany(
                "INSERT INTO metric VALUES (?, ?, ?)",
                [(flight_id, k, v) for k, v in diagnosis.metrics.items() if math.isfinite(v)],
            )
            self._db.executemany(
                "INSERT INTO finding VALUES (?, ?, ?, ?, ?)",
                [
                    (flight_id, f.check, f.severity.value, f.title, f.summary)
                    for f in diagnosis.findings
                ],
            )
        return True

    def flights(self) -> list[FlightRow]:
        """All flights in the order they were flown.

        A flight without a date keeps its place next to the flight that was added before it.
        """
        metrics: dict[int, dict[str, float]] = {}
        for flight_id, name, value in self._db.execute("SELECT flight_id, name, value FROM metric"):
            metrics.setdefault(flight_id, {})[name] = value
        findings: dict[int, list[tuple[str, str, str]]] = {}
        for flight_id, *finding in self._db.execute(
            "SELECT flight_id, severity, title, summary FROM finding ORDER BY rowid"
        ):
            findings.setdefault(flight_id, []).append((finding[0], finding[1], finding[2]))
        rows = [
            FlightRow(
                id=row[0],
                name=row[1],
                airframe=row[2],
                battery=row[3],
                firmware=Firmware(row[4]),
                start_utc=row[5],
                flight_time=row[6],
                verdict=row[7],
                damaged=bool(row[8]),
                metrics=metrics.get(row[0], {}),
                findings=tuple(findings.get(row[0], [])),
            )
            for row in self._db.execute(
                "SELECT id, name, airframe, battery, firmware, start_utc, flight_time, verdict,"
                " damaged FROM flight ORDER BY id"
            )
        ]
        dates = [f.start_utc for f in rows if f.start_utc is not None]
        latest = dates[0] if dates else ""
        order: dict[int, tuple[str, int]] = {}
        for f in rows:
            latest = f.start_utc or latest
            order[f.id] = (latest, f.id)
        return sorted(rows, key=lambda f: order[f.id])

    def histories(self, thresholds: Thresholds) -> list[History]:
        flights = self.flights()
        result: list[History] = []
        for airframe in sorted({f.airframe for f in flights}):
            own = tuple(f for f in flights if f.airframe == airframe)
            # The two autopilots measure vibration differently, so after a change of
            # firmware the history starts again.
            same = [f for f in own if f.firmware is own[-1].firmware]
            result.append(
                History("airframe", airframe, own, _airframe_trends(own, same, thresholds))
            )
        for battery in sorted({f.battery for f in flights if f.battery is not None}):
            own = tuple(f for f in flights if f.battery == battery)
            result.append(History("battery", battery, own, _battery_trends(own, thresholds)))
        return result


@contextmanager
def open_fleet(path: Path, *, create: bool = False) -> Generator[Fleet]:
    if not create and not path.is_file():
        raise FleetError(f"{path}: no such fleet database. Create it with 'flightbox fleet add'.")
    connection: sqlite3.Connection | None = None
    try:
        # Pragmas have no effect inside a transaction, so start in SQLite's autocommit mode.
        connection = sqlite3.connect(path, autocommit=True)
        connection.execute("PRAGMA foreign_keys = ON")
        _check_schema(connection, path)
        connection.autocommit = False
        yield Fleet(connection)
    except sqlite3.Error as error:
        raise FleetError(f"{path}: {error}") from error
    finally:
        if connection is not None:
            connection.close()


def _check_schema(connection: sqlite3.Connection, path: Path) -> None:
    (application,) = connection.execute("PRAGMA application_id").fetchone()
    (version,) = connection.execute("PRAGMA user_version").fetchone()
    (tables,) = connection.execute("SELECT count(*) FROM sqlite_schema").fetchone()
    if tables == 0:
        connection.executescript(
            f"BEGIN; PRAGMA application_id = {APPLICATION_ID};"
            f" PRAGMA user_version = {SCHEMA_VERSION}; {SCHEMA} COMMIT;"
        )
    elif application != APPLICATION_ID:
        raise FleetError(f"{path}: this is not a flightbox fleet database")
    elif version != SCHEMA_VERSION:
        raise FleetError(f"{path}: made by another version of flightbox (schema {version})")


def _airframe_trends(
    own: tuple[FlightRow, ...], same: list[FlightRow], thresholds: Thresholds
) -> tuple[Trend, ...]:
    ardupilot = own[-1].firmware is Firmware.ARDUPILOT
    v = thresholds.vibration
    wanted = (
        (
            "vibration_p95",
            "Vibration in flight, 95th percentile",
            v.ardupilot_warning if ardupilot else v.px4_warning,
        ),
        ("motor_imbalance", "Motor imbalance in hover", thresholds.motors.imbalance_warning),
        ("heading_error_p95", "Compass error, 95th percentile", thresholds.compass.heading_warning),
        (
            "mag_interference",
            "Magnetic field change under load",
            thresholds.compass.interference_warning,
        ),
    )
    numbers = {f.id: n for n, f in enumerate(own, start=1)}
    points = [(numbers[f.id], f) for f in same]
    return _trends(points, wanted, falling=())


def _battery_trends(own: tuple[FlightRow, ...], thresholds: Thresholds) -> tuple[Trend, ...]:
    b = thresholds.battery
    wanted = (
        ("cell_resistance", "Resistance per cell", b.resistance_warning),
        ("min_cell_voltage", "Lowest cell voltage in flight", b.cell_voltage_warning),
    )
    return _trends(list(enumerate(own, start=1)), wanted, falling=("min_cell_voltage",))


def _trends(
    points: list[tuple[int, FlightRow]],
    wanted: tuple[tuple[str, str, Threshold], ...],
    falling: tuple[str, ...],
) -> tuple[Trend, ...]:
    result: list[Trend] = []
    for metric, title, limit in wanted:
        pairs = [(n, f.metrics[metric]) for n, f in points if metric in f.metrics]
        if pairs:
            flights, values = zip(*pairs, strict=True)
            result.append(
                make_trend(metric, title, limit, flights, values, falling=metric in falling)
            )
    return tuple(result)


def make_trend(
    metric: str,
    title: str,
    limit: Threshold,
    flights: tuple[int, ...],
    values: tuple[float, ...],
    *,
    falling: bool = False,
) -> Trend:
    """Theil-Sen slope, tested with Mann-Kendall.

    Both only use pairs of flights, so one odd flight in a cold morning cannot fake a trend.
    """
    sign = -1.0 if falling else 1.0
    x, y = np.asarray(flights, dtype=np.float64), sign * np.asarray(values)
    bound = sign * limit.value
    slope, worsening = 0.0, False
    if x.size >= 2:
        first, second = np.triu_indices(x.size, k=1)
        slope = float(np.median((y[second] - y[first]) / (x[second] - x[first])))
        if x.size >= MIN_TREND_FLIGHTS and slope > 0:
            worsening = _mann_kendall_p(y) < TREND_P_VALUE
    over = bool(y[-1] > bound)
    remaining: int | None = None
    if worsening and not over:
        level = float(np.median(y - slope * x)) + slope * float(x[-1])
        steps = max(1, math.ceil((bound - level) / slope))
        remaining = steps if steps <= MAX_PROJECTION else None
    return Trend(
        metric=metric,
        title=title,
        unit=limit.unit,
        flights=flights,
        values=values,
        limit=limit,
        slope=sign * slope,
        worsening=worsening,
        over_limit=over,
        flights_to_limit=remaining,
    )


def _mann_kendall_p(y: np.ndarray[tuple[int], np.dtype[np.float64]]) -> float:
    """Two-sided p-value, normal approximation with continuity correction."""
    n = y.size
    first, second = np.triu_indices(n, k=1)
    s = float(np.sign(y[second] - y[first]).sum())
    if s == 0:
        return 1.0
    z = (abs(s) - 1) / math.sqrt(n * (n - 1) * (2 * n + 5) / 18)
    return math.erfc(z / math.sqrt(2))
