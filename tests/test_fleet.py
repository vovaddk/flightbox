from __future__ import annotations

import dataclasses
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from flightbox.errors import FleetError
from flightbox.fleet import make_trend, open_fleet
from flightbox.model import Firmware
from flightbox.rules import Diagnosis
from flightbox.thresholds import Threshold, load_thresholds
from tests import helpers as h

LIMIT = Threshold(value=10.0, unit="mOhm/cell", basis="estimate")


def _flight(number: int, **metrics: float) -> Diagnosis:
    diagnosis = h.diagnose_with(sha256=f"{number:064d}", name=f"{number}.bin")
    return dataclasses.replace(diagnosis, metrics=metrics)


def test_same_log_is_stored_once(tmp_path: Path) -> None:
    with open_fleet(tmp_path / "f.sqlite", create=True) as fleet:
        assert fleet.add(_flight(1, clips=0), "A", "P1")
        assert not fleet.add(_flight(1, clips=0), "A", "P1")
    with open_fleet(tmp_path / "f.sqlite") as fleet:
        (row,) = fleet.flights()
    assert (row.airframe, row.battery, row.metrics) == ("A", "P1", {"clips": 0.0})


def test_histories_are_split_by_airframe_and_battery(tmp_path: Path) -> None:
    name = "Robert'); DROP TABLE flight;--"
    with open_fleet(tmp_path / "f.sqlite", create=True) as fleet:
        for n in range(8):
            fleet.add(
                _flight(n, cell_resistance=5.0 + n * 0.5, vibration_p95=10.0),
                name if n % 2 else "A",
                "P1",
            )
        histories = {(x.kind, x.id): x for x in fleet.histories(load_thresholds())}
    assert set(histories) == {("airframe", "A"), ("airframe", name), ("battery", "P1")}
    (resistance,) = histories["battery", "P1"].trends
    assert resistance.values == tuple(5.0 + n * 0.5 for n in range(8))
    assert resistance.worsening
    assert resistance.flights_to_limit == 3


def test_vibration_of_another_firmware_is_not_compared(tmp_path: Path) -> None:
    with open_fleet(tmp_path / "f.sqlite", create=True) as fleet:
        fleet.add(_flight(1, vibration_p95=20.0), "A", None)
        px4 = _flight(2, vibration_p95=2.0)
        px4 = dataclasses.replace(px4, log=dataclasses.replace(px4.log, firmware=Firmware.PX4))
        fleet.add(px4, "A", None)
        (history,) = fleet.histories(load_thresholds())
    (trend,) = history.trends
    assert (trend.flights, trend.values, trend.limit.value) == ((2,), (2.0,), 4.905)


def test_noise_is_not_a_trend_and_one_outlier_does_not_hide_one() -> None:
    rng = np.random.default_rng(5)
    flights = tuple(range(1, 13))
    noise = tuple(6 + rng.normal(0, 0.5, 12))
    assert not make_trend("x", "x", LIMIT, flights, noise).worsening
    rising = [5 + 0.3 * n for n in flights]
    rising[4] = 9.5
    trend = make_trend("x", "x", LIMIT, flights, tuple(rising))
    assert trend.worsening
    assert trend.slope == pytest.approx(0.3, abs=0.02)
    assert trend.flights_to_limit in {5, 6}


def test_false_trends_are_rare() -> None:
    rng = np.random.default_rng(6)
    flights = tuple(range(1, 9))
    runs = [make_trend("x", "x", LIMIT, flights, tuple(rng.normal(6, 1, 8))) for _ in range(2000)]
    assert sum(r.worsening for r in runs) / 2000 < 0.01


def test_falling_metric_and_few_flights() -> None:
    limit = Threshold(value=3.5, unit="V", basis="estimate")
    values = tuple(3.9 - 0.02 * n for n in range(10))
    trend = make_trend("v", "v", limit, tuple(range(1, 11)), values, falling=True)
    assert trend.worsening and trend.slope == pytest.approx(-0.02)
    assert not make_trend("v", "v", limit, (1, 2, 3), (3.9, 3.8, 3.7), falling=True).worsening
    assert make_trend("v", "v", limit, (1,), (3.4,), falling=True).over_limit


def test_wrong_databases_are_refused(tmp_path: Path) -> None:
    with pytest.raises(FleetError, match="no such"), open_fleet(tmp_path / "none.sqlite"):
        pass
    foreign = tmp_path / "foreign.sqlite"
    connection = sqlite3.connect(foreign)
    connection.execute("CREATE TABLE t (x)")
    connection.close()
    with pytest.raises(FleetError, match="not a flightbox"), open_fleet(foreign, create=True):
        pass
    text = tmp_path / "text.sqlite"
    text.write_text("this is not a database" * 100)
    with pytest.raises(FleetError, match="not a database"), open_fleet(text, create=True):
        pass
