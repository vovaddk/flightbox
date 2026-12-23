"""Files for a first look: two flights with faults and a small fleet history."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from flightbox.synth.dataflash import write_dataflash
from flightbox.synth.faults import Benign, Fault
from flightbox.synth.simulate import Scenario, simulate
from flightbox.synth.ulog import write_ulog

START = datetime(2025, 3, 3, 9, 0, tzinfo=UTC)
FLEET_FLIGHTS = 14

FAULTY = Scenario(
    seed=7,
    duration=270.0,
    faults={
        Fault.PROP_DAMAGE: 8.0,
        Fault.AGED_BATTERY: 14.0,
        Fault.GNSS_JAMMING: 150.0,
        Fault.RADIO_LOSS: 12.0,
    },
    benign=frozenset({Benign.HARD_LANDING}),
)
WEAK_MOTOR = Scenario(
    seed=11, duration=240.0, faults={Fault.WEAK_MOTOR: 0.38, Fault.COMPASS_MOVED: 35.0}
)


def write_demo_flights(folder: Path) -> list[Path]:
    """Write the logs. The ArduPilot one is left out if its parser is not installed."""
    paths = [folder / "demo-weak-motor.ulg"]
    paths[0].write_bytes(write_ulog(simulate(WEAK_MOTOR), START))
    if find_spec("pymavlink") is not None:
        paths.insert(0, folder / "demo-many-faults.bin")
        paths[0].write_bytes(write_dataflash(simulate(FAULTY)))
    return paths


def write_fleet_flights(folder: Path) -> list[tuple[Path, str, str]]:
    """One aircraft with a slowly ageing battery and a propeller that gets worse.

    Two packs take turns, and only the first one ages. Returns (log, airframe, battery).
    """
    result: list[tuple[Path, str, str]] = []
    for n in range(FLEET_FLIGHTS):
        rng = np.random.default_rng([99, n])
        ageing = n % 2 == 0
        resistance = 4.5 + 0.35 * n if ageing else 4.0
        scenario = Scenario(
            seed=500 + n,
            duration=float(rng.uniform(150, 200)),
            faults={Fault.PROP_DAMAGE: 1.0 + 0.11 * n},
            cell_resistance_mohm=float(resistance + rng.normal(0, 0.15)),
        )
        path = folder / f"flight-{n + 1:02d}.ulg"
        path.write_bytes(write_ulog(simulate(scenario), START + timedelta(days=3 * n)))
        result.append((path, "QUAD-1", "PACK-A" if ageing else "PACK-B"))
    return result
