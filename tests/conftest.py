from __future__ import annotations

import pytest

from flightbox.synth.dataflash import write_dataflash
from flightbox.synth.simulate import Flight, Scenario, simulate
from flightbox.synth.ulog import write_ulog


@pytest.fixture(scope="session")
def flight() -> Flight:
    return simulate(Scenario(seed=1, duration=120.0))


@pytest.fixture(scope="session")
def dataflash(flight: Flight) -> bytes:
    return write_dataflash(flight)


@pytest.fixture(scope="session")
def ulog(flight: Flight) -> bytes:
    return write_ulog(flight)
