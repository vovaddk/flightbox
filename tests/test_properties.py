"""Whatever the bytes are: a flight log or one clear FlightboxError, never another exception.

A log that is accepted must also survive the rules and the report.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from flightbox.errors import FlightboxError
from flightbox.report.html import render_flight
from flightbox.report.json_output import to_dict
from flightbox.rules import diagnose
from flightbox.synth.dataflash import write_dataflash
from flightbox.synth.simulate import Scenario, simulate
from flightbox.synth.ulog import write_ulog
from flightbox.thresholds import load_thresholds
from tests.helpers import read_bytes

THRESHOLDS = load_thresholds()
SHORT = simulate(Scenario(seed=2, duration=62.0))
LOGS: dict[str, bytes] = {"dataflash": write_dataflash(SHORT), "ulog": write_ulog(SHORT)}
PREFIXES = {"dataflash": b"\xa3\x95\x80", "ulog": b"\x55\x4c\x6f\x67\x01\x12\x35\x01" + bytes(8)}

fuzz = settings(
    max_examples=int(os.environ.get("FUZZ_EXAMPLES", "40")),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
both = pytest.mark.parametrize("kind", ["dataflash", "ulog"])


def survives(content: bytes) -> None:
    with tempfile.TemporaryDirectory() as folder:
        for allow_damaged in (False, True):
            log, message = None, ""
            try:
                log = read_bytes(Path(folder), content, allow_damaged=allow_damaged)
            except FlightboxError as error:
                message = str(error)
            if log is None:
                assert message.startswith("log.bin: ")
                continue
            diagnosis = diagnose(log, THRESHOLDS)
            json.dumps(to_dict(diagnosis), allow_nan=False)
            render_flight(diagnosis, THRESHOLDS)


@both
@fuzz
@given(share=st.floats(0, 1))
def test_truncated_anywhere(kind: str, share: float) -> None:
    content = LOGS[kind]
    survives(content[: int(len(content) * share)])


@both
@fuzz
@given(data=st.data())
def test_overwritten_bytes(kind: str, data: st.DataObject) -> None:
    content = bytearray(LOGS[kind])
    # Half of the damage goes to the definitions at the start, which steer the parser.
    place = st.one_of(st.integers(0, 8000), st.integers(0, len(content) - 1))
    for _ in range(data.draw(st.integers(1, 12))):
        start = data.draw(place)
        patch = data.draw(st.binary(min_size=1, max_size=16))
        content[start : start + len(patch)] = patch
    survives(bytes(content))


@both
@fuzz
@given(data=st.data())
def test_removed_and_repeated_blocks(kind: str, data: st.DataObject) -> None:
    content = LOGS[kind]
    start = data.draw(st.integers(0, len(content)))
    size = data.draw(st.integers(1, 5000))
    block = content[start : start + size]
    joined = data.draw(st.sampled_from([b"", block + block, block[::-1]]))
    survives(content[:start] + joined + content[start + size :])


@both
@fuzz
@given(tail=st.binary(max_size=2000))
def test_random_bytes_after_a_valid_start(kind: str, tail: bytes) -> None:
    survives(PREFIXES[kind] + tail)
