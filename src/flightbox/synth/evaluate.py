"""Precision and recall of every check on synthetic flights.

Each flight is simulated, written as a real log file, read back and diagnosed, so the
measurement covers the readers too. Evaluation seeds start at 100000. While developing the
rules only smaller seeds were used.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from flightbox.readers import read_log
from flightbox.rules import ALL_CHECKS, diagnose
from flightbox.synth.dataflash import write_dataflash
from flightbox.synth.faults import FAULTS, Benign, Fault
from flightbox.synth.simulate import Scenario, random_fault_size, simulate
from flightbox.synth.ulog import write_ulog
from flightbox.thresholds import load_thresholds

FIRST_SEED = 100_000
WRITERS = {"ardupilot": (write_dataflash, "bin"), "px4": (write_ulog, "ulg")}


@dataclass(frozen=True, slots=True)
class Case:
    firmware: str
    scenario: Scenario


@dataclass(frozen=True, slots=True)
class Outcome:
    case: Case
    found: frozenset[str]


@dataclass(slots=True)
class Score:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0

    @property
    def precision(self) -> str:
        return _share(self.true_positive, self.false_positive)

    @property
    def recall(self) -> str:
        return _share(self.true_positive, self.false_negative)


def wilson(hits: int, total: int) -> tuple[float, float]:
    """95 % confidence interval of a share. Stays honest for small samples and for 100 %."""
    z = 1.96
    p, z2 = hits / total, z * z / total
    middle = (p + z2 / 2) / (1 + z2)
    half = z / (1 + z2) * math.sqrt(p * (1 - p) / total + z2 / (4 * total))
    return max(middle - half, 0.0), min(middle + half, 1.0)


def _share(hits: int, misses: int) -> str:
    total = hits + misses
    if total == 0:
        return "n/a"
    low, high = wilson(hits, total)
    return f"{hits / total:.0%} ({low * 100:.0f} to {high * 100:.0f})"


@dataclass(slots=True)
class Evaluation:
    flights: int
    healthy: int
    healthy_flagged: int
    checks: dict[str, Score] = field(default_factory=dict[str, Score])
    by_size: dict[Fault, list[tuple[float, bool]]] = field(
        default_factory=dict[Fault, list[tuple[float, bool]]]
    )


def make_cases(per_fault: int, healthy: int, first_seed: int = FIRST_SEED) -> list[Case]:
    """Every fault alone, plus healthy flights. All flights get random harmless oddities."""
    cases: list[Case] = []
    seed = first_seed
    wanted: list[Fault | None] = [f for f in Fault for _ in range(per_fault)]
    wanted += [None] * healthy
    for firmware in WRITERS:
        for fault in wanted:
            rng = np.random.default_rng([seed, 1])
            odd = frozenset(b for b in Benign if rng.random() < 0.25)
            faults = {fault: random_fault_size(fault, rng)} if fault else {}
            cases.append(
                Case(
                    firmware,
                    Scenario(
                        seed=seed,
                        duration=float(rng.uniform(150, 300)),
                        faults=faults,
                        benign=odd,
                        cells=int(rng.choice([4, 6, 12])),
                        cell_resistance_mohm=float(rng.uniform(2.5, 6.0)),
                        hover_current=float(rng.uniform(18, 35)),
                        declination_deg=float(rng.uniform(-12, 12)),
                    ),
                )
            )
            seed += 1
    return cases


def run_case(case: Case) -> Outcome:
    write, suffix = WRITERS[case.firmware]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"flight.{suffix}"
        path.write_bytes(write(simulate(case.scenario)))
        diagnosis = diagnose(read_log(path), load_thresholds())
    return Outcome(case, frozenset(f.check for f in diagnosis.findings))


def run_cases(cases: list[Case], workers: int | None = None) -> list[Outcome]:
    count = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    if count == 1:
        return [run_case(case) for case in cases]
    with ProcessPoolExecutor(count) as pool:
        return list(pool.map(run_case, cases, chunksize=4))


def score(outcomes: Iterable[Outcome]) -> Evaluation:
    results = list(outcomes)
    healthy = [o for o in results if not o.case.scenario.faults]
    evaluation = Evaluation(
        flights=len(results),
        healthy=len(healthy),
        healthy_flagged=sum(1 for o in healthy if o.found),
        checks={check: Score() for check in ALL_CHECKS},
    )
    for outcome in results:
        faults = outcome.case.scenario.faults
        expected = set[str]().union(*(FAULTS[f].expected for f in faults))
        ignored = set[str]().union(*(FAULTS[f].side_effects for f in faults))
        for check, tally in evaluation.checks.items():
            if check in expected:
                tally.true_positive += check in outcome.found
                tally.false_negative += check not in outcome.found
            elif check in outcome.found and check not in ignored:
                tally.false_positive += 1
        for fault, size in faults.items():
            detected = FAULTS[fault].expected <= outcome.found
            evaluation.by_size.setdefault(fault, []).append((size, detected))
    return evaluation


def to_markdown(evaluation: Evaluation) -> str:
    lines = [
        f"Synthetic data: {evaluation.flights} simulated flights, "
        f"{evaluation.healthy} of them healthy. In brackets: 95 % confidence interval.",
        "",
        "| Check | Precision | Recall | TP | FP | FN |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for check, s in evaluation.checks.items():
        lines.append(
            f"| `{check}` | {s.precision} | {s.recall} "
            f"| {s.true_positive} | {s.false_positive} | {s.false_negative} |"
        )
    lines += [
        "",
        f"Healthy flights with any finding: {evaluation.healthy_flagged} of {evaluation.healthy}.",
        "",
        "Recall by size of the injected fault, each range split into three equal parts:",
        "",
        "| Fault | Range | Small | Medium | Large |",
        "| --- | --- | --- | --- | --- |",
    ]
    for fault, points in evaluation.by_size.items():
        info = FAULTS[fault]
        width = (info.high - info.low) / 3
        cells: list[str] = []
        for part in range(3):
            low = info.low + part * width
            inside = [hit for size, hit in points if low <= size < low + width]
            cells.append(f"{sum(inside)}/{len(inside)}")
        lines.append(
            f"| `{fault}` | {info.low:g} to {info.high:g} {info.unit} | {' | '.join(cells)} |"
        )
    return "\n".join(lines) + "\n"
