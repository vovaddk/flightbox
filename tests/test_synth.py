from __future__ import annotations

import pytest

from flightbox.synth.evaluate import Case, Outcome, make_cases, run_case, score, to_markdown, wilson
from flightbox.synth.faults import FAULTS, Fault
from flightbox.synth.simulate import Scenario


@pytest.mark.parametrize("firmware", ["ardupilot", "px4"])
@pytest.mark.parametrize("fault", list(Fault))
def test_large_faults_are_found_and_nothing_unrelated(fault: Fault, firmware: str) -> None:
    info = FAULTS[fault]
    size = info.low + 0.9 * (info.high - info.low)
    outcome = run_case(Case(firmware, Scenario(seed=20, duration=200.0, faults={fault: size})))
    assert info.expected <= outcome.found
    assert outcome.found <= info.expected | info.side_effects


def test_cases_are_reproducible_and_seeds_unique() -> None:
    cases = make_cases(2, 3)
    assert cases == make_cases(2, 3)
    assert len({c.scenario.seed for c in cases}) == len(cases) == 2 * (2 * len(Fault) + 3)


def test_scoring_ignores_side_effects() -> None:
    def outcome(faults: dict[Fault, float], *found: str) -> Outcome:
        return Outcome(Case("px4", Scenario(0, faults=faults)), frozenset(found))

    result = score(
        [
            outcome({Fault.PROP_DAMAGE: 3.0}, "vibration.level", "ekf.innovation"),
            outcome({Fault.PROP_DAMAGE: 2.0}, "gnss.degraded"),
            outcome({}),
        ]
    )
    level = result.checks["vibration.level"]
    assert (level.true_positive, level.false_negative) == (1, 1)
    assert result.checks["ekf.innovation"].false_positive == 0
    assert result.checks["gnss.degraded"].false_positive == 1
    assert (result.healthy, result.healthy_flagged) == (1, 0)
    assert "| `vibration.level` | 100% (21 to 100) | 50% (9 to 91) |" in to_markdown(result)


def test_wilson_interval_against_published_values() -> None:
    """Newcombe 1998, table I: 81 of 263 and 0 of 20."""
    assert wilson(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)
    assert wilson(0, 20) == pytest.approx((0.0, 0.1611), abs=1e-4)
