from __future__ import annotations

from pathlib import Path

import pytest

from flightbox.errors import ConfigError
from flightbox.thresholds import load_thresholds


def test_every_threshold_has_a_source_or_a_reason() -> None:
    groups = load_thresholds().model_dump()
    assert len(groups) == 6
    for group in groups.values():
        for name, threshold in group.items():
            if threshold["basis"] == "documented":
                assert threshold["source"].startswith("https://"), name
            else:
                assert threshold["basis"] == "estimate" and threshold["note"], name


def test_override_changes_one_value_and_is_marked(tmp_path: Path) -> None:
    path = tmp_path / "mine.toml"
    path.write_text("[motors.imbalance_warning]\nvalue = 0.2\n", encoding="utf-8")
    limits = load_thresholds(path)
    changed = limits.motors.imbalance_warning
    assert (changed.value, changed.unit, changed.basis) == (0.2, "share", "custom")
    assert limits.motors.imbalance_critical == load_thresholds().motors.imbalance_critical


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[motors.typo]\nvalue = 1", "unknown threshold"),
        ("[typo.x]\nvalue = 1", "unknown section"),
        ("[battery.sustain]\nvalue = 3\nunit = 'min'", "must be given in s"),
        ("[battery.sustain]\nvalue = -3", "battery.sustain.value"),
        ("[battery.sustain]\nvalue = nan", "battery.sustain.value"),
        ("[battery.sustain]", "battery.sustain.value"),
        ("not toml", "not valid TOML"),
    ],
)
def test_bad_overrides_are_explained(text: str, message: str, tmp_path: Path) -> None:
    path = tmp_path / "mine.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_thresholds(path)
