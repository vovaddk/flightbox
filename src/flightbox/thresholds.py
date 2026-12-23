"""Typed access to thresholds.toml, with optional overrides from the user."""

from __future__ import annotations

import tomllib
from importlib import resources
from pathlib import Path
from typing import Any, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from flightbox.errors import ConfigError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Threshold(_Strict):
    value: float = Field(gt=0, allow_inf_nan=False)
    unit: str
    basis: Literal["documented", "estimate", "custom"]
    source: str | None = None
    note: str = ""

    @model_validator(mode="after")
    def _documented_needs_source(self) -> Self:
        if self.basis == "documented" and not self.source:
            raise ValueError("a documented threshold needs a source")
        return self


class VibrationLimits(_Strict):
    ardupilot_warning: Threshold
    ardupilot_critical: Threshold
    px4_warning: Threshold
    px4_critical: Threshold
    sustain: Threshold
    clips_warning: Threshold
    clip_windows_critical: Threshold


class BatteryLimits(_Strict):
    cell_voltage_warning: Threshold
    cell_voltage_critical: Threshold
    sustain: Threshold
    resistance_warning: Threshold
    resistance_critical: Threshold
    min_current_spread: Threshold


class MotorLimits(_Strict):
    imbalance_warning: Threshold
    imbalance_critical: Threshold
    saturation_level: Threshold
    saturation_sustain: Threshold
    saturation_critical: Threshold
    hover_tilt: Threshold
    hover_speed: Threshold


class CompassLimits(_Strict):
    heading_warning: Threshold
    heading_critical: Threshold
    heading_sustain: Threshold
    yaw_sigma_limit: Threshold
    yaw_sigma_factor: Threshold
    interference_warning: Threshold
    interference_critical: Threshold


class GnssLimits(_Strict):
    hdop_warning: Threshold
    satellites_warning: Threshold
    hdop_with_few_satellites: Threshold
    sustain: Threshold
    fix_loss: Threshold
    jamming_indicator: Threshold
    jamming_sustain: Threshold
    position_jump: Threshold


class EkfLimits(_Strict):
    failsafe_ratio: Threshold
    failsafe_sustain: Threshold
    rejected_ratio: Threshold
    rejected_sustain: Threshold


class Thresholds(_Strict):
    vibration: VibrationLimits
    battery: BatteryLimits
    motors: MotorLimits
    compass: CompassLimits
    gnss: GnssLimits
    ekf: EkfLimits


def load_thresholds(overrides: Path | None = None) -> Thresholds:
    text = resources.files("flightbox").joinpath("thresholds.toml").read_text(encoding="utf-8")
    values = tomllib.loads(text)
    if overrides is not None:
        try:
            custom = tomllib.loads(overrides.read_text(encoding="utf-8"))
        except OSError as error:
            raise ConfigError(f"{overrides}: {error.strerror or 'cannot be read'}") from error
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
            raise ConfigError(f"{overrides}: not valid TOML: {error}") from error
        _apply(values, custom, overrides)
    try:
        return Thresholds.model_validate(values)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise ConfigError(f"{overrides or 'thresholds.toml'}: {where}: {first['msg']}") from error


def _apply(values: dict[str, Any], custom: dict[str, Any], path: Path) -> None:
    for group, entries in custom.items():
        if group not in values or not isinstance(entries, dict):
            raise ConfigError(f"{path}: unknown section [{group}]")
        defaults: dict[str, dict[str, Any]] = values[group]
        for name, fields in cast(dict[str, Any], entries).items():
            if name not in defaults or not isinstance(fields, dict):
                raise ConfigError(f"{path}: unknown threshold [{group}.{name}]")
            given = cast(dict[str, Any], fields)
            unit = defaults[name]["unit"]
            # A different unit would silently change the meaning of the comparison.
            if given.get("unit", unit) != unit:
                raise ConfigError(f"{path}: {group}.{name} must be given in {unit}")
            defaults[name] = {"basis": "custom", "unit": unit, **given}
