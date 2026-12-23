"""The faults that can be injected, and which checks should notice them.

``expected`` is the ground truth for recall. ``side_effects`` are checks that may also react
for a physical reason, for example the EKF during a position jump. They count neither for
nor against a rule, because both outcomes are right.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Fault(StrEnum):
    PROP_DAMAGE = "prop_damage"
    LOOSE_MOUNT = "loose_mount"
    AGED_BATTERY = "aged_battery"
    OVERDISCHARGE = "overdischarge"
    WEAK_MOTOR = "weak_motor"
    THRUST_LIMIT = "thrust_limit"
    COMPASS_POWER_WIRE = "compass_power_wire"
    COMPASS_MOVED = "compass_moved"
    GNSS_MASKING = "gnss_masking"
    GNSS_JAMMING = "gnss_jamming"
    GNSS_JUMP = "gnss_jump"
    EKF_DIVERGENCE = "ekf_divergence"
    RADIO_LOSS = "radio_loss"
    POWER_LOSS = "power_loss"


@dataclass(frozen=True, slots=True)
class FaultInfo:
    description: str
    unit: str
    low: float
    high: float
    """Range of the injected size. It starts below what a rule can see, on purpose."""
    expected: frozenset[str]
    side_effects: frozenset[str] = frozenset()


def _info(
    description: str, unit: str, low: float, high: float, expected: str, side_effects: str = ""
) -> FaultInfo:
    return FaultInfo(
        description, unit, low, high, frozenset(expected.split()), frozenset(side_effects.split())
    )


FAULTS: dict[Fault, FaultInfo] = {
    Fault.PROP_DAMAGE: _info(
        "Damaged propeller: vibration grows with motor speed",
        "times normal vibration", 1.5, 8.0, "vibration.level", "vibration.clipping ekf.innovation",
    ),
    Fault.LOOSE_MOUNT: _info(
        "Flight controller hits the frame: bursts of accelerometer clipping",
        "clips per minute", 20, 400, "vibration.clipping", "vibration.level",
    ),
    Fault.AGED_BATTERY: _info(
        "Old pack with high internal resistance",
        "mOhm per cell", 8, 30, "battery.resistance", "battery.low_voltage motors.saturation",
    ),
    Fault.OVERDISCHARGE: _info(
        "Flight continues on an almost empty pack",
        "share of capacity used", 0.86, 1.0, "battery.low_voltage",
    ),
    Fault.WEAK_MOTOR: _info(
        "One motor needs more command for the same thrust",
        "extra command", 0.08, 0.5, "motors.imbalance", "motors.saturation",
    ),
    Fault.THRUST_LIMIT: _info(
        "Overloaded aircraft: motors reach their limit in climbs",
        "seconds at the limit", 0.5, 12, "motors.saturation",
    ),
    Fault.COMPASS_POWER_WIRE: _info(
        "Power wire next to the compass",
        "field change at hover", 0.15, 1.0,
        "compass.interference", "compass.heading ekf.innovation",
    ),
    Fault.COMPASS_MOVED: _info(
        "Compass mast turned after calibration",
        "degrees", 10, 90, "compass.heading", "ekf.innovation",
    ),
    Fault.GNSS_MASKING: _info(
        "Sky view blocked for a while",
        "satellites lost", 4, 16, "gnss.degraded", "ekf.innovation",
    ),
    Fault.GNSS_JAMMING: _info(
        "Radio noise in the GNSS band",
        "jamming indicator", 60, 220, "gnss.interference", "gnss.degraded ekf.innovation",
    ),
    Fault.GNSS_JUMP: _info(
        "Position jumps while the velocity stays plausible",
        "metres", 5, 80, "gnss.interference", "ekf.innovation",
    ),
    Fault.EKF_DIVERGENCE: _info(
        "Velocity and position innovations grow together",
        "peak test ratio", 0.6, 2.5, "ekf.innovation",
    ),
    Fault.RADIO_LOSS: _info(
        "Radio link lost, the autopilot reports a failsafe",
        "seconds", 1, 20, "failsafe.event",
    ),
    Fault.POWER_LOSS: _info(
        "Autopilot loses power in the air, the log stops",
        "share of the flight", 0.4, 0.9, "failsafe.log_end",
    ),
}  # fmt: skip


class Benign(StrEnum):
    """Unusual but healthy conditions, there to provoke false alarms."""

    WIND = "wind"
    HARD_LANDING = "hard_landing"
    COLD_BATTERY = "cold_battery"
    UNEVEN_LOAD = "uneven_load"
    FEW_SATELLITES = "few_satellites"
    BRIEF_FULL_THROTTLE = "brief_full_throttle"
    BENCH_FAILSAFE = "bench_failsafe"
    SLIGHT_COMPASS_ERROR = "slight_compass_error"
