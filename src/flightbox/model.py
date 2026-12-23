"""One typed model for flights from any autopilot.

Rules, reports and the fleet database only ever see these classes, never a raw log.

Units are fixed here and converted once, in the readers:

* time: seconds from the first timestamp in the log
* angles: radians, yaw clockwise from true north
* acceleration: m/s^2, speed: m/s, position: metres north/east of the first fix
* voltage: V, current: A, charge: mAh, magnetic field: gauss
* motor output: 0 (stopped) to 1 (full)

Absolute coordinates are dropped on purpose, so a report can be shared without
revealing where the aircraft was flown.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum, StrEnum
from typing import cast

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]


class Firmware(StrEnum):
    ARDUPILOT = "ardupilot"
    PX4 = "px4"


class Vehicle(StrEnum):
    MULTIROTOR = "multirotor"
    OTHER = "other"
    UNKNOWN = "unknown"


class FixType(IntEnum):
    """GNSS fix quality, reduced to what both autopilots can express."""

    NONE = 0
    FIX_2D = 2
    FIX_3D = 3


@dataclass(frozen=True, slots=True)
class Interval:
    """A time range in seconds from the start of the log."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True, slots=True, eq=False)
class Track:
    """Samples that share one time axis. Times are finite and strictly increasing."""

    t: FloatArray

    def __post_init__(self) -> None:
        if self.t.ndim != 1 or self.t.size == 0:
            raise ValueError("a track needs at least one sample")
        if not np.isfinite(self.t).all() or (np.diff(self.t) <= 0).any():
            raise ValueError("track times must be finite and strictly increasing")
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, np.ndarray) and len(cast(FloatArray, value)) != self.t.size:
                raise ValueError(f"{name} does not match the time axis")


@dataclass(frozen=True, slots=True, eq=False)
class VibrationTrack(Track):
    """Accelerometer vibration of one IMU.

    The two autopilots compute ``level`` with different filters, so the numbers are not
    comparable and each has its own thresholds.
    """

    imu: int
    level: FloatArray
    """m/s^2. ArduPilot: largest of the three axes. PX4: accel_vibration_metric."""
    axes: FloatArray | None
    """(n, 3) m/s^2 body x, y, z. ArduPilot only."""
    clips: FloatArray
    """Accelerometer clipping events since boot."""
    level_is_comparable: bool = True
    """False when the firmware logged the metric in another unit (PX4 before 1.13)."""


@dataclass(frozen=True, slots=True, eq=False)
class BatteryTrack(Track):
    instance: int
    voltage: FloatArray
    current: FloatArray
    """A, NaN when the power module has no current sensor."""
    consumed_mah: FloatArray
    cells: int | None
    cells_source: str
    """Where the cell count comes from, for example "from the log"."""


@dataclass(frozen=True, slots=True, eq=False)
class MotorTrack(Track):
    output: FloatArray
    """(n, motors), 0 to 1."""
    max_output: float
    """The highest output the autopilot will command, for example MOT_SPIN_MAX."""
    numbers: tuple[int, ...]
    """Motor number of each column. A tricopter has motors 1, 2 and 4."""

    @property
    def count(self) -> int:
        return int(self.output.shape[1])


@dataclass(frozen=True, slots=True, eq=False)
class AttitudeTrack(Track):
    roll: FloatArray
    pitch: FloatArray
    yaw: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class MagTrack(Track):
    instance: int
    field: FloatArray
    """(n, 3) gauss, body forward-right-down, after calibration offsets."""


@dataclass(frozen=True, slots=True, eq=False)
class GnssYawTrack(Track):
    """Yaw the EKF derived from IMU and GNSS velocity alone, without the compass."""

    yaw: FloatArray
    sigma: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class GnssTrack(Track):
    instance: int
    fix: FloatArray
    """FixType values."""
    satellites: FloatArray
    hdop: FloatArray
    north: FloatArray
    east: FloatArray
    altitude: FloatArray
    """m above the first fix."""
    velocity_north: FloatArray
    velocity_east: FloatArray
    jamming_indicator: FloatArray
    """u-blox CW jamming indicator, 0 to 255. NaN when not logged."""
    receiver_alarm: BoolArray
    """The receiver itself reports critical jamming or any spoofing."""


@dataclass(frozen=True, slots=True, eq=False)
class EkfTrack(Track):
    """Innovation test ratios: innovation divided by the largest one the filter accepts.

    Both autopilots call these "variances" in places. Above 1 the filter rejects the
    measurement.
    """

    velocity: FloatArray
    position: FloatArray
    height: FloatArray
    compass: FloatArray


class EventKind(StrEnum):
    FAILSAFE = "failsafe"
    MODE = "mode"
    ARMING = "arming"
    INFO = "info"


@dataclass(frozen=True, slots=True)
class Event:
    t: float
    kind: EventKind
    source: str
    """Stable identifier, for example ``battery`` or ``ekf``."""
    label: str
    active: bool = True
    """False when the event says that the condition has cleared."""
    critical: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class FlightLog:
    name: str
    sha256: str
    firmware: Firmware
    firmware_version: tuple[int, int, int] | None
    vehicle: Vehicle
    start_utc: datetime | None
    duration: float
    armed: tuple[Interval, ...]
    airborne: tuple[Interval, ...]
    vibration: tuple[VibrationTrack, ...] = ()
    batteries: tuple[BatteryTrack, ...] = ()
    motors: MotorTrack | None = None
    attitude: AttitudeTrack | None = None
    compasses: tuple[MagTrack, ...] = ()
    gnss_yaw: GnssYawTrack | None = None
    gnss: tuple[GnssTrack, ...] = ()
    ekf: EkfTrack | None = None
    declination: float | None = None
    """Magnetic declination in radians, east positive."""
    events: tuple[Event, ...] = ()
    notes: tuple[str, ...] = ()
    """What the reader had to assume or skip."""
    failsafes_logged: bool = True
    """False when the log has no message that could report a failsafe."""
    damaged: bool = False
    """Read with --allow-damaged: the data is incomplete."""

    @property
    def flight_time(self) -> float:
        return sum(i.duration for i in self.airborne)
