"""Hand-made flights for rule tests: 120 s in the air with one signal changed at a time."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

from flightbox.model import (
    AttitudeTrack,
    BatteryTrack,
    EkfTrack,
    Firmware,
    FlightLog,
    FloatArray,
    GnssTrack,
    GnssYawTrack,
    Interval,
    MagTrack,
    MotorTrack,
    Vehicle,
    VibrationTrack,
)
from flightbox.readers import read_log
from flightbox.rules import Diagnosis, diagnose
from flightbox.thresholds import load_thresholds

T: FloatArray = np.arange(0, 140, 0.1)
AIR = Interval(10.0, 130.0)
N = T.size


def flat(value: float) -> FloatArray:
    return np.full(N, float(value))


def during(start: float, end: float, inside: float, outside: float) -> FloatArray:
    return np.where((start <= T) & (end > T), float(inside), float(outside))


def flying(inside: float, outside: float) -> FloatArray:
    return during(AIR.start, AIR.end, inside, outside)


def vibration(level: FloatArray, clips: FloatArray | None = None, **more: Any) -> VibrationTrack:
    values: dict[str, Any] = {"axes": None, **more}
    return VibrationTrack(
        T, imu=0, level=level, clips=flat(0) if clips is None else clips, **values
    )


def battery(voltage: FloatArray, current: FloatArray, cells: int | None = 6) -> BatteryTrack:
    return BatteryTrack(
        T,
        instance=0,
        voltage=voltage,
        current=current,
        consumed_mah=np.cumsum(current) / 36,
        cells=cells,
        cells_source="from the log",
    )


def motors(*outputs: float | FloatArray, max_output: float = 1.0) -> MotorTrack:
    columns = [np.where(flying(1, 0) > 0, o, 0.0) for o in outputs]
    numbers = tuple(range(1, len(columns) + 1))
    return MotorTrack(T, output=np.stack(columns, axis=1), max_output=max_output, numbers=numbers)


def gnss(**changes: Any) -> GnssTrack:
    values: dict[str, Any] = {
        "fix": flat(3),
        "satellites": flat(20),
        "hdop": flat(0.7),
        "north": flat(0),
        "east": flat(0),
        "altitude": flat(0),
        "velocity_north": flat(0),
        "velocity_east": flat(0),
        "jamming_indicator": flat(15),
        "receiver_alarm": np.zeros(N, dtype=np.bool_),
    }
    return GnssTrack(T, instance=0, **(values | changes))


def ekf(**changes: FloatArray) -> EkfTrack:
    names = ("velocity", "position", "height", "compass")
    return EkfTrack(T, **{name: changes.get(name, flat(0.1)) for name in names})


def attitude(yaw: FloatArray | None = None) -> AttitudeTrack:
    return AttitudeTrack(T, roll=flat(0), pitch=flat(0), yaw=flat(0) if yaw is None else yaw)


def compass(heading: FloatArray, strength: FloatArray | None = None) -> MagTrack:
    """Level aircraft: field 0.2 G horizontal and 0.4 G down."""
    field = np.stack([0.2 * np.cos(heading), -0.2 * np.sin(heading), flat(0.4)], axis=1)
    scale = np.ones(N) if strength is None else strength
    return MagTrack(T, instance=0, field=field * scale[:, None])


def gsf(yaw: FloatArray, sigma_degrees: float = 3.0) -> GnssYawTrack:
    return GnssYawTrack(T, yaw=yaw, sigma=flat(np.radians(sigma_degrees)))


def healthy() -> FlightLog:
    load = 20 + 4 * np.sin(T)
    return FlightLog(
        name="test.bin",
        sha256="0" * 64,
        firmware=Firmware.ARDUPILOT,
        firmware_version=(4, 5, 7),
        vehicle=Vehicle.MULTIROTOR,
        start_utc=None,
        duration=float(T[-1]),
        armed=(Interval(5.0, 135.0),),
        airborne=(AIR,),
        vibration=(vibration(flat(10)),),
        batteries=(battery(23.5 - 0.024 * load, load),),
        motors=motors(0.4, 0.4, 0.4, 0.4),
        attitude=attitude(),
        compasses=(compass(flat(0)),),
        gnss_yaw=gsf(flat(0)),
        gnss=(gnss(),),
        ekf=ekf(),
        declination=0.0,
    )


def diagnose_with(**changes: Any) -> Diagnosis:
    return diagnose(dataclasses.replace(healthy(), **changes), load_thresholds())


def found(diagnosis: Diagnosis) -> dict[str, str]:
    return {f.check: f.severity.value for f in diagnosis.findings}


def read_bytes(folder: Path, content: bytes, *, allow_damaged: bool = False) -> FlightLog:
    path = folder / "log.bin"
    path.write_bytes(content)
    return read_log(path, allow_damaged=allow_damaged)
