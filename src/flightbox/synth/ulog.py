"""Write a flight as a PX4 ULog file.

Written from the format specification, without pyulog:
https://docs.px4.io/main/en/dev_log/ulog_file_format
"""

from __future__ import annotations

import struct
from datetime import UTC, datetime

import numpy as np
from numpy.typing import NDArray

from flightbox.model import FloatArray
from flightbox.synth.simulate import Flight

BOOT_US = 5_000_000
DEFAULT_START = datetime(2025, 1, 1, tzinfo=UTC)
SOFTWARE_VERSION = 0x010F02FF  # 1.15.2 release
VIBRATION_SCALE = 0.16
"""The PX4 metric is a different filter. This factor puts both warning levels, 30 and 4.9,
at the same physical shaking, which is an assumption of the simulation."""

TYPES = {
    "uint8_t": np.dtype("u1"), "bool": np.dtype("u1"), "uint32_t": np.dtype("<u4"),
    "int32_t": np.dtype("<i4"), "uint64_t": np.dtype("<u8"), "float": np.dtype("<f4"),
    "double": np.dtype("<f8"),
}  # fmt: skip

INTERVAL_MS = {
    "battery_status": 200, "estimator_status": 200, "failsafe_flags": 500,
    "sensor_gps": 1000, "vehicle_imu_status": 1000, "vehicle_land_detected": 500,
    "vehicle_magnetometer": 500, "vehicle_status": 500, "yaw_estimator_status": 1000,
}  # fmt: skip
"""Default rates from logged_topics.cpp of PX4 1.15, limited to the 10 Hz of the simulation.
The compass may be logged every 200 ms, but real logs of 1.14 to 1.16 have it twice per second.
The three topics below are logged when they are published, twice per second is an assumption."""
ALSO_ON_CHANGE = {"failsafe_flags", "vehicle_land_detected", "vehicle_status"}
MAX_JITTER_US = 5000
"""No two topics share a time stamp, and no interval is exact."""

type Field = tuple[str, str, FloatArray]


def _message(kind: str, body: bytes) -> bytes:
    return struct.pack("<HB", len(body), ord(kind)) + body


def _keyed(kind: str, type_name: str, key: str, value: bytes) -> bytes:
    label = f"{type_name} {key}".encode()
    return _message(kind, bytes((len(label),)) + label + value)


def _quaternion(roll: FloatArray, pitch: FloatArray, yaw: FloatArray) -> FloatArray:
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        axis=1,
    )


def _topics(f: Flight, start: datetime) -> dict[str, list[Field]]:
    n = f.t.size
    zeros, ones = np.zeros(n), np.ones(n)
    in_failsafe = f.radio_failsafe & f.armed
    motors = np.full((n, 12), np.nan)
    motors[:, :4] = np.where(f.armed[:, None], f.motors, np.nan)
    clips = np.stack([f.clips, zeros, zeros], axis=1)
    return {
        "vehicle_status": [
            ("uint8_t", "arming_state", np.where(f.armed, 2.0, 1.0)),
            ("uint8_t", "nav_state", np.where(in_failsafe, 5.0, 4.0)),
            ("uint8_t", "vehicle_type", ones),
            ("bool", "is_vtol", zeros),
            ("bool", "failsafe", in_failsafe.astype(np.float64)),
        ],
        "failsafe_flags": [
            ("bool", "manual_control_signal_lost", f.radio_failsafe.astype(np.float64)),
            ("bool", "gcs_connection_lost", ones),
            ("uint8_t", "battery_warning", zeros),
        ],
        "vehicle_land_detected": [("bool", "landed", (~f.airborne).astype(np.float64))],
        "vehicle_imu_status": [
            ("uint32_t", "accel_clipping", clips),
            ("float", "accel_vibration_metric", f.vibration.max(axis=1) * VIBRATION_SCALE),
        ],
        "battery_status": [
            ("float", "voltage_v", f.voltage),
            ("float", "current_a", f.current),
            ("float", "discharged_mah", f.consumed_mah),
            ("uint8_t", "cell_count", np.full(n, float(f.scenario.cells))),
        ],
        "actuator_motors": [("float", "control", motors)],
        "vehicle_attitude": [("float", "q", _quaternion(f.roll, f.pitch, f.yaw))],
        "vehicle_magnetometer": [("float", "magnetometer_ga", f.mag)],
        "yaw_estimator_status": [
            ("float", "yaw_composite", f.gsf_yaw),
            ("float", "yaw_variance", f.gsf_sigma**2),
            ("bool", "yaw_composite_valid", ones),
        ],
        "sensor_gps": [
            ("double", "latitude_deg", f.north / 111_194.93),
            ("double", "longitude_deg", f.east / 111_194.93),
            ("double", "altitude_msl_m", f.altitude),
            ("uint64_t", "time_utc_usec", start.timestamp() * 1e6 + np.round(f.t * 1e6)),
            ("float", "hdop", f.hdop),
            ("float", "vel_n_m_s", f.velocity_north),
            ("float", "vel_e_m_s", f.velocity_east),
            ("int32_t", "jamming_indicator", f.jamming),
            ("uint8_t", "fix_type", f.fix),
            ("uint8_t", "jamming_state", zeros),
            ("uint8_t", "spoofing_state", zeros),
            ("uint8_t", "satellites_used", f.satellites),
        ],
        "estimator_status": [
            ("float", "vel_test_ratio", f.ekf[:, 0]),
            ("float", "pos_test_ratio", f.ekf[:, 1]),
            ("float", "hgt_test_ratio", f.ekf[:, 2]),
            ("float", "mag_test_ratio", f.ekf[:, 3]),
        ],
    }


def write_ulog(flight: Flight, start: datetime = DEFAULT_START) -> bytes:
    topics = _topics(flight, start)
    parameters = {"EKF2_MAG_DECL": flight.scenario.declination_deg}
    stamps = (BOOT_US + np.round(flight.t * 1e6)).astype(np.uint64)

    out = bytearray(b"\x55\x4c\x6f\x67\x01\x12\x35\x01" + struct.pack("<Q", BOOT_US))
    out += _message("B", bytes(40))
    for name, fields in topics.items():
        parts = ["uint64_t timestamp"]
        for type_name, field, values in fields:
            size = f"[{values.shape[1]}]" if values.ndim == 2 else ""
            parts.append(f"{type_name}{size} {field}")
        out += _message("F", f"{name}:{';'.join(parts)};".encode())
    out += _keyed("I", "char[3]", "sys_name", b"PX4")
    out += _keyed("I", "uint32_t", "ver_sw_release", struct.pack("<I", SOFTWARE_VERSION))
    for name, value in parameters.items():
        out += _keyed("P", "float", name, struct.pack("<f", value))
    for number, name in enumerate(topics):
        out += _message("A", struct.pack("<BH", 0, number) + name.encode())

    rng = np.random.default_rng(flight.scenario.seed)
    messages: list[tuple[int, bytes]] = []
    for number, (name, fields) in enumerate(topics.items()):
        chosen = _logged(name, fields, stamps.size)
        layout: list[tuple[str, np.dtype[np.generic], tuple[int, ...]]] = [
            ("id", np.dtype("<u2"), ()),
            ("timestamp", np.dtype("<u8"), ()),
        ]
        layout += [(field, TYPES[kind], values.shape[1:]) for kind, field, values in fields]
        table = np.zeros(chosen.size, dtype=layout)
        table["id"] = number
        table["timestamp"] = stamps[chosen] + rng.integers(0, MAX_JITTER_US, chosen.size)
        for kind, field, values in fields:
            picked = values[chosen]
            table[field] = np.round(picked) if TYPES[kind].kind in "iu" else picked
        size = table.dtype.itemsize
        raw = table.tobytes()
        rows = (_message("D", raw[k : k + size]) for k in range(0, len(raw), size))
        messages += zip(table["timestamp"].tolist(), rows, strict=True)
    messages.sort(key=lambda m: m[0])
    return bytes(out) + b"".join(row for _, row in messages)


def _logged(name: str, fields: list[Field], size: int) -> NDArray[np.intp]:
    """Samples that the default logger would write: at a fixed rate, some also on a change."""
    keep = np.arange(size) % (INTERVAL_MS.get(name, 100) // 100) == 0
    if name in ALSO_ON_CHANGE:
        for _, _, values in fields:
            keep[1:] |= values[1:] != values[:-1]
    return np.flatnonzero(keep)
