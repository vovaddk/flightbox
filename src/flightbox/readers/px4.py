"""PX4 ULog reader, on top of pyulog.

Topic and field names follow the ``msg/`` definitions of PX4 1.13 to 1.16. Where a field was
renamed between releases, both names are accepted.
"""

from __future__ import annotations

import contextlib
import io
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pyulog import ULog

from flightbox.errors import DamagedLogError, LogError
from flightbox.model import (
    AttitudeTrack,
    BatteryTrack,
    EkfTrack,
    Event,
    EventKind,
    Firmware,
    FixType,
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
from flightbox.readers.table import (
    Clock,
    Table,
    airborne_from_motors,
    intervals_from_switches,
    local_position,
    resolve_cells,
)
from flightbox.readers.ulog_guard import check_ulog

TOPICS = [
    "actuator_motors",
    "battery_status",
    "estimator_selector_status",
    "estimator_status",
    "failsafe_flags",
    "sensor_gps",
    "vehicle_attitude",
    "vehicle_gps_position",
    "vehicle_imu_status",
    "vehicle_land_detected",
    "vehicle_magnetometer",
    "vehicle_status",
    "yaw_estimator_status",
]

VIBRATION_UNIT_FIXED_IN = (1, 13, 0)
"""Before this release accel_vibration_metric was in m/s, not m/s^2."""

ARMED = 2
ROTARY_WING = 1
JAMMING_CRITICAL = 3
SPOOFING_INDICATED = 2

NAV_STATES = {
    0: "Manual", 1: "Altitude", 2: "Position", 3: "Mission", 4: "Hold", 5: "Return",
    10: "Acro", 12: "Descend", 13: "Termination", 14: "Offboard", 15: "Stabilized",
    17: "Takeoff", 18: "Land", 19: "Follow", 20: "Precision land", 21: "Orbit",
}  # fmt: skip

# failsafe_flags field -> (source, label, critical)
FAILSAFE_CAUSES: dict[str, tuple[str, str, bool]] = {
    "manual_control_signal_lost": ("radio", "Manual control signal lost", False),
    "gcs_connection_lost": ("gcs", "Ground station link lost", False),
    "battery_low_remaining_time": ("battery", "Low remaining flight time", True),
    "battery_unhealthy": ("battery", "Battery unhealthy", True),
    "local_position_invalid": ("ekf", "Local position estimate invalid", True),
    "global_position_invalid": ("ekf", "Global position estimate invalid", True),
    "attitude_invalid": ("ekf", "Attitude estimate invalid", True),
    "fd_critical_failure": ("crash", "Failure detector: critical failure", True),
    "fd_imbalanced_prop": ("vibration", "Failure detector: imbalanced propeller", True),
    "fd_motor_failure": ("thrust", "Failure detector: motor failure", True),
    "geofence_breached": ("fence", "Geofence breached", False),
    "primary_geofence_breached": ("fence", "Geofence breached", False),  # 1.14
}
BATTERY_WARNING_CRITICAL, BATTERY_WARNING_FAILED = 2, 4
FIX_EXTRAPOLATED = 8
"""The receiver only continues the last movement, it does not see satellites."""
MAX_RATIO = 1e9
"""A ratio has no upper limit: a very large one must stay a finding, not become unknown."""

type Topics = dict[str, dict[int, Table]]


def read_px4(path: Path, sha256: str, allow_damaged: bool) -> FlightLog:
    with path.open("rb") as stream:
        problem = check_ulog(stream, path.name)
    if problem and not allow_damaged:
        raise DamagedLogError(f"{path.name}: {problem}")

    noise = io.StringIO()  # pyulog reports corruption by printing
    with contextlib.redirect_stdout(noise), path.open("rb") as stream:
        try:
            # pyulog has no type information: Any stays inside this module
            ulog: Any = ULog(stream, message_name_filter_list=TOPICS)
        except Exception as error:
            raise DamagedLogError(
                f"{path.name}: not a readable ULog file ({type(error).__name__})"
            ) from error
    if ulog.file_corruption and problem is None:
        problem = "the log is corrupt: some messages do not match their definition"
        if not allow_damaged:
            raise DamagedLogError(f"{path.name}: {problem}")
    return _build(path.name, sha256, ulog, problem)


def _tables(ulog: Any) -> tuple[Topics, Clock | None]:
    raw: list[tuple[str, int, dict[str, FloatArray]]] = []
    for data in ulog.data_list:
        with np.errstate(invalid="ignore"):  # a corrupt float can be a signalling NaN
            columns: dict[str, FloatArray] = {
                str(key): np.asarray(values, dtype=np.float64) for key, values in data.data.items()
            }
        if "timestamp" in columns:
            raw.append((str(data.name), int(data.multi_id), columns))
    clock = Clock.from_timestamps([columns["timestamp"] for _, _, columns in raw])
    topics: Topics = {}
    if clock is not None:
        for name, instance, columns in raw:
            table = Table(columns["timestamp"], columns, clock)
            if len(table):
                topics.setdefault(name, {})[instance] = table
    return topics, clock


def _first(topics: Topics, name: str) -> Table | None:
    tables = topics.get(name)
    return tables[min(tables)] if tables else None


def _build(name: str, sha256: str, ulog: Any, problem: str | None) -> FlightLog:
    topics, clock = _tables(ulog)
    if clock is None:
        raise LogError(f"{name}: the log has no timestamped flight data")

    notes: list[str] = [problem] if problem else []
    parameters = _parameters(ulog)
    version = _version(ulog)
    status = _first(topics, "vehicle_status")
    vehicle = _vehicle(status)
    motors = _motors(topics)
    armed = _armed(status, clock)
    if not armed:
        notes.append("The log has no arming event, the whole log is treated as armed.")
        armed = [Interval(0.0, clock.duration)]
    airborne = _airborne(topics, clock)
    if not airborne and motors is not None:
        airborne = airborne_from_motors(motors, armed)
        if airborne:
            notes.append("No takeoff or landing event, flight time is estimated from the motors.")

    return FlightLog(
        name=name,
        sha256=sha256,
        firmware=Firmware.PX4,
        firmware_version=version,
        vehicle=vehicle,
        start_utc=_start_utc(topics),
        duration=clock.duration,
        armed=tuple(armed),
        airborne=tuple(airborne),
        vibration=_vibration(topics, version, notes),
        batteries=_batteries(topics, parameters, notes),
        motors=motors if vehicle is Vehicle.MULTIROTOR else None,
        attitude=_attitude(topics),
        compasses=_compasses(topics),
        gnss_yaw=_gnss_yaw(topics),
        gnss=_gnss(topics),
        ekf=_ekf(topics),
        declination=_declination(parameters),
        events=_events(topics, status, armed, clock),
        notes=tuple(notes),
        damaged=problem is not None,
        failsafes_logged=status is not None and status.has("failsafe"),
    )


def _parameters(ulog: Any) -> dict[str, float]:
    raw: dict[Any, Any] = ulog.initial_parameters
    return {
        str(k): float(v) for k, v in raw.items() if isinstance(v, int | float) and math.isfinite(v)
    }


def _version(ulog: Any) -> tuple[int, int, int] | None:
    """ver_sw_release is 0xMMmmpptt: major, minor, patch, release type."""
    value: Any = ulog.msg_info_dict.get("ver_sw_release")
    if not isinstance(value, int) or value <= 0:
        return None
    return (value >> 24) & 0xFF, (value >> 16) & 0xFF, (value >> 8) & 0xFF


def _vehicle(status: Table | None) -> Vehicle:
    if status is None:
        return Vehicle.UNKNOWN
    kinds = status.column("vehicle_type", 1, 10)
    kinds = kinds[np.isfinite(kinds)]
    if kinds.size == 0:
        return Vehicle.UNKNOWN
    vtol = bool(status.flags("is_vtol").any())
    return Vehicle.MULTIROTOR if (kinds == ROTARY_WING).all() and not vtol else Vehicle.OTHER


def _start_utc(topics: Topics) -> datetime | None:
    for topic in ("vehicle_gps_position", "sensor_gps"):
        table = _first(topics, topic)
        if table is None:
            continue
        utc = table.column("time_utc_usec", 1e15, 4e15, 1.0)  # years 2001 to 2096
        valid = np.flatnonzero(np.isfinite(utc))
        if valid.size:
            i = int(valid[0])
            return datetime.fromtimestamp(float(utc[i]) / 1e6 - float(table.t[i]), UTC)
    return None


def _on_off(table: Table, values: FloatArray, on: float) -> list[tuple[float, bool]]:
    return [(float(t), v == on) for t, v in zip(table.t, values, strict=True) if np.isfinite(v)]


def _armed(status: Table | None, clock: Clock) -> list[Interval]:
    if status is None:
        return []
    states = status.column("arming_state", 0, 10)
    return intervals_from_switches(_on_off(status, states, ARMED), clock.duration)


def _airborne(topics: Topics, clock: Clock) -> list[Interval]:
    table = _first(topics, "vehicle_land_detected")
    if table is None:
        return []
    landed = table.column("landed", 0, 1)
    return intervals_from_switches(_on_off(table, landed, 0), clock.duration)


def _vector(table: Table, name: str, size: int, limit: float) -> FloatArray:
    return np.stack([table.column(f"{name}[{i}]", -limit, limit) for i in range(size)], axis=1)


def _vibration(
    topics: Topics, version: tuple[int, int, int] | None, notes: list[str]
) -> tuple[VibrationTrack, ...]:
    tracks: list[VibrationTrack] = []
    comparable = version is None or version >= VIBRATION_UNIT_FIXED_IN
    for imu, table in topics.get("vehicle_imu_status", {}).items():
        level = table.column("accel_vibration_metric", 0, 1000)
        good = np.isfinite(level)
        if not good.any():
            continue
        clips = sum(
            (np.nan_to_num(table.column(f"accel_clipping[{i}]", 0, 2**32)) for i in range(3)),
            np.zeros(len(table)),
        )
        tracks.append(
            VibrationTrack(
                t=table.t[good],
                imu=imu,
                level=level[good],
                axes=None,
                clips=clips[good],
                level_is_comparable=comparable,
            )
        )
    if tracks and not comparable:
        notes.append("PX4 before 1.13 logged vibration in m/s, the level is not judged.")
    return tuple(tracks)


def _batteries(
    topics: Topics, parameters: dict[str, float], notes: list[str]
) -> tuple[BatteryTrack, ...]:
    tracks: list[BatteryTrack] = []
    for instance, table in topics.get("battery_status", {}).items():
        voltage = table.column("voltage_v", 1.0, 1000)
        good = np.isfinite(voltage)
        if not good.any():
            continue
        # -1 marks an unknown value for both fields
        current = table.column("current_a", 0, 2000)
        if not np.nan_to_num(current).any():
            current = np.full(len(table), np.nan)
        logged = table.column("cell_count", 1, 50)
        logged = logged[np.isfinite(logged)]
        name = f"BAT{instance + 1}_N_CELLS"
        configured = [(parameters.get(name, 0.0), f"from {name}")]
        if logged.size:
            configured.insert(0, (float(np.median(logged)), "from the log"))
        cells, source = resolve_cells(instance, configured, voltage, notes)
        tracks.append(
            BatteryTrack(
                t=table.t[good],
                instance=instance,
                voltage=voltage[good],
                current=current[good],
                consumed_mah=table.column("discharged_mah", 0, 1e6)[good],
                cells=cells,
                cells_source=source,
            )
        )
    return tuple(tracks)


def _motors(topics: Topics) -> MotorTrack | None:
    table = _first(topics, "actuator_motors")
    if table is None:
        return None
    control = _vector(table, "control", 12, 1.0)
    # NaN means stopped; a motor that never gets a value does not exist.
    exists = np.isfinite(control).any(axis=0)
    if exists.sum() < 3:
        return None
    output = np.clip(np.nan_to_num(control[:, exists]), 0.0, 1.0)
    return MotorTrack(
        t=table.t,
        output=output,
        max_output=1.0,
        numbers=tuple(int(i) + 1 for i in np.flatnonzero(exists)),
    )


def _attitude(topics: Topics) -> AttitudeTrack | None:
    table = _first(topics, "vehicle_attitude")
    if table is None:
        return None
    q = _vector(table, "q", 4, 1.01)
    norm = np.linalg.norm(q, axis=1)
    good = np.isfinite(norm) & (np.abs(norm - 1.0) < 0.05)
    if not good.any():
        return None
    w, x, y, z = (q[good] / norm[good, None]).T
    return AttitudeTrack(
        t=table.t[good],
        roll=np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        pitch=np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0)),
        yaw=np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def _compasses(topics: Topics) -> tuple[MagTrack, ...]:
    tracks: list[MagTrack] = []
    for instance, table in topics.get("vehicle_magnetometer", {}).items():
        field = _vector(table, "magnetometer_ga", 3, 20.0)
        good = np.isfinite(field).all(axis=1) & (np.nan_to_num(np.abs(field)).max(axis=1) > 0)
        if good.any():
            tracks.append(MagTrack(t=table.t[good], instance=instance, field=field[good]))
    return tuple(tracks)


def _primary_estimator(topics: Topics) -> int:
    selector = _first(topics, "estimator_selector_status")
    if selector is None:
        return 0
    votes = selector.column("primary_instance", 0, 9)
    votes = votes[np.isfinite(votes)]
    if votes.size == 0:
        return 0
    numbers, counts = np.unique(votes, return_counts=True)
    return int(numbers[int(np.argmax(counts))])


def _estimator_table(topics: Topics, name: str) -> Table | None:
    tables = topics.get(name)
    if not tables:
        return None
    return tables.get(_primary_estimator(topics), tables[min(tables)])


def _gnss_yaw(topics: Topics) -> GnssYawTrack | None:
    table = _estimator_table(topics, "yaw_estimator_status")
    if table is None:
        return None
    yaw = table.column("yaw_composite", -2 * math.pi, 2 * math.pi)
    sigma = np.sqrt(table.column("yaw_variance", 0, 100))
    good = np.isfinite(yaw) & np.isfinite(sigma)
    if table.has("yaw_composite_valid"):
        good &= table.flags("yaw_composite_valid")
    if not good.any():
        return None
    return GnssYawTrack(t=table.t[good], yaw=yaw[good], sigma=sigma[good])


def _gnss(topics: Topics) -> tuple[GnssTrack, ...]:
    tables = topics.get("sensor_gps") or topics.get("vehicle_gps_position") or {}
    tracks: list[GnssTrack] = []
    for instance, table in tables.items():
        fix = np.nan_to_num(table.column("fix_type", 0, 20))
        fix = np.where(fix == FIX_EXTRAPOLATED, 0.0, np.minimum(fix, FixType.FIX_3D))
        fix = np.where(fix < FixType.FIX_2D, float(FixType.NONE), fix)
        if table.has("latitude_deg"):
            latitude = table.column("latitude_deg", -90, 90)
            longitude = table.column("longitude_deg", -180, 180)
            height = table.column("altitude_msl_m", -1000, 50_000)
        else:  # PX4 1.13 and older: 1e-7 degrees and millimetres
            latitude = table.column("lat", -90, 90, 1e-7)
            longitude = table.column("lon", -180, 180, 1e-7)
            height = table.column("alt", -1000, 50_000, 1e-3)
        north, east, altitude = local_position(latitude, longitude, height, fix >= FixType.FIX_3D)
        alarm = np.nan_to_num(table.column("jamming_state", 0, 10)) == JAMMING_CRITICAL
        alarm |= np.nan_to_num(table.column("spoofing_state", 0, 10)) >= SPOOFING_INDICATED
        tracks.append(
            GnssTrack(
                t=table.t,
                instance=instance,
                fix=fix,
                satellites=table.column("satellites_used", 0, 200),
                hdop=table.column("hdop", 0, 100),
                north=north,
                east=east,
                altitude=altitude,
                velocity_north=table.column("vel_n_m_s", -500, 500),
                velocity_east=table.column("vel_e_m_s", -500, 500),
                jamming_indicator=table.column("jamming_indicator", 0, 255),
                receiver_alarm=alarm,
            )
        )
    return tuple(tracks)


def _ekf(topics: Topics) -> EkfTrack | None:
    table = _estimator_table(topics, "estimator_status")
    if table is None:
        return None
    # mag_test_ratio was split up; newer releases log the heading ratio.
    compass = np.fmax(
        table.column("mag_test_ratio", 0, MAX_RATIO),
        table.column("hdg_test_ratio", 0, MAX_RATIO),
    )
    return EkfTrack(
        t=table.t,
        velocity=table.column("vel_test_ratio", 0, MAX_RATIO),
        position=table.column("pos_test_ratio", 0, MAX_RATIO),
        height=table.column("hgt_test_ratio", 0, MAX_RATIO),
        compass=compass,
    )


def _declination(parameters: dict[str, float]) -> float | None:
    """EKF2_MAG_DECL is in degrees; exactly 0 means that it was never saved."""
    value = parameters.get("EKF2_MAG_DECL", 0.0)
    return math.radians(value) if value != 0 and abs(value) <= 180 else None


def _events(
    topics: Topics, status: Table | None, armed: Sequence[Interval], clock: Clock
) -> tuple[Event, ...]:
    events: list[Event] = []
    if status is not None:
        previous = -1
        for t, state in zip(status.t, status.column("nav_state", 0, 63), strict=True):
            if np.isfinite(state) and int(state) != previous:
                previous = int(state)
                label = NAV_STATES.get(previous, f"Mode {previous}")
                events.append(Event(float(t), EventKind.MODE, "mode", label))
        events += _failsafes(topics, status, clock)
        for interval in armed:
            events.append(Event(interval.start, EventKind.ARMING, "arming", "Armed"))
            if interval.end < clock.duration:
                events.append(Event(interval.end, EventKind.ARMING, "arming", "Disarmed", False))
    return tuple(sorted(events, key=lambda e: e.t))


def _failsafes(topics: Topics, status: Table, clock: Clock) -> list[Event]:
    """One event pair per failsafe action, named after the flags that were set at that time.

    Single flags are not failsafes: many are normal, for example no ground station link.
    """
    switches = _on_off(status, status.column("failsafe", 0, 1), 1)
    flags = _first(topics, "failsafe_flags")
    events: list[Event] = []
    for interval in intervals_from_switches(switches, clock.duration):
        causes = _causes(flags, interval) or [("unknown", "Failsafe, cause not in the log", False)]
        for source, label, critical in causes:
            events.append(
                Event(interval.start, EventKind.FAILSAFE, source, label, critical=critical)
            )
            if interval.end < clock.duration:
                events.append(
                    Event(interval.end, EventKind.FAILSAFE, source, label, False, critical)
                )
    return events


def _causes(flags: Table | None, interval: Interval) -> list[tuple[str, str, bool]]:
    """Flags that switched on shortly before or at the start of the failsafe."""
    if flags is None:
        return []
    near = (flags.t >= interval.start - 2.0) & (flags.t <= interval.start + 1.0)
    before = flags.t < interval.start - 2.0
    found: list[tuple[str, str, bool]] = []
    for name, cause in FAILSAFE_CAUSES.items():
        values = flags.flags(name)
        if values[near].any() and not (before.any() and values[before][-1]):
            found.append(cause)
    warning = flags.column("battery_warning", BATTERY_WARNING_CRITICAL, BATTERY_WARNING_FAILED)
    if np.isfinite(warning[near]).any():
        found.append(("battery", "Critical battery level", True))
    return found
