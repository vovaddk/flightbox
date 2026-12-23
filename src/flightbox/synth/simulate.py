"""A simple model of a quadcopter flight.

This is not a flight simulator. It produces signals with plausible levels, noise and
couplings, so that the rules can be tested against faults of known size. Results measured on
it say how the rules behave on this model, not on real aircraft.

The flight: motors off, armed, takeoff, a square with a hover at each corner, landing. The
local origin is placed at 0 N 0 E in the open ocean, so no real place is involved.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from flightbox.model import BoolArray, FloatArray
from flightbox.synth.faults import FAULTS, Benign, Fault

RATE_HZ = 10.0
ARM_AT, TAKEOFF_AT = 8.0, 12.0
GROUND_AFTER = 6.0
GRAVITY = 9.81
EARTH_FIELD_GAUSS = (0.21, 0.0, 0.43)
"""North, east (before declination), down. Typical for middle latitudes."""


@dataclass(frozen=True, slots=True)
class Scenario:
    seed: int
    duration: float = 240.0
    faults: dict[Fault, float] = field(default_factory=dict[Fault, float])
    """Injected faults and their size, in the unit given in FAULTS."""
    benign: frozenset[Benign] = frozenset()
    cells: int = 6
    capacity_mah: float = 10_000.0
    cell_resistance_mohm: float = 4.0
    hover_current: float = 24.0
    declination_deg: float = 6.0


@dataclass(slots=True)
class Flight:
    """All signals on one 10 Hz time axis, in the units of ``flightbox.model``."""

    scenario: Scenario
    t: FloatArray
    armed: BoolArray
    airborne: BoolArray
    vibration: FloatArray
    """(n, 3) in ArduPilot VIBE terms."""
    clips: FloatArray
    voltage: FloatArray
    current: FloatArray
    consumed_mah: FloatArray
    motors: FloatArray
    """(n, 4) share of full output."""
    roll: FloatArray
    pitch: FloatArray
    yaw: FloatArray
    mag: FloatArray
    gsf_yaw: FloatArray
    gsf_sigma: FloatArray
    north: FloatArray
    east: FloatArray
    altitude: FloatArray
    velocity_north: FloatArray
    velocity_east: FloatArray
    fix: FloatArray
    satellites: FloatArray
    hdop: FloatArray
    jamming: FloatArray
    ekf: FloatArray
    """(n, 4) test ratios: velocity, position, height, compass."""
    radio_failsafe: BoolArray


def simulate(scenario: Scenario) -> Flight:
    rng = np.random.default_rng(scenario.seed)
    n = int(scenario.duration * RATE_HZ)
    t = np.arange(n) / RATE_HZ
    land_at = scenario.duration - GROUND_AFTER
    armed = (t >= ARM_AT) & (t < land_at + 2.0)
    airborne = (t >= TAKEOFF_AT) & (t < land_at)
    wind = 2.2 if Benign.WIND in scenario.benign else 1.0

    altitude, climb = _vertical_profile(t, land_at)
    north, east, yaw = _square(t, land_at, rng)
    v_north, v_east = np.gradient(north, t), np.gradient(east, t)
    a_north, a_east = np.gradient(v_north, t), np.gradient(v_east, t)
    drag = 0.25  # m/s^2 of extra tilt per m/s
    push_north = a_north + drag * v_north + airborne * _smooth_noise(rng, n, 0.25 * wind, 1.5)
    push_east = a_east + drag * v_east + airborne * _smooth_noise(rng, n, 0.25 * wind, 1.5)
    forward = push_north * np.cos(yaw) + push_east * np.sin(yaw)
    right = -push_north * np.sin(yaw) + push_east * np.cos(yaw)
    pitch = -np.arctan2(forward, GRAVITY)
    roll = np.arctan2(right, GRAVITY)

    thrust = (1.0 + np.gradient(climb, t) / GRAVITY) / (np.cos(roll) * np.cos(pitch))
    thrust += 0.03 * climb + _smooth_noise(rng, n, 0.02 * wind, 0.5)
    motors = _motors(scenario, rng, t, thrust, armed, airborne)
    effort = np.where(airborne, np.clip(thrust, 0.2, 2.0), np.where(armed, 0.12, 0.0))
    current = 0.4 + scenario.hover_current * effort**1.5 + rng.normal(0, 0.3, n)
    voltage, consumed = _battery(scenario, rng, current)
    vibration, clips = _vibration(scenario, rng, t, motors, airborne, land_at)
    mag = _compass(scenario, rng, (roll, pitch, yaw), effort)
    gsf_yaw, gsf_sigma = _gsf(rng, t, yaw, airborne)
    gnss = _gnss(scenario, rng, t, north, east)
    ekf = _ekf(scenario, rng, t, airborne, vibration, gnss)

    flight = Flight(
        scenario=scenario,
        t=t,
        armed=armed,
        airborne=airborne,
        vibration=vibration,
        clips=clips,
        voltage=voltage,
        current=np.maximum(current, 0.0),
        consumed_mah=consumed,
        motors=motors,
        roll=roll,
        pitch=pitch,
        yaw=yaw,
        mag=mag,
        gsf_yaw=gsf_yaw,
        gsf_sigma=gsf_sigma,
        north=gnss.north,
        east=gnss.east,
        altitude=altitude + _smooth_noise(rng, n, 0.4, 5.0),
        velocity_north=v_north + rng.normal(0, 0.08, n),
        velocity_east=v_east + rng.normal(0, 0.08, n),
        fix=gnss.fix,
        satellites=gnss.satellites,
        hdop=gnss.hdop,
        jamming=gnss.jamming,
        ekf=ekf,
        radio_failsafe=_radio(scenario, rng, t, land_at),
    )
    if Fault.POWER_LOSS in scenario.faults:
        end = TAKEOFF_AT + scenario.faults[Fault.POWER_LOSS] * (land_at - TAKEOFF_AT)
        _cut(flight, int(end * RATE_HZ))
    return flight


def _cut(flight: Flight, n: int) -> None:
    for name in flight.__dataclass_fields__:
        value = getattr(flight, name)
        if isinstance(value, np.ndarray):
            setattr(flight, name, value[:n])


def _smooth_noise(rng: np.random.Generator, n: int, sigma: float, seconds: float) -> FloatArray:
    """Gaussian noise with a correlation time, scaled back to ``sigma``."""
    width = max(int(seconds * RATE_HZ), 1)
    raw = rng.normal(0, 1, n + width - 1)
    return np.convolve(raw, np.ones(width), mode="valid") * sigma / np.sqrt(width)


def _window(rng: np.random.Generator, t: FloatArray, land_at: float, length: float) -> BoolArray:
    """A random period in the main part of the flight."""
    start = rng.uniform(TAKEOFF_AT + 25, max(land_at - 25 - length, TAKEOFF_AT + 26))
    return (t >= start) & (t < start + length)


def _vertical_profile(t: FloatArray, land_at: float) -> tuple[FloatArray, FloatArray]:
    top = 30.0
    points_t = [0, TAKEOFF_AT, TAKEOFF_AT + 12, land_at - 25, land_at, land_at + 100]
    altitude = np.interp(t, points_t, [0, 0, top, top, 0, 0])
    kernel = np.ones(15) / 15
    altitude = np.convolve(np.pad(altitude, 7, mode="edge"), kernel, mode="valid")
    return altitude, np.gradient(altitude, t)


def _square(
    t: FloatArray, land_at: float, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Fly legs of a square at 7 m/s, hover 12 s at each corner, nose along the leg."""
    speed, side, pause = 7.0, 70.0, 12.0
    first_heading = rng.uniform(0, 2 * np.pi)
    leg = side / speed
    v_north, v_east = np.zeros(t.size), np.zeros(t.size)
    yaw = np.full(t.size, first_heading)
    begin, heading = TAKEOFF_AT + 15.0, first_heading
    while begin + leg + pause < land_at - 26:
        moving = (t >= begin) & (t < begin + leg)
        v_north[moving], v_east[moving] = speed * np.cos(heading), speed * np.sin(heading)
        heading += np.pi / 2
        turning = np.clip((t - (begin + leg + 4)) / 3.0, 0, 1)  # turn within the hover
        yaw = yaw + turning * np.pi / 2
        begin += leg + pause
    kernel = np.ones(21) / 21
    v_north = np.convolve(v_north, kernel, mode="same")
    v_east = np.convolve(v_east, kernel, mode="same")
    return np.cumsum(v_north) / RATE_HZ, np.cumsum(v_east) / RATE_HZ, yaw


def _motors(
    scenario: Scenario,
    rng: np.random.Generator,
    t: FloatArray,
    thrust: FloatArray,
    armed: BoolArray,
    airborne: BoolArray,
) -> FloatArray:
    hover = 0.42
    base = hover * np.clip(thrust, 0, 3)[:, None] * np.ones((1, 4))
    spread = 0.09 if Benign.UNEVEN_LOAD in scenario.benign else 0.02
    base = base * (1 + rng.normal(0, 0.012, 4) + spread * np.array([1, -1, -1, 1]) * rng.random())
    base += np.stack([_smooth_noise(rng, t.size, 0.012, 0.3) for _ in range(4)], axis=1)
    if Fault.WEAK_MOTOR in scenario.faults:
        base[:, rng.integers(4)] *= 1 + scenario.faults[Fault.WEAK_MOTOR]
    land_at = scenario.duration - GROUND_AFTER
    if Fault.THRUST_LIMIT in scenario.faults:
        base *= 1.35
        base[_window(rng, t, land_at, scenario.faults[Fault.THRUST_LIMIT])] = 1.0
    if Benign.BRIEF_FULL_THROTTLE in scenario.benign:
        base[_window(rng, t, land_at, 0.6)] = 1.0
    idle = np.where(armed, 0.10, 0.0)[:, None]
    return np.clip(np.where(airborne[:, None], base, idle), 0.0, 1.0)


def _battery(
    scenario: Scenario, rng: np.random.Generator, current: FloatArray
) -> tuple[FloatArray, FloatArray]:
    mohm = scenario.faults.get(Fault.AGED_BATTERY, scenario.cell_resistance_mohm)
    if Benign.COLD_BATTERY in scenario.benign:
        mohm += 3.0
    consumed = np.cumsum(np.maximum(current, 0)) / RATE_HZ / 3.6  # A*s to mAh
    capacity = scenario.capacity_mah
    start = 0.02
    if Fault.OVERDISCHARGE in scenario.faults:
        start = scenario.faults[Fault.OVERDISCHARGE] - float(consumed[-1]) / capacity
    depth = np.clip(start + consumed / capacity, 0.0, 1.02)
    # Open circuit voltage of a LiPo cell over depth of discharge, with the knee near empty.
    ocv = np.interp(
        depth,
        [0.0, 0.1, 0.3, 0.5, 0.7, 0.85, 0.93, 0.97, 1.0, 1.02],
        [4.18, 4.05, 3.92, 3.82, 3.75, 3.68, 3.60, 3.48, 3.25, 3.05],
    )
    # Polarisation adds half as much again, but settles over 8 s. The rule does not measure it.
    slow = np.zeros(current.size)
    for i in range(1, current.size):
        slow[i] = slow[i - 1] + (current[i] - slow[i - 1]) / (RATE_HZ * 8.0)
    drop = (current + slow * 0.5) * mohm / 1000
    voltage = scenario.cells * (ocv - drop) + rng.normal(0, 0.02, current.size)
    return voltage, consumed


def _vibration(
    scenario: Scenario,
    rng: np.random.Generator,
    t: FloatArray,
    motors: FloatArray,
    airborne: BoolArray,
    land_at: float,
) -> tuple[FloatArray, FloatArray]:
    speed = np.sqrt(motors.mean(axis=1) / 0.42)
    normal = rng.uniform(5, 10) * np.array([1.0, rng.uniform(0.8, 1.1), rng.uniform(0.9, 1.3)])
    if Benign.WIND in scenario.benign:
        normal = normal * 1.5
    gain = scenario.faults.get(Fault.PROP_DAMAGE, 1.0)
    wobble = 1 + np.stack([_smooth_noise(rng, t.size, 0.15, 1.0) for _ in range(3)], axis=1)
    level = normal * gain * (speed**2)[:, None] * np.maximum(wobble, 0.1)
    level = np.where(airborne[:, None], level, 0.3)

    per_minute = scenario.faults.get(Fault.LOOSE_MOUNT, 0.0)
    rate = np.where(airborne, per_minute / 60 / RATE_HZ, 0.0)
    rate = rate * (1 + np.sin(t / 7)) * (speed**2)
    peak = level.max(axis=1)
    rate = rate + np.where(airborne & (peak > 60), (peak - 60) * 0.01, 0.0)
    events = rng.poisson(rate).astype(np.float64)
    if Benign.HARD_LANDING in scenario.benign:
        touchdown = (t >= land_at - 0.3) & (t < land_at + 0.5)
        level = level + np.where(touchdown, 45.0, 0.0)[:, None]
        events = events + np.where(touchdown, 18.0, 0.0)
    return np.minimum(level, 160.0), np.cumsum(events)


def body_field(
    roll: FloatArray, pitch: FloatArray, yaw: FloatArray, field_ned: tuple[float, float, float]
) -> FloatArray:
    """Rotate a constant north-east-down vector into the body frame."""
    n, e, d = field_ned
    x1, y1 = n * np.cos(yaw) + e * np.sin(yaw), -n * np.sin(yaw) + e * np.cos(yaw)
    x2, z2 = x1 * np.cos(pitch) - d * np.sin(pitch), x1 * np.sin(pitch) + d * np.cos(pitch)
    y3, z3 = y1 * np.cos(roll) + z2 * np.sin(roll), -y1 * np.sin(roll) + z2 * np.cos(roll)
    return np.stack([x2, y3, z3], axis=1)


def _compass(
    scenario: Scenario,
    rng: np.random.Generator,
    angles: tuple[FloatArray, FloatArray, FloatArray],
    effort: FloatArray,
) -> FloatArray:
    horizontal, _, down = EARTH_FIELD_GAUSS
    declination = np.radians(scenario.declination_deg)
    ned = (horizontal * np.cos(declination), horizontal * np.sin(declination), down)
    field = body_field(*angles, ned)
    error = scenario.faults.get(Fault.COMPASS_MOVED, 0.0) * rng.choice([-1, 1])
    if Benign.SLIGHT_COMPASS_ERROR in scenario.benign:
        error += 8.0
    turn = np.radians(error)
    x, y = field[:, 0].copy(), field[:, 1].copy()
    field[:, 0] = x * np.cos(turn) - y * np.sin(turn)
    field[:, 1] = x * np.sin(turn) + y * np.cos(turn)

    share = scenario.faults.get(Fault.COMPASS_POWER_WIRE, 0.03)
    direction = rng.normal(0, 1, 3) + np.array([0, 0, 2.5])
    direction /= np.linalg.norm(direction)
    strength = float(np.linalg.norm(EARTH_FIELD_GAUSS))
    field += share * strength * effort[:, None] ** 1.5 * direction
    return field + rng.normal(0, 0.004, field.shape)


def _gsf(
    rng: np.random.Generator, t: FloatArray, yaw: FloatArray, airborne: BoolArray
) -> tuple[FloatArray, FloatArray]:
    since = np.where(airborne, t - (TAKEOFF_AT + 15.0), 0.0)  # accurate once it has accelerated
    sigma = np.radians(4 + 80 * np.exp(-np.maximum(since, 0) / 4))
    error = _smooth_noise(rng, t.size, 1.0, 6.0) * sigma
    return (yaw + error + np.pi) % (2 * np.pi) - np.pi, sigma


@dataclass(slots=True)
class _Gnss:
    north: FloatArray
    east: FloatArray
    fix: FloatArray
    satellites: FloatArray
    hdop: FloatArray
    jamming: FloatArray
    jump: FloatArray


def _gnss(
    scenario: Scenario,
    rng: np.random.Generator,
    t: FloatArray,
    north: FloatArray,
    east: FloatArray,
) -> _Gnss:
    n = t.size
    land_at = scenario.duration - GROUND_AFTER
    usual = 13.0 if Benign.FEW_SATELLITES in scenario.benign else float(rng.integers(17, 24))
    satellites = np.round(usual + _smooth_noise(rng, n, 1.0, 8.0))
    geometry = np.ones(n)
    if Fault.GNSS_MASKING in scenario.faults:
        masked = _window(rng, t, land_at, rng.uniform(12, 40))
        lost = np.round(scenario.faults[Fault.GNSS_MASKING])
        satellites = satellites - masked * lost
        # An obstacle takes away one side of the sky, which hurts more than the count alone.
        geometry += masked * lost / usual
    jamming = np.clip(18 + _smooth_noise(rng, n, 5, 3.0), 0, 255)
    if Fault.GNSS_JAMMING in scenario.faults:
        size = scenario.faults[Fault.GNSS_JAMMING]
        hit = _window(rng, t, land_at, rng.uniform(8, 30))
        jamming = np.where(hit, np.clip(size + _smooth_noise(rng, n, 6, 2.0), 0, 255), jamming)
        satellites = satellites - hit * np.round(max(size - 80, 0) / 9)
    satellites = np.maximum(satellites, 0)
    hdop = np.clip(
        geometry * 11.0 / np.maximum(satellites, 1) + _smooth_noise(rng, n, 0.04, 4.0), 0.5, 50
    )
    fix = np.where(satellites >= 5, 3.0, np.where(satellites >= 4, 2.0, 0.0))

    jump = np.zeros(n)
    if Fault.GNSS_JUMP in scenario.faults:
        jump[_window(rng, t, land_at, rng.uniform(4, 15))] = scenario.faults[Fault.GNSS_JUMP]
    angle = rng.uniform(0, 2 * np.pi)
    scatter = 0.15 * hdop
    return _Gnss(
        north=north + jump * np.cos(angle) + scatter * _smooth_noise(rng, n, 1.0, 5.0),
        east=east + jump * np.sin(angle) + scatter * _smooth_noise(rng, n, 1.0, 5.0),
        fix=fix,
        satellites=satellites,
        hdop=hdop,
        jamming=jamming,
        jump=jump,
    )


def _ekf(
    scenario: Scenario,
    rng: np.random.Generator,
    t: FloatArray,
    airborne: BoolArray,
    vibration: FloatArray,
    gnss: _Gnss,
) -> FloatArray:
    n = t.size
    ratios = np.stack(
        [np.abs(_smooth_noise(rng, n, s, 1.0)) + 0.03 for s in (0.09, 0.08, 0.10, 0.10)], axis=1
    )
    shake = np.maximum(vibration.max(axis=1) - 45, 0) / 60
    ratios[:, 0] += shake
    ratios[:, 2] += shake
    ratios[:, 0] += np.where(gnss.jump > 0, gnss.jump / 60, 0)
    ratios[:, 1] += np.where(gnss.jump > 0, gnss.jump / 25, 0)
    ratios[:, 3] += scenario.faults.get(Fault.COMPASS_MOVED, 0.0) / 60 * airborne
    ratios[:, 3] += scenario.faults.get(Fault.COMPASS_POWER_WIRE, 0.0) * 0.8 * airborne
    if Fault.EKF_DIVERGENCE in scenario.faults:
        land_at = scenario.duration - GROUND_AFTER
        hit = _window(rng, t, land_at, rng.uniform(5, 20))
        middle = float(t[hit].mean())
        shape = np.exp(-(((t - middle) / 4.0) ** 2))
        ratios[:, :2] += scenario.faults[Fault.EKF_DIVERGENCE] * shape[:, None]
    return np.clip(ratios, 0, 50)


def _radio(
    scenario: Scenario, rng: np.random.Generator, t: FloatArray, land_at: float
) -> BoolArray:
    active = np.zeros(t.size, dtype=np.bool_)
    if Fault.RADIO_LOSS in scenario.faults:
        active |= _window(rng, t, land_at, scenario.faults[Fault.RADIO_LOSS])
    if Benign.BENCH_FAILSAFE in scenario.benign:
        active |= (t >= 2.0) & (t < 5.0)
    return active


def random_fault_size(fault: Fault, rng: np.random.Generator) -> float:
    info = FAULTS[fault]
    return float(rng.uniform(info.low, info.high))
