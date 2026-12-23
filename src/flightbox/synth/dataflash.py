"""Write a flight as an ArduPilot DataFlash log.

The writer does not use pymavlink, so reading the file back is a real test of the reader.
Names, formats and unit codes follow ArduPilot's ``LogStructure.h``.
"""

from __future__ import annotations

import struct

import numpy as np

from flightbox.model import FloatArray
from flightbox.synth.simulate import RATE_HZ, Flight

GPS_WEEK = 2400
BOOT_US = 5_000_000
STRUCT_CODES = {
    "b": "b", "B": "B", "h": "h", "H": "H", "i": "i", "I": "I", "f": "f", "d": "d", "Q": "Q",
    "n": "4s", "N": "16s", "Z": "64s", "c": "h", "C": "H", "e": "i", "E": "I", "L": "i", "M": "B",
}  # fmt: skip
SCALES = {"c": 100.0, "C": 100.0, "e": 100.0, "E": 100.0, "L": 1e7}
UNITS = {"s": "s", "d": "deg", "h": "degheading", "v": "V", "A": "A", "a": "Ah", "G": "Gauss",
         "o": "m/s/s", "n": "m/s", "m": "m", "D": "deglatitude", "U": "deglongitude",
         "w": "Ohm", "Y": "us", "%": "%", "O": "degC", "X": "W.h"}  # fmt: skip
MULTIPLIERS = {"-": 0.0, "0": 1.0, "B": 1e-2, "C": 1e-3, "F": 1e-6, "G": 1e-7}

# name -> (type id, format, columns, unit codes, multiplier codes)
MESSAGES: dict[str, tuple[int, str, str, str, str]] = {
    "UNIT": (176, "QbZ", "TimeUS,Id,Label", "s--", "F--"),
    "FMTU": (177, "QBNN", "TimeUS,FmtType,UnitIds,MultIds", "s---", "F---"),
    "MULT": (178, "Qbd", "TimeUS,Id,Mult", "s--", "F--"),
    "PARM": (64, "QNff", "TimeUS,Name,Value,Default", "s---", "F---"),
    "MSG": (91, "QZ", "TimeUS,Message", "s-", "F-"),
    "MODE": (92, "QMBB", "TimeUS,Mode,ModeNum,Rsn", "s---", "F---"),
    "EV": (93, "QB", "TimeUS,Id", "s-", "F-"),
    "ARM": (94, "QBIBB", "TimeUS,ArmState,ArmChecks,Forced,Method", "s----", "F----"),
    "ERR": (95, "QBB", "TimeUS,Subsys,ECode", "s--", "F--"),
    "ATT": (100, "QccC", "TimeUS,Roll,Pitch,Yaw", "sddh", "FBBB"),
    "VIBE": (101, "QBfffI", "TimeUS,IMU,VibeX,VibeY,VibeZ,Clip", "s#ooo-", "F-000-"),
    "BAT": (102, "QBfffffcf", "TimeUS,Inst,Volt,VoltR,Curr,CurrTot,EnrgTot,Temp,Res",
            "s#vvAaXOw", "F-000C0?0"),
    "RCOU": (103, "QHHHH", "TimeUS,C1,C2,C3,C4", "sYYYY", "F----"),
    "MAG": (104, "QBhhh", "TimeUS,I,MagX,MagY,MagZ", "s#GGG", "F-CCC"),
    "GPS": (105, "QBBIHBcLLeff", "TimeUS,I,Status,GMS,GWk,NSats,HDop,Lat,Lng,Alt,Spd,GCrs",
            "s#-s---DUmnh", "F--C---GGB00"),
    "UBX1": (106, "QBHBBH", "TimeUS,Instance,noisePerMS,jamInd,aPower,agcCnt", "s#----", "F-----"),
    "XKF4": (107, "QBcccccb", "TimeUS,C,SV,SP,SH,SM,SVT,PI", "s#------", "F-------"),
    "XKY0": (108, "QBff", "TimeUS,C,YC,YCS", "s#hd", "F-00"),
}  # fmt: skip

PARAMETERS = {
    "SERVO1_FUNCTION": 33.0, "SERVO2_FUNCTION": 34.0,
    "SERVO3_FUNCTION": 35.0, "SERVO4_FUNCTION": 36.0,
    "MOT_PWM_MIN": 1000.0, "MOT_PWM_MAX": 2000.0, "MOT_SPIN_MAX": 0.95,
}  # fmt: skip


def _encode(name: str, *values: float | bytes) -> bytes:
    kind, fmt, *_ = MESSAGES[name]
    packed: list[float | int | bytes] = []
    for code, value in zip(fmt, values, strict=True):
        if isinstance(value, bytes) or code in "fd":
            packed.append(value)
        else:
            packed.append(round(value * SCALES.get(code, 1.0)))
    layout = "<" + "".join(STRUCT_CODES[c] for c in fmt)
    return bytes((0xA3, 0x95, kind)) + struct.pack(layout, *packed)


def _definitions() -> bytes:
    out = bytearray()
    layout = struct.Struct("<BB4s16s64s")
    head = bytes((0xA3, 0x95, 0x80))
    out += head + layout.pack(0x80, 89, b"FMT", b"BBnNZ", b"Type,Length,Name,Format,Columns")
    for name, (kind, fmt, columns, _, _) in MESSAGES.items():
        size = 3 + struct.calcsize("<" + "".join(STRUCT_CODES[c] for c in fmt))
        out += head + layout.pack(kind, size, name.encode(), fmt.encode(), columns.encode())
    for code, label in UNITS.items():
        out += _encode("UNIT", BOOT_US, ord(code), label.encode())
    for code, factor in MULTIPLIERS.items():
        out += _encode("MULT", BOOT_US, ord(code), factor)
    for kind, _, _, units, multipliers in MESSAGES.values():
        out += _encode("FMTU", BOOT_US, kind, units.encode(), multipliers.encode())
    return bytes(out)


def _degrees(angle: FloatArray) -> FloatArray:
    return np.degrees(angle) % 360.0


def write_dataflash(flight: Flight) -> bytes:
    s = flight.scenario
    out = bytearray(_definitions())
    parameters = PARAMETERS | {"COMPASS_DEC": float(np.radians(s.declination_deg))}
    for name, value in parameters.items():
        out += _encode("PARM", BOOT_US, name.encode(), value, value)
    out += _encode("MSG", BOOT_US, b"ArduCopter V4.5.7 (flightbox synthetic)")
    out += _encode("MODE", BOOT_US, 5, 5, 1)

    stamps = BOOT_US + np.round(flight.t * 1e6)
    speed = np.hypot(flight.velocity_north, flight.velocity_east)
    course = _degrees(np.arctan2(flight.velocity_east, flight.velocity_north))
    # 0 N 0 E: one degree is 111195 m in both directions
    latitude, longitude = flight.north / 111_194.93, flight.east / 111_194.93
    yaw, gsf_yaw = _degrees(flight.yaw), _degrees(flight.gsf_yaw)
    pwm = 1000 + 1000 * np.minimum(flight.motors, PARAMETERS["MOT_SPIN_MAX"])
    was_armed = was_airborne = failsafe = False
    for i, stamp in enumerate(stamps):
        us = int(stamp)
        if flight.armed[i] != was_armed:
            was_armed = bool(flight.armed[i])
            out += _encode("ARM", us, was_armed, 0, 0, 0)
            out += _encode("EV", us, 10 if was_armed else 11)
        if flight.airborne[i] != was_airborne:
            was_airborne = bool(flight.airborne[i])
            out += _encode("EV", us, 28 if was_airborne else 18)
        if flight.radio_failsafe[i] != failsafe:
            failsafe = bool(flight.radio_failsafe[i])
            out += _encode("ERR", us, 5, failsafe)
            if was_airborne:
                out += _encode("MODE", us, 6 if failsafe else 5, 6 if failsafe else 5, 4)
        out += _encode("ATT", us, *np.degrees((flight.roll[i], flight.pitch[i])), yaw[i])
        out += _encode("VIBE", us, 0, *flight.vibration[i], flight.clips[i])
        out += _encode("RCOU", us, *pwm[i])
        out += _encode("MAG", us, 0, *(flight.mag[i] * 1000))  # milligauss
        out += _encode(
            "BAT", us, 0, flight.voltage[i], flight.voltage[i], flight.current[i],
            flight.consumed_mah[i], 0, 25, 0,
        )  # fmt: skip
        out += _encode("XKF4", us, 0, *flight.ekf[i], 0, 0)
        out += _encode("XKY0", us, 0, gsf_yaw[i], np.degrees(flight.gsf_sigma[i]))
        if i % 2 == 0:
            millis = 200_000_000 + int(i * 1000 / RATE_HZ)
            out += _encode(
                "GPS", us, 0, flight.fix[i] if flight.fix[i] else 1, millis, GPS_WEEK,
                flight.satellites[i], flight.hdop[i], latitude[i], longitude[i],
                flight.altitude[i], speed[i], course[i],
            )  # fmt: skip
        if i % 10 == 0:
            out += _encode("UBX1", us, 0, 90, flight.jamming[i], 2, 5000)
    return bytes(out)
