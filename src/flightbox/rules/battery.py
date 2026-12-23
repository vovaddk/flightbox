"""Cell voltage under load and estimated internal resistance.

The resistance is the slope between quick changes of voltage and of current. Subtracting a
10 s moving mean from both removes the slow fall of the open circuit voltage as well as
polarisation, which settles over many seconds. What is left is the ohmic resistance of the
cells, plugs and wires. That is close to what a charger measures, and it does not depend on
how empty the pack is, so flights can be compared.
"""

from __future__ import annotations

import numpy as np

from flightbox.model import BatteryTrack, BoolArray, FlightLog, FloatArray
from flightbox.rules.base import Evidence, Finding, RuleResult, Severity
from flightbox.rules.signals import coverage, moving_mean, sustained, too_little, within
from flightbox.thresholds import BatteryLimits, Thresholds

MIN_FIT_SAMPLES = 60
DETREND_SECONDS = 10.0


def check_battery(log: FlightLog, thresholds: Thresholds) -> RuleResult:
    result = RuleResult()
    if not log.batteries:
        reason = "no battery messages in the log"
        result.skipped = {"battery.low_voltage": reason, "battery.resistance": reason}
        return result
    for track in log.batteries:
        # With several packs the fleet metrics describe the first one.
        prefix = "" if track is log.batteries[0] else f"battery{track.instance}_"
        if track.cells is None:
            reason = "the number of cells is unknown, give it with --cells"
            result.skipped["battery.low_voltage"] = reason
            result.skipped["battery.resistance"] = reason
            continue
        flying = within(track.t, log.airborne)
        _low_voltage(log, track, track.cells, flying, thresholds.battery, result, prefix)
        _resistance(log, track, track.cells, flying, thresholds.battery, result, prefix)
    return result


def _cells_evidence(track: BatteryTrack, cells: int) -> Evidence:
    return Evidence(f"Cells in series ({track.cells_source})", float(cells), "count")


def _low_voltage(
    log: FlightLog,
    track: BatteryTrack,
    cells: int,
    flying: BoolArray,
    limits: BatteryLimits,
    result: RuleResult,
    prefix: str,
) -> None:
    if not flying.any():
        result.skipped["battery.low_voltage"] = "no battery samples in flight"
        return
    share = coverage(track.t, np.isfinite(track.voltage), log.airborne)
    if (reason := too_little(share, "battery samples")) is not None:
        result.skipped["battery.low_voltage"] = reason
    per_cell = track.voltage / cells
    lowest = float(per_cell[flying].min())
    result.metrics[f"{prefix}min_cell_voltage"] = lowest

    hold = limits.sustain.value
    low = sustained(track.t, flying & (per_cell < limits.cell_voltage_warning.value), hold)
    if not low:
        return
    very_low = sustained(track.t, flying & (per_cell < limits.cell_voltage_critical.value), hold)
    limit = limits.cell_voltage_critical if very_low else limits.cell_voltage_warning
    result.findings.append(
        Finding(
            check="battery.low_voltage",
            severity=Severity.CRITICAL if very_low else Severity.WARNING,
            title="Battery voltage too low under load",
            summary=(
                f"Battery {track.instance} fell to {lowest:.2f} V per cell in flight, "
                f"below {limit.value:g} V for at least {hold:g} s."
            ),
            intervals=low,
            evidence=(
                Evidence("Lowest cell voltage (pack average)", lowest, "V", limit),
                _cells_evidence(track, cells),
            ),
            advice=(
                "Measure each cell at rest and compare them. Land earlier or fly a fresher pack; "
                "retire a pack that reaches this voltage well before its rated capacity."
            ),
        )
    )


def _resistance(
    log: FlightLog,
    track: BatteryTrack,
    cells: int,
    flying: BoolArray,
    limits: BatteryLimits,
    result: RuleResult,
    prefix: str,
) -> None:
    use = flying & np.isfinite(track.current)
    if use.sum() < MIN_FIT_SAMPLES:
        result.skipped["battery.resistance"] = "no current measurements in flight"
        return
    t, voltage, current = track.t[use], track.voltage[use], track.current[use]
    low, high = np.percentile(current - moving_mean(t, current, DETREND_SECONDS), [5, 95])
    if high - low < limits.min_current_spread.value:
        result.skipped["battery.resistance"] = "the load was too steady to measure resistance"
        return

    ohms = fit_resistance(t, voltage, current)
    if ohms is None or ohms <= 0:
        result.skipped["battery.resistance"] = "voltage does not follow the load"
        return
    milliohms = ohms * 1000 / cells
    result.metrics[f"{prefix}cell_resistance"] = milliohms
    if milliohms <= limits.resistance_warning.value:
        return
    critical = milliohms > limits.resistance_critical.value
    limit = limits.resistance_critical if critical else limits.resistance_warning
    strong = float(np.percentile(current, 95))
    sag = strong * ohms
    result.findings.append(
        Finding(
            check="battery.resistance",
            severity=Severity.CRITICAL if critical else Severity.WARNING,
            title="High battery resistance",
            summary=(
                f"Battery {track.instance} has about {milliohms:.0f} mΩ per cell. "
                f"At {strong:.0f} A it loses {sag:.1f} V."
            ),
            intervals=log.airborne,
            evidence=(
                Evidence("Resistance per cell", milliohms, "mOhm/cell", limit),
                Evidence("Voltage sag at 95th percentile current", sag, "V"),
                _cells_evidence(track, cells),
            ),
            advice=(
                "Check plugs and solder joints for heat marks, then measure the pack with a "
                "charger that reports cell resistance. Cold packs also read high."
            ),
        )
    )


def fit_resistance(t: FloatArray, voltage: FloatArray, current: FloatArray) -> float | None:
    """Ohmic resistance of pack and wiring in ohms, or None without any change of load."""
    quick_voltage = voltage - moving_mean(t, voltage, DETREND_SECONDS)
    quick_current = current - moving_mean(t, current, DETREND_SECONDS)
    power = float(quick_current @ quick_current)
    if power == 0:
        return None
    return -float(quick_voltage @ quick_current) / power
