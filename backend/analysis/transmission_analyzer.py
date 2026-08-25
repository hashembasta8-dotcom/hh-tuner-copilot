"""
ZF8 Transmission Analyzer — Comprehensive 8HP70/75 shift analysis.

Analyzes:
- Shift detection and timing
- Shift quality (duration, overshoot, torque management)
- Converter slip detection
- Gear ratio verification and slip detection
- Optimal shift RPM calculation
- SRV (Speed Read Valve) transition analysis
"""

import numpy as np
import pandas as pd
from typing import Optional, List, Tuple, Dict
from dataclasses import dataclass, field


# ZF 8HP70/75 gear ratios
ZF8_RATIOS = {
    1: 4.714,
    2: 3.143,
    3: 2.106,
    4: 1.667,
    5: 1.285,
    6: 1.000,
    7: 0.839,
    8: 0.667,
}

# Reverse
ZF8_RATIOS[-1] = 3.317


@dataclass
class ShiftEvent:
    """A detected gear shift event."""
    shift_id: int
    from_gear: int
    to_gear: int
    time: float              # seconds when shift initiated
    duration_ms: float       # shift duration in milliseconds
    rpm_before: float        # RPM before shift
    rpm_after: float         # RPM after shift (settled)
    rpm_peak: float          # peak RPM during shift (overshoot)
    rpm_target: float        # theoretical post-shift RPM
    overshoot_rpm: float     # RPM overshoot
    input_rpm_before: float = 0
    input_rpm_after: float = 0
    output_rpm: float = 0
    torque_reduction: Optional[float] = None
    throttle_closure: Optional[float] = None
    spark_reduction: Optional[float] = None
    converter_slip: float = 0
    is_wot: bool = False

    @property
    def ratio_error_pct(self) -> float:
        if self.rpm_after > 0 and self.rpm_target > 0:
            return abs(self.rpm_after - self.rpm_target) / self.rpm_target * 100
        return 0

    def summary_text(self) -> str:
        wot_tag = " [WOT]" if self.is_wot else ""
        lines = [
            f"Shift #{self.shift_id}: {self.from_gear} -> {self.to_gear}{wot_tag}",
            f"  Time:       {self.duration_ms:.0f} ms",
            f"  RPM:        {self.rpm_before:.0f} -> {self.rpm_after:.0f}"
            f" (peak {self.rpm_peak:.0f}, target {self.rpm_target:.0f})",
            f"  Overshoot:  {self.overshoot_rpm:+.0f} rpm",
            f"  Slip:       {self.converter_slip:.0f} rpm",
        ]
        return "\n".join(lines)


@dataclass
class TransmissionSlip:
    """A detected transmission slip event."""
    gear: int
    time: float
    rpm: float
    expected_ratio: float
    measured_ratio: float
    deviation_pct: float
    severity: str  # "LOW", "MEDIUM", "HIGH"


@dataclass
class TransmissionAnalysisResult:
    """Complete transmission analysis result."""
    shifts: List[ShiftEvent] = field(default_factory=list)
    slip_events: List[TransmissionSlip] = field(default_factory=list)

    avg_shift_duration_ms: float = 0
    wot_shifts_count: int = 0
    max_overshoot_rpm: float = 0
    max_converter_slip: float = 0

    gear_distribution: Dict[int, int] = field(default_factory=dict)
    current_gear_rpm: Dict[int, List[float]] = field(default_factory=dict)

    recommendations: List[str] = field(default_factory=list)

    def summary_text(self) -> str:
        lines = [
            "ZF8 Transmission Analysis",
            f"  Shifts detected:     {len(self.shifts)}",
            f"  WOT shifts:          {self.wot_shifts_count}",
            f"  Avg shift duration:  {self.avg_shift_duration_ms:.0f} ms",
            f"  Max overshoot:       {self.max_overshoot_rpm:.0f} rpm",
            f"  Max converter slip:  {self.max_converter_slip:.0f} rpm",
        ]
        if self.slip_events:
            lines.append(f"\n  SLIP EVENTS: {len(self.slip_events)} detected!")
            for s in self.slip_events:
                lines.append(
                    f"    [{s.severity}] Gear {s.gear} @ {s.rpm:.0f} RPM: "
                    f"deviation {s.deviation_pct:.1f}%"
                )
        if self.recommendations:
            lines.append("\n  Recommendations:")
            for r in self.recommendations:
                lines.append(f"    - {r}")
        return "\n".join(lines)


def detect_shifts(
    df: pd.DataFrame,
    column_map: dict,
    wot_pulls: Optional[List] = None,
    min_rpm_change: float = 200,
    min_shift_duration_ms: float = 50,
    max_shift_duration_ms: float = 1500,
) -> List[ShiftEvent]:
    """Detect gear shifts in the datalog.
    
    Detects shifts by monitoring gear changes and RPM transitions.
    """
    gear_col = column_map.get("current_gear")
    rpm_col = column_map.get("rpm")
    input_rpm_col = column_map.get("trans_input_rpm")
    output_rpm_col = column_map.get("trans_output_rpm")
    converter_col = column_map.get("converter_slip")
    torque_col = column_map.get("torque_delivered")
    pedal_col = column_map.get("accelerator_pedal")
    throttle_col = column_map.get("throttle_position")
    spark_col = column_map.get("spark_advance")

    if not gear_col or gear_col not in df.columns:
        return []
    if not rpm_col or rpm_col not in df.columns:
        return []

    shifts = []
    shift_id = 1
    time_arr = df.index.values

    # Detect gear changes
    gear_series = df[gear_col].dropna()
    gear_changes = gear_series[gear_series.diff() != 0].index

    for change_time in gear_changes:
        row_idx = df.index.get_loc(change_time)
        if row_idx < 2 or row_idx >= len(df) - 5:
            continue

        from_gear = int(df.iloc[row_idx - 1][gear_col])
        to_gear = int(df.iloc[row_idx][gear_col])

        if from_gear == to_gear or from_gear == 0 or to_gear == 0:
            continue

        # RPM values
        rpm_before = float(df.iloc[row_idx - 1][rpm_col])
        rpm_after_settled = float(df.iloc[min(row_idx + 5, len(df) - 1)][rpm_col])
        rpm_peak_window = df.iloc[row_idx - 1:row_idx + 10][rpm_col].max()
        rpm_peak = float(rpm_peak_window)

        # Duration estimate
        if row_idx + 5 < len(time_arr):
            duration_sec = time_arr[min(row_idx + 5, len(time_arr) - 1)] - time_arr[max(row_idx - 1, 0)]
            duration_ms = duration_sec * 1000
        else:
            duration_ms = 100  # default

        if duration_ms < min_shift_duration_ms or duration_ms > max_shift_duration_ms:
            continue

        # Theoretical post-shift RPM
        if from_gear in ZF8_RATIOS and to_gear in ZF8_RATIOS:
            rpm_target = rpm_before * ZF8_RATIOS[to_gear] / ZF8_RATIOS[from_gear]
        else:
            rpm_target = rpm_after_settled

        overshoot = rpm_peak - rpm_target

        # Converter slip
        conv_slip = 0
        if converter_col and converter_col in df.columns:
            conv_slip = float(df.iloc[row_idx][converter_col]) if not pd.isna(df.iloc[row_idx][converter_col]) else 0

        # Input/Output RPM
        input_before = 0
        input_after = 0
        output_rpm = 0
        if input_rpm_col and input_rpm_col in df.columns:
            input_before = float(df.iloc[row_idx - 1][input_rpm_col]) if not pd.isna(df.iloc[row_idx - 1][input_rpm_col]) else 0
            input_after = float(df.iloc[row_idx + 2][input_rpm_col]) if row_idx + 2 < len(df) and not pd.isna(df.iloc[row_idx + 2][input_rpm_col]) else 0
        if output_rpm_col and output_rpm_col in df.columns:
            output_rpm = float(df.iloc[row_idx][output_rpm_col]) if not pd.isna(df.iloc[row_idx][output_rpm_col]) else 0

        # Determine if WOT shift
        is_wot = False
        if pedal_col and pedal_col in df.columns:
            is_wot = float(df.iloc[row_idx - 1][pedal_col]) > 85
        elif throttle_col and throttle_col in df.columns:
            is_wot = float(df.iloc[row_idx - 1][throttle_col]) > 80

        shift = ShiftEvent(
            shift_id=shift_id,
            from_gear=from_gear,
            to_gear=to_gear,
            time=float(change_time),
            duration_ms=duration_ms,
            rpm_before=rpm_before,
            rpm_after=rpm_after_settled,
            rpm_peak=rpm_peak,
            rpm_target=float(rpm_target),
            overshoot_rpm=float(overshoot),
            input_rpm_before=input_before,
            input_rpm_after=input_after,
            output_rpm=output_rpm,
            converter_slip=conv_slip,
            is_wot=is_wot,
        )

        shifts.append(shift)
        shift_id += 1

    return shifts


def detect_transmission_slip(
    df: pd.DataFrame,
    column_map: dict,
    slip_threshold_pct: float = 2.0,
) -> List[TransmissionSlip]:
    """Detect transmission clutch slip by comparing expected vs measured gear ratio."""
    input_col = column_map.get("trans_input_rpm")
    output_col = column_map.get("trans_output_rpm")
    gear_col = column_map.get("current_gear")
    rpm_col = column_map.get("rpm")

    slip_events = []
    if not all([input_col, output_col, gear_col]):
        return slip_events

    if input_col not in df.columns or output_col not in df.columns or gear_col not in df.columns:
        return slip_events

    for i in range(len(df)):
        gear = df.iloc[i].get(gear_col)
        if pd.isna(gear) or gear not in ZF8_RATIOS:
            continue

        input_rpm = df.iloc[i].get(input_col)
        output_rpm = df.iloc[i].get(output_col)

        if pd.isna(input_rpm) or pd.isna(output_rpm) or output_rpm <= 0:
            continue

        expected_ratio = ZF8_RATIOS[int(gear)]
        measured_ratio = input_rpm / output_rpm

        deviation = abs(measured_ratio - expected_ratio) / expected_ratio * 100

        if deviation > slip_threshold_pct:
            rpm_val = df.iloc[i].get(rpm_col, 0) if rpm_col in df.columns else 0
            severity = "LOW" if deviation < 4 else "MEDIUM" if deviation < 7 else "HIGH"

            slip_events.append(TransmissionSlip(
                gear=int(gear),
                time=float(df.index[i]),
                rpm=float(rpm_val),
                expected_ratio=expected_ratio,
                measured_ratio=float(measured_ratio),
                deviation_pct=float(deviation),
                severity=severity,
            ))

    return slip_events


def calculate_post_shift_rpm(
    shift_rpm: float,
    from_gear: int,
    to_gear: int,
) -> float:
    """Calculate theoretical post-shift RPM."""
    if from_gear not in ZF8_RATIOS or to_gear not in ZF8_RATIOS:
        return shift_rpm
    return shift_rpm * ZF8_RATIOS[to_gear] / ZF8_RATIOS[from_gear]


def analyze_transmission(
    df: pd.DataFrame,
    column_map: dict,
    wot_pulls: Optional[List] = None,
) -> TransmissionAnalysisResult:
    """Complete ZF8 transmission analysis."""
    shifts = detect_shifts(df, column_map, wot_pulls)
    slip_events = detect_transmission_slip(df, column_map)

    result = TransmissionAnalysisResult(
        shifts=shifts,
        slip_events=slip_events,
    )

    if shifts:
        durations = [s.duration_ms for s in shifts]
        result.avg_shift_duration_ms = float(np.mean(durations))
        result.wot_shifts_count = sum(1 for s in shifts if s.is_wot)
        result.max_overshoot_rpm = max(abs(s.overshoot_rpm) for s in shifts)
        result.max_converter_slip = max(s.converter_slip for s in shifts)

        # Gear distribution
        gear_col = column_map.get("current_gear")
        if gear_col and gear_col in df.columns:
            gear_data = df[gear_col].dropna()
            for g in gear_data.unique():
                result.gear_distribution[int(g)] = int((gear_data == g).sum())

    # Recommendations
    recommendations = []

    if slip_events:
        high_slip = [s for s in slip_events if s.severity == "HIGH"]
        if high_slip:
            recommendations.append(
                f"Transmission slip detected in {len(high_slip)} instances. "
                f"Max deviation: {max(s.deviation_pct for s in high_slip):.1f}%. "
                f"Inspect clutch packs and transmission fluid."
            )

    # Check shift quality
    wot_shifts = [s for s in shifts if s.is_wot]
    if wot_shifts:
        high_overshoot = [s for s in wot_shifts if s.overshoot_rpm > 200]
        if high_overshoot:
            avg_overshoot = np.mean([s.overshoot_rpm for s in high_overshoot])
            recommendations.append(
                f"WOT shifts averaging +{avg_overshoot:.0f} rpm overshoot. "
                f"Consider reducing commanded shift point by 100-200 rpm "
                f"or improving shift firmness."
            )

    # 2-3 shift specifically
    two_three = [s for s in wot_shifts if s.from_gear == 2 and s.to_gear == 3]
    if two_three:
        avg_23_overshoot = np.mean([s.overshoot_rpm for s in two_three])
        if avg_23_overshoot > 150:
            recommendations.append(
                f"2->3 WOT shift overshoots by {avg_23_overshoot:.0f} rpm on average. "
                f"Reduce commanded shift point approximately 150-200 rpm "
                f"if maintaining current shift latency."
            )

    result.recommendations = recommendations
    return result


def get_optimal_shift_rpms(
    power_curve: Dict[int, float],
    gear_ratios: Dict[int, float] = ZF8_RATIOS,
    final_drive: float = 3.09,
) -> Dict[int, float]:
    """Calculate optimal shift RPM for each gear based on power curve.
    
    Args:
        power_curve: Dict mapping RPM to wheel horsepower
        gear_ratios: Transmission gear ratios
        final_drive: Final drive ratio
    
    Returns:
        Dict mapping gear -> optimal shift RPM
    """
    if not power_curve:
        return {}

    rpms = sorted(power_curve.keys())
    whp_values = [power_curve[r] for r in rpms]

    # Calculate wheel torque in each gear at each RPM
    # Wheel torque = Engine torque × gear ratio × final drive
    # Engine torque = HP × 5252 / RPM
    optimal = {}

    for gear in gear_ratios:
        if gear <= 0:
            continue

        best_rpm = rpms[0]
        best_force = 0

        for rpm in rpms:
            if rpm <= 0:
                continue

            # Find HP at this RPM
            hp = np.interp(rpm, rpms, whp_values)
            engine_torque = hp * 5252 / rpm
            wheel_torque = engine_torque * gear_ratios[gear] * final_drive

            if wheel_torque > best_force:
                best_force = wheel_torque
                best_rpm = rpm

        optimal[gear] = best_rpm

    return optimal
