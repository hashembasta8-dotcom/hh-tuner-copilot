"""
Boost Analyzer — Tracks boost/throttle behavior for supercharged/turbo vehicles.

Detects:
- Belt slip (boost rises then falls at high RPM)
- Throttle intervention (boost drops while pedal at WOT)
- Bypass opening (boost loss despite constant throttle)
- Turbo control error (desired vs actual boost divergence)
- Charge air temperature rise (IAT2)
"""

import numpy as np
import pandas as pd
from typing import Optional, List
from dataclasses import dataclass, field


@dataclass
class BoostWarning:
    """A boost system warning."""
    level: str
    timestamp: float
    rpm: float
    message: str
    metric: str


@dataclass
class BoostAnalysisResult:
    """Complete boost analysis result."""
    boost_peak: Optional[float] = None
    boost_avg_wot: Optional[float] = None
    boost_start_rpm: Optional[float] = None
    boost_peak_rpm: Optional[float] = None
    boost_end: Optional[float] = None

    # Pressure trend
    boost_rising: bool = True
    boost_falling_at_high_rpm: bool = False
    boost_drop_rpm: Optional[float] = None
    boost_drop_amount: Optional[float] = None

    # IAT2 rise
    iat2_start: Optional[float] = None
    iat2_end: Optional[float] = None
    iat2_rise: Optional[float] = None

    # Throttle
    throttle_stable: bool = True
    throttle_avg_wot: Optional[float] = None

    # Desired vs actual (for turbo)
    desired_boost: Optional[float] = None
    boost_control_error: Optional[float] = None

    # Bypass / wastegate
    bypass_position: Optional[float] = None
    wastegate_position: Optional[float] = None

    # Diagnosis
    warnings: List[BoostWarning] = field(default_factory=list)
    diagnosis: Optional[str] = None
    is_belt_slip: bool = False
    is_throttle_intervention: bool = False

    def summary_text(self) -> str:
        lines = ["Boost / Throttle Analysis"]
        if self.boost_peak is not None:
            lines.append(f"  Peak boost:     {self.boost_peak:.1f} psi @ {self.boost_peak_rpm:.0f} RPM")
        if self.boost_avg_wot is not None:
            lines.append(f"  Avg WOT boost:  {self.boost_avg_wot:.1f} psi")
        if self.boost_falling_at_high_rpm:
            lines.append(f"  Boost drop:     {self.boost_drop_amount:.1f} psi starting @ {self.boost_drop_rpm:.0f} RPM")
        if self.iat2_start is not None and self.iat2_end is not None:
            lines.append(f"  IAT2:           {self.iat2_start:.0f} -> {self.iat2_end:.0f} C (+{self.iat2_rise:.0f} C)")
        if self.throttle_avg_wot is not None:
            lines.append(f"  Throttle:       {self.throttle_avg_wot:.1f}% avg (stable: {'YES' if self.throttle_stable else 'NO'})")
        if self.desired_boost is not None:
            lines.append(f"  Desired boost:  {self.desired_boost:.1f} psi (error: {self.boost_control_error:+.1f} psi)")

        for w in self.warnings:
            lines.append(f"  [{'!!!' if w.level == 'CRITICAL' else '!!' if w.level == 'WARNING' else 'i'}] {w.message}")

        if self.diagnosis:
            lines.append(f"\n  DIAGNOSIS: {self.diagnosis}")
        return "\n".join(lines)


def analyze_boost(
    df: pd.DataFrame,
    column_map: dict,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
) -> BoostAnalysisResult:
    """Analyze boost/throttle behavior during a WOT pull."""
    if end_idx is None:
        end_idx = len(df) - 1

    result = BoostAnalysisResult()
    slice_df = df.iloc[start_idx:end_idx + 1]

    boost_col = column_map.get("boost_pressure")
    map_col = column_map.get("map")
    desired_boost_col = column_map.get("desired_boost")
    actual_boost_col = column_map.get("actual_boost")
    throttle_col = column_map.get("throttle_position")
    pedal_col = column_map.get("accelerator_pedal")
    iat2_col = column_map.get("iat2")
    rpm_col = column_map.get("rpm")
    bypass_col = column_map.get("bypass_position")
    wg_col = column_map.get("wastegate_position")
    speed_col = column_map.get("vehicle_speed")

    # Use best boost source
    boost_src = boost_col or map_col or actual_boost_col

    # === Boost Analysis ===
    if boost_src and boost_src in slice_df.columns:
        boost_data = slice_df[boost_src].dropna()
        if len(boost_data) > 3:
            result.boost_peak = float(boost_data.max())
            result.boost_avg_wot = float(boost_data.mean())
            result.boost_peak_rpm = float(
                slice_df.loc[boost_data.idxmax(), rpm_col]
            ) if rpm_col and rpm_col in slice_df.columns else None

            # Check if boost drops at high RPM
            if rpm_col and rpm_col in slice_df.columns:
                half_idx = len(boost_data) // 2
                first_half = boost_data.iloc[:half_idx]
                second_half = boost_data.iloc[half_idx:]

                if len(first_half) > 3 and len(second_half) > 3:
                    first_avg = float(first_half.mean())
                    second_avg = float(second_half.mean())
                    rpm_high = float(slice_df.loc[second_half.index[0], rpm_col])

                    # Belt slip pattern: boost drops at high RPM
                    if second_avg < first_avg * 0.9:
                        result.boost_falling_at_high_rpm = True
                        result.boost_drop_rpm = rpm_high
                        result.boost_drop_amount = first_avg - second_avg

                        # Check if throttle is still open
                        if throttle_col and throttle_col in slice_df.columns:
                            high_rpm_throttle = slice_df.loc[second_half.index, throttle_col].mean()
                            if high_rpm_throttle > 80:
                                result.is_belt_slip = True
                                result.warnings.append(BoostWarning(
                                    level="WARNING",
                                    timestamp=float(second_half.index[0]),
                                    rpm=rpm_high,
                                    message=(
                                        f"Boost falls from {first_avg:.1f} to {second_avg:.1f} psi "
                                        f"between {rpm_high:.0f} RPM while throttle remains stable. "
                                        f"Check belt slip or blower airflow limitation."
                                    ),
                                    metric="belt_slip",
                                ))

            # MAP-based boost calculation
            if map_col and map_col in slice_df.columns and not boost_col:
                barometric = 14.7  # default
                bp_col = column_map.get("barometric_pressure")
                if bp_col and bp_col in slice_df.columns:
                    bp_data = slice_df[bp_col].dropna()
                    if len(bp_data) > 0:
                        barometric = float(bp_data.mean())

                boost_psi = slice_df[map_col] / 6.895 - barometric
                result.boost_peak = float(boost_psi.max())
                result.boost_avg_wot = float(boost_psi.mean())

    # === Desired vs Actual (Turbo) ===
    if desired_boost_col and desired_boost_col in slice_df.columns:
        result.desired_boost = float(slice_df[desired_boost_col].mean())
        if result.boost_peak:
            result.boost_control_error = result.boost_peak - result.desired_boost
            if abs(result.boost_control_error) > 2:
                result.warnings.append(BoostWarning(
                    level="WARNING",
                    timestamp=float(slice_df.index[0]),
                    rpm=float(slice_df[rpm_col].mean()) if rpm_col and rpm_col in slice_df.columns else 0,
                    message=(
                        f"Boost control error: desired {result.desired_boost:.1f} vs "
                        f"actual {result.boost_peak:.1f} psi (Δ {result.boost_control_error:+.1f})."
                    ),
                    metric="boost_control_error",
                ))

    # === IAT2 / Charge Air Temperature ===
    if iat2_col and iat2_col in slice_df.columns:
        iat2_data = slice_df[iat2_col].dropna()
        if len(iat2_data) > 2:
            result.iat2_start = float(iat2_data.iloc[0])
            result.iat2_end = float(iat2_data.iloc[-1])
            result.iat2_rise = result.iat2_end - result.iat2_start

            if result.iat2_rise > 30:
                result.warnings.append(BoostWarning(
                    level="WARNING",
                    timestamp=float(iat2_data.index[-1]),
                    rpm=float(slice_df.loc[iat2_data.index[-1], rpm_col])
                         if rpm_col and rpm_col in slice_df.columns else 0,
                    message=(
                        f"IAT2 rose {result.iat2_rise:.0f} C during pull "
                        f"({result.iat2_start:.0f} -> {result.iat2_end:.0f} C). "
                        f"Check intercooler/chiller efficiency."
                    ),
                    metric="iat2_rise",
                ))

    # === Throttle Stability ===
    if throttle_col and throttle_col in slice_df.columns:
        thr_data = slice_df[throttle_col].dropna()
        if len(thr_data) > 3:
            result.throttle_avg_wot = float(thr_data.mean())
            thr_std = float(thr_data.std())
            thr_min = float(thr_data.min())

            # Throttle closes significantly during WOT
            if thr_min < result.throttle_avg_wot * 0.85:
                result.throttle_stable = False
                result.is_throttle_intervention = True
                result.warnings.append(BoostWarning(
                    level="WARNING",
                    timestamp=float(thr_data.idxmin()),
                    rpm=float(slice_df.loc[thr_data.idxmin(), rpm_col])
                         if rpm_col and rpm_col in slice_df.columns else 0,
                    message=(
                        f"Throttle dropped to {thr_min:.1f}% during WOT "
                        f"(avg {result.throttle_avg_wot:.1f}%). "
                        f"Possible torque management intervention."
                    ),
                    metric="throttle_intervention",
                ))

    # === Bypass / Wastegate ===
    if bypass_col and bypass_col in slice_df.columns:
        bp_data = slice_df[bypass_col].dropna()
        if len(bp_data) > 0:
            result.bypass_position = float(bp_data.mean())
            if result.bypass_position > 50:
                result.warnings.append(BoostWarning(
                    level="WARNING",
                    timestamp=float(bp_data.index[0]),
                    rpm=0,
                    message=f"Bypass position averaging {result.bypass_position:.0f}% during WOT.",
                    metric="bypass_position",
                ))

    if wg_col and wg_col in slice_df.columns:
        wg_data = slice_df[wg_col].dropna()
        if len(wg_data) > 0:
            result.wastegate_position = float(wg_data.mean())

    # === Diagnosis ===
    if result.is_belt_slip:
        result.diagnosis = (
            "Belt slip suspected — boost drops at high RPM despite stable throttle. "
            "Check belt tension, condition, and blower pulley alignment."
        )
    elif result.is_throttle_intervention:
        result.diagnosis = (
            "Throttle intervention detected — engine management is closing the throttle. "
            "This may be torque management, not a boost issue."
        )
    elif result.boost_falling_at_high_rpm:
        result.diagnosis = (
            "Boost falling at high RPM. Could be belt slip, bypass opening, "
            "or turbo airflow limitation. Cross-reference with throttle and bypass data."
        )
    elif result.iat2_rise and result.iat2_rise > 25:
        result.diagnosis = (
            "Significant charge air temperature rise. "
            "Intercooler or chiller may be undersized for sustained WOT."
        )
    else:
        result.diagnosis = "Boost and throttle system operating within normal parameters."

    return result
