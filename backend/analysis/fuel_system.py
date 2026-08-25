"""
Fuel System Analyzer — Tracks fuel delivery health during WOT.

Detects:
- Fuel pressure drops under load
- Injector duty cycle limits
- Low-side fuel pressure issues
- Fuel supply limitations vs airflow calibration errors

Tiered warnings:
- Level 1: Injector duty > 85%
- Level 2: Injector duty > 92%
- Critical: Injector duty > 98% OR fuel pressure drop > 15%
"""

import numpy as np
import pandas as pd
from typing import Optional, List, Tuple
from dataclasses import dataclass, field


@dataclass
class FuelSystemWarning:
    """A fuel system warning event."""
    level: str  # "INFO", "WARNING_1", "WARNING_2", "CRITICAL"
    timestamp: float
    rpm: float
    message: str
    metric: str
    value: float
    threshold: float


@dataclass
class FuelSystemResult:
    """Complete fuel system analysis result."""
    # Pressure analysis
    fuel_pressure_start_psi: Optional[float] = None
    fuel_pressure_min_psi: Optional[float] = None
    fuel_pressure_max_psi: Optional[float] = None
    fuel_pressure_drop_pct: float = 0.0
    fuel_pressure_rpm_onset: Optional[float] = None

    # Low-side pressure
    low_side_pressure_start: Optional[float] = None
    low_side_pressure_min: Optional[float] = None

    # Injector analysis
    injector_duty_peak: Optional[float] = None
    injector_duty_avg_wot: Optional[float] = None
    injector_duty_rpm_onset: Optional[float] = None

    # Injector pulse width
    inj_pw_peak: Optional[float] = None

    # Lambda correlation
    lambda_leanest_in_pull: Optional[float] = None
    lean_condition_correlated: bool = False

    # Warnings
    warnings: List[FuelSystemWarning] = field(default_factory=list)

    # Diagnosis
    diagnosis: Optional[str] = None
    is_fuel_limited: bool = False

    def summary_text(self) -> str:
        lines = ["Fuel System Analysis"]
        if self.fuel_pressure_start_psi is not None:
            lines.append(f"  Rail Pressure: {self.fuel_pressure_start_psi:.1f} -> "
                         f"{self.fuel_pressure_min_psi:.1f} psi "
                         f"({self.fuel_pressure_drop_pct:+.1f}%)")
        if self.low_side_pressure_min is not None:
            lines.append(f"  Low-Side:      {self.low_side_pressure_start:.1f} -> "
                         f"{self.low_side_pressure_min:.1f} psi")
        if self.injector_duty_peak is not None:
            lines.append(f"  Inj Duty:      peak {self.injector_duty_peak:.1f}% "
                         f"(avg WOT: {self.injector_duty_avg_wot:.1f}%)")
        if self.inj_pw_peak is not None:
            lines.append(f"  Inj PW:        peak {self.inj_pw_peak:.2f} ms")
        if self.lean_condition_correlated:
            lines.append(f"  Lean Corr:     YES — lambda leanest at {self.lambda_leanest_in_pull:.3f}")

        for w in self.warnings:
            prefix = {"INFO": "[i]", "WARNING_1": "[!]", "WARNING_2": "[!!]", "CRITICAL": "[!!!]"}.get(w.level, "[?]")
            lines.append(f"  {prefix} {w.message}")

        if self.diagnosis:
            lines.append(f"\n  DIAGNOSIS: {self.diagnosis}")

        return "\n".join(lines)


def analyze_fuel_system(
    df: pd.DataFrame,
    column_map: dict,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
) -> FuelSystemResult:
    """Analyze fuel system health during a WOT pull.
    
    Args:
        df: Normalized datalog DataFrame
        column_map: HH param -> column name mapping
        start_idx: Start index for the pull
        end_idx: End index for the pull (None = entire log)
    """
    if end_idx is None:
        end_idx = len(df) - 1

    result = FuelSystemResult()
    slice_df = df.iloc[start_idx:end_idx + 1]

    fp_col = column_map.get("fuel_pressure")
    fp_cmd_col = column_map.get("fuel_pressure_commanded")
    ls_col = column_map.get("low_side_pressure")
    inj_col = column_map.get("injector_duty_cycle")
    pw_col = column_map.get("injector_pulse_width")
    lambda_col = (column_map.get("wideband_lambda")
                  or column_map.get("actual_lambda"))
    rpm_col = column_map.get("rpm")
    boost_col = column_map.get("boost_pressure")

    # === Fuel Pressure Analysis ===
    if fp_col and fp_col in slice_df.columns:
        fp_data = slice_df[fp_col].dropna()
        if len(fp_data) > 0:
            result.fuel_pressure_start_psi = float(fp_data.iloc[0])
            result.fuel_pressure_min_psi = float(fp_data.min())
            result.fuel_pressure_max_psi = float(fp_data.max())

            if result.fuel_pressure_start_psi > 0:
                result.fuel_pressure_drop_pct = (
                    (result.fuel_pressure_min_psi - result.fuel_pressure_start_psi)
                    / result.fuel_pressure_start_psi * 100
                )

            # Find RPM where pressure starts dropping
            if rpm_col and rpm_col in slice_df.columns:
                fp_series = slice_df[fp_col].dropna()
                if len(fp_series) > 5:
                    rolling_max = fp_series.expanding().max()
                    drop_mask = (rolling_max - fp_series) / rolling_max.abs().replace(0, 1) > 0.03
                    if drop_mask.any():
                        drop_start = drop_mask.idxmax()
                        result.fuel_pressure_rpm_onset = float(
                            slice_df.loc[drop_start, rpm_col]
                        ) if rpm_col in slice_df.columns else None

            # Pressure drop warning
            if result.fuel_pressure_drop_pct < -10:
                result.warnings.append(FuelSystemWarning(
                    level="CRITICAL",
                    timestamp=float(slice_df.index[0]),
                    rpm=float(slice_df[rpm_col].mean()) if rpm_col and rpm_col in slice_df.columns else 0,
                    message=f"Fuel pressure dropped {abs(result.fuel_pressure_drop_pct):.1f}% during pull.",
                    metric="fuel_pressure_drop",
                    value=result.fuel_pressure_drop_pct,
                    threshold=-10.0,
                ))
            elif result.fuel_pressure_drop_pct < -5:
                result.warnings.append(FuelSystemWarning(
                    level="WARNING_2",
                    timestamp=float(slice_df.index[0]),
                    rpm=float(slice_df[rpm_col].mean()) if rpm_col and rpm_col in slice_df.columns else 0,
                    message=f"Fuel pressure dropped {abs(result.fuel_pressure_drop_pct):.1f}%. Monitor closely.",
                    metric="fuel_pressure_drop",
                    value=result.fuel_pressure_drop_pct,
                    threshold=-5.0,
                ))

    # === Low-Side Pressure ===
    if ls_col and ls_col in slice_df.columns:
        ls_data = slice_df[ls_col].dropna()
        if len(ls_data) > 0:
            result.low_side_pressure_start = float(ls_data.iloc[0])
            result.low_side_pressure_min = float(ls_data.min())

            if result.low_side_pressure_min < 40:
                result.warnings.append(FuelSystemWarning(
                    level="WARNING_1",
                    timestamp=float(slice_df.index[0]),
                    rpm=0,
                    message=f"Low-side pressure: {result.low_side_pressure_min:.1f} psi (check LPFP).",
                    metric="low_side_pressure",
                    value=result.low_side_pressure_min,
                    threshold=40.0,
                ))

    # === Injector Duty Cycle ===
    if inj_col and inj_col in slice_df.columns:
        inj_data = slice_df[inj_col].dropna()
        if len(inj_data) > 0:
            result.injector_duty_peak = float(inj_data.max())
            result.injector_duty_avg_wot = float(inj_data.mean())

            # Duty cycle warnings
            thresholds = [
                (98, "CRITICAL", "Injector duty at {val:.1f}% — fuel system at limit!"),
                (92, "WARNING_2", "Injector duty at {val:.1f}% — approaching limit."),
                (85, "WARNING_1", "Injector duty at {val:.1f}% — elevated."),
            ]

            for thresh, level, msg_template in thresholds:
                if result.injector_duty_peak >= thresh:
                    result.warnings.append(FuelSystemWarning(
                        level=level,
                        timestamp=float(inj_data.idxmax()),
                        rpm=float(slice_df.loc[inj_data.idxmax(), rpm_col])
                             if rpm_col and rpm_col in slice_df.columns else 0,
                        message=msg_template.format(val=result.injector_duty_peak),
                        metric="injector_duty",
                        value=result.injector_duty_peak,
                        threshold=thresh,
                    ))
                    break

            # Find RPM where duty exceeds 85%
            if rpm_col and rpm_col in slice_df.columns:
                high_duty_mask = inj_data > 85
                if high_duty_mask.any():
                    result.injector_duty_rpm_onset = float(
                        slice_df.loc[high_duty_mask.idxmax(), rpm_col]
                    )

    # === Injector Pulse Width ===
    if pw_col and pw_col in slice_df.columns:
        pw_data = slice_df[pw_col].dropna()
        if len(pw_data) > 0:
            result.inj_pw_peak = float(pw_data.max())

    # === Lambda correlation ===
    if lambda_col and lambda_col in slice_df.columns:
        lam_data = slice_df[lambda_col].dropna()
        if len(lam_data) > 0:
            result.lambda_leanest_in_pull = float(lam_data.max())

            # Check if lean condition correlates with pressure drop or high duty
            is_lean = result.lambda_leanest_in_pull > 0.85
            has_pressure_issue = (result.fuel_pressure_drop_pct < -5
                                  if result.fuel_pressure_start_psi else False)
            has_high_duty = (result.injector_duty_peak > 85
                             if result.injector_duty_peak else False)

            if is_lean and (has_pressure_issue or has_high_duty):
                result.lean_condition_correlated = True

    # === Generate Diagnosis ===
    result.is_fuel_limited = (
        result.lean_condition_correlated or
        (result.injector_duty_peak or 0) > 92 or
        (result.fuel_pressure_drop_pct < -8)
    )

    if result.is_fuel_limited:
        parts = []
        if result.fuel_pressure_drop_pct < -5:
            parts.append(f"fuel pressure declining {abs(result.fuel_pressure_drop_pct):.1f}%")
        if (result.injector_duty_peak or 0) > 85:
            parts.append(f"injector duty at {result.injector_duty_peak:.0f}%")
        if result.lean_condition_correlated:
            parts.append(f"lambda trending lean ({result.lambda_leanest_in_pull:.3f})")

        result.diagnosis = (
            f"Fuel supply limitation detected: {', '.join(parts)}. "
            f"Investigate fuel delivery (pump, filter, lines, regulator) "
            f"before correcting the airflow model aggressively."
        )
    elif result.warnings:
        result.diagnosis = (
            "Some fuel system parameters are elevated. "
            "Monitor during continued testing."
        )
    else:
        result.diagnosis = "Fuel system operating within normal parameters."

    return result


def analyze_fuel_system_pulls(
    df: pd.DataFrame,
    column_map: dict,
    pulls: list,
) -> List[FuelSystemResult]:
    """Analyze fuel system for each WOT pull."""
    results = []
    for pull in pulls:
        result = analyze_fuel_system(
            df, column_map, pull.start_idx, pull.end_idx
        )
        results.append(result)
    return results
