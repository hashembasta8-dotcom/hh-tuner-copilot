"""
WOT Summary — Generates compact per-pull summaries.

Combines data from all analyzers into a concise report for each pull:
RPM, Boost, Lambda, Spark, KR, Fuel Pressure, IAT2, Throttle, Inj Duty, Safety.
"""

from typing import Optional, List
from dataclasses import dataclass


@dataclass
class WTOSummary:
    """Compact summary for a single WOT pull."""
    pull_id: int
    gear: Optional[int]
    rpm_start: float
    rpm_end: float
    duration: float

    boost_start: Optional[float] = None
    boost_peak: Optional[float] = None

    commanded_lambda: Optional[float] = None
    actual_lambda_avg: Optional[float] = None
    lambda_leanest: Optional[float] = None
    lambda_leanest_rpm: Optional[float] = None

    spark_start: Optional[float] = None
    spark_end: Optional[float] = None
    max_kr: Optional[float] = None
    max_kr_rpm: Optional[float] = None

    fuel_pressure_start: Optional[float] = None
    fuel_pressure_end: Optional[float] = None
    fuel_pressure_drop_pct: float = 0

    iat2_start: Optional[float] = None
    iat2_end: Optional[float] = None

    throttle_avg: Optional[float] = None
    injector_duty_peak: Optional[float] = None

    safety_ok: bool = True
    safety_issues: List[str] = None
    diagnosis: str = ""

    def summary_text(self) -> str:
        lines = [f"Pull #{self.pull_id}", ""]

        # RPM
        lines.append(f"RPM:")
        lines.append(f"  {self.rpm_start:.0f} -> {self.rpm_end:.0f}")
        lines.append("")

        # Boost
        if self.boost_peak is not None:
            lines.append(f"Boost:")
            lines.append(f"  {self.boost_start:.1f} -> {self.boost_peak:.1f} psi")
            lines.append("")

        # Lambda
        if self.commanded_lambda is not None:
            lines.append(f"Commanded lambda:  {self.commanded_lambda:.3f}")
        if self.actual_lambda_avg is not None:
            lines.append(f"Average actual:    {self.actual_lambda_avg:.3f}")
        if self.lambda_leanest is not None:
            lines.append(f"Leanest:           {self.lambda_leanest:.3f}"
                         + (f" @ {self.lambda_leanest_rpm:.0f} rpm"
                            if self.lambda_leanest_rpm else ""))
        lines.append("")

        # Spark
        if self.spark_start is not None:
            lines.append(f"Spark:")
            lines.append(f"  {self.spark_start:.1f} -> {self.spark_end:.1f} deg")
        if self.max_kr is not None:
            lines.append(f"Maximum KR:        {self.max_kr:.2f} deg"
                         + (f" @ {self.max_kr_rpm:.0f} rpm"
                            if self.max_kr_rpm else ""))
        lines.append("")

        # Fuel Pressure
        if self.fuel_pressure_start is not None:
            lines.append(f"Fuel Pressure:")
            status = "Stable" if abs(self.fuel_pressure_drop_pct) < 3 else \
                     f"Drops {self.fuel_pressure_drop_pct:.1f}%"
            lines.append(f"  {self.fuel_pressure_start:.1f} -> {self.fuel_pressure_end:.1f} psi ({status})")
            lines.append("")

        # IAT2
        if self.iat2_start is not None:
            lines.append(f"IAT2:")
            lines.append(f"  {self.iat2_start:.0f} -> {self.iat2_end:.0f} C")
            lines.append("")

        # Throttle
        if self.throttle_avg is not None:
            lines.append(f"Throttle:          {self.throttle_avg:.1f}%")
        if self.injector_duty_peak is not None:
            lines.append(f"Injector Duty:     {self.injector_duty_peak:.1f}%")
        lines.append("")

        # Safety
        if not self.safety_ok:
            lines.append("SAFETY ISSUES:")
            for issue in (self.safety_issues or []):
                lines.append(f"  !!! {issue}")
            lines.append("")

        # Diagnosis
        if self.diagnosis:
            lines.append(f"Result:")
            lines.append(f"  {self.diagnosis}")

        return "\n".join(lines)


def generate_wot_summary(
    pull,
    df,
    column_map: dict,
    fuel_result=None,
    knock_result=None,
    boost_result=None,
    safety_result=None,
    fuel_system_result=None,
) -> WTOSummary:
    """Generate a compact WOT summary for a single pull."""
    import pandas as pd
    import numpy as np

    summary = WTOSummary(
        pull_id=pull.pull_id,
        gear=pull.gear,
        rpm_start=pull.start_rpm,
        rpm_end=pull.end_rpm,
        duration=pull.duration_sec,
    )

    # Pull basic data
    summary.boost_start = pull.map_start
    summary.boost_peak = pull.boost_peak
    summary.max_kr = pull.max_knock_retard
    summary.fuel_pressure_start = pull.fuel_pressure_start
    summary.fuel_pressure_end = pull.fuel_pressure_min
    summary.iat2_start = pull.iat_start
    summary.iat2_end = pull.iat_end
    summary.spark_start = pull.spark_start
    summary.spark_end = pull.spark_end
    summary.injector_duty_peak = pull.injector_duty_peak
    summary.throttle_avg = pull.throttle_avg

    # Lambda
    summary.actual_lambda_avg = pull.lambda_avg
    summary.lambda_leanest = pull.lambda_leanest

    if pull.fuel_pressure_start and pull.fuel_pressure_min:
        summary.fuel_pressure_drop_pct = (
            (pull.fuel_pressure_min - pull.fuel_pressure_start)
            / pull.fuel_pressure_start * 100
        )

    # Commanded lambda from data
    cmd_col = column_map.get("commanded_lambda") or column_map.get("eq_ratio")
    if cmd_col and cmd_col in df.columns:
        slice_data = df.iloc[pull.start_idx:pull.end_idx + 1]
        cmd_vals = slice_data[cmd_col].dropna()
        if len(cmd_vals) > 0:
            summary.commanded_lambda = float(cmd_vals.mean())

    # Find leanest RPM
    lam_col = (column_map.get("wideband_lambda")
               or column_map.get("actual_lambda"))
    rpm_col = column_map.get("rpm")
    if lam_col and lam_col in df.columns and rpm_col and rpm_col in df.columns:
        slice_data = df.iloc[pull.start_idx:pull.end_idx + 1]
        lam_vals = slice_data[lam_col].dropna()
        if len(lam_vals) > 0:
            leanest_idx = lam_vals.values.argmax()
            summary.lambda_leanest_rpm = float(slice_data.iloc[leanest_idx][rpm_col])

    # Max KR RPM
    kr_col = column_map.get("knock_retard")
    if kr_col and kr_col in df.columns and rpm_col and rpm_col in df.columns:
        slice_data = df.iloc[pull.start_idx:pull.end_idx + 1]
        kr_vals = slice_data[kr_col].dropna()
        if len(kr_vals) > 0:
            max_kr_idx = kr_vals.values.argmax()
            summary.max_kr_rpm = float(slice_data.iloc[max_kr_idx][rpm_col])

    # Safety
    if safety_result:
        summary.safety_ok = not safety_result.stop_pull
        summary.safety_issues = [
            c.message for c in safety_result.conditions
            if c.severity.value in ("CRITICAL", "STOP PULL")
        ]

    # Diagnosis
    diagnoses = []

    if fuel_system_result and fuel_system_result.is_fuel_limited:
        diagnoses.append(
            "High-RPM fuel delivery requires attention before additional spark or boost."
        )

    if knock_result and knock_result.repeatable_knock_detected:
        diagnoses.append(
            "Repeatable knock detected. Reduce timing in affected RPM region."
        )

    if summary.fuel_pressure_drop_pct < -8:
        diagnoses.append(
            f"Fuel pressure dropped {abs(summary.fuel_pressure_drop_pct):.1f}%. "
            f"Investigate fuel system."
        )

    if summary.injector_duty_peak and summary.injector_duty_peak > 90:
        diagnoses.append(
            f"Inj duty at {summary.injector_duty_peak:.0f}% — approaching limit."
        )

    if boost_result and boost_result.is_belt_slip:
        diagnoses.append(
            "Belt slip suspected at high RPM."
        )

    summary.diagnosis = " ".join(diagnoses) if diagnoses else "Pull appears clean."

    return summary
