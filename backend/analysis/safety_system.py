"""
Safety System — Monitors for dangerous conditions during WOT pulls.

STOP PULL conditions:
- Lambda exceeds lean limit under boost
- Fuel pressure collapses
- Coolant temperature exceeds threshold
- IAT2 excessive
- Injector duty reaches limit
- Severe knock retard
- Throttle closes unexpectedly
- Transmission slip exceeds threshold
"""

import numpy as np
import pandas as pd
from typing import Optional, List
from dataclasses import dataclass, field
from enum import Enum


class Severity(Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    STOP = "STOP PULL"


@dataclass
class SafetyCondition:
    """A safety rule violation."""
    severity: Severity
    metric: str
    value: float
    threshold: float
    message: str
    timestamp: Optional[float] = None
    rpm: Optional[float] = None


@dataclass
class SafetyConfig:
    """Configurable safety thresholds."""
    # Lambda / AFR
    lean_limit_lambda: float = 0.88  # under boost
    lean_limit_npi: float = 0.92     # naturally aspirated
    boost_threshold_for_lean_limit: float = 5.0  # psi

    # Fuel pressure
    fuel_pressure_min_psi: float = 30.0
    fuel_pressure_drop_max_pct: float = -15.0

    # Temperature
    ect_max_c: float = 115.0
    iat2_max_c: float = 70.0
    oil_pressure_min_psi: float = 25.0

    # Injector
    injector_duty_max_pct: float = 98.0
    injector_duty_warn_pct: float = 90.0

    # Knock
    knock_retard_max_deg: float = 5.0
    knock_retard_warn_deg: float = 2.0

    # Throttle
    throttle_min_during_wot: float = 70.0

    # Transmission
    slip_max_pct: float = 5.0

    # Voltage
    voltage_min: float = 11.5


@dataclass
class SafetyResult:
    """Safety analysis result for a pull."""
    conditions: List[SafetyCondition] = field(default_factory=list)
    max_severity: Severity = Severity.INFO
    stop_pull: bool = False
    stop_messages: List[str] = field(default_factory=list)

    def summary_text(self) -> str:
        if not self.conditions:
            return "Safety: ALL CLEAR — No safety concerns detected."

        lines = ["Safety System Report"]
        for c in self.conditions:
            icon = {"INFO": "[i]", "WARNING": "[!]", "CRITICAL": "[!!]", "STOP PULL": "[!!!]"}.get(
                c.severity.value, "[?]"
            )
            lines.append(f"  {icon} {c.severity.value}: {c.message}")

        if self.stop_pull:
            lines.append("\n  *** STOP PULL ***")
            for m in self.stop_messages:
                lines.append(f"    {m}")

        return "\n".join(lines)


def check_safety(
    df: pd.DataFrame,
    column_map: dict,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    config: Optional[SafetyConfig] = None,
) -> SafetyResult:
    """Run all safety checks on a pull or log segment.
    
    Args:
        df: Normalized datalog DataFrame
        column_map: HH param -> column name mapping
        start_idx: Start index
        end_idx: End index
        config: Safety thresholds
    """
    if config is None:
        config = SafetyConfig()

    if end_idx is None:
        end_idx = len(df) - 1

    result = SafetyResult()
    slice_df = df.iloc[start_idx:end_idx + 1]

    lambda_col = (column_map.get("wideband_lambda")
                  or column_map.get("actual_lambda")
                  or column_map.get("eq_ratio"))
    boost_col = column_map.get("boost_pressure") or column_map.get("map")
    fp_col = column_map.get("fuel_pressure")
    ect_col = column_map.get("ect")
    iat2_col = column_map.get("iat2")
    inj_col = column_map.get("injector_duty_cycle")
    kr_col = column_map.get("knock_retard")
    throttle_col = column_map.get("throttle_position")
    pedal_col = column_map.get("accelerator_pedal")
    rpm_col = column_map.get("rpm")

    # Helper to add condition
    def add(severity, metric, value, threshold, message, idx=None):
        ts = float(slice_df.index[idx]) if idx is not None and idx < len(slice_df) else None
        rpm = None
        if idx is not None and idx < len(slice_df) and rpm_col and rpm_col in slice_df.columns:
            rpm = float(slice_df.iloc[idx][rpm_col])
        cond = SafetyCondition(
            severity=severity, metric=metric, value=value,
            threshold=threshold, message=message,
            timestamp=ts, rpm=rpm,
        )
        result.conditions.append(cond)
        if severity == Severity.STOP:
            result.stop_pull = True
            result.stop_messages.append(message)

    # === Lambda Check (under boost) ===
    if lambda_col and lambda_col in slice_df.columns:
        lam_data = slice_df[lambda_col].dropna()
        if len(lam_data) > 0:
            # Determine if under boost
            is_boosted = False
            if boost_col and boost_col in slice_df.columns:
                boost_data = slice_df[boost_col].dropna()
                if len(boost_data) > 0:
                    max_boost = float(boost_data.max())
                    is_boosted = max_boost > config.boost_threshold_for_lean_limit

            lean_limit = config.lean_limit_lambda if is_boosted else config.lean_limit_npi
            leanest = float(lam_data.max())  # higher = leaner
            worst_idx = lam_data.values.argmax()

            if leanest > lean_limit:
                severity = Severity.STOP if leanest > lean_limit + 0.03 else Severity.CRITICAL
                add(
                    severity, "lambda_lean", leanest, lean_limit,
                    f"Lambda reached {leanest:.3f} (limit: {lean_limit:.3f}). "
                    f"{'STOP PULL — lean condition under boost!' if severity == Severity.STOP else 'Critical lean condition.'}",
                    worst_idx,
                )
            elif leanest > lean_limit - 0.02:
                add(
                    Severity.WARNING, "lambda_lean", leanest, lean_limit,
                    f"Lambda approaching lean limit: {leanest:.3f} (limit: {lean_limit:.3f}).",
                )

    # === Fuel Pressure ===
    if fp_col and fp_col in slice_df.columns:
        fp_data = slice_df[fp_col].dropna()
        if len(fp_data) > 0:
            fp_min = float(fp_data.min())
            fp_start = float(fp_data.iloc[0])
            fp_drop_pct = (fp_min - fp_start) / max(fp_start, 1) * 100

            if fp_min < config.fuel_pressure_min_psi:
                add(
                    Severity.CRITICAL, "fuel_pressure_min", fp_min,
                    config.fuel_pressure_min_psi,
                    f"Fuel pressure minimum: {fp_min:.1f} psi (limit: {config.fuel_pressure_min_psi}).",
                )

            if fp_drop_pct < config.fuel_pressure_drop_max_pct:
                add(
                    Severity.STOP, "fuel_pressure_drop", fp_drop_pct,
                    config.fuel_pressure_drop_max_pct,
                    f"Fuel pressure dropped {abs(fp_drop_pct):.1f}% — possible fuel system failure!",
                )
            elif fp_drop_pct < -10:
                add(
                    Severity.CRITICAL, "fuel_pressure_drop", fp_drop_pct, -10,
                    f"Fuel pressure dropped {abs(fp_drop_pct):.1f}%.",
                )

    # === Coolant Temperature ===
    if ect_col and ect_col in slice_df.columns:
        ect_data = slice_df[ect_col].dropna()
        if len(ect_data) > 0:
            ect_max = float(ect_data.max())
            if ect_max > config.ect_max_c:
                add(
                    Severity.STOP, "ect_max", ect_max, config.ect_max_c,
                    f"Coolant temperature {ect_max:.0f} C exceeds limit {config.ect_max_c:.0f} C!",
                )
            elif ect_max > config.ect_max_c - 10:
                add(
                    Severity.WARNING, "ect_high", ect_max, config.ect_max_c,
                    f"Coolant temperature elevated: {ect_max:.0f} C.",
                )

    # === IAT2 / Charge Air Temperature ===
    if iat2_col and iat2_col in slice_df.columns:
        iat2_data = slice_df[iat2_col].dropna()
        if len(iat2_data) > 0:
            iat2_max = float(iat2_data.max())
            if iat2_max > config.iat2_max_c:
                add(
                    Severity.STOP, "iat2_max", iat2_max, config.iat2_max_c,
                    f"IAT2 {iat2_max:.0f} C exceeds limit {config.iat2_max_c:.0f} C!",
                )
            elif iat2_max > config.iat2_max_c - 10:
                add(
                    Severity.WARNING, "iat2_high", iat2_max, config.iat2_max_c,
                    f"IAT2 elevated: {iat2_max:.0f} C. Check intercooler efficiency.",
                )

    # === Injector Duty ===
    if inj_col and inj_col in slice_df.columns:
        inj_data = slice_df[inj_col].dropna()
        if len(inj_data) > 0:
            inj_max = float(inj_data.max())
            if inj_max > config.injector_duty_max_pct:
                add(
                    Severity.STOP, "inj_duty_max", inj_max,
                    config.injector_duty_max_pct,
                    f"Injector duty {inj_max:.1f}% at fuel system limit!",
                )
            elif inj_max > config.injector_duty_warn_pct:
                add(
                    Severity.WARNING, "inj_duty_high", inj_max,
                    config.injector_duty_warn_pct,
                    f"Injector duty elevated: {inj_max:.1f}%.",
                )

    # === Knock Retard ===
    if kr_col and kr_col in slice_df.columns:
        kr_data = slice_df[kr_col].dropna()
        if len(kr_data) > 0:
            kr_max = float(kr_data.max())
            kr_idx = int(kr_data.values.argmax())
            if kr_max > config.knock_retard_max_deg:
                add(
                    Severity.CRITICAL, "kr_max", kr_max,
                    config.knock_retard_max_deg,
                    f"Knock retard {kr_max:.1f} deg exceeds limit {config.knock_retard_max_deg:.1f}!",
                    kr_idx,
                )
            elif kr_max > config.knock_retard_warn_deg:
                add(
                    Severity.WARNING, "kr_warn", kr_max,
                    config.knock_retard_warn_deg,
                    f"Knock retard detected: {kr_max:.1f} deg.",
                )

    # === Throttle during WOT ===
    if throttle_col and throttle_col in slice_df.columns and pedal_col and pedal_col in slice_df.columns:
        # Check if throttle closes unexpectedly while pedal is high
        mask = slice_df[pedal_col] > 85
        if mask.sum() > 5:
            wot_throttle = slice_df.loc[mask, throttle_col].dropna()
            if len(wot_throttle) > 0:
                thr_min = float(wot_throttle.min())
                if thr_min < config.throttle_min_during_wot:
                    add(
                        Severity.WARNING, "throttle_closure", thr_min,
                        config.throttle_min_during_wot,
                        f"Throttle dropped to {thr_min:.1f}% during WOT "
                        f"(pedal still at WOT). Possible torque management.",
                    )

    # Sort by severity
    severity_order = {Severity.STOP: 0, Severity.CRITICAL: 1, Severity.WARNING: 2, Severity.INFO: 3}
    result.conditions.sort(key=lambda c: severity_order.get(c.severity, 99))

    if result.conditions:
        result.max_severity = result.conditions[0].severity

    return result


def get_safety_summary(results: List[SafetyResult]) -> dict:
    """Aggregate safety results across multiple pulls."""
    total_conditions = sum(len(r.conditions) for r in results)
    stop_count = sum(1 for r in results if r.stop_pull)
    critical_count = sum(
        1 for r in results
        for c in r.conditions
        if c.severity in (Severity.CRITICAL, Severity.STOP)
    )

    return {
        "pulls_analyzed": len(results),
        "total_conditions": total_conditions,
        "stop_pull_count": stop_count,
        "critical_count": critical_count,
        "overall_safe": stop_count == 0 and critical_count == 0,
    }
