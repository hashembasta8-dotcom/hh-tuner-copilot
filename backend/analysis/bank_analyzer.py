"""
Bank-to-Bank Analyzer — Compares lambda readings between Bank 1 and Bank 2.

Persistent bank differences indicate mechanical issues (injector, exhaust leak,
sensor drift) rather than calibration errors. This prevents incorrectly correcting
the entire VE table for a problem affecting one bank.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class BankDifference:
    """Lambda difference between banks for a specific RPM range."""
    rpm_min: float
    rpm_max: float
    rpm_center: float
    avg_difference_pct: float     # positive = Bank 2 lean relative to Bank 1
    max_difference_pct: float
    samples: int
    bank1_avg_lambda: float
    bank2_avg_lambda: float
    warning: Optional[str] = None


@dataclass
class BankAnalysisResult:
    """Complete bank-to-bank analysis result."""
    differences: List[BankDifference]
    overall_avg_diff_pct: float
    overall_max_diff_pct: float
    persistent_lean_bank: Optional[str]  # "B1", "B2", or None
    persistent_lean_rpm_range: Optional[Tuple[float, float]]
    warnings: List[str]
    recommendation: Optional[str] = None

    def summary_text(self) -> str:
        lines = ["Bank-to-Bank Analysis", f"  Overall avg difference: {self.overall_avg_diff_pct:+.2f}%"]
        for d in self.differences:
            warning_flag = " ⚠️" if d.warning else ""
            lines.append(
                f"  {d.rpm_min:.0f}-{d.rpm_max:.0f} RPM: "
                f"{d.avg_difference_pct:+.2f}% "
                f"(max {d.max_difference_pct:+.2f}%) "
                f"[{d.samples} samples]{warning_flag}"
            )
        for w in self.warnings:
            lines.append(f"  WARNING: {w}")
        if self.recommendation:
            lines.append(f"  RECOMMENDATION: {self.recommendation}")
        return "\n".join(lines)


# Default RPM ranges for bank comparison
DEFAULT_RPM_RANGES = [
    (2000, 3000),
    (3000, 4000),
    (4000, 5000),
    (5000, 6000),
    (6000, 7000),
    (7000, 8000),
]

# Warning thresholds
WARN_DIFF_PCT = 2.0    # Warn if bank difference > 2%
CRIT_DIFF_PCT = 5.0    # Critical if bank difference > 5%


def analyze_bank_difference(
    df: pd.DataFrame,
    column_map: dict,
    rpm_ranges: Optional[List[Tuple[float, float]]] = None,
    min_samples: int = 10,
) -> BankAnalysisResult:
    """Analyze bank-to-bank lambda differences across RPM ranges.
    
    Args:
        df: Normalized datalog DataFrame
        column_map: HH param -> column name mapping
        rpm_ranges: List of (rpm_min, rpm_max) tuples to analyze
        min_samples: Minimum samples per range for valid analysis
    
    Returns:
        BankAnalysisResult with per-range differences and warnings
    """
    if rpm_ranges is None:
        rpm_ranges = DEFAULT_RPM_RANGES

    b1_col = (column_map.get("wideband_lambda")
              or column_map.get("actual_lambda"))
    b2_col = column_map.get("actual_lambda")  # second O2 sensor
    rpm_col = column_map.get("rpm")

    # Try explicit bank columns
    stft_b1 = column_map.get("stft_b1")
    stft_b2 = column_map.get("stft_b2")

    differences = []
    warnings = []
    persistent_lean_bank = None
    persistent_lean_range = None

    # Determine which columns to use for bank comparison
    # Priority: wideband B1 vs B2, then O2 sensors, then fuel trims
    use_lambda = False
    use_fuel_trim = False

    if b1_col and b2_col and b1_col in df.columns and b2_col in df.columns and b1_col != b2_col:
        use_lambda = True
    elif stft_b1 and stft_b2 and stft_b1 in df.columns and stft_b2 in df.columns:
        use_fuel_trim = True
    elif stft_b1 and stft_b1 in df.columns:
        # Only one bank available — can't do bank-to-bank
        return BankAnalysisResult(
            differences=[],
            overall_avg_diff_pct=0,
            overall_max_diff_pct=0,
            persistent_lean_bank=None,
            persistent_lean_rpm_range=None,
            warnings=["Only one bank lambda/fuel trim available. Bank-to-bank comparison not possible."],
            recommendation=None,
        )
    else:
        return BankAnalysisResult(
            differences=[],
            overall_avg_diff_pct=0,
            overall_max_diff_pct=0,
            persistent_lean_bank=None,
            persistent_lean_rpm_range=None,
            warnings=["No bank lambda or fuel trim channels found."],
            recommendation=None,
        )

    if not rpm_col or rpm_col not in df.columns:
        return BankAnalysisResult(
            differences=[],
            overall_avg_diff_pct=0,
            overall_max_diff_pct=0,
            persistent_lean_bank=None,
            persistent_lean_rpm_range=None,
            warnings=["No RPM channel found."],
            recommendation=None,
        )

    all_diffs = []

    for rpm_min, rpm_max in rpm_ranges:
        # Filter by RPM range
        rpm_mask = (df[rpm_col] >= rpm_min) & (df[rpm_col] < rpm_max)
        subset = df[rpm_mask]

        if len(subset) < min_samples:
            continue

        if use_lambda:
            b1_vals = subset[b1_col].dropna()
            b2_vals = subset[b2_col].dropna()
            # Align by index
            common_idx = b1_vals.index.intersection(b2_vals.index)
            if len(common_idx) < min_samples:
                continue
            b1_avg = float(b1_vals.loc[common_idx].mean())
            b2_avg = float(b2_vals.loc[common_idx].mean())
            # Calculate difference (B2 - B1) as percentage
            # In lambda: higher = leaner
            if b1_avg > 0:
                diff_pct = ((b2_avg - b1_avg) / b1_avg) * 100
            else:
                diff_pct = 0
            max_diff = float(((b2_vals.loc[common_idx] - b1_vals.loc[common_idx])
                              / b1_vals.loc[common_idx].abs().replace(0, 1)).abs().max() * 100)
        else:
            # Use fuel trims
            b1_vals = subset[stft_b1].dropna()
            common_idx = b1_vals.index
            if stft_b2 and stft_b2 in subset.columns:
                b2_vals = subset[stft_b2].dropna()
                common_idx = b1_vals.index.intersection(b2_vals.index)
                if len(common_idx) < min_samples:
                    continue
                b1_avg = float(b1_vals.loc[common_idx].mean())
                b2_avg = float(b2_vals.loc[common_idx].mean())
                diff_pct = b2_avg - b1_avg  # direct difference in fuel trim %
                max_diff = float(abs(b2_vals.loc[common_idx] - b1_vals.loc[common_idx]).max())
            else:
                # Can't compare without both banks
                continue

        # Determine warning
        warning = None
        if abs(diff_pct) >= CRIT_DIFF_PCT:
            warning = f"CRITICAL: {abs(diff_pct):.1f}% difference"
        elif abs(diff_pct) >= WARN_DIFF_PCT:
            warning = f"WARNING: {abs(diff_pct):.1f}% difference"

        diff = BankDifference(
            rpm_min=rpm_min,
            rpm_max=rpm_max,
            rpm_center=(rpm_min + rpm_max) / 2,
            avg_difference_pct=diff_pct,
            max_difference_pct=max_diff,
            samples=len(common_idx),
            bank1_avg_lambda=b1_avg if use_lambda else b1_avg,
            bank2_avg_lambda=b2_avg if use_lambda else 0,
            warning=warning,
        )
        differences.append(diff)
        all_diffs.append(diff_pct)

        if warning:
            warnings.append(
                f"Bank 2 {'lean' if diff_pct > 0 else 'rich'} "
                f"relative to Bank 1 by {abs(diff_pct):.1f}% "
                f"in {rpm_min:.0f}-{rpm_max:.0f} RPM range."
            )

    # Determine persistent lean condition
    if differences:
        # Find RPM range with worst imbalance
        worst = max(differences, key=lambda d: abs(d.avg_difference_pct))
        if abs(worst.avg_difference_pct) >= WARN_DIFF_PCT:
            persistent_lean_bank = "B2" if worst.avg_difference_pct > 0 else "B1"
            persistent_lean_range = (worst.rpm_min, worst.rpm_max)

    # Generate recommendation
    recommendation = None
    if persistent_lean_bank:
        high_rpm_diffs = [d for d in differences if d.rpm_min >= 5000 and d.warning]
        if high_rpm_diffs:
            recommendation = (
                f"Persistent Bank {persistent_lean_bank} lean condition at high RPM. "
                f"Investigate injector, exhaust leak, fuel delivery, sensor, or "
                f"mechanical issue before compensating globally."
            )
        else:
            recommendation = (
                f"Bank imbalance detected. Check for injector imbalance, "
                f"exhaust leak on Bank {persistent_lean_bank}, or sensor calibration."
            )

    overall_avg = float(np.mean(all_diffs)) if all_diffs else 0
    overall_max = float(np.max([abs(d) for d in all_diffs])) if all_diffs else 0

    return BankAnalysisResult(
        differences=differences,
        overall_avg_diff_pct=overall_avg,
        overall_max_diff_pct=overall_max,
        persistent_lean_bank=persistent_lean_bank,
        persistent_lean_rpm_range=persistent_lean_range,
        warnings=warnings,
        recommendation=recommendation,
    )
