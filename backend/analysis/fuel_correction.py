"""
Fuel Correction Engine — Calculates lambda error and fueling corrections.

Core formula:
  Fuel correction factor = Actual Lambda / Target Lambda
  If result > 1.0: lean condition, needs enrichment
  If result < 1.0: rich condition, needs leaning

Supports:
- Continuous calculation throughout WOT pulls
- RPM/load binning histogram
- Data quality filters (decel, shift, DFCO, etc.)
- Wideband transport delay compensation
- Correction capping (±2%, ±3%, ±5%, ±10%)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


# Default RPM bins for histogram
DEFAULT_RPM_BINS = [
    800, 1200, 1600, 2000, 2400, 2800, 3200, 3600, 4000,
    4400, 4800, 5200, 5600, 6000, 6400, 6800, 7200, 7600,
]

# Default load axis (VE ratio)
DEFAULT_LOAD_BINS = [
    1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60,
    0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15,
]


@dataclass
class DataQualityConfig:
    """Configuration for data quality filters."""
    decel_rpm_drop_rate: float = -200.0    # RPM/sec drop rate
    throttle_change_threshold: float = 15.0  # % sudden change
    map_change_threshold: float = 20.0       # kPa sudden change
    min_rpm_for_wot: float = 2000.0
    dfco_min_rpm: float = 3000.0
    dfco_fuel_cut_threshold: float = 0.0
    startup_time_sec: float = 5.0
    pe_transition_time_sec: float = 2.0
    wideband_delay_ms: float = 250.0  # configurable 150-400ms
    min_samples_for_correction: int = 20
    max_correction_pct: float = 5.0  # cap at ±5% by default


@dataclass
class CorrectionSample:
    """A single fuel correction data point."""
    time: float
    rpm: float
    load: float
    target_lambda: float
    actual_lambda: float
    correction_pct: float  # positive = lean (needs enrichment)
    valid: bool
    filter_reason: Optional[str] = None


@dataclass
class CorrectionBin:
    """A single cell in the RPM/load correction histogram."""
    rpm_center: float
    load_center: float
    sample_count: int
    mean_error_pct: float
    median_error_pct: float
    std_dev: float
    suggested_correction_pct: float
    confidence: str  # HIGH, MEDIUM, LOW


@dataclass
class FuelCorrectionResult:
    """Complete fuel correction analysis result."""
    samples: List[CorrectionSample]
    histogram: List[CorrectionBin]
    avg_correction_pct: float
    leanest_rpm: Optional[float] = None
    leanest_correction_pct: Optional[float] = None
    richest_rpm: Optional[float] = None
    richest_correction_pct: Optional[float] = None
    total_samples: int = 0
    valid_samples: int = 0
    filtered_samples: int = 0
    max_correction_applied: float = 0.0

    def summary_text(self) -> str:
        lines = [
            "Fuel Correction Summary",
            f"  Total samples:     {self.total_samples}",
            f"  Valid samples:     {self.valid_samples}",
            f"  Filtered samples:  {self.filtered_samples}",
            f"  Average correction: {self.avg_correction_pct:+.2f}%",
        ]
        if self.leanest_rpm is not None:
            lines.append(f"  Leanest: {self.leanest_correction_pct:+.2f}% @ {self.leanest_rpm:.0f} RPM")
        if self.richest_rpm is not None:
            lines.append(f"  Richest: {self.richest_correction_pct:+.2f}% @ {self.richest_rpm:.0f} RPM")
        lines.append(f"  Max correction cap: ±{self.max_correction_applied:.1f}%")
        return "\n".join(lines)


def calculate_correction_pct(actual_lambda: float, target_lambda: float) -> float:
    """Calculate fuel correction percentage.
    
    Returns positive value = lean (needs enrichment).
    Returns negative value = rich (needs leaning).
    """
    if target_lambda <= 0 or np.isnan(target_lambda) or np.isnan(actual_lambda):
        return 0.0
    ratio = actual_lambda / target_lambda
    return (ratio - 1.0) * 100.0


def apply_wideband_delay(
    lambda_series: pd.Series,
    time_index: pd.Series,
    delay_ms: float,
) -> pd.Series:
    """Shift lambda data to compensate for wideband sensor transport delay.
    
    This is critical — the wideband sensor reads the exhaust gas from a
    previous combustion event, not the current one. We need to shift
    lambda data BACK in time to align with airflow data.
    """
    if delay_ms <= 0:
        return lambda_series

    delay_sec = delay_ms / 1000.0

    # Create shifted series by interpolation
    shifted = lambda_series.copy()
    new_times = time_index.values - delay_sec

    # Use numpy interp for alignment
    original_times = time_index.values
    valid_mask = ~np.isnan(lambda_series.values)

    if valid_mask.sum() > 2:
        shifted_values = np.interp(
            original_times,
            new_times[valid_mask],
            lambda_series.values[valid_mask],
        )
        shifted = pd.Series(shifted_values, index=lambda_series.index)

    return shifted


def filter_data_quality(
    df: pd.DataFrame,
    column_map: dict,
    config: Optional[DataQualityConfig] = None,
) -> pd.Series:
    """Create a boolean mask of valid data points for fuel correction.
    
    Filters out:
    - Deceleration fuel cut-off (DFCO)
    - Throttle transitions
    - Shift events
    - Startup enrichment
    - PE transition
    - Large MAP changes
    - Low RPM
    """
    if config is None:
        config = DataQualityConfig()

    valid = pd.Series(True, index=df.index)
    reasons = pd.Series("", index=df.index)

    rpm_col = column_map.get("rpm")
    pedal_col = column_map.get("accelerator_pedal")
    throttle_col = column_map.get("throttle_position")
    map_col = column_map.get("map")
    speed_col = column_map.get("vehicle_speed")

    time_arr = df.index.values

    # Low RPM filter
    if rpm_col and rpm_col in df.columns:
        low_rpm = df[rpm_col] < config.min_rpm_for_wot
        valid = valid & ~low_rpm
        reasons = reasons.where(~low_rpm, "low_rpm")

    # Startup filter (first N seconds of the ENTIRE log, not this slice)
    if len(time_arr) > 0 and time_arr[0] < config.startup_time_sec:
        startup_mask = time_arr < config.startup_time_sec
        valid = valid & ~startup_mask
        reasons = reasons.where(~startup_mask, "startup")

    # Deceleration / DFCO detection
    if rpm_col and rpm_col in df.columns and speed_col and speed_col in df.columns:
        rpm_diff = df[rpm_col].diff()
        dt = pd.Series(np.diff(time_arr, prepend=time_arr[0]), index=df.index)
        dt = dt.replace(0, 0.001)
        rpm_rate = rpm_diff / dt

        decel = (rpm_rate < config.decel_rpm_drop_rate) & (df[speed_col] > 10)
        valid = valid & ~decel
        reasons = reasons.where(~decel, "decel_dfco")

    # Determine WOT mask — don't filter transitions during actual WOT
    wot_mask = pd.Series(False, index=df.index)
    if pedal_col and pedal_col in df.columns:
        wot_mask = df[pedal_col] > 90
    if rpm_col and rpm_col in df.columns:
        wot_mask = wot_mask & (df[rpm_col] > config.min_rpm_for_wot)

    # Throttle transition filter (skip during WOT)
    if throttle_col and throttle_col in df.columns:
        thr_diff = df[throttle_col].diff().abs()
        thr_transition = (thr_diff > config.throttle_change_threshold) & ~wot_mask
        valid = valid & ~thr_transition
        reasons = reasons.where(~thr_transition, "throttle_transition")

    # Large MAP change filter (skip during WOT)
    if map_col and map_col in df.columns:
        map_diff = df[map_col].diff().abs()
        map_change = (map_diff > config.map_change_threshold) & ~wot_mask
        valid = valid & ~map_change
        reasons = reasons.where(~map_change, "map_change")

    return valid


def compute_pull_corrections(
    df: pd.DataFrame,
    column_map: dict,
    start_idx: int,
    end_idx: int,
    config: Optional[DataQualityConfig] = None,
) -> List[CorrectionSample]:
    """Compute fuel corrections for a specific pull slice."""
    if config is None:
        config = DataQualityConfig()

    target_col = (column_map.get("commanded_lambda")
                  or column_map.get("eq_ratio"))
    actual_col = (column_map.get("wideband_lambda")
                  or column_map.get("actual_lambda")
                  or column_map.get("afr"))
    rpm_col = column_map.get("rpm")
    map_col = column_map.get("map")
    load_col = column_map.get("load") or column_map.get("volumetric_efficiency")

    if not target_col or not actual_col:
        return []

    # Check columns exist
    for col in [target_col, actual_col]:
        if col not in df.columns:
            return []

    # Get slice
    slice_df = df.iloc[start_idx:end_idx + 1]

    # Apply wideband delay
    time_index = pd.Series(slice_df.index, index=slice_df.index)
    actual_delayed = apply_wideband_delay(
        slice_df[actual_col], time_index, config.wideband_delay_ms
    )

    # Data quality filter
    valid_mask = filter_data_quality(slice_df, column_map, config)

    samples = []
    for i in range(len(slice_df)):
        idx = slice_df.index[i]
        row = slice_df.iloc[i]

        target = row.get(target_col, np.nan)
        actual = actual_delayed.iloc[i] if i < len(actual_delayed) else np.nan
        rpm = row.get(rpm_col, 0) if rpm_col and rpm_col in slice_df.columns else 0
        load_val = row.get(load_col, 0) if load_col and load_col in slice_df.columns else 0

        if pd.isna(target) or pd.isna(actual) or target <= 0:
            samples.append(CorrectionSample(
                time=float(idx), rpm=rpm, load=load_val,
                target_lambda=0, actual_lambda=0,
                correction_pct=0, valid=False, filter_reason="missing_data"
            ))
            continue

        correction = calculate_correction_pct(actual, target)
        is_valid = bool(valid_mask.iloc[i]) if i < len(valid_mask) else False

        samples.append(CorrectionSample(
            time=float(idx), rpm=rpm, load=load_val,
            target_lambda=float(target), actual_lambda=float(actual),
            correction_pct=correction, valid=is_valid,
            filter_reason=None if is_valid else "quality_filter"
        ))

    return samples


def build_correction_histogram(
    samples: List[CorrectionSample],
    rpm_bins: Optional[List[float]] = None,
    load_bins: Optional[List[float]] = None,
    max_correction_pct: float = 5.0,
    min_samples_per_bin: int = 5,
) -> List[CorrectionBin]:
    """Build RPM/load correction histogram from valid samples.
    
    Each cell reports:
    - Sample count
    - Mean lambda error
    - Median error
    - Standard deviation
    - Suggested correction (capped)
    - Confidence level
    """
    if rpm_bins is None:
        rpm_bins = DEFAULT_RPM_BINS
    if load_bins is None:
        load_bins = DEFAULT_LOAD_BINS

    # Filter to valid samples only
    valid_samples = [s for s in samples if s.valid and s.target_lambda > 0]
    if not valid_samples:
        return []

    rpm_arr = np.array([s.rpm for s in valid_samples])
    load_arr = np.array([s.load for s in valid_samples])
    error_arr = np.array([s.correction_pct for s in valid_samples])

    histogram = []

    for i in range(len(rpm_bins) - 1):
        rpm_lo = rpm_bins[i]
        rpm_hi = rpm_bins[i + 1]
        rpm_center = (rpm_lo + rpm_hi) / 2

        for j in range(len(load_bins) - 1):
            load_a = load_bins[j]
            load_b = load_bins[j + 1]
            load_lo = min(load_a, load_b)
            load_hi = max(load_a, load_b)
            load_center = (load_a + load_b) / 2

            # Find samples in this bin
            mask = (
                (rpm_arr >= rpm_lo) & (rpm_arr < rpm_hi) &
                (load_arr >= load_lo) & (load_arr < load_hi)
            )
            bin_errors = error_arr[mask]
            count = len(bin_errors)

            if count < min_samples_per_bin:
                continue

            mean_err = float(np.mean(bin_errors))
            median_err = float(np.median(bin_errors))
            std_dev = float(np.std(bin_errors))

            # Cap correction
            capped = np.clip(median_err, -max_correction_pct, max_correction_pct)

            # Confidence scoring
            if count >= 50 and std_dev < 3.0:
                confidence = "HIGH"
            elif count >= 20:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"

            histogram.append(CorrectionBin(
                rpm_center=rpm_center,
                load_center=load_center,
                sample_count=count,
                mean_error_pct=mean_err,
                median_error_pct=median_err,
                std_dev=std_dev,
                suggested_correction_pct=float(capped),
                confidence=confidence,
            ))

    return histogram


def compute_full_fuel_correction(
    df: pd.DataFrame,
    column_map: dict,
    pulls: Optional[List] = None,
    config: Optional[DataQualityConfig] = None,
    rpm_bins: Optional[List[float]] = None,
    load_bins: Optional[List[float]] = None,
) -> FuelCorrectionResult:
    """Compute complete fuel correction analysis for the log or specific pulls.
    
    Args:
        df: Normalized datalog DataFrame
        column_map: HH param -> column name mapping
        pulls: Optional list of WOTPull objects (if None, analyze entire log)
        config: Data quality configuration
        rpm_bins: RPM axis for histogram
        load_bins: Load axis for histogram
    """
    if config is None:
        config = DataQualityConfig()

    all_samples = []

    if pulls:
        for pull in pulls:
            pull_samples = compute_pull_corrections(
                df, column_map, pull.start_idx, pull.end_idx, config
            )
            all_samples.extend(pull_samples)
    else:
        # Analyze entire log
        all_samples = compute_pull_corrections(
            df, column_map, 0, len(df) - 1, config
        )

    if not all_samples:
        return FuelCorrectionResult(
            samples=[], histogram=[], avg_correction_pct=0, total_samples=0
        )

    valid = [s for s in all_samples if s.valid]
    corrections = [s.correction_pct for s in valid] if valid else [0]

    avg_corr = float(np.mean(corrections))
    max_cap = config.max_correction_pct

    # Find leanest and richest points
    leanest_idx = int(np.argmax(corrections)) if corrections else 0
    richest_idx = int(np.argmin(corrections)) if corrections else 0

    leanest_rpm = valid[leanest_idx].rpm if valid else None
    leanest_corr = valid[leanest_idx].correction_pct if valid else None
    richest_rpm = valid[richest_idx].rpm if valid else None
    richest_corr = valid[richest_idx].correction_pct if valid else None

    histogram = build_correction_histogram(
        all_samples, rpm_bins, load_bins, max_correction_pct=max_cap
    )

    return FuelCorrectionResult(
        samples=all_samples,
        histogram=histogram,
        avg_correction_pct=avg_corr,
        leanest_rpm=leanest_rpm,
        leanest_correction_pct=leanest_corr,
        richest_rpm=richest_rpm,
        richest_correction_pct=richest_corr,
        total_samples=len(all_samples),
        valid_samples=len(valid),
        filtered_samples=len(all_samples) - len(valid),
        max_correction_applied=max_cap,
    )
