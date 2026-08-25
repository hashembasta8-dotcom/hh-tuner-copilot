"""
WOT Pull Detector — Automatically detects Wide Open Throttle pulls in datalogs.

Detection logic:
- WOT starts when accelerator > 90% AND throttle > 80% AND RPM > 2000 for > 1.0s
- WOT ends when accelerator drops OR throttle closes OR gear changes OR RPM drops sharply
- Supports Mopar 86% effective WOT threshold
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class WTORConfig:
    """Configuration for WOT detection thresholds."""
    accelerator_threshold: float = 90.0    # % pedal position
    throttle_threshold: float = 80.0       # % throttle position
    mopar_throttle_threshold: float = 86.0  # Mopar effective WOT (different scaling)
    min_rpm: float = 2000.0                # Minimum RPM for WOT
    min_duration_sec: float = 1.0           # Minimum pull duration
    rpm_drop_threshold: float = 500.0       # RPM drop to end pull
    gear_change_ends_pull: bool = True
    min_samples_per_pull: int = 10          # Minimum data points for valid pull


@dataclass
class WOTPull:
    """A detected WOT pull with summary statistics."""
    pull_id: int
    start_time: float        # seconds
    end_time: float          # seconds
    duration_sec: float
    start_rpm: float
    end_rpm: float
    peak_rpm: float
    gear: Optional[int]
    samples: int
    accelerator_avg: float
    throttle_avg: float
    boost_peak: Optional[float] = None
    max_knock_retard: Optional[float] = None
    lambda_avg: Optional[float] = None
    lambda_leanest: Optional[float] = None
    fuel_pressure_min: Optional[float] = None
    fuel_pressure_start: Optional[float] = None
    iat_start: Optional[float] = None
    iat_end: Optional[float] = None
    spark_start: Optional[float] = None
    spark_end: Optional[float] = None
    injector_duty_peak: Optional[float] = None
    map_start: Optional[float] = None
    map_end: Optional[float] = None

    # Data slice indices
    start_idx: int = 0
    end_idx: int = 0

    @property
    def avg_rpm(self) -> float:
        return (self.start_rpm + self.end_rpm) / 2

    def summary_text(self) -> str:
        lines = [
            f"Pull #{self.pull_id}",
            f"  Time:     {self.start_time:.2f} - {self.end_time:.2f} sec",
            f"  Duration: {self.duration_sec:.2f} sec",
            f"  Gear:     {self.gear if self.gear else 'Unknown'}",
            f"  RPM:      {self.start_rpm:.0f} -> {self.end_rpm:.0f} (peak {self.peak_rpm:.0f})",
            f"  Throttle: {self.throttle_avg:.1f}% avg",
        ]
        if self.boost_peak is not None:
            lines.append(f"  Boost:    peak {self.boost_peak:.1f} psi")
        if self.max_knock_retard is not None:
            lines.append(f"  Max KR:   {self.max_knock_retard:.2f} deg")
        if self.lambda_avg is not None:
            lines.append(f"  Lambda:   avg {self.lambda_avg:.3f}, leanest {self.lambda_leanest:.3f}")
        if self.fuel_pressure_start and self.fuel_pressure_min:
            delta = ((self.fuel_pressure_min - self.fuel_pressure_start)
                     / self.fuel_pressure_start * 100)
            lines.append(f"  Fuel PSI: {self.fuel_pressure_start:.1f} -> {self.fuel_pressure_min:.1f} ({delta:+.1f}%)")
        if self.injector_duty_peak is not None:
            lines.append(f"  Inj Duty: peak {self.injector_duty_peak:.1f}%")
        if self.iat_start is not None and self.iat_end is not None:
            lines.append(f"  IAT2:     {self.iat_start:.0f} -> {self.iat_end:.0f} C")
        if self.spark_start is not None and self.spark_end is not None:
            lines.append(f"  Spark:    {self.spark_start:.1f} -> {self.spark_end:.1f} deg")
        return "\n".join(lines)


def detect_wot_pulls(
    df: pd.DataFrame,
    column_map: dict,
    config: Optional[WTORConfig] = None,
    use_mopar_threshold: bool = True,
) -> List[WOTPull]:
    """Detect WOT pulls from a normalized datalog DataFrame.
    
    Args:
        df: DataFrame with time index and normalized column names
        column_map: dict mapping HH param names to actual column names in df
        config: WOT detection configuration
        use_mopar_threshold: Use 86% throttle for Mopar vehicles
    
    Returns:
        List of detected WOTPull objects
    """
    if config is None:
        config = WTORConfig()

    pedal_col = column_map.get("accelerator_pedal")
    throttle_col = column_map.get("throttle_position")
    rpm_col = column_map.get("rpm")
    gear_col = column_map.get("current_gear")
    boost_col = column_map.get("boost_pressure") or column_map.get("map")
    kr_col = column_map.get("knock_retard")
    lambda_col = (column_map.get("wideband_lambda")
                  or column_map.get("actual_lambda")
                  or column_map.get("eq_ratio"))
    fp_col = column_map.get("fuel_pressure")
    iat2_col = column_map.get("iat2")
    spark_col = column_map.get("spark_advance")
    inj_col = column_map.get("injector_duty_cycle")
    map_col = column_map.get("map")
    speed_col = column_map.get("vehicle_speed")

    thresh = config.mopar_throttle_threshold if use_mopar_threshold else config.throttle_threshold

    # Build boolean WOT mask
    wot_mask = pd.Series(False, index=df.index)
    if pedal_col and pedal_col in df.columns:
        wot_mask = wot_mask | (df[pedal_col] >= config.accelerator_threshold)
    if throttle_col and throttle_col in df.columns:
        wot_mask = wot_mask | (df[throttle_col] >= thresh)
    if rpm_col and rpm_col in df.columns:
        wot_mask = wot_mask & (df[rpm_col] >= config.min_rpm)

    # If we have both pedal and throttle, require both
    if pedal_col and pedal_col in df.columns and throttle_col and throttle_col in df.columns:
        wot_mask = (
            (df[pedal_col] >= config.accelerator_threshold) &
            (df[throttle_col] >= thresh) &
            (df[rpm_col] >= config.min_rpm) if rpm_col and rpm_col in df.columns
            else wot_mask
        )

    # Extract WOT segments
    time_values = df.index.values
    wot_indices = np.where(wot_mask.values)[0]

    if len(wot_indices) == 0:
        return []

    # Group consecutive indices into pulls
    segments = []
    current_seg = [wot_indices[0]]

    for i in range(1, len(wot_indices)):
        gap = wot_indices[i] - wot_indices[i - 1]
        if gap <= 1:
            current_seg.append(wot_indices[i])
        else:
            segments.append(current_seg)
            current_seg = [wot_indices[i]]
    segments.append(current_seg)

    # Also check gear changes to split pulls
    if gear_col and gear_col in df.columns and config.gear_change_ends_pull:
        refined_segments = []
        for seg in segments:
            gears = df[gear_col].iloc[seg].values
            # Find gear change boundaries
            gear_changes = np.where(np.diff(gears) != 0)[0]
            if len(gear_changes) > 0:
                splits = [0] + list(gear_changes + 1) + [len(seg)]
                for j in range(len(splits) - 1):
                    sub_seg = seg[splits[j]:splits[j + 1]]
                    if len(sub_seg) >= config.min_samples_per_pull:
                        refined_segments.append(sub_seg)
            else:
                refined_segments.append(seg)
        segments = refined_segments

    # Build WOTPull objects
    pulls = []
    pull_id = 1

    for seg in segments:
        if len(seg) < config.min_samples_per_pull:
            continue

        start_idx = seg[0]
        end_idx = seg[-1]

        start_time = float(time_values[start_idx])
        end_time = float(time_values[end_idx])
        duration = end_time - start_time

        if duration < config.min_duration_sec:
            continue

        # Extract segment data
        seg_data = df.iloc[start_idx:end_idx + 1]

        # RPM
        start_rpm = float(seg_data[rpm_col].iloc[0]) if rpm_col and rpm_col in df.columns else 0
        end_rpm = float(seg_data[rpm_col].iloc[-1]) if rpm_col and rpm_col in df.columns else 0
        peak_rpm = float(seg_data[rpm_col].max()) if rpm_col and rpm_col in df.columns else 0

        # Gear
        gear = None
        if gear_col and gear_col in df.columns:
            try:
                gear = int(seg_data[gear_col].mode().iloc[0])
            except Exception:
                gear = None

        # Accelerator / Throttle
        acc_avg = float(seg_data[pedal_col].mean()) if pedal_col and pedal_col in df.columns else 0
        thr_avg = float(seg_data[throttle_col].mean()) if throttle_col and throttle_col in df.columns else 0

        # Build pull
        pull = WOTPull(
            pull_id=pull_id,
            start_time=start_time,
            end_time=end_time,
            duration_sec=duration,
            start_rpm=start_rpm,
            end_rpm=end_rpm,
            peak_rpm=peak_rpm,
            gear=gear,
            samples=len(seg),
            accelerator_avg=acc_avg,
            throttle_avg=thr_avg,
            start_idx=start_idx,
            end_idx=end_idx,
        )

        # Optional fields
        if boost_col and boost_col in df.columns:
            pull.boost_peak = float(seg_data[boost_col].max())

        if kr_col and kr_col in df.columns:
            pull.max_knock_retard = float(seg_data[kr_col].max())

        if lambda_col and lambda_col in df.columns:
            valid_lam = seg_data[lambda_col].dropna()
            if len(valid_lam) > 0:
                pull.lambda_avg = float(valid_lam.mean())
                pull.lambda_leanest = float(valid_lam.max())  # higher = leaner

        if fp_col and fp_col in df.columns:
            fp_data = seg_data[fp_col].dropna()
            if len(fp_data) > 0:
                pull.fuel_pressure_start = float(fp_data.iloc[0])
                pull.fuel_pressure_min = float(fp_data.min())

        if iat2_col and iat2_col in df.columns:
            iat_data = seg_data[iat2_col].dropna()
            if len(iat_data) > 0:
                pull.iat_start = float(iat_data.iloc[0])
                pull.iat_end = float(iat_data.iloc[-1])

        if spark_col and spark_col in df.columns:
            sp_data = seg_data[spark_col].dropna()
            if len(sp_data) > 0:
                pull.spark_start = float(sp_data.iloc[0])
                pull.spark_end = float(sp_data.iloc[-1])

        if inj_col and inj_col in df.columns:
            pull.injector_duty_peak = float(seg_data[inj_col].max())

        if map_col and map_col in df.columns:
            map_data = seg_data[map_col].dropna()
            if len(map_data) > 0:
                pull.map_start = float(map_data.iloc[0])
                pull.map_end = float(map_data.iloc[-1])

        pulls.append(pull)
        pull_id += 1

    return pulls


def get_pull_data_slice(
    df: pd.DataFrame, pull: WOTPull, pad_seconds: float = 0.5
) -> pd.DataFrame:
    """Get the DataFrame slice for a specific pull with optional padding."""
    time_values = df.index.values

    # Find indices within the time range
    mask = (time_values >= pull.start_time - pad_seconds) & \
           (time_values <= pull.end_time + pad_seconds)

    return df.loc[mask]
