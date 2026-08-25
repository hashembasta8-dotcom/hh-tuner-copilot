"""
Acceleration Calculator — Measures vehicle acceleration through speed ranges.

Standard ranges:
- 60-130 mph
- 100-200 km/h (62-124 mph)
- 100-160 km/h
- 160-200 km/h
- 60-100 mph
- 80-120 mph
- Custom ranges

Supports revision comparison to show exactly where gains were made.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


# Standard speed ranges (mph)
STANDARD_RANGES = {
    "60-130 mph": (60, 130),
    "100-200 km/h": (62.137, 124.274),
    "100-160 km/h": (62.137, 99.419),
    "160-200 km/h": (99.419, 124.274),
    "60-100 mph": (60, 100),
    "80-120 mph": (80, 120),
    "40-80 mph": (40, 80),
    "0-60 mph": (0, 60),
    "0-100 mph": (0, 100),
}


@dataclass
class SpeedSegment:
    """Acceleration through a specific speed sub-range."""
    speed_start: float
    speed_end: float
    time_seconds: float
    delta_seconds: float  # change vs previous revision


@dataclass
class AccelerationResult:
    """Acceleration measurement result."""
    range_name: str
    speed_start_mph: float
    speed_end_mph: float
    time_seconds: Optional[float] = None
    distance_feet: Optional[float] = None
    start_time: Optional[float] = None  # log timestamp
    end_time: Optional[float] = None
    start_rpm: Optional[float] = None
    end_rpm: Optional[float] = None
    gear_start: Optional[int] = None
    gear_end: Optional[int] = None

    # Revision comparison
    previous_time: Optional[float] = None
    improvement_seconds: Optional[float] = None
    improvement_pct: Optional[float] = None

    # Sub-range breakdown
    segments: List[SpeedSegment] = None

    def summary_text(self) -> str:
        lines = [f"{self.range_name}"]
        if self.time_seconds:
            lines.append(f"  Time: {self.time_seconds:.2f} sec")
        if self.previous_time:
            delta = self.time_seconds - self.previous_time
            lines.append(f"  Previous: {self.previous_time:.2f} sec")
            lines.append(f"  Delta: {delta:+.2f} sec ({self.improvement_pct:+.1f}%)")
        if self.gear_start and self.gear_end:
            lines.append(f"  Gear: {self.gear_start} -> {self.gear_end}")
        if self.start_rpm and self.end_rpm:
            lines.append(f"  RPM: {self.start_rpm:.0f} -> {self.end_rpm:.0f}")
        if self.segments:
            lines.append("  Breakdown:")
            for seg in self.segments:
                lines.append(f"    {seg.speed_start:.0f}-{seg.speed_end:.0f}: {seg.time_seconds:.2f}s "
                             f"({seg.delta_seconds:+.2f}s)")
        return "\n".join(lines)


def measure_acceleration(
    df: pd.DataFrame,
    column_map: dict,
    range_name: str = "100-200 km/h",
    custom_range: Optional[Tuple[float, float]] = None,
    unit: str = "mph",  # "mph" or "kmh"
) -> Optional[AccelerationResult]:
    """Measure acceleration through a speed range.
    
    Args:
        df: Normalized datalog DataFrame
        column_map: HH param -> column name mapping
        range_name: Name of the speed range to measure
        custom_range: Custom (start, end) in mph
        unit: Speed unit in the log ("mph" or "kmh")
    """
    speed_col = column_map.get("vehicle_speed")
    rpm_col = column_map.get("rpm")
    gear_col = column_map.get("current_gear")

    if not speed_col or speed_col not in df.columns:
        return None

    # Get speed range
    if custom_range:
        speed_start, speed_end = custom_range
        range_name = f"{speed_start}-{speed_end} custom"
    elif range_name in STANDARD_RANGES:
        speed_start, speed_end = STANDARD_RANGES[range_name]
    else:
        return None

    # Convert km/h to mph if needed
    if unit == "kmh":
        speed_start *= 0.621371
        speed_end *= 0.621371
        range_name = f"{speed_start/0.621371:.0f}-{speed_end/0.621371:.0f} km/h"

    speed_data = df[speed_col].dropna()
    if len(speed_data) < 10:
        return None

    # Find the first crossing of speed_start going up
    time_arr = df.index.values
    speed_arr = speed_data.values

    # Find start point
    start_mask = speed_arr >= speed_start
    start_indices = np.where(start_mask)[0]
    if len(start_indices) == 0:
        return None

    # Find the segment where speed crosses both thresholds
    best_start = None
    best_end = None
    best_duration = float("inf")

    for si in start_indices:
        # Find where speed reaches end speed after this start
        end_candidates = np.where(speed_arr[si:] >= speed_end)[0]
        if len(end_candidates) == 0:
            continue

        ei = si + end_candidates[0]
        duration = time_arr[ei] - time_arr[si]

        if 0.5 < duration < best_duration:
            best_start = si
            best_end = ei
            best_duration = duration

    if best_start is None or best_end is None:
        return None

    result = AccelerationResult(
        range_name=range_name,
        speed_start_mph=speed_start,
        speed_end_mph=speed_end,
        time_seconds=float(time_arr[best_end] - time_arr[best_start]),
        start_time=float(time_arr[best_start]),
        end_time=float(time_arr[best_end]),
    )

    # RPM at start and end
    if rpm_col and rpm_col in df.columns:
        result.start_rpm = float(df.iloc[best_start][rpm_col])
        result.end_rpm = float(df.iloc[best_end][rpm_col])

    # Gear at start and end
    if gear_col and gear_col in df.columns:
        try:
            result.gear_start = int(df.iloc[best_start][gear_col])
            result.gear_end = int(df.iloc[best_end][gear_col])
        except (ValueError, TypeError):
            pass

    # Sub-range breakdown (divide into 4 segments)
    total_speed_range = speed_end - speed_start
    segment_count = 4
    segment_speed_range = total_speed_range / segment_count

    result.segments = []
    for i in range(segment_count):
        seg_start_speed = speed_start + i * segment_speed_range
        seg_end_speed = speed_start + (i + 1) * segment_speed_range

        seg_start_mask = speed_arr >= seg_start_speed
        seg_end_mask = speed_arr >= seg_end_speed

        seg_start_indices = np.where(seg_start_mask)[0]
        seg_end_indices = np.where(seg_end_mask)[0]

        if len(seg_start_indices) > 0 and len(seg_end_indices) > 0:
            seg_start_idx = seg_start_indices[0]
            seg_end_idx = seg_end_indices[0]
            seg_time = float(time_arr[seg_end_idx] - time_arr[seg_start_idx])

            result.segments.append(SpeedSegment(
                speed_start=seg_start_speed,
                speed_end=seg_end_speed,
                time_seconds=seg_time,
                delta_seconds=0,  # filled in comparison
            ))

    return result


def compare_acceleration(
    current: AccelerationResult,
    previous: AccelerationResult,
) -> AccelerationResult:
    """Compare acceleration between two revisions."""
    if current.time_seconds and previous.time_seconds:
        current.previous_time = previous.time_seconds
        current.improvement_seconds = previous.time_seconds - current.time_seconds
        if previous.time_seconds > 0:
            current.improvement_pct = (
                current.improvement_seconds / previous.time_seconds * 100
            )

    # Compare segments
    if current.segments and previous.segments:
        for i, seg in enumerate(current.segments):
            if i < len(previous.segments):
                seg.delta_seconds = previous.segments[i].time_seconds - seg.time_seconds

    return current


def measure_all_ranges(
    df: pd.DataFrame,
    column_map: dict,
    unit: str = "mph",
) -> Dict[str, AccelerationResult]:
    """Measure acceleration for all standard ranges."""
    results = {}
    for range_name in STANDARD_RANGES:
        result = measure_acceleration(df, column_map, range_name, unit=unit)
        if result and result.time_seconds:
            results[range_name] = result
    return results
