"""
Knock Analyzer — Classifies and analyzes knock retard events.

Beyond simply reporting maximum KR, this module:
- Classifies events across multiple pulls
- Detects repeatable knock in same RPM/load region
- Identifies heat-related knock patterns
- Detects gear-dependent knock
- Identifies cylinder-specific issues
- Flags possible false knock from shifts/driveline shock
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum


class KnockClassification(Enum):
    ISOLATED = "Isolated Event"
    REPEATABLE = "Repeatable Knock"
    HEAT_RELATED = "Heat-Related"
    GEAR_DEPENDENT = "Gear-Dependent"
    CYLINDER_SPECIFIC = "Cylinder-Specific"
    FALSE_KNOCK = "Possible False Knock"


@dataclass
class KnockEvent:
    """A single knock event within a pull."""
    pull_id: int
    time: float
    rpm: float
    kr_degrees: float
    spark_advance: float
    gear: Optional[int]
    iat: Optional[float]
    iat2: Optional[float]
    ect: Optional[float]
    load: Optional[float]
    lambda_val: Optional[float]
    is_shift_event: bool = False
    cylinder: Optional[int] = None


@dataclass
class KnockCluster:
    """A group of related knock events (same RPM region across pulls)."""
    classification: KnockClassification
    rpm_min: float
    rpm_max: float
    rpm_center: float
    kr_peak: float
    kr_average: float
    occurs_in_pulls: List[int]
    occurrence_count: int
    total_samples: int
    description: str
    severity: str  # "LOW", "MEDIUM", "HIGH", "CRITICAL"


@dataclass
class KnockAnalysisResult:
    """Complete knock analysis result."""
    max_kr_overall: float = 0.0
    max_kr_rpm: Optional[float] = None
    max_kr_pull: Optional[int] = None

    clusters: List[KnockCluster] = field(default_factory=list)
    individual_events: List[KnockEvent] = field(default_factory=list)

    repeatable_knock_detected: bool = False
    heat_related_knock_detected: bool = False
    cylinder_specific_detected: bool = False
    possible_false_knock_detected: bool = False

    total_knock_events: int = 0
    pulls_analyzed: int = 0
    recommendations: List[str] = field(default_factory=list)

    def summary_text(self) -> str:
        lines = [
            "Knock Analysis",
            f"  Pulls analyzed:    {self.pulls_analyzed}",
            f"  Total KR events:   {self.total_knock_events}",
            f"  Max KR overall:    {self.max_kr_overall:.2f} deg"
            + (f" @ {self.max_kr_rpm:.0f} RPM (Pull #{self.max_kr_pull})"
               if self.max_kr_rpm else ""),
        ]

        if self.clusters:
            lines.append("\n  Knock Classifications:")
            for c in self.clusters:
                lines.append(
                    f"    [{c.severity}] {c.classification.value}: "
                    f"{c.rpm_min:.0f}-{c.rpm_max:.0f} RPM, "
                    f"peak {c.kr_peak:.2f} deg, "
                    f"{c.occurrence_count} pull(s)"
                )
                lines.append(f"      {c.description}")

        for r in self.recommendations:
            lines.append(f"\n  RECOMMENDATION: {r}")

        return "\n".join(lines)


def detect_knock_events(
    df: pd.DataFrame,
    column_map: dict,
    kr_threshold: float = 0.5,
) -> List[KnockEvent]:
    """Find all knock retard events in a datalog.
    
    Args:
        df: Normalized datalog DataFrame
        column_map: HH param -> column name mapping
        kr_threshold: Minimum KR in degrees to consider as an event
    """
    kr_col = column_map.get("knock_retard")
    rpm_col = column_map.get("rpm")
    spark_col = column_map.get("spark_advance")
    gear_col = column_map.get("current_gear")
    iat_col = column_map.get("iat")
    iat2_col = column_map.get("iat2")
    ect_col = column_map.get("ect")
    load_col = column_map.get("load")
    lambda_col = (column_map.get("wideband_lambda")
                  or column_map.get("actual_lambda"))
    pedal_col = column_map.get("accelerator_pedal")
    speed_col = column_map.get("vehicle_speed")

    events = []

    if not kr_col or kr_col not in df.columns:
        return events

    # Find rows where KR exceeds threshold
    kr_mask = df[kr_col] > kr_threshold
    kr_indices = kr_mask[kr_mask].index

    for idx in kr_indices:
        row_idx = df.index.get_loc(idx)

        kr_val = float(df.loc[idx, kr_col])
        rpm_val = float(df.loc[idx, rpm_col]) if rpm_col and rpm_col in df.columns else 0
        spark_val = float(df.loc[idx, spark_col]) if spark_col and spark_col in df.columns else 0
        gear_val = int(df.loc[idx, gear_col]) if gear_col and gear_col in df.columns else None
        iat_val = float(df.loc[idx, iat_col]) if iat_col and iat_col in df.columns else None
        iat2_val = float(df.loc[idx, iat2_col]) if iat2_col and iat2_col in df.columns else None
        ect_val = float(df.loc[idx, ect_col]) if ect_col and ect_col in df.columns else None
        load_val = float(df.loc[idx, load_col]) if load_col and load_col in df.columns else None
        lam_val = float(df.loc[idx, lambda_col]) if lambda_col and lambda_col in df.columns else None

        # Detect shift event
        is_shift = False
        if speed_col and speed_col in df.columns and pedal_col and pedal_col in df.columns:
            if row_idx > 0 and row_idx < len(df) - 1:
                pedal_drop = (df.iloc[row_idx - 1].get(pedal_col, 100)
                              - df.iloc[row_idx].get(pedal_col, 100))
                speed_change = abs(
                    df.iloc[row_idx + 1].get(speed_col, 0)
                    - df.iloc[row_idx - 1].get(speed_col, 0)
                )
                is_shift = pedal_drop > 20 or speed_change < 2

        events.append(KnockEvent(
            pull_id=0,  # assigned later
            time=float(idx),
            rpm=rpm_val,
            kr_degrees=kr_val,
            spark_advance=spark_val,
            gear=gear_val,
            iat=iat_val,
            iat2=iat2_val,
            ect=ect_val,
            load=load_val,
            lambda_val=lam_val,
            is_shift_event=is_shift,
        ))

    return events


def classify_knock_events(
    events: List[KnockEvent],
    kr_rpm_tolerance: float = 250,
    min_repeats: int = 2,
) -> List[KnockCluster]:
    """Classify knock events into clusters.
    
    Rules:
    - Isolated: appeared once, not repeated
    - Repeatable: same RPM region across multiple pulls
    - Heat-Related: KR rises as IAT/IAT2 rises
    - Gear-Dependent: only in specific gear
    - Cylinder-Specific: one cylinder with repeated events
    - False Knock: sharp event at shift/torque intervention
    """
    if not events:
        return []

    clusters = []

    # Group events by RPM region (within tolerance)
    rpm_groups = {}
    for evt in events:
        assigned = False
        for rpm_center in rpm_groups:
            if abs(evt.rpm - rpm_center) < kr_rpm_tolerance:
                rpm_groups[rpm_center].append(evt)
                assigned = True
                break
        if not assigned:
            rpm_groups[evt.rpm] = [evt]

    # Analyze each group
    for rpm_center, group_events in rpm_groups.items():
        pull_ids = list(set(e.pull_id for e in group_events if e.pull_id > 0))
        kr_values = [e.kr_degrees for e in group_events]
        kr_peak = max(kr_values)
        kr_avg = np.mean(kr_values)

        # Determine RPM range
        rpms = [e.rpm for e in group_events]
        rpm_min = min(rpms)
        rpm_max = max(rpms)

        # Classification
        classification = KnockClassification.ISOLATED
        severity = "LOW"
        description = ""

        # Check for shift/false knock
        shift_events = [e for e in group_events if e.is_shift_event]
        non_shift_events = [e for e in group_events if not e.is_shift_event]

        if len(shift_events) > len(non_shift_events) and kr_peak < 3.0:
            classification = KnockClassification.FALSE_KNOCK
            severity = "LOW"
            description = (
                f"KR event {kr_peak:.1f} deg associated with shift events. "
                f"Likely driveline shock or torque intervention."
            )
        elif len(pull_ids) >= min_repeats:
            classification = KnockClassification.REPEATABLE
            severity = "HIGH" if kr_peak > 2.0 else "MEDIUM"
            description = (
                f"KR {kr_peak:.1f} deg occurred in {len(pull_ids)} consecutive pulls "
                f"between {rpm_min:.0f}-{rpm_max:.0f} RPM. "
                f"This event is repeatable and should be treated as genuine "
                f"until proven otherwise."
            )

        # Check heat-related
        temps = [(e.iat2 or e.iat or 0, e.kr_degrees) for e in group_events if e.iat2 or e.iat]
        if len(temps) >= 4:
            temp_vals = [t[0] for t in temps]
            kr_vals = [t[1] for t in temps]
            correlation = np.corrcoef(temp_vals, kr_vals)[0, 1] if len(temp_vals) > 2 else 0
            if correlation > 0.6:
                classification = KnockClassification.HEAT_RELATED
                severity = "MEDIUM"
                description = (
                    f"KR correlates with temperature rise (r={correlation:.2f}). "
                    f"KR increases as IAT/IAT2 rises. "
                    f"Consider intercooler efficiency or timing reduction at high temps."
                )

        # Check gear-dependent (only if not already classified as repeatable)
        gear_groups = {}
        for e in group_events:
            if e.gear:
                gear_groups.setdefault(e.gear, []).append(e)
        if (len(gear_groups) == 1 and len(group_events) >= 3
                and classification == KnockClassification.ISOLATED):
            gear = list(gear_groups.keys())[0]
            classification = KnockClassification.GEAR_DEPENDENT
            severity = "MEDIUM"
            description = (
                f"KR only appears in {gear}th gear. "
                f"Higher load in this gear may be exposing knock."
            )

        # Check cylinder-specific
        cyl_groups = {}
        for e in group_events:
            if e.cylinder:
                cyl_groups.setdefault(e.cylinder, []).append(e)
        if len(cyl_groups) == 1 and len(group_events) >= 3:
            cyl = list(cyl_groups.keys())[0]
            classification = KnockClassification.CYLINDER_SPECIFIC
            severity = "HIGH"
            description = (
                f"Cylinder {cyl} repeatedly records knock activity. "
                f"Investigate injector, coil, plug, or mechanical issue on this cylinder."
            )

        # Default for isolated
        if classification == KnockClassification.ISOLATED:
            description = (
                f"Isolated KR event: {kr_peak:.1f} deg at {rpm_center:.0f} RPM. "
                f"Monitor but may not require immediate action."
            )

        clusters.append(KnockCluster(
            classification=classification,
            rpm_min=rpm_min,
            rpm_max=rpm_max,
            rpm_center=rpm_center,
            kr_peak=kr_peak,
            kr_average=float(kr_avg),
            occurs_in_pulls=pull_ids,
            occurrence_count=len(group_events),
            total_samples=len(group_events),
            description=description,
            severity=severity,
        ))

    return sorted(clusters, key=lambda c: c.kr_peak, reverse=True)


def analyze_knock(
    df: pd.DataFrame,
    column_map: dict,
    pulls: Optional[List] = None,
    kr_threshold: float = 0.5,
) -> KnockAnalysisResult:
    """Complete knock analysis across multiple pulls.
    
    Args:
        df: Normalized datalog DataFrame
        column_map: HH param -> column name mapping
        pulls: List of WOTPull objects (assigns pull_ids to events)
        kr_threshold: Minimum KR degrees to report
    """
    all_events = []

    if pulls:
        for pull in pulls:
            pull_slice = df.iloc[pull.start_idx:pull.end_idx + 1]
            events = detect_knock_events(pull_slice, column_map, kr_threshold)
            for evt in events:
                evt.pull_id = pull.pull_id
            all_events.extend(events)
    else:
        all_events = detect_knock_events(df, column_map, kr_threshold)
        for evt in all_events:
            evt.pull_id = 1

    if not all_events:
        return KnockAnalysisResult(
            pulls_analyzed=len(pulls) if pulls else 1,
            total_knock_events=0,
            recommendations=["No significant knock retard events detected. Spark timing appears safe."],
        )

    # Find max KR
    max_event = max(all_events, key=lambda e: e.kr_degrees)

    # Classify
    clusters = classify_knock_events(all_events)

    # Generate recommendations
    recommendations = []
    has_repeatable = any(c.classification == KnockClassification.REPEATABLE for c in clusters)
    has_heat = any(c.classification == KnockClassification.HEAT_RELATED for c in clusters)
    has_cylinder = any(c.classification == KnockClassification.CYLINDER_SPECIFIC for c in clusters)
    has_false = any(c.classification == KnockClassification.FALSE_KNOCK for c in clusters)

    if has_repeatable:
        repeat_clusters = [c for c in clusters if c.classification == KnockClassification.REPEATABLE]
        for c in repeat_clusters:
            recommendations.append(
                f"Repeatable knock detected at {c.rpm_min:.0f}-{c.rpm_max:.0f} RPM. "
                f"Reduce timing by 1-2 degrees in this region or verify fuel quality."
            )

    if has_heat:
        recommendations.append(
            "Heat-related knock pattern detected. "
            "Check intercooler efficiency, heat soak, or consider timing reduction at high IAT."
        )

    if has_cylinder:
        cyl_clusters = [c for c in clusters if c.classification == KnockClassification.CYLINDER_SPECIFIC]
        for c in cyl_clusters:
            recommendations.append(
                f"Cylinder-specific knock detected. "
                f"Investigate individual cylinder (injector, coil, plug, mechanical)."
            )

    if has_false:
        recommendations.append(
            "Some KR events appear to be false knock from shifts/driveline. "
            "These may not require timing reduction."
        )

    if not recommendations:
        recommendations.append(
            f"Max KR of {max_event.kr_degrees:.1f} deg detected but appears isolated. "
            f"Monitor for recurrence in future pulls."
        )

    return KnockAnalysisResult(
        max_kr_overall=max_event.kr_degrees,
        max_kr_rpm=max_event.rpm,
        max_kr_pull=max_event.pull_id,
        clusters=clusters,
        individual_events=all_events,
        repeatable_knock_detected=has_repeatable,
        heat_related_knock_detected=has_heat,
        cylinder_specific_detected=has_cylinder,
        possible_false_knock_detected=has_false,
        total_knock_events=len(all_events),
        pulls_analyzed=len(pulls) if pulls else 1,
        recommendations=recommendations,
    )
