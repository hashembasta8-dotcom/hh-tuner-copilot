"""
DEEP VERIFICATION — Checks every technical data point for accuracy.
This is safety-critical. Wrong numbers = damaged engines.
"""
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

ERRORS = []
WARNINGS = []

def check(name, condition, detail=""):
    if not condition:
        ERRORS.append(f"[ERROR] {name}: {detail}")
        print(f"  FAIL: {name} — {detail}")
    else:
        print(f"  PASS: {name}")

def warn(name, detail=""):
    WARNINGS.append(f"[WARN] {name}: {detail}")
    print(f"  WARN: {name} — {detail}")


# ================================================================
print("\n=== 1. ZF8 GEAR RATIOS (ZF 8HP70/75) ===")
# ================================================================
from backend.analysis.transmission_analyzer import ZF8_RATIOS
from backend.knowledge.mopar_presets import ZF8_8HP70, ZF8_8HP90, NAG1_W5A580

# ZF 8HP70 ratios per ZF documentation
# Source: ZF Friedrichshafen AG, 8HP 2nd Generation
EXPECTED_ZF8 = {
    1: 4.714,   # Exact from ZF spec
    2: 3.143,   # Exact from ZF spec
    3: 2.106,   # Exact from ZF spec
    4: 1.667,   # Exact from ZF spec
    5: 1.285,   # Exact from ZF spec
    6: 1.000,   # Direct drive
    7: 0.839,   # Exact from ZF spec
    8: 0.667,   # Exact from ZF spec
}

for gear, expected in EXPECTED_ZF8.items():
    check(f"ZF8 Gear {gear} ratio",
          abs(ZF8_RATIOS[gear] - expected) < 0.001,
          f"Got {ZF8_RATIOS[gear]}, expected {expected}")

# Verify 8HP90 uses same ratios (ZF confirms same gearset, different clutch packs)
for gear, expected in EXPECTED_ZF8.items():
    check(f"ZF8 HP90 Gear {gear} ratio",
          abs(ZF8_8HP90.ratios[gear] - expected) < 0.001,
          f"Got {ZF8_8HP90.ratios[gear]}, expected {expected}")

# NAG1 (W5A580) — Mercedes 5G-Tronic
EXPECTED_NAG1 = {1: 3.595, 2: 2.188, 3: 1.405, 4: 1.000, 5: 0.831}
for gear, expected in EXPECTED_NAG1.items():
    check(f"NAG1 Gear {gear} ratio",
          abs(NAG1_W5A580.ratios[gear] - expected) < 0.001,
          f"Got {NAG1_W5A580.ratios[gear]}, expected {expected}")

# Torque capacity
check("ZF8 HP70 torque capacity", ZF8_8HP70.max_torque_lbft == 590,
      f"Got {ZF8_8HP70.max_torque_lbft}")
check("ZF8 HP90 torque capacity", ZF8_8HP90.max_torque_lbft == 664,
      f"Got {ZF8_8HP90.max_torque_lbft}")


# ================================================================
print("\n=== 2. ENGINE PRESETS ACCURACY ===")
# ================================================================
from backend.knowledge.mopar_presets import ENGINE_PRESETS

# 5.7 HEMI Eagle — 2009+ (390 HP, 10.5:1 CR, 6400 RPM redline)
e57 = ENGINE_PRESETS["5.7 Eagle"]
check("5.7 Eagle displacement", e57.displacement == 5.7)
check("5.7 Eagle CR", e57.compression_ratio == 10.5,
      f"Got {e57.compression_ratio}")
check("5.7 Eagle redline", e57.redline == 6400,
      f"Got {e57.redline}")
check("5.7 Eagle cylinders", e57.cylinders == 8)

# 6.2 Hellcat — 707 HP, IHI 2.4L TVS, 9.5:1 CR, 6500 RPM redline, 11.6 PSI
e62hc = ENGINE_PRESETS["6.2 Hellcat"]
check("6.2 Hellcat displacement", e62hc.displacement == 6.2)
check("6.2 Hellcat CR", e62hc.compression_ratio == 9.5,
      f"Got {e62hc.compression_ratio}")
check("6.2 Hellcat redline", e62hc.redline == 6500)
check("6.2 Hellcat max boost", e62hc.max_boost_forced == 11.6,
      f"Got {e62hc.max_boost_forced} — HP Tuners stock max is ~11.6 PSI")
check("6.2 Hellcat safe lambda under boost", e62hc.safe_max_lambda_boost == 0.82,
      f"Got {e62hc.safe_max_lambda_boost} — 0.82 is conservative safe limit")

# 6.4 BGE — 410 HP (Ram trucks), 10.0:1 CR
e64bge = ENGINE_PRESETS["6.4 BGE"]
check("6.4 BGE displacement", e64bge.displacement == 6.4)
check("6.4 BGE CR", e64bge.compression_ratio == 10.0,
      f"Got {e64bge.compression_ratio}")

# 3.6 Pentastar Gen 1 — 290-305 HP, 10.2:1 CR, 6800 RPM redline
e36g1 = ENGINE_PRESETS["3.6 Gen 1"]
check("3.6 Gen 1 displacement", e36g1.displacement == 3.6)
check("3.6 Gen 1 CR", e36g1.compression_ratio == 10.2,
      f"Got {e36g1.compression_ratio}")
check("3.6 Gen 1 cylinders", e36g1.cylinders == 6)
check("3.6 Gen 1 redline", e36g1.redline == 6800)


# ================================================================
print("\n=== 3. FUEL CORRECTION FORMULA ===")
# ================================================================
from backend.analysis.fuel_correction import calculate_correction_pct

# SAE J1979: Fuel correction = (Actual Lambda / Target Lambda - 1) * 100
# If actual = 0.811 and target = 0.780: correction = +3.97%
result = calculate_correction_pct(0.811, 0.780)
check("Fuel correction math (0.811/0.780)",
      abs(result - 3.97) < 0.1,
      f"Got {result:.2f}%, expected ~3.97%")

# Perfect stoich: 0 correction
check("Stoich correction", abs(calculate_correction_pct(1.0, 1.0)) < 0.01)

# Lean case: actual > target = positive correction (needs enrichment)
lean = calculate_correction_pct(0.85, 0.78)
check("Lean detection", lean > 0, f"Got {lean:.2f}% (should be positive)")

# Rich case: actual < target = negative correction (needs leaning)
rich = calculate_correction_pct(0.75, 0.78)
check("Rich detection", rich < 0, f"Got {rich:.2f}% (should be negative)")

# Edge: divide by zero protection
check("Zero target protection", calculate_correction_pct(0.8, 0) == 0)
check("NaN protection", calculate_correction_pct(float("nan"), 0.78) == 0)


# ================================================================
print("\n=== 4. SAFETY THRESHOLDS REASONABILITY ===")
# ================================================================
from backend.analysis.safety_system import SafetyConfig

cfg = SafetyConfig()

# Lambda lean limit under boost: 0.88 (conservative but not triggering false alarms)
check("Lean limit under boost", cfg.lean_limit_lambda == 0.88,
      f"0.88 is conservative; typical safe range 0.82-0.88 for boosted Mopar")

# ECT max: 115°C (239°F) — factory warning ~120°C, safe to limit at 115°C
check("ECT max temp", cfg.ect_max_c == 115.0,
      f"115C = 239F — factory limits at ~120C, we're 5C conservative")

# IAT2 max: 70°C — important for boosted apps
check("IAT2 max temp", cfg.iat2_max_c == 70.0,
      f"70C = 158F — reasonable for intercooled applications")

# Injector duty max: 98% (absolute limit)
check("Inj duty max", cfg.injector_duty_max_pct == 98.0)

# Injector duty warn: 90%
check("Inj duty warn", cfg.injector_duty_warn_pct == 90.0)

# KR max: 5.0 degrees
check("KR max degrees", cfg.knock_retard_max_deg == 5.0,
      f"5.0 deg is reasonable as absolute max")

# KR warn: 2.0 degrees
check("KR warn degrees", cfg.knock_retard_warn_deg == 2.0)


# ================================================================
print("\n=== 5. WOT DETECTION LOGIC ===")
# ================================================================
from backend.analysis.pull_detector import WTORConfig, detect_wot_pulls

cfg = WTORConfig()
check("WOT accelerator threshold", cfg.accelerator_threshold == 90.0)
check("WOT throttle threshold", cfg.throttle_threshold == 80.0)
check("Mopar 86% threshold", cfg.mopar_throttle_threshold == 86.0,
      f"86% is correct — Mopar throttle sensor reads differently from GM/Ford")
check("Min RPM for WOT", cfg.min_rpm == 2000.0)
check("Min duration", cfg.min_duration_sec == 1.0)

# Test with idle data — should find no pulls
idle_df = pd.DataFrame({
    "Engine RPM": np.full(200, 650),
    "Accelerator Pedal Position (%)": np.full(200, 15),
    "Throttle Position (%)": np.full(200, 8),
    "Wideband Lambda": np.ones(200),
    "Commanded EQ Ratio": np.ones(200),
    "Fuel Rail Pressure (psi)": np.full(200, 58),
    "Knock Retard (*ATDC)": np.zeros(200),
    "Spark Advance (*ATDC)": np.full(200, 22),
    "Boost Pressure (PSI)": np.zeros(200),
    "Current Gear": np.zeros(200, dtype=int),
    "Charge Air Temperature (*C)": np.full(200, 38),
    "Injector Duty Cycle (%)": np.full(200, 15),
}, index=np.arange(200) / 10.0)
idle_df.index.name = "time_seconds"

idle_map = {
    "rpm": "Engine RPM",
    "accelerator_pedal": "Accelerator Pedal Position (%)",
    "throttle_position": "Throttle Position (%)",
    "wideband_lambda": "Wideband Lambda",
    "commanded_lambda": "Commanded EQ Ratio",
    "fuel_pressure": "Fuel Rail Pressure (psi)",
    "knock_retard": "Knock Retard (*ATDC)",
    "spark_advance": "Spark Advance (*ATDC)",
    "boost_pressure": "Boost Pressure (PSI)",
    "current_gear": "Current Gear",
    "iat2": "Charge Air Temperature (*C)",
    "injector_duty_cycle": "Injector Duty Cycle (%)",
}

pulls = detect_wot_pulls(idle_df, idle_map, cfg)
check("No WOT pulls in idle data", len(pulls) == 0,
      f"Got {len(pulls)} pulls from idle data")


# ================================================================
print("\n=== 6. KNOCK CLASSIFICATION LOGIC ===")
# ================================================================
from backend.analysis.knock_analyzer import (
    detect_knock_events, classify_knock_events,
    KnockClassification, KnockEvent
)

# Test: isolated event (appears once)
isolated = [
    KnockEvent(pull_id=1, time=1.0, rpm=6200, kr_degrees=1.5,
               spark_advance=18, gear=4, iat=35, iat2=45, ect=92,
               load=80, lambda_val=0.80)
]
clusters = classify_knock_events(isolated, min_repeats=2)
check("Isolated event classified", len(clusters) >= 1)
if clusters:
    check("Isolation classification",
          clusters[0].classification == KnockClassification.ISOLATED,
          f"Got {clusters[0].classification}")

# Test: repeatable knock (same RPM region across 3 pulls)
repeatable = [
    KnockEvent(pull_id=1, time=1.0, rpm=6200, kr_degrees=1.8,
               spark_advance=18, gear=4, iat=35, iat2=45, ect=92,
               load=80, lambda_val=0.80),
    KnockEvent(pull_id=2, time=5.0, rpm=6180, kr_degrees=2.0,
               spark_advance=18, gear=4, iat=36, iat2=46, ect=93,
               load=81, lambda_val=0.81),
    KnockEvent(pull_id=3, time=9.0, rpm=6250, kr_degrees=1.5,
               spark_advance=17, gear=4, iat=37, iat2=47, ect=94,
               load=82, lambda_val=0.79),
]
clusters = classify_knock_events(repeatable, min_repeats=2)
check("Repeatable knock classified", len(clusters) >= 1)
if clusters:
    check("Repeatable classification",
          clusters[0].classification == KnockClassification.REPEATABLE,
          f"Got {clusters[0].classification}")


# ================================================================
print("\n=== 7. POST-SHIFT RPM CALCULATION ===")
# ================================================================
from backend.analysis.transmission_analyzer import calculate_post_shift_rpm

# 2->3 at 6600 RPM: 6600 * (2.106 / 3.143) = 4425.5
result = calculate_post_shift_rpm(6600, 2, 3)
expected = 6600 * 2.106 / 3.143
check("Post-shift RPM 2->3",
      abs(result - expected) < 1.0,
      f"Got {result:.0f}, expected {expected:.0f}")

# 3->4 at 6200: 6200 * (1.667 / 2.106) = 4903.3
result = calculate_post_shift_rpm(6200, 3, 4)
expected = 6200 * 1.667 / 2.106
check("Post-shift RPM 3->4",
      abs(result - expected) < 1.0,
      f"Got {result:.0f}, expected {expected:.0f}")


# ================================================================
print("\n=== 8. END-TO-END PIPELINE ===")
# ================================================================
from backend.sample_data import generate_sample_log
from backend.engine.csv_parser import parse_csv
from backend.engine.channel_normalizer import ChannelNormalizer
from backend.analysis.pull_detector import detect_wot_pulls
from backend.analysis.fuel_correction import compute_full_fuel_correction
from backend.analysis.knock_analyzer import analyze_knock
from backend.analysis.boost_analyzer import analyze_boost
from backend.analysis.fuel_system import analyze_fuel_system
from backend.analysis.transmission_analyzer import detect_shifts
from backend.analysis.acceleration import measure_all_ranges
from backend.analysis.safety_system import check_safety
from backend.analysis.wot_summary import generate_wot_summary

# Generate and parse
log_path = generate_sample_log(num_pulls=3, filename="data/verify_test.csv")
df, meta = parse_csv(log_path)

check("Demo log generated", meta.row_count > 500,
      f"Got {meta.row_count} rows")
check("Sample rate detected", meta.sample_rate_hz > 0,
      f"Got {meta.sample_rate_hz:.1f} Hz")

# Channel normalization
norm = ChannelNormalizer()
mappings = norm.get_all_mapped_columns(meta.columns)
col_map = {v.hh_name: k for k, v in mappings.items()}
check("RPM mapped", "rpm" in col_map, f"Got: {list(col_map.keys())[:5]}")
check("Lambda mapped", "wideband_lambda" in col_map or "actual_lambda" in col_map)
check("Knock mapped", "knock_retard" in col_map)
check("Boost mapped", "boost_pressure" in col_map)
check("Fuel pressure mapped", "fuel_pressure" in col_map)
check("Gear mapped", "current_gear" in col_map)

# WOT pull detection
cfg = WTORConfig()
pulls = detect_wot_pulls(df, col_map, cfg, use_mopar_threshold=True)
check("WOT pulls detected", len(pulls) >= 1,
      f"Got {len(pulls)} pulls")

if pulls:
    pull = pulls[0]
    check("Pull has RPM range", pull.start_rpm < pull.end_rpm,
          f"start={pull.start_rpm:.0f}, end={pull.end_rpm:.0f}")
    check("Pull duration valid", pull.duration_sec > 0)
    check("Pull has lambda", pull.lambda_avg is not None)
    check("Pull has boost", pull.boost_peak is not None)
    check("Pull has fuel pressure", pull.fuel_pressure_start is not None)

    # Fuel correction
    fuel_corr = compute_full_fuel_correction(df, col_map, pulls)
    check("Fuel correction computed", fuel_corr.total_samples > 0)
    check("Fuel correction has valid samples", fuel_corr.valid_samples > 0)
    check("Avg correction reasonable", -10 < fuel_corr.avg_correction_pct < 10,
          f"Got {fuel_corr.avg_correction_pct:.2f}%")

    # Knock
    knock = analyze_knock(df, col_map, pulls)
    check("Knock analysis complete", knock.total_knock_events >= 0)
    check("Max KR reasonable", knock.max_kr_overall < 10,
          f"Got {knock.max_kr_overall:.2f} deg")

    # Boost
    for p in pulls:
        boost = analyze_boost(df, col_map, p.start_idx, p.end_idx)
        check(f"Pull #{p.pull_id} boost analysis", boost.boost_peak is not None)

    # Fuel system
    for p in pulls:
        fs = analyze_fuel_system(df, col_map, p.start_idx, p.end_idx)
        check(f"Pull #{p.pull_id} fuel system", fs.diagnosis is not None)

    # Safety
    for p in pulls:
        safety = check_safety(df, col_map, p.start_idx, p.end_idx)
        check(f"Pull #{p.pull_id} safety check", safety is not None)

    # WOT summary
    s = generate_wot_summary(pull, df, col_map)
    text = s.summary_text()
    check("WOT summary has RPM", "RPM" in text)
    check("WOT summary has Lambda", "lambda" in text.lower() or "Lambda" in text)

# Acceleration
accel = measure_all_ranges(df, col_map)
check("Acceleration measurement", isinstance(accel, dict))


# ================================================================
print("\n=== 9. DATABASE ACCURACY ===")
# ================================================================
from backend.models.database import Database

db = Database(":memory:")

# Customer
cid = db.add_customer("Test Tuner", phone="555-0123")
check("Customer created", cid > 0)

# Vehicle
vid = db.add_vehicle(
    vin="2C3CDXCT9NH123456",
    year=2021, model="Charger", engine="6.2 Hellcat",
    transmission="ZF8", fuel="E85",
)
check("Vehicle created", vid > 0)
v = db.get_vehicle(vid)
check("Vehicle engine correct", v["engine"] == "6.2 Hellcat")
check("Vehicle fuel correct", v["fuel"] == "E85")

# Revision
rid = db.add_revision(
    vid, "R08",
    what_changed="+2% fuel above 5600 rpm",
    why_changed="High RPM lean condition",
    result="Lambda corrected, no KR",
    status="KEEP",
)
check("Revision created", rid > 0)
revs = db.get_revisions(vid)
check("Revision number correct", revs[0]["revision_number"] == "R08")

# Search
results = db.search_vehicles(engine="Hellcat")
check("Search by engine", len(results) == 1)
results = db.search_vehicles(fuel="E85")
check("Search by fuel", len(results) == 1)
db.close()


# ================================================================
# SUMMARY
# ================================================================
print("\n" + "=" * 60)
if ERRORS:
    print(f"FAILED: {len(ERRORS)} errors found!")
    for e in ERRORS:
        print(f"  {e}")
else:
    print("ALL CHECKS PASSED — 0 errors!")

if WARNINGS:
    print(f"\nWarnings: {len(WARNINGS)}")
    for w in WARNINGS:
        print(f"  {w}")

print("=" * 60)
