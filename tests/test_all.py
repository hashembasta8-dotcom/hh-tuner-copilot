"""
Comprehensive tests for HH Tuner Copilot — all analysis modules.
"""

import sys
import os
import tempfile
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from engine.csv_parser import (
    parse_csv, parse_csv_string, detect_delimiter, detect_encoding,
    parse_hpt_timestamp, detect_time_column, LogMetadata,
)
from engine.channel_normalizer import ChannelNormalizer, HH_PARAMS
from analysis.pull_detector import detect_wot_pulls, WTORConfig, WOTPull
from analysis.fuel_correction import (
    calculate_correction_pct, apply_wideband_delay,
    filter_data_quality, build_correction_histogram,
    compute_full_fuel_correction, DataQualityConfig,
)
from analysis.bank_analyzer import analyze_bank_difference
from analysis.fuel_system import analyze_fuel_system
from analysis.knock_analyzer import analyze_knock, detect_knock_events
from analysis.boost_analyzer import analyze_boost
from analysis.transmission_analyzer import (
    detect_shifts, detect_transmission_slip,
    calculate_post_shift_rpm, ZF8_RATIOS,
)
from analysis.acceleration import measure_acceleration, STANDARD_RANGES
from analysis.safety_system import check_safety, SafetyConfig, Severity
from analysis.wot_summary import generate_wot_summary
from knowledge.mopar_presets import (
    ENGINE_PRESETS, TRANSMISSION_PRESETS, ZF8_8HP70,
    get_safe_limits,
)
from models.database import Database, init_db
from sample_data import generate_sample_log


# ==========================================
# Fixtures
# ==========================================

@pytest.fixture
def sample_df():
    """Create a minimal synthetic DataFrame for testing."""
    np.random.seed(42)
    n = 1000
    time = np.arange(n) / 10.0

    rpm = np.concatenate([
        np.full(200, 650),                    # idle
        np.linspace(2000, 6500, 500),          # WOT pull
        np.full(200, 650),                     # idle
        np.full(100, 650),                     # idle
    ])[:n]

    accelerator = np.concatenate([
        np.full(200, 15),
        np.full(500, 93),
        np.full(200, 15),
        np.full(100, 15),
    ])[:n]

    throttle = np.concatenate([
        np.full(200, 8),
        np.full(500, 86),
        np.full(200, 8),
        np.full(100, 8),
    ])[:n]

    commanded_lambda = np.concatenate([
        np.full(200, 1.0),
        np.full(500, 0.78),
        np.full(200, 1.0),
        np.full(100, 1.0),
    ])[:n]

    actual_lambda = commanded_lambda + np.random.normal(0.01, 0.005, n)

    fuel_pressure = np.concatenate([
        np.full(200, 58.0),
        np.linspace(58, 54, 500),
        np.full(200, 58.0),
        np.full(100, 58.0),
    ])[:n]

    boost = np.concatenate([
        np.full(200, 0),
        np.linspace(8, 12, 500),
        np.full(200, 0),
        np.full(100, 0),
    ])[:n]

    kr = np.zeros(n)
    kr[300:320] = np.random.uniform(0.5, 2.0, 20)
    kr[600:610] = np.random.uniform(1.0, 3.0, 10)

    spark = np.concatenate([
        np.full(200, 22),
        np.linspace(17, 20, 500),
        np.full(200, 22),
        np.full(100, 22),
    ])[:n]

    gear = np.concatenate([
        np.full(200, 0),
        np.full(250, 3),
        np.full(250, 4),
        np.full(200, 0),
        np.full(100, 0),
    ])[:n].astype(int)

    iat2 = np.concatenate([
        np.full(200, 38),
        np.linspace(38, 58, 500),
        np.full(200, 50),
        np.full(100, 45),
    ])[:n]

    df = pd.DataFrame({
        "Engine RPM": rpm,
        "Accelerator Pedal Position (%)": accelerator,
        "Throttle Position (%)": throttle,
        "Manifold Absolute Pressure (kPa)": np.full(n, 100),
        "Commanded EQ Ratio": commanded_lambda,
        "Wideband Lambda": actual_lambda,
        "Fuel Rail Pressure (psi)": fuel_pressure,
        "Boost Pressure (PSI)": boost,
        "Knock Retard (*ATDC)": kr,
        "Spark Advance (*ATDC)": spark,
        "Current Gear": gear,
        "Charge Air Temperature (*C)": iat2,
        "Engine Coolant Temperature (*C)": np.full(n, 92),
        "Intake Air Temperature (*C)": np.full(n, 35),
        "Injector Duty Cycle (%)": np.clip(65 + (rpm - 2000) / 5000 * 30, 15, 95),
        "Low Side Fuel Pressure (psi)": np.full(n, 55),
    }, index=time)
    df.index.name = "time_seconds"
    return df


@pytest.fixture
def column_map():
    """Standard column mapping for sample_df."""
    return {
        "rpm": "Engine RPM",
        "accelerator_pedal": "Accelerator Pedal Position (%)",
        "throttle_position": "Throttle Position (%)",
        "map": "Manifold Absolute Pressure (kPa)",
        "commanded_lambda": "Commanded EQ Ratio",
        "actual_lambda": "Wideband Lambda",
        "wideband_lambda": "Wideband Lambda",
        "fuel_pressure": "Fuel Rail Pressure (psi)",
        "boost_pressure": "Boost Pressure (PSI)",
        "knock_retard": "Knock Retard (*ATDC)",
        "spark_advance": "Spark Advance (*ATDC)",
        "current_gear": "Current Gear",
        "iat2": "Charge Air Temperature (*C)",
        "ect": "Engine Coolant Temperature (*C)",
        "iat": "Intake Air Temperature (*C)",
        "injector_duty_cycle": "Injector Duty Cycle (%)",
        "low_side_pressure": "Low Side Fuel Pressure (psi)",
    }


@pytest.fixture
def sample_csv_file(tmp_path):
    """Create a sample CSV file for parser testing."""
    csv_content = """Time (s),Engine RPM,Throttle Position (%),Accelerator Pedal Position (%),Wideband Lambda,Commanded EQ Ratio
0.0,650,8.0,15.0,1.000,1.000
0.1,660,8.2,15.5,0.998,1.000
0.2,680,9.0,18.0,0.995,1.000
0.5,2500,45.0,60.0,0.880,0.850
1.0,4500,86.0,93.0,0.790,0.780
1.5,6200,86.5,93.5,0.810,0.780
2.0,6500,86.0,92.0,0.825,0.780
2.5,3000,10.0,20.0,0.950,0.980
3.0,650,8.0,15.0,1.000,1.000
3.5,650,8.0,15.0,1.001,1.000
"""
    file_path = tmp_path / "test_log.csv"
    file_path.write_text(csv_content)
    return str(file_path)


# ==========================================
# CSV Parser Tests
# ==========================================

class TestCSVParser:
    def test_parse_csv_string(self, sample_csv_file):
        with open(sample_csv_file, "r") as f:
            content = f.read()
        df, meta = parse_csv_string(content, "test.csv")
        assert meta.filename == "test.csv"
        assert len(df) > 0
        assert "time_seconds" in df.index.name

    def test_parse_csv_file(self, sample_csv_file):
        df, meta = parse_csv(sample_csv_file)
        assert len(df) == 10
        assert meta.row_count == 10
        assert meta.column_count >= 5

    def test_detect_delimiter_comma(self, tmp_path):
        f = tmp_path / "test.csv"
        f.write_text("a,b,c\n1,2,3\n")
        assert detect_delimiter(str(f)) == ","

    def test_detect_delimiter_semicolon(self, tmp_path):
        f = tmp_path / "test.csv"
        f.write_text("a;b;c\n1;2;3\n")
        assert detect_delimiter(str(f)) == ";"

    def test_parse_hpt_timestamp_mmss(self):
        assert parse_hpt_timestamp("01:23.456") == 83.456

    def test_parse_hpt_timestamp_hhmmss(self):
        assert parse_hpt_timestamp("1:02:03.000") == 3723.0

    def test_parse_hpt_timestamp_seconds(self):
        assert parse_hpt_timestamp("45.5") == 45.5

    def test_detect_time_column(self):
        cols = ["Frame", "Engine RPM", "Throttle", "Time (s)"]
        assert detect_time_column(cols) == "Time (s)"

    def test_detect_time_column_first(self):
        cols = ["Timestamp", "RPM", "MAP"]
        assert detect_time_column(cols) == "Timestamp"

    def test_metadata_sample_rate(self, sample_csv_file):
        df, meta = parse_csv(sample_csv_file)
        assert meta.sample_rate_hz is not None
        assert meta.sample_rate_hz > 0


# ==========================================
# Channel Normalizer Tests
# ==========================================

class TestChannelNormalizer:
    def test_auto_map_rpm(self):
        norm = ChannelNormalizer()
        mapping = norm._map_column("Engine RPM")
        assert mapping is not None
        assert mapping.hh_name == "rpm"

    def test_auto_map_throttle(self):
        norm = ChannelNormalizer()
        mapping = norm._map_column("Throttle Position (%)")
        assert mapping is not None
        assert mapping.hh_name == "throttle_position"

    def test_auto_map_wideband(self):
        norm = ChannelNormalizer()
        mapping = norm._map_column("Wideband Lambda")
        assert mapping is not None
        assert mapping.hh_name == "wideband_lambda"

    def test_auto_map_knock(self):
        norm = ChannelNormalizer()
        mapping = norm._map_column("Knock Retard (*ATDC)")
        assert mapping is not None
        assert mapping.hh_name == "knock_retard"

    def test_auto_map_boost(self):
        norm = ChannelNormalizer()
        mapping = norm._map_column("Boost Pressure (PSI)")
        assert mapping is not None
        assert mapping.hh_name == "boost_pressure"

    def test_auto_map_fuel_pressure(self):
        norm = ChannelNormalizer()
        mapping = norm._map_column("Fuel Rail Pressure (psi)")
        assert mapping is not None
        assert mapping.hh_name == "fuel_pressure"

    def test_auto_map_inj_duty(self):
        norm = ChannelNormalizer()
        mapping = norm._map_column("Injector Duty Cycle (%)")
        assert mapping is not None
        assert mapping.hh_name == "injector_duty_cycle"

    def test_auto_map_charge_air_temp(self):
        norm = ChannelNormalizer()
        mapping = norm._map_column("Charge Air Temperature (*C)")
        assert mapping is not None
        assert mapping.hh_name == "iat2"

    def test_auto_map_coolant(self):
        norm = ChannelNormalizer()
        mapping = norm._map_column("Engine Coolant Temperature (*C)")
        assert mapping is not None
        assert mapping.hh_name == "ect"

    def test_auto_map_stft(self):
        norm = ChannelNormalizer()
        mapping = norm._map_column("STFT B1")
        assert mapping is not None
        assert mapping.hh_name == "stft_b1"

    def test_auto_map_gear(self):
        norm = ChannelNormalizer()
        mapping = norm._map_column("Current Gear")
        assert mapping is not None
        assert mapping.hh_name == "current_gear"

    def test_auto_map_speed(self):
        norm = ChannelNormalizer()
        mapping = norm._map_column("Vehicle Speed (MPH)")
        assert mapping is not None
        assert mapping.hh_name == "vehicle_speed"

    def test_custom_mapping(self):
        norm = ChannelNormalizer()
        norm.save_mapping("My Custom RPM", "rpm")
        mapping = norm._map_column("My Custom RPM")
        assert mapping is not None
        assert mapping.hh_name == "rpm"
        assert mapping.confidence == 1.0
        assert mapping.manual is True

    def test_normalize_columns(self):
        norm = ChannelNormalizer()
        cols = ["Engine RPM", "Throttle Position (%)", "Wideband Lambda"]
        result = norm.normalize_columns(cols)
        assert "Engine RPM" in result
        assert result["Engine RPM"] == "rpm"
        assert "Throttle Position (%)" in result
        assert "Wideband Lambda" in result

    def test_unmapped_columns(self):
        norm = ChannelNormalizer()
        cols = ["Engine RPM", "SomeUnknownChannel", "Fuel Rail Pressure (psi)"]
        unmapped = norm.get_unmapped_columns(cols)
        assert "SomeUnknownChannel" in unmapped
        assert "Engine RPM" not in unmapped

    def test_all_hh_params_defined(self):
        assert len(HH_PARAMS) > 50
        assert "rpm" in HH_PARAMS
        assert "knock_retard" in HH_PARAMS
        assert "injector_duty_cycle" in HH_PARAMS


# ==========================================
# Pull Detector Tests
# ==========================================

class TestPullDetector:
    def test_detect_pulls(self, sample_df, column_map):
        config = WTORConfig()
        pulls = detect_wot_pulls(sample_df, column_map, config, use_mopar_threshold=True)
        assert len(pulls) >= 1

    def test_pull_has_rpm_range(self, sample_df, column_map):
        config = WTORConfig()
        pulls = detect_wot_pulls(sample_df, column_map, config)
        if pulls:
            assert pulls[0].start_rpm < pulls[0].end_rpm

    def test_pull_duration(self, sample_df, column_map):
        config = WTORConfig()
        pulls = detect_wot_pulls(sample_df, column_map, config)
        if pulls:
            assert pulls[0].duration_sec > 0

    def test_pull_has_lambda(self, sample_df, column_map):
        config = WTORConfig()
        pulls = detect_wot_pulls(sample_df, column_map, config)
        if pulls:
            assert pulls[0].lambda_avg is not None

    def test_pull_has_fuel_pressure(self, sample_df, column_map):
        config = WTORConfig()
        pulls = detect_wot_pulls(sample_df, column_map, config)
        if pulls:
            assert pulls[0].fuel_pressure_start is not None

    def test_pull_summary_text(self, sample_df, column_map):
        config = WTORConfig()
        pulls = detect_wot_pulls(sample_df, column_map, config)
        if pulls:
            text = pulls[0].summary_text()
            assert "Pull #1" in text
            assert "RPM" in text

    def test_no_pulls_in_idle_data(self, column_map):
        idle_df = pd.DataFrame({
            "Engine RPM": np.full(100, 650),
            "Accelerator Pedal Position (%)": np.full(100, 15),
            "Throttle Position (%)": np.full(100, 8),
            "Knock Retard (*ATDC)": np.zeros(100),
            "Wideband Lambda": np.ones(100),
            "Fuel Rail Pressure (psi)": np.full(100, 58),
            "Boost Pressure (PSI)": np.zeros(100),
            "Spark Advance (*ATDC)": np.full(100, 22),
            "Current Gear": np.zeros(100, dtype=int),
            "Charge Air Temperature (*C)": np.full(100, 38),
            "Injector Duty Cycle (%)": np.full(100, 15),
        }, index=np.arange(100) / 10.0)
        idle_df.index.name = "time_seconds"

        config = WTORConfig()
        pulls = detect_wot_pulls(idle_df, column_map, config)
        assert len(pulls) == 0


# ==========================================
# Fuel Correction Tests
# ==========================================

class TestFuelCorrection:
    def test_correction_pct_lean(self):
        # Actual lean of target
        result = calculate_correction_pct(0.82, 0.78)
        assert result > 0  # needs enrichment

    def test_correction_pct_rich(self):
        # Actual rich of target
        result = calculate_correction_pct(0.75, 0.78)
        assert result < 0  # needs leaning

    def test_correction_pct_stoich(self):
        result = calculate_correction_pct(1.0, 1.0)
        assert abs(result) < 0.01

    def test_correction_pct_nan(self):
        result = calculate_correction_pct(float("nan"), 0.78)
        assert result == 0

    def test_correction_pct_zero_target(self):
        result = calculate_correction_pct(0.8, 0)
        assert result == 0

    def test_correction_percentage_math(self):
        # 0.811 / 0.780 = 1.0397 -> +3.97%
        result = calculate_correction_pct(0.811, 0.780)
        assert abs(result - 3.97) < 0.1

    def test_wideband_delay(self):
        series = pd.Series(np.ones(100) * 0.78)
        time_index = pd.Series(np.arange(100) / 10.0)
        shifted = apply_wideband_delay(series, time_index, 250)
        assert len(shifted) == 100
        assert shifted.mean() > 0

    def test_correction_histogram(self):
        from analysis.fuel_correction import CorrectionSample
        samples = []
        for i in range(500):
            rpm = 3200 + (i % 5) * 800  # 3200-6400 in 800 steps
            load = 0.7 + (i % 4) * 0.05  # 0.70-0.85
            samples.append(
                CorrectionSample(time=i/10, rpm=rpm, load=load,
                               target_lambda=0.78, actual_lambda=0.80,
                               correction_pct=2.56, valid=True)
            )
        histogram = build_correction_histogram(samples, min_samples_per_bin=5)
        assert len(histogram) > 0

    def test_full_correction_analysis(self, sample_df, column_map):
        result = compute_full_fuel_correction(sample_df, column_map)
        assert result.total_samples > 0
        assert result.valid_samples > 0


# ==========================================
# Bank Analyzer Tests
# ==========================================

class TestBankAnalyzer:
    def test_bank_analysis_runs(self, sample_df, column_map):
        # Need both bank channels for full test
        result = analyze_bank_difference(sample_df, column_map)
        assert result is not None
        assert isinstance(result.differences, list)


# ==========================================
# Fuel System Analyzer Tests
# ==========================================

class TestFuelSystem:
    def test_fuel_system_analysis(self, sample_df, column_map):
        result = analyze_fuel_system(sample_df, column_map, 200, 700)
        assert result.fuel_pressure_start_psi is not None
        assert result.fuel_pressure_min_psi is not None

    def test_fuel_pressure_drop_detected(self, sample_df, column_map):
        result = analyze_fuel_system(sample_df, column_map, 200, 700)
        assert result.fuel_pressure_drop_pct < 0  # pressure drops in test data

    def test_inj_duty_detected(self, sample_df, column_map):
        result = analyze_fuel_system(sample_df, column_map, 200, 700)
        assert result.injector_duty_peak is not None
        assert result.injector_duty_peak > 0

    def test_fuel_system_summary(self, sample_df, column_map):
        result = analyze_fuel_system(sample_df, column_map, 200, 700)
        text = result.summary_text()
        assert "Fuel System" in text

    def test_diagnosis_generated(self, sample_df, column_map):
        result = analyze_fuel_system(sample_df, column_map, 200, 700)
        assert result.diagnosis is not None


# ==========================================
# Knock Analyzer Tests
# ==========================================

class TestKnockAnalyzer:
    def test_detect_knock_events(self, sample_df, column_map):
        events = detect_knock_events(sample_df, column_map)
        assert len(events) > 0

    def test_knock_events_have_rpm(self, sample_df, column_map):
        events = detect_knock_events(sample_df, column_map)
        for evt in events:
            assert evt.rpm >= 0

    def test_knock_analysis_runs(self, sample_df, column_map):
        result = analyze_knock(sample_df, column_map)
        assert result.total_knock_events > 0
        assert result.max_kr_overall > 0

    def test_knock_summary(self, sample_df, column_map):
        result = analyze_knock(sample_df, column_map)
        text = result.summary_text()
        assert "Knock Analysis" in text

    def test_knock_recommendations(self, sample_df, column_map):
        result = analyze_knock(sample_df, column_map)
        assert len(result.recommendations) > 0


# ==========================================
# Boost Analyzer Tests
# ==========================================

class TestBoostAnalyzer:
    def test_boost_analysis(self, sample_df, column_map):
        result = analyze_boost(sample_df, column_map, 200, 700)
        assert result.boost_peak is not None
        assert result.boost_peak > 0

    def test_boost_summary(self, sample_df, column_map):
        result = analyze_boost(sample_df, column_map, 200, 700)
        text = result.summary_text()
        assert "Boost" in text

    def test_throttle_stable(self, sample_df, column_map):
        result = analyze_boost(sample_df, column_map, 200, 700)
        assert isinstance(result.throttle_stable, bool)


# ==========================================
# Transmission Analyzer Tests
# ==========================================

class TestTransmissionAnalyzer:
    def test_detect_shifts(self, sample_df, column_map):
        shifts = detect_shifts(sample_df, column_map)
        assert isinstance(shifts, list)

    def test_post_shift_rpm(self):
        # 2->3 at 6600: 6600 * 2.106 / 3.143 = ~4425
        result = calculate_post_shift_rpm(6600, 2, 3)
        assert 4400 < result < 4450

    def test_zf8_ratios(self):
        assert ZF8_RATIOS[1] == 4.714
        assert ZF8_RATIOS[4] == 1.667
        assert ZF8_RATIOS[8] == 0.667

    def test_transmission_analysis(self, sample_df, column_map):
        result = detect_shifts(sample_df, column_map)
        assert isinstance(result, list)


# ==========================================
# Acceleration Tests
# ==========================================

class TestAcceleration:
    def test_standard_ranges_defined(self):
        assert "60-130 mph" in STANDARD_RANGES
        assert "100-200 km/h" in STANDARD_RANGES

    def test_acceleration_measurement(self, sample_df, column_map):
        result = measure_acceleration(sample_df, column_map, "60-130 mph")
        # May or may not find a 60-130 segment in synthetic data
        if result:
            assert result.time_seconds > 0


# ==========================================
# Safety System Tests
# ==========================================

class TestSafetySystem:
    def test_safety_check(self, sample_df, column_map):
        result = check_safety(sample_df, column_map, 200, 700)
        assert result is not None
        assert isinstance(result.conditions, list)

    def test_safety_summary(self, sample_df, column_map):
        result = check_safety(sample_df, column_map, 200, 700)
        text = result.summary_text()
        assert "Safety" in text or "CLEAR" in text

    def test_safety_config_defaults(self):
        config = SafetyConfig()
        assert config.lean_limit_lambda == 0.88
        assert config.ect_max_c == 115.0
        assert config.injector_duty_max_pct == 98.0

    def test_safety_detects_high_kr(self, column_map):
        # Create data with extreme knock
        n = 100
        df = pd.DataFrame({
            "Engine RPM": np.full(n, 6000),
            "Accelerator Pedal Position (%)": np.full(n, 93),
            "Throttle Position (%)": np.full(n, 86),
            "Knock Retard (*ATDC)": np.full(n, 6.0),
            "Wideband Lambda": np.full(n, 0.80),
            "Fuel Rail Pressure (psi)": np.full(n, 58),
            "Commanded EQ Ratio": np.full(n, 0.78),
            "Boost Pressure (PSI)": np.full(n, 12),
            "Charge Air Temperature (*C)": np.full(n, 45),
            "Engine Coolant Temperature (*C)": np.full(n, 92),
            "Current Gear": np.full(n, 4),
            "Injector Duty Cycle (%)": np.full(n, 70),
            "Intake Air Temperature (*C)": np.full(n, 35),
        }, index=np.arange(n) / 10.0)
        df.index.name = "time_seconds"

        result = check_safety(df, column_map, 0, n - 1)
        kr_warning = any(c.metric == "kr_max" for c in result.conditions)
        assert kr_warning

    def test_safety_detects_lean(self, column_map):
        n = 100
        df = pd.DataFrame({
            "Engine RPM": np.full(n, 6000),
            "Accelerator Pedal Position (%)": np.full(n, 93),
            "Throttle Position (%)": np.full(n, 86),
            "Knock Retard (*ATDC)": np.zeros(n),
            "Wideband Lambda": np.full(n, 0.92),  # very lean under boost
            "Fuel Rail Pressure (psi)": np.full(n, 58),
            "Commanded EQ Ratio": np.full(n, 0.78),
            "Boost Pressure (PSI)": np.full(n, 12),
            "Charge Air Temperature (*C)": np.full(n, 45),
            "Engine Coolant Temperature (*C)": np.full(n, 92),
            "Current Gear": np.full(n, 4),
            "Injector Duty Cycle (%)": np.full(n, 70),
            "Intake Air Temperature (*C)": np.full(n, 35),
        }, index=np.arange(n) / 10.0)
        df.index.name = "time_seconds"

        result = check_safety(df, column_map, 0, n - 1)
        lean_warning = any(c.metric == "lambda_lean" for c in result.conditions)
        assert lean_warning


# ==========================================
# Knowledge Pack Tests
# ==========================================

class TestKnowledgePacks:
    def test_engine_presets_exist(self):
        assert "5.7 Eagle" in ENGINE_PRESETS
        assert "6.2 Hellcat" in ENGINE_PRESETS
        assert "6.4 BGE" in ENGINE_PRESETS
        assert "3.6 Gen 1" in ENGINE_PRESETS

    def test_hellcat_preset(self):
        hc = ENGINE_PRESETS["6.2 Hellcat"]
        assert hc.displacement == 6.2
        assert hc.max_boost_forced == 11.6
        assert hc.compression_ratio == 9.5

    def test_transmission_presets(self):
        assert "ZF8" in TRANSMISSION_PRESETS
        assert ZF8_8HP70.ratios[1] == 4.714
        assert ZF8_8HP70.ratios[8] == 0.667

    def test_safe_limits(self):
        limits = get_safe_limits("6.2 Hellcat")
        assert limits["max_kr"] == 3.0
        assert limits["max_iat2"] == 65.0
        assert limits["redline"] == 6500

    def test_safe_limits_unknown_engine(self):
        limits = get_safe_limits("Unknown Engine")
        assert limits["max_kr"] == 3.0  # default


# ==========================================
# Database Tests
# ==========================================

class TestDatabase:
    def test_init_db(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        conn = init_db(db_path)
        assert conn is not None
        conn.close()

    def test_add_customer(self, tmp_path):
        db = Database(str(tmp_path / "test.db"))
        cid = db.add_customer("John Doe", phone="555-0123", email="john@test.com")
        assert cid > 0
        customer = db.get_customer(cid)
        assert customer["name"] == "John Doe"
        db.close()

    def test_add_vehicle(self, tmp_path):
        db = Database(str(tmp_path / "test.db"))
        vid = db.add_vehicle(
            vin="2C3CDXCT9NH123456",
            year=2021,
            model="Charger",
            engine="6.2 Hellcat",
            transmission="ZF8",
            fuel="93 Octane",
            power_adder="Hellcat Supercharger (IHI 2.4L)",
        )
        assert vid > 0
        vehicle = db.get_vehicle(vid)
        assert vehicle["engine"] == "6.2 Hellcat"
        db.close()

    def test_add_revision(self, tmp_path):
        db = Database(str(tmp_path / "test.db"))
        vid = db.add_vehicle("VIN123", 2021, "Challenger", "6.2 Hellcat")
        rid = db.add_revision(
            vid, "R08",
            notes="First pull",
            what_changed="+2% fuel above 5600",
            why_changed="High RPM lean",
            result="Lambda corrected, no KR",
        )
        assert rid > 0
        revisions = db.get_revisions(vid)
        assert len(revisions) == 1
        assert revisions[0]["revision_number"] == "R08"
        db.close()

    def test_search_vehicles(self, tmp_path):
        db = Database(str(tmp_path / "test.db"))
        db.add_vehicle("VIN001", 2021, "Charger", "6.2 Hellcat", fuel="E85")
        db.add_vehicle("VIN002", 2019, "Challenger", "6.4 Apache", fuel="93 Octane")
        db.add_vehicle("VIN003", 2022, "Durango", "6.4 BGE", fuel="93 Octane")

        hellcats = db.search_vehicles(engine="Hellcat")
        assert len(hellcats) == 1
        assert hellcats[0]["model"] == "Charger"

        e85 = db.search_vehicles(fuel="E85")
        assert len(e85) == 1

        db.close()


# ==========================================
# Sample Data Tests
# ==========================================

class TestSampleData:
    def test_generate_log(self, tmp_path):
        path = generate_sample_log(
            num_pulls=2,
            filename=str(tmp_path / "test_log.csv"),
        )
        assert os.path.exists(path)
        df = pd.read_csv(path)
        assert len(df) > 100
        assert "Engine RPM" in df.columns
        assert "Wideband Lambda" in df.columns

    def test_generated_log_parseable(self, tmp_path):
        path = generate_sample_log(
            num_pulls=1,
            filename=str(tmp_path / "test_log2.csv"),
        )
        df, meta = parse_csv(path)
        assert meta.row_count > 0
        assert meta.sample_rate_hz > 0


# ==========================================
# WOT Summary Tests
# ==========================================

class TestWTOSummary:
    def test_generate_summary(self, sample_df, column_map):
        config = WTORConfig()
        pulls = detect_wot_pulls(sample_df, column_map, config)
        if pulls:
            summary = generate_wot_summary(pulls[0], sample_df, column_map)
            text = summary.summary_text()
            assert "Pull #1" in text
            assert "RPM" in text
