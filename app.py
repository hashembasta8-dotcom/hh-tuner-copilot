"""
HH Tuner Copilot — Streamlit Dashboard

Main UI for the Mopar tuning assistant. Features:
- Vehicle database management
- HPT CSV log upload and analysis
- WOT pull detection and summary
- Fuel correction engine with histogram
- Bank-to-bank analysis
- Knock analysis with classification
- Boost/throttle analysis
- ZF8 transmission analysis
- Acceleration measurement
- Safety system
- Revision comparison
- AI summary
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
import sys
import time

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

from engine.csv_parser import parse_csv, LogMetadata
from engine.channel_normalizer import ChannelNormalizer, HH_PARAMS
from analysis.pull_detector import detect_wot_pulls, WTORConfig, get_pull_data_slice
from analysis.fuel_correction import compute_full_fuel_correction, DataQualityConfig
from analysis.bank_analyzer import analyze_bank_difference
from analysis.fuel_system import analyze_fuel_system
from analysis.knock_analyzer import analyze_knock
from analysis.boost_analyzer import analyze_boost
from analysis.transmission_analyzer import analyze_transmission
from analysis.acceleration import measure_all_ranges, compare_acceleration
from analysis.safety_system import check_safety, SafetyConfig
from analysis.wot_summary import generate_wot_summary
from models.database import Database

# ==========================================
# Page Config
# ==========================================
st.set_page_config(
    page_title="HH Tuner Copilot",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 20px;
        color: white;
        text-align: center;
    }
    .metric-card h3 { color: #e94560; margin: 0; font-size: 14px; }
    .metric-card h1 { margin: 5px 0; font-size: 28px; }
    .stop-pull {
        background: #ff0000;
        color: white;
        padding: 15px;
        border-radius: 8px;
        font-size: 18px;
        font-weight: bold;
        text-align: center;
        animation: pulse 1s infinite;
    }
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.7; }
        100% { opacity: 1; }
    }
    .status-ok { color: #00ff88; }
    .status-warn { color: #ffaa00; }
    .status-danger { color: #ff4444; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# Session State
# ==========================================
if "log_data" not in st.session_state:
    st.session_state.log_data = None
if "log_metadata" not in st.session_state:
    st.session_state.log_metadata = None
if "column_map" not in st.session_state:
    st.session_state.column_map = {}
if "pulls" not in st.session_state:
    st.session_state.pulls = []
if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = {}
if "vehicle_data" not in st.session_state:
    st.session_state.vehicle_data = {}
if "db" not in st.session_state:
    st.session_state.db = Database()


# ==========================================
# Helper Functions
# ==========================================
def color_status(value, good_range, warn_range=None):
    """Return colored metric display."""
    if good_range[0] <= value <= good_range[1]:
        return f":green[{value:.2f}]"
    elif warn_range and warn_range[0] <= value <= warn_range[1]:
        return f":orange[{value:.2f}]"
    else:
        return f":red[{value:.2f}]"


def make_rpm_chart(df, column_map, title="RPM vs Time"):
    """Create an interactive RPM chart."""
    rpm_col = column_map.get("rpm")
    if not rpm_col or rpm_col not in df.columns:
        return None

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df[rpm_col],
        mode="lines", name="RPM",
        line=dict(color="#e94560", width=2),
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Time (sec)",
        yaxis_title="RPM",
        template="plotly_dark",
        height=300,
    )
    return fig


def make_fuel_chart(df, column_map, title="Lambda vs Time"):
    """Create lambda chart with target line."""
    target_col = column_map.get("commanded_lambda") or column_map.get("eq_ratio")
    actual_col = (column_map.get("wideband_lambda")
                  or column_map.get("actual_lambda"))

    fig = go.Figure()

    if target_col and target_col in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df[target_col],
            mode="lines", name="Target",
            line=dict(color="#ffaa00", width=2, dash="dash"),
        ))

    if actual_col and actual_col in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df[actual_col],
            mode="lines", name="Actual",
            line=dict(color="#00ff88", width=2),
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Time (sec)",
        yaxis_title="Lambda",
        template="plotly_dark",
        height=300,
    )
    return fig


def make_knock_chart(df, column_map, pulls=None, title="Knock Retard vs RPM"):
    """Create knock retard chart."""
    kr_col = column_map.get("knock_retard")
    rpm_col = column_map.get("rpm")
    if not kr_col or kr_col not in df.columns:
        return None
    if not rpm_col or rpm_col not in df.columns:
        return None

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df[rpm_col], y=df[kr_col],
        mode="markers", name="KR",
        marker=dict(
            color=df[kr_col],
            colorscale=[[0, "#00ff88"], [0.5, "#ffaa00"], [1, "#ff4444"]],
            size=4,
            opacity=0.7,
        ),
    ))

    fig.update_layout(
        title=title,
        xaxis_title="RPM",
        yaxis_title="Knock Retard (deg)",
        template="plotly_dark",
        height=300,
    )
    return fig


def make_boost_chart(df, column_map, title="Boost vs RPM"):
    """Create boost vs RPM chart."""
    boost_col = column_map.get("boost_pressure") or column_map.get("map")
    rpm_col = column_map.get("rpm")
    if not boost_col or boost_col not in df.columns:
        return None

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df[rpm_col] if rpm_col and rpm_col in df.columns else df.index,
        y=df[boost_col],
        mode="lines", name="Boost",
        line=dict(color="#00aaff", width=2),
    ))
    fig.update_layout(
        title=title,
        xaxis_title="RPM",
        yaxis_title="Boost (psi)" if "psi" in str(column_map.get("boost_pressure", "")).lower() else "MAP (kPa)",
        template="plotly_dark",
        height=300,
    )
    return fig


def make_correction_histogram(histogram_data, title="Fuel Correction Histogram"):
    """Create RPM/load correction heatmap."""
    if not histogram_data:
        return None

    # Build matrix
    rpms = sorted(set(b.rpm_center for b in histogram_data))
    loads = sorted(set(b.load_center for b in histogram_data), reverse=True)

    z = np.full((len(loads), len(rpms)), np.nan)
    for b in histogram_data:
        ri = rpms.index(b.rpm_center)
        li = loads.index(b.load_center)
        z[li][ri] = b.suggested_correction_pct

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=[f"{r:.0f}" for r in rpms],
        y=[f"{l:.2f}" for l in loads],
        colorscale=[
            [0, "#00ff88"],
            [0.5, "#ffffff"],
            [1, "#ff4444"],
        ],
        zmid=0,
        text=[[f"{v:+.1f}%" if not np.isnan(v) else "" for v in row] for row in z],
        texttemplate="%{text}",
        textfont={"size": 10},
        hovertemplate="RPM: %{x}<br>Load: %{y}<br>Correction: %{z:+.1f}%<extra></extra>",
    ))

    fig.update_layout(
        title=title,
        xaxis_title="RPM",
        yaxis_title="Load (VE Ratio)",
        template="plotly_dark",
        height=400,
    )
    return fig


# ==========================================
# Sidebar
# ==========================================
with st.sidebar:
    st.title("🔧 HH Tuner Copilot")
    st.caption("Mopar-First Tuning Assistant")

    # Vehicle selection
    st.subheader("🚗 Vehicle")
    vehicle_name = st.text_input("Vehicle Name", value="", placeholder="e.g. 2021 Charger Hellcat")
    engine_type = st.selectbox("Engine", [
        "5.7 Eagle", "5.7 Pre-Eagle", "6.1", "6.4 Apache", "6.4 BGE",
        "6.2 Hellcat", "6.2 Redeye", "6.2 TRX", "3.6 Gen 1", "3.6 Gen 2", "Custom"
    ])
    trans_type = st.selectbox("Transmission", ["ZF8", "ZF8 HP90", "NAG1"])
    fuel_type = st.selectbox("Fuel", [
        "93 Octane", "E85", "87 Octane", "Race Gas 100", "Race Gas 110", "Methanol"
    ])
    power_adder = st.selectbox("Power Adder", [
        "None (N/A)", "Hellcat Supercharger (IHI 2.4L)", "P1SC-1 ProCharger",
        "Turbos (Single)", "Turbos (Twin)", "Kenne Bell 2.8", "Whipple 2.9",
        "Methanol Injection", "Nitrous",
    ])

    st.divider()
    st.subheader("⚙️ Configuration")
    use_mopar_threshold = st.checkbox("Mopar 86% WOT Threshold", value=True)
    wideband_delay_ms = st.slider("Wideband Delay (ms)", 100, 500, 250)
    correction_cap = st.select_slider("Correction Cap", options=[2, 3, 5, 10], value=5)

    st.divider()
    st.subheader("📊 Session Info")
    if st.session_state.log_metadata:
        meta = st.session_state.log_metadata
        st.write(f"**File:** {meta.filename}")
        st.write(f"**Rows:** {meta.row_count:,}")
        st.write(f"**Columns:** {meta.column_count}")
        st.write(f"**Duration:** {meta.time_span_seconds:.1f}s")
        st.write(f"**Sample Rate:** {meta.sample_rate_hz:.1f} Hz")
    else:
        st.info("No log loaded")


# ==========================================
# Main Tabs
# ==========================================
tab_upload, tab_overview, tab_pulls, tab_fuel, tab_knock, tab_boost, tab_trans, tab_accel, tab_safety, tab_compare = st.tabs([
    "📤 Upload", "📊 Overview", "🏎️ WOT Pulls", "⛽ Fuel", "💥 Knock",
    "🚀 Boost", "⚙️ Transmission", "⏱️ Acceleration", "🛡️ Safety", "🔀 Compare"
])


# ==========================================
# Tab: Upload
# ==========================================
with tab_upload:
    st.header("Upload HPT Log")

    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_file = st.file_uploader(
            "Drop your HPT CSV log here",
            type=["csv"],
            help="Export your log from VCM Scanner as CSV: Log File > Export Log File"
        )

        if uploaded_file:
            with st.spinner("Parsing log file..."):
                # Save to temp file
                temp_path = os.path.join("data", "uploads", uploaded_file.name)
                os.makedirs(os.path.dirname(temp_path), exist_ok=True)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                df, metadata = parse_csv(temp_path)
                st.session_state.log_data = df
                st.session_state.log_metadata = metadata

            st.success(f"Loaded: {metadata.filename} ({metadata.row_count:,} rows, {metadata.column_count} columns)")

            # Channel mapping
            normalizer = ChannelNormalizer()
            mappings = normalizer.get_all_mapped_columns(metadata.columns)

            st.subheader("Channel Mapping")
            mapped_count = len(mappings)
            total_cols = len([c for c in metadata.columns if c != "__time_seconds__"])

            st.write(f"**Auto-mapped:** {mapped_count}/{total_cols} channels")

            # Show mapping table
            if mappings:
                mapping_df = pd.DataFrame([
                    {"Original": k, "HH Parameter": v.hh_name, "Confidence": f"{v.confidence:.0%}", "Category": v.category}
                    for k, v in sorted(mappings.items(), key=lambda x: -x[1].confidence)
                ])
                st.dataframe(mapping_df, use_container_width=True, height=300)

            # Unmapped columns
            unmapped = normalizer.get_unmapped_columns(metadata.columns)
            if unmapped:
                st.warning(f"**Unmapped:** {len(unmapped)} channels")
                with st.expander("Show unmapped channels"):
                    st.write(unmapped)

            # Save mapping
            st.session_state.column_map = {v.hh_name: k for k, v in mappings.items()}

    with col2:
        st.subheader("Quick Actions")
        if st.button("🔍 Auto-analyze", type="primary", use_container_width=True):
            if st.session_state.log_data is not None:
                with st.spinner("Running full analysis..."):
                    df = st.session_state.log_data
                    col_map = st.session_state.column_map
                    config = WTORConfig()
                    config.mopar_throttle_threshold = 86 if use_mopar_threshold else 80

                    pulls = detect_wot_pulls(df, col_map, config, use_mopar_threshold)
                    st.session_state.pulls = pulls

                    # Run all analyzers
                    fuel_corr = compute_full_fuel_correction(
                        df, col_map, pulls,
                        DataQualityConfig(wideband_delay_ms=wideband_delay_ms,
                                          max_correction_pct=correction_cap),
                    )
                    bank_result = analyze_bank_difference(df, col_map)
                    knock_result = analyze_knock(df, col_map, pulls)
                    boost_results = [analyze_boost(df, col_map, p.start_idx, p.end_idx) for p in pulls]
                    fuel_sys_results = [analyze_fuel_system(df, col_map, p.start_idx, p.end_idx) for p in pulls]
                    trans_result = analyze_transmission(df, col_map, pulls)
                    accel_results = measure_all_ranges(df, col_map)
                    safety_results = [check_safety(df, col_map, p.start_idx, p.end_idx) for p in pulls]

                    st.session_state.analysis_results = {
                        "fuel_correction": fuel_corr,
                        "bank_analysis": bank_result,
                        "knock_analysis": knock_result,
                        "boost_analysis": boost_results,
                        "fuel_system": fuel_sys_results,
                        "transmission": trans_result,
                        "acceleration": accel_results,
                        "safety": safety_results,
                    }

                    # Generate WOT summaries
                    summaries = []
                    for i, pull in enumerate(pulls):
                        s = generate_wot_summary(
                            pull, df, col_map,
                            fuel_system_result=fuel_sys_results[i] if i < len(fuel_sys_results) else None,
                            safety_result=safety_results[i] if i < len(safety_results) else None,
                            knock_result=knock_result,
                            boost_result=boost_results[i] if i < len(boost_results) else None,
                        )
                        summaries.append(s)
                    st.session_state.analysis_results["summaries"] = summaries

                st.success("Analysis complete!")
                st.rerun()

        # Demo data
        if st.button("📦 Load Demo Data", use_container_width=True):
            from sample_data import generate_sample_log
            demo_path = os.path.join("data", "demo", "demo_log.csv")
            os.makedirs(os.path.dirname(demo_path), exist_ok=True)
            generate_sample_log(num_pulls=3, filename=demo_path)
            df, metadata = parse_csv(demo_path)
            st.session_state.log_data = df
            st.session_state.log_metadata = metadata
            normalizer = ChannelNormalizer()
            mappings = normalizer.get_all_mapped_columns(metadata.columns)
            st.session_state.column_map = {v.hh_name: k for k, v in mappings.items()}
            st.success("Demo data loaded! Click 'Auto-analyze' to run analysis.")
            st.rerun()


# ==========================================
# Tab: Overview
# ==========================================
with tab_overview:
    st.header("📊 Vehicle Health Overview")

    if not st.session_state.pulls:
        st.info("Upload a log and run analysis to see the overview.")
    else:
        results = st.session_state.analysis_results
        pulls = st.session_state.pulls

        # Safety status grid
        st.subheader("Vehicle Health")
        safety_results = results.get("safety", [])
        fuel_sys = results.get("fuel_system", [])
        knock_result = results.get("knock_analysis")
        boost_results = results.get("boost_analysis", [])
        trans_result = results.get("transmission")
        accel_results = results.get("acceleration", {})

        # Determine overall status per system
        def get_system_status(system_name):
            if system_name == "Fuel":
                if any(fs.is_fuel_limited for fs in fuel_sys):
                    return "❌", "FAIL"
                elif any(len(fs.warnings) > 0 for fs in fuel_sys):
                    return "⚠️", "WARN"
                return "✅", "OK"

            elif system_name == "Spark":
                if knock_result and knock_result.max_kr_overall > 3:
                    return "❌", "FAIL"
                elif knock_result and knock_result.max_kr_overall > 1.5:
                    return "⚠️", "WARN"
                return "✅", "OK"

            elif system_name == "Knock":
                if knock_result and knock_result.repeatable_knock_detected:
                    return "⚠️", "REPEAT"
                elif knock_result and knock_result.max_kr_overall > 2:
                    return "⚠️", "WARN"
                return "✅", "OK"

            elif system_name == "Fuel Pressure":
                drops = [fs.fuel_pressure_drop_pct for fs in fuel_sys if fs.fuel_pressure_start_psi]
                if any(d < -10 for d in drops):
                    return "❌", "FAIL"
                elif any(d < -5 for d in drops):
                    return "⚠️", "WARN"
                return "✅", "OK"

            elif system_name == "Boost":
                if any(b.is_belt_slip for b in boost_results):
                    return "⚠️", "SLIP"
                return "✅", "OK"

            elif system_name == "Throttle":
                if any(b.is_throttle_intervention for b in boost_results):
                    return "⚠️", "INTV"
                return "✅", "OK"

            elif system_name == "Transmission":
                if trans_result and trans_result.slip_events:
                    return "❌", "SLIP"
                return "✅", "OK"

            return "✅", "OK"

        health_systems = ["Fuel", "Spark", "Knock", "Fuel Pressure", "Boost", "Throttle", "Transmission"]
        cols = st.columns(len(health_systems))
        for i, system in enumerate(health_systems):
            icon, status = get_system_status(system)
            with cols[i]:
                st.metric(system, f"{icon} {status}")

        st.divider()

        # Performance metrics
        st.subheader("Performance")
        perf_cols = st.columns(4)
        with perf_cols[0]:
            st.metric("Pulls Detected", len(pulls))
        with perf_cols[1]:
            if knock_result:
                st.metric("Max KR", f"{knock_result.max_kr_overall:.2f}°")
        with perf_cols[2]:
            fuel_corr = results.get("fuel_correction")
            if fuel_corr:
                st.metric("Avg Fuel Correction", f"{fuel_corr.avg_correction_pct:+.2f}%")
        with perf_cols[3]:
            if trans_result:
                st.metric("Shifts Detected", len(trans_result.shifts))

        # Acceleration
        if accel_results:
            st.subheader("Acceleration")
            acc_cols = st.columns(min(len(accel_results), 4))
            for i, (range_name, acc_result) in enumerate(accel_results.items()):
                if acc_result.time_seconds:
                    with acc_cols[i % len(acc_cols)]:
                        st.metric(range_name, f"{acc_result.time_seconds:.2f}s")

        # Pulls table
        st.subheader("WOT Pulls Summary")
        if pulls:
            pull_data = []
            for p in pulls:
                pull_data.append({
                    "Pull": p.pull_id,
                    "Gear": p.gear or "?",
                    "RPM": f"{p.start_rpm:.0f} -> {p.end_rpm:.0f}",
                    "Duration": f"{p.duration_sec:.2f}s",
                    "Boost Peak": f"{p.boost_peak:.1f}" if p.boost_peak else "-",
                    "Max KR": f"{p.max_knock_retard:.2f}°" if p.max_knock_retard else "0°",
                    "Lambda Avg": f"{p.lambda_avg:.3f}" if p.lambda_avg else "-",
                    "Inj Duty": f"{p.injector_duty_peak:.0f}%" if p.injector_duty_peak else "-",
                })
            st.dataframe(pd.DataFrame(pull_data), use_container_width=True)


# ==========================================
# Tab: WOT Pulls
# ==========================================
with tab_pulls:
    st.header("🏎️ WOT Pull Analysis")

    pulls = st.session_state.pulls
    if not pulls:
        st.info("Upload a log and run analysis first.")
    else:
        # Pull selector
        selected_pull = st.selectbox(
            "Select Pull",
            pulls,
            format_func=lambda p: f"Pull #{p.pull_id} — Gear {p.gear or '?'} — {p.start_rpm:.0f}-{p.end_rpm:.0f} RPM ({p.duration_sec:.2f}s)"
        )

        if selected_pull:
            # Summary
            st.subheader(f"Pull #{selected_pull.pull_id} Summary")

            summaries = st.session_state.analysis_results.get("summaries", [])
            if summaries and selected_pull.pull_id <= len(summaries):
                summary = summaries[selected_pull.pull_id - 1]
                st.code(summary.summary_text(), language=None)
            else:
                # Fallback to basic pull info
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("RPM Range", f"{selected_pull.start_rpm:.0f} → {selected_pull.end_rpm:.0f}")
                col2.metric("Duration", f"{selected_pull.duration_sec:.2f}s")
                col3.metric("Boost Peak", f"{selected_pull.boost_peak:.1f} psi" if selected_pull.boost_peak else "N/A")
                col4.metric("Max KR", f"{selected_pull.max_knock_retard:.2f}°" if selected_pull.max_knock_retard else "0°")

            # Charts for selected pull
            df = st.session_state.log_data
            col_map = st.session_state.column_map

            if df is not None:
                pull_data = df.iloc[selected_pull.start_idx:selected_pull.end_idx + 1]

                chart_col1, chart_col2 = st.columns(2)
                with chart_col1:
                    fig = make_rpm_chart(pull_data, col_map, f"Pull #{selected_pull.pull_id} — RPM")
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

                with chart_col2:
                    fig = make_fuel_chart(pull_data, col_map, f"Pull #{selected_pull.pull_id} — Lambda")
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

                chart_col3, chart_col4 = st.columns(2)
                with chart_col3:
                    fig = make_knock_chart(pull_data, col_map, title=f"Pull #{selected_pull.pull_id} — Knock Retard")
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

                with chart_col4:
                    fig = make_boost_chart(pull_data, col_map, title=f"Pull #{selected_pull.pull_id} — Boost")
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

        # Pull list
        st.divider()
        st.subheader("All Pulls")
        for p in pulls:
            with st.expander(f"Pull #{p.pull_id} — Gear {p.gear or '?'} — {p.start_rpm:.0f}-{p.end_rpm:.0f} RPM"):
                st.write(p.summary_text())


# ==========================================
# Tab: Fuel
# ==========================================
with tab_fuel:
    st.header("⛽ Fuel Correction Analysis")

    results = st.session_state.analysis_results
    fuel_corr = results.get("fuel_correction")

    if not fuel_corr:
        st.info("Run analysis to see fuel correction data.")
    else:
        # Summary
        col1, col2, col3 = st.columns(3)
        col1.metric("Avg Correction", f"{fuel_corr.avg_correction_pct:+.2f}%")
        col2.metric("Valid Samples", f"{fuel_corr.valid_samples:,}")
        col3.metric("Max Allowed", f"±{fuel_corr.max_correction_applied:.0f}%")

        if fuel_corr.leanest_rpm:
            st.warning(f"Leanest point: {fuel_corr.leanest_correction_pct:+.2f}% @ {fuel_corr.leanest_rpm:.0f} RPM")

        # Histogram
        if fuel_corr.histogram:
            st.subheader("Correction Histogram (RPM × Load)")
            fig = make_correction_histogram(fuel_corr.histogram)
            if fig:
                st.plotly_chart(fig, use_container_width=True)

            # Table
            hist_df = pd.DataFrame([{
                "RPM": f"{b.rpm_center:.0f}",
                "Load": f"{b.load_center:.2f}",
                "Samples": b.sample_count,
                "Mean Error": f"{b.mean_error_pct:+.2f}%",
                "Median Error": f"{b.median_error_pct:+.2f}%",
                "Std Dev": f"{b.std_dev:.2f}",
                "Suggested": f"{b.suggested_correction_pct:+.2f}%",
                "Confidence": b.confidence,
            } for b in fuel_corr.histogram])
            st.dataframe(hist_df, use_container_width=True)

        # Bank-to-bank
        bank_result = results.get("bank_analysis")
        if bank_result:
            st.subheader("Bank-to-Bank Comparison")
            if bank_result.differences:
                bank_df = pd.DataFrame([{
                    "RPM Range": f"{d.rpm_min:.0f}-{d.rpm_max:.0f}",
                    "Avg Diff": f"{d.avg_difference_pct:+.2f}%",
                    "Max Diff": f"{d.max_difference_pct:+.2f}%",
                    "Samples": d.samples,
                    "Warning": d.warning or "",
                } for d in bank_result.differences])
                st.dataframe(bank_df, use_container_width=True)

                if bank_result.recommendation:
                    st.warning(bank_result.recommendation)
            else:
                st.info("Bank-to-bank data not available (need both bank lambda channels).")


# ==========================================
# Tab: Knock
# ==========================================
with tab_knock:
    st.header("💥 Knock Analysis")

    knock_result = results.get("knock_analysis")
    if not knock_result:
        st.info("Run analysis to see knock data.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Max KR", f"{knock_result.max_kr_overall:.2f}°")
        col2.metric("Total Events", knock_result.total_knock_events)
        col3.metric("Pulls Analyzed", knock_result.pulls_analyzed)

        if knock_result.clusters:
            st.subheader("Knock Classifications")
            for cluster in knock_result.clusters:
                severity_colors = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}
                icon = severity_colors.get(cluster.severity, "⚪")
                with st.expander(f"{icon} {cluster.classification.value} — {cluster.rpm_min:.0f}-{cluster.rpm_max:.0f} RPM (peak {cluster.kr_peak:.2f}°)"):
                    st.write(cluster.description)
                    st.write(f"**Severity:** {cluster.severity}")
                    st.write(f"**Occurs in pulls:** {cluster.occurs_in_pulls}")

        # Knock chart
        df = st.session_state.log_data
        col_map = st.session_state.column_map
        if df is not None:
            fig = make_knock_chart(df, col_map, knock_result)
            if fig:
                st.plotly_chart(fig, use_container_width=True)

        if knock_result.recommendations:
            st.subheader("Recommendations")
            for r in knock_result.recommendations:
                st.info(r)


# ==========================================
# Tab: Boost
# ==========================================
with tab_boost:
    st.header("🚀 Boost / Throttle Analysis")

    boost_results = results.get("boost_analysis", [])
    if not boost_results:
        st.info("Run analysis to see boost data.")
    else:
        for i, boost_result in enumerate(boost_results):
            pull = st.session_state.pulls[i] if i < len(st.session_state.pulls) else None
            with st.expander(f"Pull #{i+1}" + (f" — {pull.start_rpm:.0f}-{pull.end_rpm:.0f} RPM" if pull else "")):
                st.code(boost_result.summary_text(), language=None)


# ==========================================
# Tab: Transmission
# ==========================================
with tab_trans:
    st.header("⚙️ ZF8 Transmission Analysis")

    trans_result = results.get("transmission")
    if not trans_result:
        st.info("Run analysis to see transmission data.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Shifts Detected", len(trans_result.shifts))
        col2.metric("WOT Shifts", trans_result.wot_shifts_count)
        col3.metric("Avg Shift Time", f"{trans_result.avg_shift_duration_ms:.0f} ms")
        col4.metric("Max Overshoot", f"{trans_result.max_overshoot_rpm:.0f} rpm")

        if trans_result.slip_events:
            st.warning(f"Transmission slip detected in {len(trans_result.slip_events)} instances!")

        # Shift table
        if trans_result.shifts:
            st.subheader("Shift Log")
            shift_df = pd.DataFrame([{
                "Shift": f"{s.from_gear}→{s.to_gear}",
                "Time (ms)": f"{s.duration_ms:.0f}",
                "RPM Before": f"{s.rpm_before:.0f}",
                "RPM After": f"{s.rpm_after:.0f}",
                "Target RPM": f"{s.rpm_target:.0f}",
                "Overshoot": f"{s.overshoot_rpm:+.0f}",
                "WOT": "Yes" if s.is_wot else "No",
            } for s in trans_result.shifts])
            st.dataframe(shift_df, use_container_width=True)

        if trans_result.recommendations:
            st.subheader("Recommendations")
            for r in trans_result.recommendations:
                st.info(r)


# ==========================================
# Tab: Acceleration
# ==========================================
with tab_accel:
    st.header("⏱️ Acceleration Analysis")

    accel_results = results.get("acceleration", {})
    if not accel_results:
        st.info("Run analysis to see acceleration data.")
    else:
        for range_name, acc in accel_results.items():
            if acc.time_seconds:
                col1, col2, col3 = st.columns(3)
                col1.metric(range_name, f"{acc.time_seconds:.2f}s")
                if acc.gear_start and acc.gear_end:
                    col2.metric("Gear", f"{acc.gear_start} → {acc.gear_end}")
                if acc.start_rpm and acc.end_rpm:
                    col3.metric("RPM", f"{acc.start_rpm:.0f} → {acc.end_rpm:.0f}")

                if acc.segments:
                    with st.expander(f"Breakdown — {range_name}"):
                        seg_df = pd.DataFrame([{
                            "Range": f"{s.speed_start:.0f}-{s.speed_end:.0f}",
                            "Time": f"{s.time_seconds:.2f}s",
                        } for s in acc.segments])
                        st.dataframe(seg_df, use_container_width=True)


# ==========================================
# Tab: Safety
# ==========================================
with tab_safety:
    st.header("🛡️ Safety System")

    safety_results = results.get("safety", [])
    if not safety_results:
        st.info("Run analysis to see safety data.")
    else:
        for i, safety in enumerate(safety_results):
            pull = st.session_state.pulls[i] if i < len(st.session_state.pulls) else None

            if safety.stop_pull:
                st.markdown(f'<div class="stop-pull">🚨 STOP PULL — Pull #{i+1}</div>', unsafe_allow_html=True)

            with st.expander(f"Pull #{i+1} Safety" + (f" — {pull.start_rpm:.0f}-{pull.end_rpm:.0f} RPM" if pull else ""),
                           expanded=safety.stop_pull):
                st.code(safety.summary_text(), language=None)

        # Aggregate
        from analysis.safety_system import get_safety_summary
        agg = get_safety_summary(safety_results)
        st.subheader("Overall")
        col1, col2, col3 = st.columns(3)
        col1.metric("Pulls Safe", f"{agg['pulls_analyzed'] - agg['stop_pull_count']}/{agg['pulls_analyzed']}")
        col2.metric("Critical Events", agg["critical_count"])
        col3.metric("Stop Pull Events", agg["stop_pull_count"])


# ==========================================
# Tab: Compare
# ==========================================
with tab_compare:
    st.header("🔀 Revision Compare")

    st.info("Upload two logs (current + previous revision) to compare side-by-side.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Revision A (Previous)")
        rev_a_file = st.file_uploader("Upload Revision A", type=["csv"], key="rev_a")
    with col2:
        st.subheader("Revision B (Current)")
        rev_b_file = st.file_uploader("Upload Revision B", type=["csv"], key="rev_b")

    if rev_a_file and rev_b_file:
        if st.button("Compare Revisions", type="primary"):
            with st.spinner("Analyzing both revisions..."):
                # Parse both
                temp_a = os.path.join("data", "uploads", rev_a_file.name)
                temp_b = os.path.join("data", "uploads", rev_b_file.name)
                os.makedirs(os.path.dirname(temp_a), exist_ok=True)

                with open(temp_a, "wb") as f:
                    f.write(rev_a_file.getbuffer())
                with open(temp_b, "wb") as f:
                    f.write(rev_b_file.getbuffer())

                df_a, meta_a = parse_csv(temp_a)
                df_b, meta_b = parse_csv(temp_b)

                normalizer = ChannelNormalizer()
                map_a = {v.hh_name: k for k, v in normalizer.get_all_mapped_columns(meta_a.columns).items()}
                map_b = {v.hh_name: k for k, v in normalizer.get_all_mapped_columns(meta_b.columns).items()}

                # Detect pulls in both
                config = WTORConfig()
                pulls_a = detect_wot_pulls(df_a, map_a, config, use_mopar_threshold)
                pulls_b = detect_wot_pulls(df_b, map_b, config, use_mopar_threshold)

            st.success(f"Rev A: {len(pulls_a)} pulls | Rev B: {len(pulls_b)} pulls")

            # Side-by-side pull comparison
            if pulls_a and pulls_b:
                # Use best pull from each
                best_a = max(pulls_a, key=lambda p: p.peak_rpm)
                best_b = max(pulls_b, key=lambda p: p.peak_rpm)

                st.subheader("Best Pull Comparison")
                comp_df = pd.DataFrame({
                    "Metric": ["Duration", "RPM Start", "RPM End", "Boost Peak", "Max KR", "Lambda Avg"],
                    "Rev A": [
                        f"{best_a.duration_sec:.2f}s",
                        f"{best_a.start_rpm:.0f}",
                        f"{best_a.end_rpm:.0f}",
                        f"{best_a.boost_peak:.1f}" if best_a.boost_peak else "-",
                        f"{best_a.max_knock_retard:.2f}°" if best_a.max_knock_retard else "0°",
                        f"{best_a.lambda_avg:.3f}" if best_a.lambda_avg else "-",
                    ],
                    "Rev B": [
                        f"{best_b.duration_sec:.2f}s",
                        f"{best_b.start_rpm:.0f}",
                        f"{best_b.end_rpm:.0f}",
                        f"{best_b.boost_peak:.1f}" if best_b.boost_peak else "-",
                        f"{best_b.max_knock_retard:.2f}°" if best_b.max_knock_retard else "0°",
                        f"{best_b.lambda_avg:.3f}" if best_b.lambda_avg else "-",
                    ],
                })
                st.dataframe(comp_df, use_container_width=True)

                # Acceleration comparison
                accel_a = measure_all_ranges(df_a, map_a)
                accel_b = measure_all_ranges(df_b, map_b)

                if accel_a and accel_b:
                    st.subheader("Acceleration Comparison")
                    for range_name in accel_a:
                        if range_name in accel_b:
                            acc_a = accel_a[range_name]
                            acc_b = accel_b[range_name]
                            if acc_a.time_seconds and acc_b.time_seconds:
                                delta = acc_b.time_seconds - acc_a.time_seconds
                                st.metric(
                                    range_name,
                                    f"{acc_b.time_seconds:.2f}s",
                                    delta=f"{delta:+.2f}s",
                                    delta_color="inverse",
                                )

                # Lambda comparison chart
                st.subheader("Lambda Comparison")
                fig = go.Figure()
                rpm_col_a = map_a.get("rpm")
                lam_col_a = map_a.get("wideband_lambda") or map_a.get("actual_lambda")
                rpm_col_b = map_b.get("rpm")
                lam_col_b = map_b.get("wideband_lambda") or map_b.get("actual_lambda")

                if rpm_col_a and lam_col_a and rpm_col_a in df_a.columns:
                    fig.add_trace(go.Scatter(
                        x=df_a[rpm_col_a], y=df_a[lam_col_a],
                        mode="markers", name="Rev A",
                        marker=dict(color="#ffaa00", size=3, opacity=0.5),
                    ))
                if rpm_col_b and lam_col_b and rpm_col_b in df_b.columns:
                    fig.add_trace(go.Scatter(
                        x=df_b[rpm_col_b], y=df_b[lam_col_b],
                        mode="markers", name="Rev B",
                        marker=dict(color="#00ff88", size=3, opacity=0.5),
                    ))

                fig.update_layout(
                    template="plotly_dark",
                    xaxis_title="RPM",
                    yaxis_title="Lambda",
                    height=400,
                )
                st.plotly_chart(fig, use_container_width=True)


# ==========================================
# Footer
# ==========================================
st.divider()
st.caption("HH Tuner Copilot v1.0 — Mopar-First Tuning Assistant | Measure → Calculate → Compare → Diagnose → Recommend")
