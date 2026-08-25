"""
Sample Data Generator — Creates realistic HPT-style CSV logs for testing.

Generates synthetic data mimicking:
- Idle cruise and WOT pull driving patterns
- Proper RPM lambda spark knock boost and fuel pressure dynamics
- Gear shifts and realistic sensor behavior
"""

import numpy as np
import pandas as pd
from typing import Optional, List
import os


def generate_sample_log(
    num_pulls: int = 3,
    sample_rate_hz: float = 10,
    base_rpm: float = 650,
    peak_rpm: float = 6500,
    include_knock: bool = True,
    include_fuel_pressure_drop: bool = True,
    filename: str = "sample_hpt_log.csv",
) -> str:
    """Generate a realistic HPT-style CSV log file.
    
    Returns the file path of the generated log.
    """
    duration_per_section = 30  # seconds per driving section
    total_sections = num_pulls + 2  # idle + cruise + pulls
    total_time = total_sections * duration_per_section
    total_samples = int(total_time * sample_rate_hz)

    time = np.arange(total_samples) / sample_rate_hz

    # Initialize arrays
    rpm = np.full(total_samples, base_rpm, dtype=float)
    accelerator = np.full(total_samples, 15.0)
    throttle = np.full(total_samples, 8.0)
    map_kpa = np.full(total_samples, 30.0)
    ect = np.full(total_samples, 92.0)
    iat = np.full(total_samples, 35.0)
    iat2 = np.full(total_samples, 38.0)
    spark = np.full(total_samples, 22.0)
    knock_retard = np.zeros(total_samples)
    commanded_lambda = np.full(total_samples, 1.0)
    actual_lambda = np.full(total_samples, 1.0)
    fuel_pressure = np.full(total_samples, 58.0)
    low_side_pressure = np.full(total_samples, 55.0)
    inj_duty = np.full(total_samples, 15.0)
    inj_pw = np.full(total_samples, 1.5)
    vehicle_speed = np.full(total_samples, 0.0)
    gear = np.zeros(total_samples, dtype=float)
    trans_input_rpm = np.full(total_samples, 650.0)
    trans_output_rpm = np.full(total_samples, 650.0)
    boost_psi = np.zeros(total_samples)
    ethanol_content = np.full(total_samples, 0.0)

    # Generate WOT pulls
    pull_start_samples = []
    samples_per_section = int(duration_per_section * sample_rate_hz)

    for pull_num in range(num_pulls):
        # Each pull starts after idle/cruise
        section_start = (1 + pull_num) * samples_per_section
        pull_duration = np.random.uniform(4, 8)  # 4-8 second pull
        pull_samples = int(pull_duration * sample_rate_hz)
        pull_end = min(section_start + pull_samples, total_samples)

        # Ramp up
        ramp_up = int(1.5 * sample_rate_hz)
        # Steady WOT
        steady = pull_samples - ramp_up - int(1.0 * sample_rate_hz)
        # Ramp down
        ramp_down = int(1.0 * sample_rate_hz)

        idx = section_start
        if idx >= total_samples:
            break

        # Ramp up phase
        ramp_end = min(idx + ramp_up, pull_end)
        for i in range(idx, ramp_end):
            progress = (i - idx) / max(ramp_up, 1)
            accelerator[i] = 15 + 80 * progress
            throttle[i] = 8 + 78 * progress
            rpm[i] = base_rpm + (3500 - base_rpm) * progress
            map_kpa[i] = 30 + 80 * progress
            gear[i] = 3 if progress > 0.3 else 2
            vehicle_speed[i] = 30 + 40 * progress
            commanded_lambda[i] = 1.0 - 0.22 * progress  # rich for WOT
            actual_lambda[i] = 1.0 - 0.20 * progress + np.random.normal(0, 0.01)
            fuel_pressure[i] = 58 - 0.5 * progress
            inj_duty[i] = 15 + 50 * progress
            inj_pw[i] = 1.5 + 3.0 * progress
            spark[i] = 22 - 5 * progress
            boost_psi[i] = 0 + 8 * progress
            trans_input_rpm[i] = rpm[i]
            trans_output_rpm[i] = rpm[i] / 3.143
            knock_retard[i] = 0

        # Steady WOT phase
        steady_start = ramp_end
        steady_end = min(steady_start + steady, pull_end)
        for i in range(steady_start, steady_end):
            pull_progress = (i - steady_start) / max(steady, 1)
            rpm[i] = 3500 + 3000 * pull_progress
            accelerator[i] = 95 + np.random.normal(0, 1)
            throttle[i] = 92 + np.random.normal(0, 1)
            map_kpa[i] = 110 + 10 * pull_progress
            boost_psi[i] = 8 + 2 * pull_progress
            gear[i] = 3 if pull_progress < 0.5 else 4
            vehicle_speed[i] = 70 + 50 * pull_progress
            commanded_lambda[i] = 0.78
            actual_lambda[i] = 0.79 + 0.03 * pull_progress + np.random.normal(0, 0.008)
            fuel_pressure[i] = 57.5 - 2.0 * pull_progress if include_fuel_pressure_drop else 57.5
            low_side_pressure[i] = 54.5 - 1.0 * pull_progress
            inj_duty[i] = 65 + 25 * pull_progress
            inj_pw[i] = 4.5 + 1.5 * pull_progress
            spark[i] = 17 + 3 * pull_progress
            knock_retard[i] = (np.random.random() < 0.1) * np.random.uniform(0.5, 2.5) if include_knock else 0
            iat2[i] = 38 + 20 * pull_progress
            trans_input_rpm[i] = rpm[i]
            trans_output_rpm[i] = rpm[i] / (2.106 if gear[i] == 3 else 1.667)

        # Ramp down
        ramp_start = steady_end
        ramp_end = min(ramp_start + ramp_down, pull_end)
        for i in range(ramp_start, ramp_end):
            progress = (i - ramp_start) / max(ramp_down, 1)
            accelerator[i] = 92 - 77 * progress
            throttle[i] = 85 - 77 * progress
            rpm[i] = 6500 - 3000 * progress
            map_kpa[i] = 110 - 80 * progress
            boost_psi[i] = 10 - 10 * progress
            commanded_lambda[i] = 0.78 + 0.22 * progress
            actual_lambda[i] = 0.82 + 0.18 * progress
            fuel_pressure[i] = 55.5 + 2.5 * progress
            inj_duty[i] = 90 - 75 * progress
            spark[i] = 20 - 2 * progress
            vehicle_speed[i] = 120 - 50 * progress
            gear[i] = 4 if progress < 0.5 else 3
            knock_retard[i] = 0

        # Set remaining to idle
        for i in range(ramp_end, pull_end):
            accelerator[i] = 15
            throttle[i] = 8
            rpm[i] = base_rpm + np.random.normal(0, 20)
            map_kpa[i] = 30
            gear[i] = 0
            vehicle_speed[i] = 0
            commanded_lambda[i] = 1.0
            actual_lambda[i] = 1.0
            fuel_pressure[i] = 58
            inj_duty[i] = 15
            spark[i] = 22
            knock_retard[i] = 0

        pull_start_samples.append(section_start)

    # Add noise only to non-WOT sections (idle/cruise)
    rpm += np.random.normal(0, 5, total_samples)
    actual_lambda += np.random.normal(0, 0.003, total_samples)
    fuel_pressure += np.random.normal(0, 0.2, total_samples)
    spark += np.random.normal(0, 0.2, total_samples)

    # Clamp values
    rpm = np.clip(rpm, 0, 8000)
    throttle = np.clip(throttle, 0, 100)
    accelerator = np.clip(accelerator, 0, 100)
    actual_lambda = np.clip(actual_lambda, 0.6, 1.2)
    fuel_pressure = np.clip(fuel_pressure, 0, 70)
    knock_retard = np.clip(knock_retard, 0, 10)

    # Build DataFrame
    df = pd.DataFrame({
        "Time (s)": np.round(time, 3),
        "Engine RPM": np.round(rpm, 0).astype(int),
        "Accelerator Pedal Position (%)": np.round(accelerator, 1),
        "Throttle Position (%)": np.round(throttle, 1),
        "Manifold Absolute Pressure (kPa)": np.round(map_kpa, 1),
        "Engine Coolant Temperature (*C)": np.round(ect, 1),
        "Intake Air Temperature (*C)": np.round(iat, 1),
        "Charge Air Temperature (*C)": np.round(iat2, 1),
        "Spark Advance (*ATDC)": np.round(spark, 1),
        "Knock Retard (*ATDC)": np.round(knock_retard, 2),
        "Commanded EQ Ratio": np.round(commanded_lambda, 4),
        "Wideband Lambda": np.round(actual_lambda, 4),
        "Fuel Rail Pressure (psi)": np.round(fuel_pressure, 1),
        "Low Side Fuel Pressure (psi)": np.round(low_side_pressure, 1),
        "Injector Duty Cycle (%)": np.round(inj_duty, 1),
        "Injector Pulse Width (ms)": np.round(inj_pw, 2),
        "Vehicle Speed (MPH)": np.round(vehicle_speed, 1),
        "Current Gear": gear,
        "Trans Input Speed (RPM)": np.round(trans_input_rpm, 0).astype(int),
        "Trans Output Speed (RPM)": np.round(trans_output_rpm, 0).astype(int),
        "Boost Pressure (PSI)": np.round(boost_psi, 1),
    })

    # Save
    os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
    df.to_csv(filename, index=False)
    return filename


def generate_revision_log(
    base_log_path: str,
    revision_modifications: dict,
    output_path: str,
) -> str:
    """Generate a modified revision of an existing log.
    
    revision_modifications can include:
    - timing_offset: +/- degrees of spark
    - lambda_offset: +/- lambda change
    - boost_offset: +/- psi change
    """
    df = pd.read_csv(base_log_path)

    if "timing_offset" in df.columns:
        df["Spark Advance (*ATDC)"] += revision_modifications.get("timing_offset", 0)

    if "Wideband Lambda" in df.columns:
        df["Wideband Lambda"] += revision_modifications.get("lambda_offset", 0)

    if "Boost Pressure (PSI)" in df.columns:
        df["Boost Pressure (PSI)"] += revision_modifications.get("boost_offset", 0)

    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = generate_sample_log(
        num_pulls=4,
        filename="sample_data/hpt_log_r08.csv",
    )
    print(f"Generated sample log: {path}")
    print(f"Rows: {len(pd.read_csv(path))}")
