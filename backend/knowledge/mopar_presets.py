"""
Mopar Knowledge Packs — Engine presets, safe limits, and reference data.

Pack 1: 5.7 / 6.4 Naturally Aspirated
Pack 2: Hellcat / Redeye / TRX
Pack 3: Cammed HEMI
Pack 4: Boosted HEMI
Pack 5: 3.6 Pentastar
Pack 6: ZF8 Transmission
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class EnginePreset:
    """Engine configuration preset."""
    name: str
    displacement: float  # liters
    cylinders: int = 8
    firing_order: str = "1-8-4-3-6-5-7-2"
    redline: int = 6500
    idle_rpm: int = 650
    max_boost_npi: float = 0
    max_boost_forced: float = 15
    stock_injector_size_cc: int = 58
    stock_injector_flow_lbhr: float = 36
    suggested_injector_max_duty: float = 85.0
    safe_max_iat2: float = 60.0
    safe_max_ect: float = 110.0
    safe_max_lambda_boost: float = 0.85
    safe_max_kr: float = 3.0
    fuel_pressure_stock_psi: float = 58.0
    compression_ratio: float = 10.5
    max_safe_rpm: int = 7000
    notes: str = ""


@dataclass
class TransmissionPreset:
    """Transmission configuration preset."""
    name: str
    model: str
    ratios: Dict[int, float] = field(default_factory=dict)
    max_torque_lbft: float = 590
    max_input_rpm: int = 7200
    shift_time_target_ms: float = 250
    notes: str = ""


# ========================================
# ENGINE PRESETS
# ========================================

ENGINE_57_EAGLE = EnginePreset(
    name="5.7 Eagle HEMI",
    displacement=5.7,
    cylinders=8,
    redline=6400,
    idle_rpm=650,
    stock_injector_size_cc=58,
    stock_injector_flow_lbhr=36.0,
    safe_max_iat2=60.0,
    safe_max_ect=110.0,
    safe_max_lambda_boost=0.85,
    compression_ratio=10.5,
    notes="2009+ Eagle heads, VVT, 390 HP stock",
)

ENGINE_57_PRE_EAGLE = EnginePreset(
    name="5.7 Pre-Eagle HEMI",
    displacement=5.7,
    cylinders=8,
    redline=6250,
    idle_rpm=650,
    stock_injector_size_cc=58,
    stock_injector_flow_lbhr=36.0,
    compression_ratio=9.6,
    notes="1992-2008, non-Eagle heads, 345-370 HP stock",
)

ENGINE_61 = EnginePreset(
    name="6.1 HEMI",
    displacement=6.1,
    cylinders=8,
    redline=6400,
    idle_rpm=650,
    stock_injector_size_cc=58,
    stock_injector_flow_lbhr=36.0,
    compression_ratio=10.2,
    notes="SRT8, 425 HP stock, cast iron block variant available",
)

ENGINE_64_APACHE = EnginePreset(
    name="6.4 Apache HEMI",
    displacement=6.4,
    cylinders=8,
    redline=6400,
    idle_rpm=650,
    stock_injector_size_cc=60,
    stock_injector_flow_lbhr=40.0,
    compression_ratio=10.0,
    notes="Cherokee SRT, Durango 392, 475-485 HP stock",
)

ENGINE_64_BGE = EnginePreset(
    name="6.4 BGE HEMI",
    displacement=6.4,
    cylinders=8,
    redline=6400,
    idle_rpm=650,
    stock_injector_size_cc=60,
    stock_injector_flow_lbhr=40.0,
    compression_ratio=10.0,
    notes="392 BGE — Badge Engineering, used in Ram 2500/3500"
)

ENGINE_62_HELLCAT = EnginePreset(
    name="6.2 Hellcat",
    displacement=6.2,
    cylinders=8,
    redline=6500,
    idle_rpm=650,
    max_boost_forced=11.6,
    stock_injector_size_cc=90,
    stock_injector_flow_lbhr=60.0,
    safe_max_iat2=65.0,
    safe_max_lambda_boost=0.82,
    compression_ratio=9.5,
    notes="IHI 2.4L TVS supercharger, 707 HP stock, 650 HP at crank",
)

ENGINE_62_REDEYE = EnginePreset(
    name="6.2 Redeye",
    displacement=6.2,
    cylinders=8,
    redline=6500,
    max_boost_forced=12.5,
    stock_injector_size_cc=90,
    stock_injector_flow_lbhr=60.0,
    compression_ratio=9.5,
    notes="797 HP stock, higher boost than Hellcat",
)

ENGINE_62_TRX = EnginePreset(
    name="6.2 TRX",
    displacement=6.2,
    cylinders=8,
    redline=6400,
    max_boost_forced=11.0,
    stock_injector_size_cc=90,
    stock_injector_flow_lbhr=60.0,
    compression_ratio=9.5,
    notes="702 HP, truck application, higher load conditions",
)

ENGINE_36_GEN1 = EnginePreset(
    name="3.6 Pentastar Gen 1",
    displacement=3.6,
    cylinders=6,
    firing_order="1-2-3-4-5-6",
    redline=6800,
    idle_rpm=700,
    stock_injector_size_cc=44,
    stock_injector_flow_lbhr=28.0,
    safe_max_iat2=55.0,
    safe_max_ect=108.0,
    safe_max_lambda_boost=0.87,
    compression_ratio=10.2,
    notes="2011-2016, 290-305 HP stock, VVT, MultiAir on some variants",
)

ENGINE_36_GEN2 = EnginePreset(
    name="3.6 Pentastar Gen 2",
    displacement=3.6,
    cylinders=6,
    firing_order="1-2-3-4-5-6",
    redline=6800,
    idle_rpm=700,
    stock_injector_size_cc=44,
    stock_injector_flow_lbhr=28.0,
    compression_ratio=11.3,
    notes="2016+, 295-305 HP, improved heads, eTorque on some variants",
)

# Engine preset lookup
ENGINE_PRESETS = {
    "5.7 Eagle": ENGINE_57_EAGLE,
    "5.7 Pre-Eagle": ENGINE_57_PRE_EAGLE,
    "6.1": ENGINE_61,
    "6.4 Apache": ENGINE_64_APACHE,
    "6.4 BGE": ENGINE_64_BGE,
    "6.2 Hellcat": ENGINE_62_HELLCAT,
    "6.2 Redeye": ENGINE_62_REDEYE,
    "6.2 TRX": ENGINE_62_TRX,
    "3.6 Gen 1": ENGINE_36_GEN1,
    "3.6 Gen 2": ENGINE_36_GEN2,
}

# ========================================
# TRANSMISSION PRESETS
# ========================================

ZF8_8HP70 = TransmissionPreset(
    name="ZF8 8HP70",
    model="8HP70/75",
    ratios={1: 4.714, 2: 3.143, 3: 2.106, 4: 1.667,
            5: 1.285, 6: 1.000, 7: 0.839, 8: 0.667},
    max_torque_lbft=590,
    max_input_rpm=7200,
    shift_time_target_ms=250,
    notes="Standard ZF8 in HEMI cars, 590 lb-ft rating",
)

ZF8_8HP90 = TransmissionPreset(
    name="ZF8 8HP90",
    model="8HP90/95",
    ratios={1: 4.714, 2: 3.143, 3: 2.106, 4: 1.667,
            5: 1.285, 6: 1.000, 7: 0.839, 8: 0.667},
    max_torque_lbft=664,
    max_input_rpm=7200,
    shift_time_target_ms=230,
    notes="Hellcat/Redeye/TRX ZF8, higher torque capacity",
)

NAG1_W5A580 = TransmissionPreset(
    name="NAG1 5-speed",
    model="W5A580",
    ratios={1: 3.595, 2: 2.188, 3: 1.405, 4: 1.000, 5: 0.831},
    max_torque_lbft=590,
    max_input_rpm=7200,
    shift_time_target_ms=350,
    notes="Mercedes NAG1, used in 2005-2012 HEMI cars",
)

TRANSMISSION_PRESETS = {
    "ZF8": ZF8_8HP70,
    "ZF8 HP90": ZF8_8HP90,
    "NAG1": NAG1_W5A580,
}

# ========================================
# FUEL REFERENCE
# ========================================

FUEL_REFERENCE = {
    "87 Octane": {"ron": 91, "mon": 83, "aki": 87, "stoich_afr": 14.7, "stoich_lambda": 1.0},
    "91 Octane": {"ron": 96, "mon": 86, "aki": 91, "stoich_afr": 14.7, "stoich_lambda": 1.0},
    "93 Octane": {"ron": 98, "mon": 88, "aki": 93, "stoich_afr": 14.7, "stoich_lambda": 1.0},
    "E85": {"ron": 105, "mon": 89, "aki": 100, "stoich_afr": 9.8, "stoich_lambda": 1.0},
    "Methanol": {"ron": 109, "mon": 89, "aki": 100, "stoich_afr": 6.4, "stoich_lambda": 1.0},
    "Race Gas 100": {"ron": 105, "mon": 94, "aki": 100, "stoich_afr": 14.7, "stoich_lambda": 1.0},
    "Race Gas 110": {"ron": 115, "mon": 104, "aki": 110, "stoich_afr": 14.7, "stoich_lambda": 1.0},
}

# ========================================
# COMMON MODIFICATIONS
# ========================================

COMMON_POWER_ADDERS = [
    "None (N/A)",
    "Hellcat Supercharger (IHI 2.4L)",
    "P1SC-1 ProCharger",
    "Turbos (Single)",
    "Turbos (Twin)",
    "Kenne Bell 2.8",
    "Whipple 2.9",
    "Methanol Injection (Wet)",
    "Methanol Injection (Dry)",
    "Nitrous (Wet)",
    "Nitrous (Dry)",
    "Nitrous + Supercharger",
]

COMMON_FUEL_SETUPS = [
    "93 Octane Pump",
    "E85",
    "E85 + Pump",
    "Race Gas 100",
    "Race Gas 110",
    "Methanol + 93",
    "Methanol + E85",
]

COMMON_CAMSHAFTS = [
    "Stock",
    "MOPAR 270/284 (Stage 1)",
    "Comp Cams NSR 274",
    "Comp Cams 280 Blower",
    "BTR Truck Norris",
    "Livernois Stage 2",
    "Custom Grind",
    "Other",
]

# ========================================
# SAFE LIMITS PER ENGINE
# ========================================

def get_safe_limits(engine_name: str) -> Dict:
    """Get safe operating limits for a given engine."""
    preset = ENGINE_PRESETS.get(engine_name)
    if not preset:
        # Default conservative limits
        return {
            "max_kr": 3.0,
            "max_iat2": 60.0,
            "max_ect": 110.0,
            "max_lambda_boost": 0.85,
            "max_inj_duty": 90.0,
            "redline": 6500,
        }

    return {
        "max_kr": preset.safe_max_kr,
        "max_iat2": preset.safe_max_iat2,
        "max_ect": preset.safe_max_ect,
        "max_lambda_boost": preset.safe_max_lambda_boost,
        "max_inj_duty": preset.suggested_injector_max_duty,
        "redline": preset.redline,
    }


def get_recommended_gear_rpms(
    engine_name: str,
    final_drive: float = 3.09,
    tire_diameter: float = 27.0,
    trans_name: str = "ZF8",
) -> Dict[int, float]:
    """Calculate speed at each RPM in each gear for a given vehicle configuration."""
    preset = ENGINE_PRESETS.get(engine_name)
    trans = TRANSMISSION_PRESETS.get(trans_name, ZF8_8HP70)

    if not preset:
        return {}

    result = {}
    for gear, ratio in trans.ratios.items():
        # Speed = RPM / (gear_ratio * final_drive) * (tire_circumference / 63360) * 60
        tire_circumference = 3.14159 * tire_diameter
        overall_ratio = ratio * final_drive
        # MPH = RPM * tire_circumference / (overall_ratio * 336)
        # Simplified: MPH = RPM / overall_ratio * (tire_diameter * pi / (336 * 12))
        mph_per_rpm = tire_diameter * 3.14159 / (overall_ratio * 336 * 12) * 60
        result[gear] = mph_per_rpm

    return result
