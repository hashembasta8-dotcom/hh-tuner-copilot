"""
Channel Normalizer — Maps HPT scanner channel names to standard HH parameters.

Different scanner configurations produce different column names for the same data.
This module normalizes them to a consistent internal format.
"""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


# Standard HH parameter names (internal canonical form)
HH_PARAMS = {
    # Engine
    "rpm": {"unit": "RPM", "category": "engine"},
    "accelerator_pedal": {"unit": "%", "category": "engine"},
    "throttle_position": {"unit": "%", "category": "engine"},
    "map": {"unit": "kPa", "category": "engine"},
    "boost_pressure": {"unit": "psi", "category": "engine"},
    "iat": {"unit": "C", "category": "engine"},
    "iat2": {"unit": "C", "category": "engine"},
    "ect": {"unit": "C", "category": "engine"},
    "spark_advance": {"unit": "deg", "category": "engine"},
    "knock_retard": {"unit": "deg", "category": "engine"},
    "load": {"unit": "%", "category": "engine"},
    "volumetric_efficiency": {"unit": "%", "category": "engine"},
    "airmass": {"unit": "mg/cyl", "category": "engine"},
    "commanded_airflow": {"unit": "g/s", "category": "engine"},

    # Fuel
    "commanded_lambda": {"unit": "lambda", "category": "fuel"},
    "actual_lambda": {"unit": "lambda", "category": "fuel"},
    "eq_ratio": {"unit": "EQ", "category": "fuel"},
    "wideband_lambda": {"unit": "lambda", "category": "fuel"},
    "afr": {"unit": "AFR", "category": "fuel"},
    "commanded_afr": {"unit": "AFR", "category": "fuel"},
    "stft_b1": {"unit": "%", "category": "fuel"},
    "stft_b2": {"unit": "%", "category": "fuel"},
    "ltft_b1": {"unit": "%", "category": "fuel"},
    "ltft_b2": {"unit": "%", "category": "fuel"},
    "fuel_pressure": {"unit": "psi", "category": "fuel"},
    "fuel_pressure_commanded": {"unit": "psi", "category": "fuel"},
    "low_side_pressure": {"unit": "psi", "category": "fuel"},
    "injector_pulse_width": {"unit": "ms", "category": "fuel"},
    "injector_duty_cycle": {"unit": "%", "category": "fuel"},
    "ethanol_content": {"unit": "%", "category": "fuel"},
    "fuel_type": {"unit": "", "category": "fuel"},
    "fuel_temp": {"unit": "C", "category": "fuel"},

    # Transmission
    "current_gear": {"unit": "", "category": "transmission"},
    "vehicle_speed": {"unit": "mph", "category": "transmission"},
    "trans_input_rpm": {"unit": "RPM", "category": "transmission"},
    "trans_output_rpm": {"unit": "RPM", "category": "transmission"},
    "converter_slip": {"unit": "%", "category": "transmission"},
    "torque_delivered": {"unit": "lb-ft", "category": "transmission"},
    "torque_requested": {"unit": "lb-ft", "category": "transmission"},
    "torque_limit": {"unit": "lb-ft", "category": "transmission"},
    "trans_line_pressure": {"unit": "psi", "category": "transmission"},

    # VVT / Cam
    "intake_cam_commanded": {"unit": "deg", "category": "vvt"},
    "intake_cam_actual": {"unit": "deg", "category": "vvt"},
    "exhaust_cam_commanded": {"unit": "deg", "category": "vvt"},
    "exhaust_cam_actual": {"unit": "deg", "category": "vvt"},

    # Boost
    "desired_boost": {"unit": "psi", "category": "boost"},
    "actual_boost": {"unit": "psi", "category": "boost"},
    "bypass_position": {"unit": "%", "category": "boost"},
    "wastegate_position": {"unit": "%", "category": "boost"},

    # Misfire
    "misfire_cyl1": {"unit": "count", "category": "misfire"},
    "misfire_cyl2": {"unit": "count", "category": "misfire"},
    "misfire_cyl3": {"unit": "count", "category": "misfire"},
    "misfire_cyl4": {"unit": "count", "category": "misfire"},
    "misfire_cyl5": {"unit": "count", "category": "misfire"},
    "misfire_cyl6": {"unit": "count", "category": "misfire"},
    "misfire_cyl7": {"unit": "count", "category": "misfire"},
    "misfire_cyl8": {"unit": "count", "category": "misfire"},
    "misfire_total": {"unit": "count", "category": "misfire"},

    # Environment
    "barometric_pressure": {"unit": "psi", "category": "environment"},
    "ambient_temp": {"unit": "C", "category": "environment"},
    "humidity": {"unit": "%", "category": "environment"},
}


# Mapping from common HPT channel names -> HH canonical names
# Each entry: (pattern_to_match, hh_canonical_name, optional_scale_fn)
# Patterns are case-insensitive regex applied to the column header.

HPT_CHANNEL_MAP: List[Tuple[str, str, Optional[str]]] = [
    # RPM
    (r"engine\s*rpm\b", "rpm", None),
    (r"\brpm\b", "rpm", None),

    # Accelerator / Throttle
    (r"accelerat(or|ing)\s*(pedal)?\s*pos", "accelerator_pedal", None),
    (r"pedal\s*pos", "accelerator_pedal", None),
    (r"app\s*sensor", "accelerator_pedal", None),
    (r"throttle\s*pos(ition)?\s*(sensor)?\s*[12]?", "throttle_position", None),
    (r"throt\b", "throttle_position", None),
    (r"tps\b", "throttle_position", None),

    # MAP / Boost
    (r"manifold\s*absolute\s*press", "map", None),
    (r"\bmap\b(?!.*(?:sensor|error|code))", "map", None),
    (r"boost\s*press(ure)?", "boost_pressure", None),
    (r"boost\s*(psi|psi\s*gauge)", "boost_pressure", None),
    (r"boost\b", "boost_pressure", None),
    (r"desired\s*boost", "desired_boost", None),
    (r"actual\s*boost", "actual_boost", None),

    # Temperatures
    (r"intake\s*air\s*temp\b(?!\s*2)", "iat", None),
    (r"\biat\b(?!\s*[2-9])", "iat", None),
    (r"intake\s*air\s*temp\s*2", "iat2", None),
    (r"\biat\s*2\b", "iat2", None),
    (r"charge\s*air\s*temp", "iat2", None),
    (r"post\s*(inter)?cooler", "iat2", None),
    (r"engine\s*cool(ant)?\s*temp", "ect", None),
    (r"\bect\b", "ect", None),
    (r"coolant\s*temp", "ect", None),

    # Spark / Knock
    (r"spark\s*adv(ance)?", "spark_advance", None),
    (r"ignition\s*adv(ance)?", "spark_advance", None),
    (r"timing\s*adv(ance)?", "spark_advance", None),
    (r"spark\b", "spark_advance", None),
    (r"knock\s*retard", "knock_retard", None),
    (r"knock\s*comp", "knock_retard", None),
    (r"\bkr\b", "knock_retard", None),

    # Load / VE / Airmass
    (r"engine\s*load\b", "load", None),
    (r"cylinder\s*airmass", "airmass", None),
    (r"airmass\b", "airmass", None),
    (r"volumetric\s*eff", "volumetric_efficiency", None),
    (r"\bve\b", "volumetric_efficiency", None),
    (r"commanded\s*airflow", "commanded_airflow", None),

    # Lambda / AFR / EQ
    (r"commanded\s*lambda", "commanded_lambda", None),
    (r"target\s*lambda", "commanded_lambda", None),
    (r"desired\s*lambda", "commanded_lambda", None),
    (r"(actual|measured)\s*lambda", "actual_lambda", None),
    (r"wideband\s*lambda", "wideband_lambda", None),
    (r"wb\s*lambda", "wideband_lambda", None),
    (r"o2\s*(sensor)?\s*[12]\s*(lambda|v)", "actual_lambda", None),
    (r"lambda", "actual_lambda", None),
    (r"commanded\s*eq\s*ratio", "commanded_lambda", None),
    (r"eq\s*ratio\b", "eq_ratio", None),
    (r"commanded\s*afr", "commanded_afr", None),
    (r"target\s*afr", "commanded_afr", None),
    (r"(actual|measured)\s*afr", "afr", None),
    (r"\bafr\b", "afr", None),

    # Fuel Trims
    (r"short\s*term\s*fuel\s*trim\s*b(?:ank)?\s*1", "stft_b1", None),
    (r"stft\s*b1", "stft_b1", None),
    (r"stft\s*bank\s*1", "stft_b1", None),
    (r"short\s*term\s*fuel\s*trim\s*b(?:ank)?\s*2", "stft_b2", None),
    (r"stft\s*b2", "stft_b2", None),
    (r"stft\s*bank\s*2", "stft_b2", None),
    (r"long\s*term\s*fuel\s*trim\s*b(?:ank)?\s*1", "ltft_b1", None),
    (r"ltft\s*b1", "ltft_b1", None),
    (r"ltft\s*bank\s*1", "ltft_b1", None),
    (r"long\s*term\s*fuel\s*trim\s*b(?:ank)?\s*2", "ltft_b2", None),
    (r"ltft\s*b2", "ltft_b2", None),
    (r"ltft\s*bank\s*2", "ltft_b2", None),

    # Fuel Pressure
    (r"fuel\s*rail\s*press(ure)?", "fuel_pressure", None),
    (r"fuel\s*press(ure)?\s*(rail|high\s*side)?", "fuel_pressure", None),
    (r"rail\s*press(ure)?", "fuel_pressure", None),
    (r"commanded\s*fuel\s*press", "fuel_pressure_commanded", None),
    (r"desired\s*fuel\s*press", "fuel_pressure_commanded", None),
    (r"low\s*side\s*(fuel\s*)?press(ure)?", "low_side_pressure", None),
    (r"low\s*side\s*press", "low_side_pressure", None),
    (r"lpfp\b", "low_side_pressure", None),

    # Injectors
    (r"injector\s*pulse\s*width", "injector_pulse_width", None),
    (r"inj\s*pw\b", "injector_pulse_width", None),
    (r"injector\s*duty\s*cycle", "injector_duty_cycle", None),
    (r"inj\s*duty", "injector_duty_cycle", None),
    (r"calculated\s*inj", "injector_duty_cycle", None),

    # Ethanol
    (r"ethanol\s*content", "ethanol_content", None),
    (r"flex\s*fuel", "ethanol_content", None),
    (r"e(?:thanol)?\s*(\d+)", "ethanol_content", None),
    (r"fuel\s*temp", "fuel_temp", None),
    (r"fuel\s*type", "fuel_type", None),

    # Transmission
    (r"current\s*gear", "current_gear", None),
    (r"gear\s*(ratio|position|commanded)", "current_gear", None),
    (r"trans\s*gear", "current_gear", None),
    (r"vehicle\s*speed", "vehicle_speed", None),
    (r"\bvss\b", "vehicle_speed", None),
    (r"trans\s*input\s*(speed|rpm)", "trans_input_rpm", None),
    (r"input\s*(shaft\s*)?(speed|rpm)", "trans_input_rpm", None),
    (r"turbine\s*(speed|rpm)", "trans_input_rpm", None),
    (r"trans\s*output\s*(speed|rpm)", "trans_output_rpm", None),
    (r"output\s*(shaft\s*)?(speed|rpm)", "trans_output_rpm", None),
    (r"converter\s*slip", "converter_slip", None),
    (r"tcc\s*slip", "converter_slip", None),
    (r"delivered\s*torque", "torque_delivered", None),
    (r"engine\s*torque", "torque_delivered", None),
    (r"requested\s*torque", "torque_requested", None),
    (r"torque\s*request", "torque_requested", None),
    (r"torque\s*limit", "torque_limit", None),
    (r"torque\s*management", "torque_delivered", None),
    (r"line\s*pressure", "trans_line_pressure", None),
    (r"trans\s*press", "trans_line_pressure", None),

    # VVT / Cam
    (r"(intake|in)\s*cam\s*(commanded|desired|target)", "intake_cam_commanded", None),
    (r"(intake|in)\s*cam\s*(actual|position)", "intake_cam_actual", None),
    (r"(exhaust|ex)\s*cam\s*(commanded|desired|target)", "exhaust_cam_commanded", None),
    (r"(exhaust|ex)\s*cam\s*(actual|position)", "exhaust_cam_actual", None),

    # Bypass / Wastegate
    (r"bypass\s*pos(ition)?", "bypass_position", None),
    (r"wastegate\s*pos(ition)?", "wastegate_position", None),

    # Misfire
    (r"misfire.*cyl(?:inder)?\s*1", "misfire_cyl1", None),
    (r"misfire.*cyl(?:inder)?\s*2", "misfire_cyl2", None),
    (r"misfire.*cyl(?:inder)?\s*3", "misfire_cyl3", None),
    (r"misfire.*cyl(?:inder)?\s*4", "misfire_cyl4", None),
    (r"misfire.*cyl(?:inder)?\s*5", "misfire_cyl5", None),
    (r"misfire.*cyl(?:inder)?\s*6", "misfire_cyl6", None),
    (r"misfire.*cyl(?:inder)?\s*7", "misfire_cyl7", None),
    (r"misfire.*cyl(?:inder)?\s*8", "misfire_cyl8", None),
    (r"misfire.*total", "misfire_total", None),
    (r"cyl(?:inder)?\s*1\s*misfire", "misfire_cyl1", None),
    (r"cyl(?:inder)?\s*2\s*misfire", "misfire_cyl2", None),
    (r"cyl(?:inder)?\s*3\s*misfire", "misfire_cyl3", None),
    (r"cyl(?:inder)?\s*4\s*misfire", "misfire_cyl4", None),
    (r"cyl(?:inder)?\s*5\s*misfire", "misfire_cyl5", None),
    (r"cyl(?:inder)?\s*6\s*misfire", "misfire_cyl6", None),
    (r"cyl(?:inder)?\s*7\s*misfire", "misfire_cyl7", None),
    (r"cyl(?:inder)?\s*8\s*misfire", "misfire_cyl8", None),

    # Environment
    (r"barometric\s*press(ure)?", "barometric_pressure", None),
    (r"ambient\s*temp", "ambient_temp", None),
    (r"humidity", "humidity", None),
]


@dataclass
class ChannelMapping:
    """Result of mapping a single column."""
    original_name: str
    hh_name: str
    confidence: float  # 0-1
    category: str
    unit: str
    manual: bool = False


class ChannelNormalizer:
    """Maps HPT scanner column names to standard HH parameter names."""

    def __init__(self):
        self._custom_mappings: Dict[str, str] = {}  # user-saved mappings
        self._compiled_patterns = []
        for pattern, hh_name, scale_fn in HPT_CHANNEL_MAP:
            self._compiled_patterns.append(
                (re.compile(pattern, re.IGNORECASE), hh_name, scale_fn)
            )

    def save_mapping(self, original: str, hh_name: str):
        """Save a user-defined channel mapping for future use."""
        self._custom_mappings[original.strip().lower()] = hh_name

    def clear_custom_mappings(self):
        """Clear all user-defined mappings."""
        self._custom_mappings.clear()

    def get_mapping_suggestions(self, columns: List[str]) -> List[ChannelMapping]:
        """Suggest mappings for a list of column names.
        
        Returns mappings sorted by confidence (highest first).
        Already-mapped columns are excluded.
        """
        suggestions = []
        for col in columns:
            mapping = self._map_column(col)
            if mapping:
                suggestions.append(mapping)
        return sorted(suggestions, key=lambda m: m.confidence, reverse=True)

    def normalize_columns(self, columns: List[str]) -> Dict[str, str]:
        """Normalize a list of column names to HH parameter names.
        
        Returns dict mapping original column name -> HH canonical name.
        Only columns that successfully map are included.
        """
        result = {}
        for col in columns:
            mapping = self._map_column(col)
            if mapping and mapping.confidence >= 0.3:
                result[col] = mapping.hh_name
        return result

    def _map_column(self, column_name: str) -> Optional[ChannelMapping]:
        """Map a single column name to an HH parameter."""
        col_clean = column_name.strip()
        col_lower = col_clean.lower()

        # Check user custom mappings first
        if col_lower in self._custom_mappings:
            hh_name = self._custom_mappings[col_lower]
            param_info = HH_PARAMS.get(hh_name, {})
            return ChannelMapping(
                original_name=col_clean,
                hh_name=hh_name,
                confidence=1.0,
                category=param_info.get("category", "unknown"),
                unit=param_info.get("unit", ""),
                manual=True,
            )

        # Try pattern matching
        best_match = None
        best_confidence = 0.0

        for pattern, hh_name, scale_fn in self._compiled_patterns:
            match = pattern.search(col_lower)
            if match:
                # Confidence based on how much of the string matched
                match_len = match.end() - match.start()
                confidence = min(1.0, match_len / max(len(col_lower), 1) + 0.3)

                if confidence > best_confidence:
                    best_confidence = confidence
                    param_info = HH_PARAMS.get(hh_name, {})
                    best_match = ChannelMapping(
                        original_name=col_clean,
                        hh_name=hh_name,
                        confidence=confidence,
                        category=param_info.get("category", "unknown"),
                        unit=param_info.get("unit", ""),
                    )

        return best_match

    def get_unmapped_columns(self, columns: List[str]) -> List[str]:
        """Return columns that could not be automatically mapped."""
        unmapped = []
        for col in columns:
            mapping = self._map_column(col)
            if not mapping or mapping.confidence < 0.3:
                unmapped.append(col)
        return unmapped

    def get_all_mapped_columns(self, df_columns: List[str]) -> Dict[str, ChannelMapping]:
        """Map all columns and return full mapping info."""
        result = {}
        for col in df_columns:
            mapping = self._map_column(col)
            if mapping:
                result[col] = mapping
        return result
