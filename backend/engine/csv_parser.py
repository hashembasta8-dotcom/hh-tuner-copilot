"""
HPT CSV Log Parser — Reads HP Tuners VCM Scanner exported CSV files.

Supports:
- Standard HPT CSV format (comma-delimited)
- European semicolon-delimited format
- HPL binary format (basic header detection)
- Generic automotive CSV formats
"""

import csv
import re
import io
import os
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
import pandas as pd
import numpy as np


@dataclass
class LogMetadata:
    """Metadata extracted from an HPT log file."""
    filename: str
    file_size_bytes: int = 0
    row_count: int = 0
    column_count: int = 0
    columns: List[str] = field(default_factory=list)
    date_detected: Optional[str] = None
    time_span_seconds: Optional[float] = None
    sample_rate_hz: Optional[float] = None
    delimiter: str = ","
    encoding: str = "utf-8"
    format_type: str = "hpt_csv"  # hpt_csv, generic_csv, hpl_binary


def detect_delimiter(file_path: str, sample_lines: int = 10) -> str:
    """Detect CSV delimiter by analyzing the first N lines."""
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        sample = "".join(f.readline() for _ in range(sample_lines))

    sniffer = csv.Sniffer()
    try:
        dialect = sniffer.sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ","


def detect_encoding(file_path: str) -> str:
    """Try common encodings to read the file."""
    encodings = ["utf-8", "latin-1", "cp1252", "utf-16", "utf-8-sig"]
    for enc in encodings:
        try:
            with open(file_path, "r", encoding=enc) as f:
                f.read(4096)
            return enc
        except (UnicodeDecodeError, UnicodeError):
            continue
    return "utf-8"


def is_hpl_binary(file_path: str) -> bool:
    """Check if file is an HPL binary log file."""
    try:
        with open(file_path, "rb") as f:
            header = f.read(16)
        # HPL files start with specific magic bytes
        return header[:4] == b"HPL\x00" or b"HPT" in header[:16]
    except Exception:
        return False


def parse_hpt_timestamp(ts_str: str) -> Optional[float]:
    """Parse HPT timestamp formats to seconds.
    
    HPT formats:
    - "MM:SS.mmm" (e.g. "01:23.456")
    - "HH:MM:SS.mmm"
    - "SS.mmm"
    - Raw float seconds
    """
    if not isinstance(ts_str, str):
        try:
            return float(ts_str) if ts_str >= 0 else None
        except (TypeError, ValueError):
            return None

    ts_str = ts_str.strip()
    if not ts_str:
        return None

    # Try raw float first
    try:
        val = float(ts_str)
        if val >= 0:
            return val
    except ValueError:
        pass

    # Try MM:SS.mmm or HH:MM:SS.mmm
    parts = ts_str.replace(",", ".").split(":")
    try:
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + float(s)
        elif len(parts) == 2:
            m, s = parts
            return int(m) * 60 + float(s)
    except (ValueError, TypeError):
        pass

    return None


def detect_time_column(columns: List[str]) -> Optional[str]:
    """Find the time/timestamp column in the log."""
    time_patterns = [
        r"^time", r"^timestamp$", r"^sec", r"^seconds$",
        r"^elapsed$", r"^log.?time$", r"^sample.?time$",
        r"^frame.?time$", r"^clock$", r"^date.?time$",
    ]
    for col in columns:
        col_lower = col.lower().strip()
        for pattern in time_patterns:
            if re.match(pattern, col_lower):
                return col

    # First column is often time
    if columns:
        first = columns[0].lower().strip()
        if any(kw in first for kw in ["time", "sec", "clk", "date"]):
            return columns[0]

    return None


def parse_csv(file_path: str) -> Tuple[pd.DataFrame, LogMetadata]:
    """Parse an HPT CSV log file into a DataFrame + metadata.
    
    Returns:
        (df, metadata) where df has datetime index and numeric columns.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Log file not found: {file_path}")

    file_size = os.path.getsize(file_path)
    encoding = detect_encoding(file_path)

    if is_hpl_binary(file_path):
        raise ValueError(
            "HPL binary format not yet supported. "
            "Please export the log as CSV from VCM Scanner: "
            "Log File > Export Log File > CSV."
        )

    delimiter = detect_delimiter(file_path)

    # Read CSV
    df = pd.read_csv(
        file_path,
        delimiter=delimiter,
        encoding=encoding,
        on_bad_lines="skip",
        low_memory=False,
    )

    # Clean column names
    df.columns = [str(c).strip() for c in df.columns]

    # Remove empty columns
    df = df.loc[:, df.columns.notna() & (df.columns != "")]

    # Detect time column
    time_col = detect_time_column(list(df.columns))

    metadata = LogMetadata(
        filename=os.path.basename(file_path),
        file_size_bytes=file_size,
        row_count=len(df),
        column_count=len(df.columns),
        columns=list(df.columns),
        delimiter=delimiter,
        encoding=encoding,
        format_type="hpt_csv",
    )

    # Parse time column
    if time_col:
        timestamps = df[time_col].apply(parse_hpt_timestamp)
        valid_mask = timestamps.notna()

        if valid_mask.sum() > len(df) * 0.5:
            df["__time_seconds__"] = timestamps
            metadata.time_span_seconds = float(
                timestamps.max() - timestamps.min()
            )
            if metadata.time_span_seconds > 0:
                metadata.sample_rate_hz = len(df) / metadata.time_span_seconds
            df = df.drop(columns=[time_col])
        else:
            # Time parsing failed mostly — create sequential time based on sample rate
            df["__time_seconds__"] = np.arange(len(df)) / 10.0  # Assume 10 Hz
            metadata.sample_rate_hz = 10.0
            metadata.time_span_seconds = len(df) / 10.0
    else:
        # No time column found — create sequential time
        df["__time_seconds__"] = np.arange(len(df)) / 10.0
        metadata.sample_rate_hz = 10.0
        metadata.time_span_seconds = len(df) / 10.0

    # Convert all non-time columns to numeric
    for col in df.columns:
        if col != "__time_seconds__":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows where all values are NaN
    df = df.dropna(how="all", subset=[c for c in df.columns if c != "__time_seconds__"])

    # Set time as index
    df = df.set_index("__time_seconds__")
    df.index.name = "time_seconds"

    metadata.row_count = len(df)

    return df, metadata


def parse_csv_string(csv_content: str, filename: str = "inline.csv") -> Tuple[pd.DataFrame, LogMetadata]:
    """Parse CSV content from a string (for API/testing)."""
    delimiter = detect_delimiter_string(csv_content)

    df = pd.read_csv(
        io.StringIO(csv_content),
        delimiter=delimiter,
        on_bad_lines="skip",
        low_memory=False,
    )

    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, df.columns.notna() & (df.columns != "")]

    time_col = detect_time_column(list(df.columns))

    metadata = LogMetadata(
        filename=filename,
        file_size_bytes=len(csv_content.encode("utf-8")),
        row_count=len(df),
        column_count=len(df.columns),
        columns=list(df.columns),
        delimiter=delimiter,
    )

    if time_col:
        timestamps = df[time_col].apply(parse_hpt_timestamp)
        valid_mask = timestamps.notna()

        if valid_mask.sum() > len(df) * 0.5:
            df["__time_seconds__"] = timestamps
            metadata.time_span_seconds = float(timestamps.max() - timestamps.min())
            if metadata.time_span_seconds > 0:
                metadata.sample_rate_hz = len(df) / metadata.time_span_seconds
            df = df.drop(columns=[time_col])
        else:
            df["__time_seconds__"] = np.arange(len(df)) / 10.0
            metadata.sample_rate_hz = 10.0
            metadata.time_span_seconds = len(df) / 10.0
    else:
        df["__time_seconds__"] = np.arange(len(df)) / 10.0
        metadata.sample_rate_hz = 10.0
        metadata.time_span_seconds = len(df) / 10.0

    for col in df.columns:
        if col != "__time_seconds__":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(how="all", subset=[c for c in df.columns if c != "__time_seconds__"])
    df = df.set_index("__time_seconds__")
    df.index.name = "time_seconds"

    metadata.row_count = len(df)
    return df, metadata


def detect_delimiter_string(content: str) -> str:
    """Detect delimiter from a string."""
    sample = "\n".join(content.split("\n")[:10])
    sniffer = csv.Sniffer()
    try:
        dialect = sniffer.sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ","
