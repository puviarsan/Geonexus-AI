"""Shared utility functions for GeoNexus AI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

from utils.config import DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, SAMPLE_DATA_DIR


def ensure_data_directories() -> None:
    """Ensure raw, processed, and sample data directories exist."""
    for directory in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLE_DATA_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_acq_time(value: Any) -> str:
    """Normalize FIRMS acquisition time (e.g. 45, '0045', '13:45') to 'HHMM'."""
    if pd.isna(value):
        return "0000"
    text = str(value).strip().replace(":", "")
    if "." in text:
        text = text.split(".", maxsplit=1)[0]
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        return "0000"
    digits = digits.zfill(4)[:4]
    hour = min(int(digits[:2]), 23)
    minute = min(int(digits[2:]), 59)
    return f"{hour:02d}{minute:02d}"


def normalize_confidence_value(value: Any) -> Tuple[str, float, str]:
    """
    Normalize MODIS numeric (0-100) and VIIRS categorical ('l', 'n', 'h') confidence.

    Returns:
        Tuple of (confidence_raw, confidence_numeric, confidence_level).
        VIIRS categorical values are mapped deterministically to representative
        midpoints (l->25.0, n->60.0, h->90.0) for numeric ML compatibility.
    """
    if pd.isna(value):
        return ("unknown", np.nan, "unknown")

    raw_str = str(value).strip()
    lower = raw_str.lower()

    categorical_map = {
        "l": (25.0, "low"),
        "low": (25.0, "low"),
        "n": (60.0, "nominal"),
        "nominal": (60.0, "nominal"),
        "m": (60.0, "nominal"),
        "medium": (60.0, "nominal"),
        "h": (90.0, "high"),
        "high": (90.0, "high"),
    }
    if lower in categorical_map:
        numeric_val, level = categorical_map[lower]
        return (raw_str, numeric_val, level)

    try:
        numeric = float(raw_str)
    except ValueError:
        return (raw_str, np.nan, "unknown")

    numeric = float(np.clip(numeric, 0.0, 100.0))
    if numeric < 30.0:
        level = "low"
    elif numeric < 80.0:
        level = "nominal"
    else:
        level = "high"
    return (raw_str, numeric, level)


def normalize_daynight(value: Any) -> str:
    """Normalize day/night indicator to 'D', 'N', or 'U' (unknown)."""
    if pd.isna(value):
        return "U"
    text = str(value).strip().upper()
    if text in ("D", "DAY"):
        return "D"
    if text in ("N", "NIGHT"):
        return "N"
    return "U"


def assign_world_region(lat: Optional[float], lon: Optional[float]) -> str:
    """
    Assign a coarse geographic macro-region from latitude and longitude.

    Used when country-level attributes are absent in raw satellite telemetry.
    """
    if lat is None or lon is None or pd.isna(lat) or pd.isna(lon):
        return "Unknown"

    if lat < -60:
        return "Antarctica"
    if 15 <= lat <= 75 and -170 <= lon <= -50:
        return "North America"
    if -60 <= lat < 15 and -90 <= lon <= -30:
        return "South America"
    if 35 <= lat <= 72 and -25 <= lon <= 45:
        return "Europe"
    if -36 <= lat < 37 and -20 <= lon <= 52:
        return "Africa"
    if -12 <= lat <= 80 and 45 < lon <= 180:
        return "Asia"
    if -50 <= lat < -10 and 110 <= lon <= 180:
        return "Oceania"
    if 10 <= lat <= 35 and -20 <= lon <= 60:
        return "Middle East & North Africa"
    return "Other / Oceanic"
