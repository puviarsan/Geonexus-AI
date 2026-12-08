"""Configuration constants and canonical schema definitions for GeoNexus AI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

# Base directories
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
SAMPLE_DATA_DIR: Path = DATA_DIR / "sample"

SAMPLE_DATASET_PATH: Path = SAMPLE_DATA_DIR / "sample_thermal_observations.csv"

# Default local NASA FIRMS NRT raw datasets in data/raw/
LOCAL_RAW_FIRMS_FILES: Tuple[Tuple[str, str], ...] = (
    ("fire_nrt_J1V-C2_862426.csv", "VIIRS NOAA-20 (J1V-C2)"),
    ("fire_nrt_J2V-C2_862427.csv", "VIIRS NOAA-21 (J2V-C2)"),
    ("fire_nrt_M-C61_862425.csv", "MODIS C6.1 (M-C61)"),
)

# NASA FIRMS API & Public Feeds
# Credentials must always come from environment variables, never hardcoded.
FIRMS_API_BASE_URL: str = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
FIRMS_API_ENV_VAR: str = "FIRMS_MAP_KEY"

# Supported FIRMS API sources
FIRMS_API_SOURCES: Tuple[str, ...] = (
    "VIIRS_SNPP_NRT",
    "VIIRS_NOAA20_NRT",
    "VIIRS_NOAA21_NRT",
    "MODIS_NRT",
    "MODIS_SP",
    "VIIRS_SNPP_SP",
)

# Publicly accessible NASA FIRMS 24h/48h global active-fire CSV endpoints (no MAP_KEY required)
FIRMS_PUBLIC_FEEDS: Dict[str, Dict[str, str]] = {
    "VIIRS_NOAA20_24H": {
        "label": "NASA FIRMS VIIRS NOAA-20 (Global 24h)",
        "url": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_Global_24h.csv",
        "instrument": "VIIRS",
    },
    "MODIS_24H": {
        "label": "NASA FIRMS MODIS C6.1 (Global 24h)",
        "url": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_Global_24h.csv",
        "instrument": "MODIS",
    },
    "VIIRS_SNPP_24H": {
        "label": "NASA FIRMS VIIRS Suomi-NPP (Global 24h)",
        "url": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/suomi-npp-viirs-c2/csv/SUOMI_VIIRS_C2_Global_24h.csv",
        "instrument": "VIIRS",
    },
}

# HTTP & Caching configuration
REQUEST_TIMEOUT_SECONDS: int = 30
MAX_API_RETRIES: int = 3
RETRY_BACKOFF_SECONDS: float = 1.5
CACHE_TTL_SECONDS: int = 3600  # 1 hour cache for downloaded feeds

# Column normalization aliases (MODIS / VIIRS / generic CSV exports)
COLUMN_ALIASES: Dict[str, str] = {
    "lat": "latitude",
    "lon": "longitude",
    "lng": "longitude",
    "long": "longitude",
    "bright_ti4": "brightness",
    "bright_ti5": "bright_t31",
    "brightness_t21": "brightness",
    "date": "acq_date",
    "time": "acq_time",
    "sat": "satellite",
    "sensor": "instrument",
    "day_night": "daynight",
    "country": "country_id",
}

CANONICAL_COLUMNS: Tuple[str, ...] = (
    "latitude",
    "longitude",
    "brightness",
    "bright_t31",
    "scan",
    "track",
    "acq_date",
    "acq_time",
    "acq_datetime",
    "satellite",
    "instrument",
    "satellite_source",
    "confidence",
    "confidence_numeric",
    "confidence_level",
    "version",
    "frp",
    "daynight",
    "region",
)

CORE_REQUIRED_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("latitude", "lat"),
    ("longitude", "lon", "lng", "long"),
    ("brightness", "bright_ti4", "brightness_t21"),
    ("frp",),
    ("acq_date", "date"),
)

DEDUPLICATION_SUBSET: Tuple[str, ...] = (
    "latitude",
    "longitude",
    "acq_date",
    "acq_time",
    "satellite",
    "instrument",
)


def get_firms_map_key() -> str:
    """Return the NASA FIRMS MAP_KEY from environment variables, if set."""
    return os.getenv(FIRMS_API_ENV_VAR, "").strip()
