"""Data cleaning and normalization pipeline for MODIS and VIIRS observations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data_loader import DatasetMetadata, load_sample_dataset
from src.data_validator import ValidationReport, validate_raw_dataframe
from utils.config import COLUMN_ALIASES, DEDUPLICATION_SUBSET
from utils.helpers import (
    assign_world_region,
    normalize_acq_time,
    normalize_confidence_value,
    normalize_daynight,
)


@dataclass
class CleaningReport:
    """Audit log of cleaning transformations applied to raw satellite records."""

    input_rows: int
    output_rows: int
    dropped_invalid_coords: int = 0
    dropped_missing_core: int = 0
    dropped_duplicates: int = 0
    imputed_fields: Dict[str, int] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    renamed: Dict[str, str] = {}
    seen_targets: set[str] = set()
    for col in df.columns:
        normalized = str(col).strip().lower()
        target = COLUMN_ALIASES.get(normalized, normalized)
        # Avoid colliding duplicate columns if both alias and canonical exist
        if target in seen_targets:
            renamed[col] = normalized
        else:
            renamed[col] = target
            seen_targets.add(target)
    return df.rename(columns=renamed)


def _infer_instrument(df: pd.DataFrame) -> pd.Series:
    if "instrument" in df.columns:
        series = df["instrument"].fillna("Unknown").astype(str).str.strip()
        series = series.replace("", "Unknown")
        return series

    if "satellite" in df.columns:
        sat = df["satellite"].fillna("").astype(str).str.upper()
        return np.where(
            sat.str.contains("TERRA|AQUA|MODIS"),
            "MODIS",
            np.where(sat.str.contains("NPP|N20|N21|NOAA|VIIRS|J1|J2"), "VIIRS", "Unknown"),
        )
    return pd.Series(["Unknown"] * len(df), index=df.index)


def clean_observations(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
    """
    Normalize, validate coordinates, deduplicate, and clean satellite observations.

    Preserves raw scientific semantics while making numeric fields consistent
    for spatial clustering and anomaly detection.
    """
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(), CleaningReport(input_rows=0, output_rows=0, notes=["Empty input DataFrame."])

    df = _normalize_column_names(raw_df.copy())
    input_rows = len(df)
    notes: List[str] = []
    imputed_fields: Dict[str, int] = {}

    # 1. Numeric coercion for coordinates and physical measurements
    for num_col in ("latitude", "longitude", "brightness", "bright_t31", "frp", "scan", "track"):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    # 2. Coordinate validation
    valid_coords_mask = (
        df["latitude"].notna()
        & df["longitude"].notna()
        & (df["latitude"] >= -90.0)
        & (df["latitude"] <= 90.0)
        & (df["longitude"] >= -180.0)
        & (df["longitude"] <= 180.0)
    )
    dropped_invalid_coords = int((~valid_coords_mask).sum())
    df = df.loc[valid_coords_mask].copy()

    if df.empty:
        return df, CleaningReport(
            input_rows=input_rows,
            output_rows=0,
            dropped_invalid_coords=dropped_invalid_coords,
            notes=["All rows failed coordinate validation."],
        )

    # 3. Sanitize physical bounds (FRP cannot be negative; brightness in Kelvin > 0)
    if "frp" in df.columns:
        neg_frp = df["frp"] < 0
        if neg_frp.any():
            df.loc[neg_frp, "frp"] = np.nan
            notes.append(f"Converted {int(neg_frp.sum())} negative FRP value(s) to NaN.")

    if "brightness" in df.columns:
        invalid_bt = df["brightness"] <= 0
        if invalid_bt.any():
            df.loc[invalid_bt, "brightness"] = np.nan
            notes.append(f"Converted {int(invalid_bt.sum())} non-positive brightness value(s) to NaN.")

    # 4. Drop rows missing both brightness and FRP (cannot analyze thermal signature)
    core_missing_mask = df["brightness"].isna() & df["frp"].isna()
    dropped_missing_core = int(core_missing_mask.sum())
    df = df.loc[~core_missing_mask].copy()

    # 5. Acquisition date & time normalization
    if "acq_date" in df.columns:
        parsed_dates = pd.to_datetime(df["acq_date"], errors="coerce")
        df["acq_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    else:
        df["acq_date"] = "1970-01-01"
        notes.append("Missing 'acq_date'; defaulted to placeholder '1970-01-01'.")

    if "acq_time" in df.columns:
        df["acq_time"] = df["acq_time"].apply(normalize_acq_time)
    else:
        df["acq_time"] = "0000"
        notes.append("Missing 'acq_time'; defaulted to '0000'.")

    df["acq_datetime"] = pd.to_datetime(
        df["acq_date"].fillna("1970-01-01") + " " + df["acq_time"],
        format="%Y-%m-%d %H%M",
        errors="coerce",
        utc=True,
    )

    # 6. Satellite, instrument, and day/night normalization
    if "satellite" not in df.columns:
        df["satellite"] = "Unknown"
    else:
        df["satellite"] = df["satellite"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    df["instrument"] = _infer_instrument(df)

    if "satellite_source" in df.columns:
        sat_src = df["satellite_source"].fillna("").astype(str).str.strip()
        fallback_src = df["instrument"].astype(str) + " " + df["satellite"].astype(str)
        df["satellite_source"] = np.where(sat_src != "", sat_src, fallback_src)
    else:
        df["satellite_source"] = df["instrument"].astype(str) + " " + df["satellite"].astype(str)

    if "daynight" in df.columns:
        df["daynight"] = df["daynight"].apply(normalize_daynight)
    else:
        df["daynight"] = "U"

    # 7. Confidence normalization (handles both MODIS numeric and VIIRS l/n/h)
    if "confidence" in df.columns:
        parsed_conf = df["confidence"].apply(normalize_confidence_value)
        df["confidence"] = [item[0] for item in parsed_conf]
        df["confidence_numeric"] = [item[1] for item in parsed_conf]
        df["confidence_level"] = [item[2] for item in parsed_conf]
    else:
        df["confidence"] = "unknown"
        df["confidence_numeric"] = np.nan
        df["confidence_level"] = "unknown"

    # 8. Deduplication
    dedup_cols = [col for col in DEDUPLICATION_SUBSET if col in df.columns]
    before_dedup = len(df)
    if dedup_cols:
        df = df.drop_duplicates(subset=dedup_cols, keep="first").copy()
    else:
        df = df.drop_duplicates(keep="first").copy()
    dropped_duplicates = before_dedup - len(df)

    # 9. Impute remaining missing numeric values for downstream ML stability while tracking counts
    for col in ("brightness", "bright_t31", "frp", "confidence_numeric", "scan", "track"):
        if col in df.columns:
            missing_n = int(df[col].isna().sum())
            if missing_n > 0 and df[col].notna().any():
                median_val = float(df[col].median())
                df[col] = df[col].fillna(median_val)
                imputed_fields[col] = missing_n

    # 10. Macro-region assignment for regional analytics
    if "region" not in df.columns or df["region"].isna().all():
        df["region"] = [
            assign_world_region(lat, lon)
            for lat, lon in zip(df["latitude"], df["longitude"])
        ]

    df = df.reset_index(drop=True)
    report = CleaningReport(
        input_rows=input_rows,
        output_rows=len(df),
        dropped_invalid_coords=dropped_invalid_coords,
        dropped_missing_core=dropped_missing_core,
        dropped_duplicates=dropped_duplicates,
        imputed_fields=imputed_fields,
        notes=notes,
    )
    return df, report


def prepare_observation_pipeline(
    raw_df: Optional[pd.DataFrame] = None,
    metadata: Optional[DatasetMetadata] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, DatasetMetadata, ValidationReport, CleaningReport]:
    """
    Run validation and cleaning on provided raw data, or fall back to sample dataset.
    """
    if raw_df is None or metadata is None:
        raw_df, metadata = load_sample_dataset()

    validation_report = validate_raw_dataframe(raw_df)
    cleaned_df, cleaning_report = clean_observations(raw_df)
    return raw_df, cleaned_df, metadata, validation_report, cleaning_report
