"""Data quality validation for satellite thermal anomaly observations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import pandas as pd

from utils.config import COLUMN_ALIASES, CORE_REQUIRED_GROUPS, DEDUPLICATION_SUBSET


@dataclass
class ValidationReport:
    """Structured summary of raw dataset quality and schema checks."""

    is_valid: bool
    total_rows: int
    missing_required_columns: List[str] = field(default_factory=list)
    invalid_lat_count: int = 0
    invalid_lon_count: int = 0
    negative_frp_count: int = 0
    duplicate_count: int = 0
    missing_value_counts: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_summary_dataframe(self) -> pd.DataFrame:
        """Return a tabular summary suitable for dashboard display."""
        rows = [
            {"Check": "Total Raw Rows", "Result": self.total_rows},
            {"Check": "Schema Valid", "Result": "Pass" if self.is_valid else "Fail"},
            {"Check": "Invalid Latitudes", "Result": self.invalid_lat_count},
            {"Check": "Invalid Longitudes", "Result": self.invalid_lon_count},
            {"Check": "Negative FRP Records", "Result": self.negative_frp_count},
            {"Check": "Exact Duplicate Rows", "Result": self.duplicate_count},
            {
                "Check": "Missing Required Column Groups",
                "Result": ", ".join(self.missing_required_columns) or "None",
            },
        ]
        return pd.DataFrame(rows)


def _normalized_columns_preview(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for col in df.columns:
        clean_name = str(col).strip().lower()
        renamed[col] = COLUMN_ALIASES.get(clean_name, clean_name)
    return df.rename(columns=renamed)


def validate_raw_dataframe(df: pd.DataFrame) -> ValidationReport:
    """
    Validate raw satellite observation DataFrame prior to cleaning.

    Checks schema presence (accounting for MODIS/VIIRS column aliases),
    coordinate bounds, negative FRP values, missing counts, and duplicates.
    """
    if df is None or df.empty:
        return ValidationReport(
            is_valid=False,
            total_rows=0,
            errors=["Dataset is empty (0 rows)."],
        )

    lower_cols = {str(col).strip().lower() for col in df.columns}
    missing_groups: List[str] = []
    for group in CORE_REQUIRED_GROUPS:
        if not any(alias in lower_cols for alias in group):
            missing_groups.append(group[0])

    errors: List[str] = []
    warnings: List[str] = []

    if missing_groups:
        errors.append(
            f"Missing required column(s): {', '.join(missing_groups)}."
        )

    preview = _normalized_columns_preview(df)

    invalid_lat_count = 0
    if "latitude" in preview.columns:
        lat_vals = pd.to_numeric(preview["latitude"], errors="coerce")
        invalid_lat_count = int((lat_vals.isna() | (lat_vals < -90.0) | (lat_vals > 90.0)).sum())
        if invalid_lat_count > 0:
            warnings.append(
                f"{invalid_lat_count} row(s) have missing or out-of-range latitude (valid: [-90, 90])."
            )

    invalid_lon_count = 0
    if "longitude" in preview.columns:
        lon_vals = pd.to_numeric(preview["longitude"], errors="coerce")
        invalid_lon_count = int((lon_vals.isna() | (lon_vals < -180.0) | (lon_vals > 180.0)).sum())
        if invalid_lon_count > 0:
            warnings.append(
                f"{invalid_lon_count} row(s) have missing or out-of-range longitude (valid: [-180, 180])."
            )

    negative_frp_count = 0
    if "frp" in preview.columns:
        frp_vals = pd.to_numeric(preview["frp"], errors="coerce")
        negative_frp_count = int((frp_vals < 0).sum())
        if negative_frp_count > 0:
            warnings.append(
                f"{negative_frp_count} row(s) have negative FRP values and will be sanitized."
            )

    dedup_cols = [col for col in DEDUPLICATION_SUBSET if col in preview.columns]
    if dedup_cols:
        duplicate_count = int(preview.duplicated(subset=dedup_cols).sum())
    else:
        duplicate_count = int(preview.duplicated().sum())

    if duplicate_count > 0:
        warnings.append(f"{duplicate_count} duplicate observation(s) detected.")

    missing_counts = {str(col): int(count) for col, count in df.isna().sum().items() if count > 0}
    if missing_counts:
        warnings.append(
            f"Missing values detected across {len(missing_counts)} column(s)."
        )

    is_valid = len(errors) == 0
    return ValidationReport(
        is_valid=is_valid,
        total_rows=int(len(df)),
        missing_required_columns=missing_groups,
        invalid_lat_count=invalid_lat_count,
        invalid_lon_count=invalid_lon_count,
        negative_frp_count=negative_frp_count,
        duplicate_count=duplicate_count,
        missing_value_counts=missing_counts,
        warnings=warnings,
        errors=errors,
    )
