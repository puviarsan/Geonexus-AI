"""Data ingestion module for NASA FIRMS API, public feeds, CSV uploads, and sample fallback."""

from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import pandas as pd
import requests

from utils.config import (
    CACHE_TTL_SECONDS,
    FIRMS_API_BASE_URL,
    FIRMS_API_SOURCES,
    FIRMS_PUBLIC_FEEDS,
    LOCAL_RAW_FIRMS_FILES,
    MAX_API_RETRIES,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_BACKOFF_SECONDS,
    SAMPLE_DATASET_PATH,
    get_firms_map_key,
)
from utils.helpers import ensure_data_directories, utc_now_iso


@dataclass
class DatasetMetadata:
    """Provenance and retrieval metadata for a loaded dataset."""

    source_name: str
    source_type: str  # "firms_api" | "firms_public_feed" | "csv_upload" | "local_csv" | "sample_dataset"
    source_url: Optional[str]
    is_real_nasa_data: bool
    retrieved_at_utc: str
    from_cache: bool
    raw_row_count: int
    disclaimer: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DataIngestionError(RuntimeError):
    """Raised when satellite observation ingestion fails."""


def _cache_paths(cache_key: str) -> Tuple[Path, Path]:
    ensure_data_directories()
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
    return (
        RAW_DATA_DIR / f"firms_cache_{digest}.csv",
        RAW_DATA_DIR / f"firms_cache_{digest}.meta.json",
    )


def _is_cache_fresh(csv_path: Path, meta_path: Path, ttl_seconds: int) -> bool:
    if not csv_path.exists() or not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("raw_row_count", 0)) <= 0:
            return False
    except Exception:
        return False
    age_seconds = time.time() - csv_path.stat().st_mtime
    return age_seconds <= ttl_seconds


def _request_csv_with_retries(url: str) -> str:
    """Fetch CSV text from NASA FIRMS with rate-limit and transient error handling."""
    last_error: Optional[Exception] = None

    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)

            if response.status_code == 200:
                text = response.text.strip()
                if not text:
                    raise DataIngestionError("NASA FIRMS returned an empty response body.")
                lowered = text.lower()
                if lowered.startswith("invalid") or "error" in lowered[:120]:
                    raise DataIngestionError(f"NASA FIRMS API error response: {text[:250]}")
                return text

            if response.status_code in (401, 403):
                raise DataIngestionError(
                    f"Authentication failed (HTTP {response.status_code}). "
                    "Verify your FIRMS_MAP_KEY environment variable."
                )
            if response.status_code == 400:
                raise DataIngestionError(
                    f"Invalid NASA FIRMS request parameters (HTTP 400): {response.text[:200]}"
                )
            if response.status_code in (429, 500, 502, 503, 504):
                last_error = DataIngestionError(
                    f"NASA FIRMS temporary HTTP {response.status_code} on attempt {attempt}."
                )
                if attempt < MAX_API_RETRIES:
                    time.sleep(RETRY_BACKOFF_SECONDS * attempt)
                    continue
                raise last_error

            raise DataIngestionError(
                f"Unexpected HTTP {response.status_code} from NASA FIRMS: {response.text[:200]}"
            )
        except requests.RequestException as exc:
            last_error = exc
            if attempt < MAX_API_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
                continue
            raise DataIngestionError(f"Network error contacting NASA FIRMS: {exc}") from exc

    raise DataIngestionError(f"Failed to retrieve data from NASA FIRMS: {last_error}")


def _write_cache_and_read_df(
    csv_text: str,
    csv_path: Path,
    meta_path: Path,
    metadata_partial: dict[str, Any],
) -> Tuple[pd.DataFrame, DatasetMetadata]:
    df = pd.read_csv(io.StringIO(csv_text))
    if not df.empty:
        csv_path.write_text(csv_text, encoding="utf-8")

    metadata = DatasetMetadata(
        source_name=metadata_partial["source_name"],
        source_type=metadata_partial["source_type"],
        source_url=metadata_partial["source_url"],
        is_real_nasa_data=True,
        retrieved_at_utc=utc_now_iso(),
        from_cache=False,
        raw_row_count=len(df),
        disclaimer=(
            "Live/cached NASA FIRMS satellite thermal anomaly detections. "
            "Detections indicate thermal signatures, not confirmed wildfires."
        ),
    )
    if not df.empty:
        meta_path.write_text(json.dumps(metadata.to_dict(), indent=2), encoding="utf-8")
    return df, metadata


def _read_cached_df(csv_path: Path, meta_path: Path) -> Tuple[pd.DataFrame, DatasetMetadata]:
    df = pd.read_csv(csv_path)
    meta_dict = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_dict["from_cache"] = True
    meta_dict["raw_row_count"] = len(df)
    return df, DatasetMetadata(**meta_dict)


def load_from_firms_api(
    source: str = "VIIRS_SNPP_NRT",
    area_coords: str = "world",
    day_range: int = 1,
    map_key: Optional[str] = None,
    use_cache: bool = True,
    cache_ttl_seconds: int = CACHE_TTL_SECONDS,
) -> Tuple[pd.DataFrame, DatasetMetadata]:
    """
    Fetch active-fire observations from the official NASA FIRMS Area CSV API.

    Args:
        source: FIRMS product identifier (e.g., 'VIIRS_SNPP_NRT', 'MODIS_NRT').
        area_coords: 'world' or 'west,south,east,north' bounding box.
        day_range: Number of days (1 to 10).
        map_key: Optional explicit MAP_KEY; falls back to FIRMS_MAP_KEY env var.
        use_cache: Whether to reuse fresh cached CSVs in data/raw/.
        cache_ttl_seconds: Cache expiration window in seconds.
    """
    resolved_key = (map_key or get_firms_map_key()).strip()
    if not resolved_key:
        raise DataIngestionError(
            "FIRMS_MAP_KEY environment variable is not set. "
            "Set FIRMS_MAP_KEY or use a public NASA FIRMS 24h feed / local CSV."
        )

    if source not in FIRMS_API_SOURCES:
        raise DataIngestionError(
            f"Unsupported FIRMS API source '{source}'. Expected one of {FIRMS_API_SOURCES}."
        )
    if not (1 <= int(day_range) <= 10):
        raise DataIngestionError("day_range must be between 1 and 10 for NASA FIRMS API.")

    request_url = f"{FIRMS_API_BASE_URL}/{resolved_key}/{source}/{area_coords}/{int(day_range)}"
    cache_key = f"api|{source}|{area_coords}|{int(day_range)}"
    csv_path, meta_path = _cache_paths(cache_key)

    if use_cache and _is_cache_fresh(csv_path, meta_path, cache_ttl_seconds):
        return _read_cached_df(csv_path, meta_path)

    csv_text = _request_csv_with_retries(request_url)
    redacted_url = f"{FIRMS_API_BASE_URL}/<REDACTED_KEY>/{source}/{area_coords}/{int(day_range)}"
    return _write_cache_and_read_df(
        csv_text=csv_text,
        csv_path=csv_path,
        meta_path=meta_path,
        metadata_partial={
            "source_name": f"NASA FIRMS API ({source}, {day_range}d, {area_coords})",
            "source_type": "firms_api",
            "source_url": redacted_url,
        },
    )


def load_from_public_firms_feed(
    feed_key: str = "VIIRS_SNPP_24H",
    use_cache: bool = True,
    cache_ttl_seconds: int = CACHE_TTL_SECONDS,
) -> Tuple[pd.DataFrame, DatasetMetadata]:
    """
    Fetch publicly available 24-hour NASA FIRMS global active-fire CSVs (no MAP_KEY needed).
    """
    if feed_key not in FIRMS_PUBLIC_FEEDS:
        raise DataIngestionError(
            f"Unknown public feed '{feed_key}'. Choose from {tuple(FIRMS_PUBLIC_FEEDS.keys())}."
        )

    feed_info = FIRMS_PUBLIC_FEEDS[feed_key]
    url = feed_info["url"]
    cache_key = f"public|{feed_key}|{url}"
    csv_path, meta_path = _cache_paths(cache_key)

    if use_cache and _is_cache_fresh(csv_path, meta_path, cache_ttl_seconds):
        return _read_cached_df(csv_path, meta_path)

    csv_text = _request_csv_with_retries(url)
    return _write_cache_and_read_df(
        csv_text=csv_text,
        csv_path=csv_path,
        meta_path=meta_path,
        metadata_partial={
            "source_name": feed_info["label"],
            "source_type": "firms_public_feed",
            "source_url": url,
        },
    )


def load_from_csv(
    file_or_path: Union[str, Path, Any],
    source_name: str = "Uploaded CSV Dataset",
    is_real_nasa_data: bool = False,
) -> Tuple[pd.DataFrame, DatasetMetadata]:
    """Load satellite observations from a local CSV path or uploaded file-like object."""
    ensure_data_directories()
    try:
        if isinstance(file_or_path, (str, Path)):
            path = Path(file_or_path)
            if not path.exists():
                raise DataIngestionError(f"CSV file not found: {path}")
            df = pd.read_csv(path)
            resolved_url = str(path)
            source_type = "local_csv"
        else:
            if hasattr(file_or_path, "seek"):
                file_or_path.seek(0)
            df = pd.read_csv(file_or_path)
            resolved_url = getattr(file_or_path, "name", "uploaded_file.csv")
            source_type = "csv_upload"
    except DataIngestionError:
        raise
    except Exception as exc:
        raise DataIngestionError(f"Failed to parse CSV file: {exc}") from exc

    disclaimer = (
        "User-provided CSV dataset. Verify provenance before treating detections as live NASA telemetry."
        if not is_real_nasa_data
        else "NASA FIRMS CSV dataset. Detections indicate thermal anomalies, not confirmed wildfires."
    )
    metadata = DatasetMetadata(
        source_name=source_name,
        source_type=source_type,
        source_url=resolved_url,
        is_real_nasa_data=is_real_nasa_data,
        retrieved_at_utc=utc_now_iso(),
        from_cache=False,
        raw_row_count=len(df),
        disclaimer=disclaimer,
    )
    return df, metadata


def load_local_firms_datasets(
    raw_dir: Path = RAW_DATA_DIR,
    file_specs: Tuple[Tuple[str, str], ...] = LOCAL_RAW_FIRMS_FILES,
) -> Tuple[pd.DataFrame, DatasetMetadata]:
    """
    Load and combine the local NASA FIRMS NRT CSV datasets from data/raw/,
    preserving a `satellite_source` column for each record.

    Raises DataIngestionError with explicit missing file details if any required
    file is absent or unreadable (never silently falls back to sample data).
    """
    ensure_data_directories()
    missing_files = [
        str(raw_dir / filename)
        for filename, _ in file_specs
        if not (raw_dir / filename).is_file()
    ]
    if missing_files:
        raise DataIngestionError(
            "Required NASA FIRMS raw dataset file(s) not found: "
            + "; ".join(missing_files)
        )

    frames = []
    loaded_names = []
    for filename, source_label in file_specs:
        file_path = raw_dir / filename
        try:
            df_part = pd.read_csv(file_path)
        except Exception as exc:
            raise DataIngestionError(
                f"Failed to read NASA FIRMS raw file '{file_path}': {exc}"
            ) from exc

        if df_part.empty:
            raise DataIngestionError(
                f"NASA FIRMS raw file '{file_path}' contains 0 rows."
            )

        df_part["satellite_source"] = source_label
        frames.append(df_part)
        loaded_names.append(f"{filename} ({len(df_part):,})")

    combined_df = pd.concat(frames, ignore_index=True)
    metadata = DatasetMetadata(
        source_name="NASA FIRMS Raw Datasets (J1V-C2, J2V-C2, M-C61)",
        source_type="local_firms_multi",
        source_url="; ".join(loaded_names),
        is_real_nasa_data=True,
        retrieved_at_utc=utc_now_iso(),
        from_cache=False,
        raw_row_count=len(combined_df),
        disclaimer=(
            "Actual NASA FIRMS Near Real-Time (NRT) satellite observations combined from "
            "VIIRS NOAA-20 (J1V-C2), VIIRS NOAA-21 (J2V-C2), and MODIS C6.1 (M-C61). "
            "Detections indicate thermal signatures, not confirmed wildfires."
        ),
    )
    return combined_df, metadata


def load_sample_dataset(
    sample_path: Path = SAMPLE_DATASET_PATH,
) -> Tuple[pd.DataFrame, DatasetMetadata]:
    """
    Load the clearly labelled development/testing sample dataset.

    Never presents synthetic/sample data as live NASA satellite telemetry.
    """
    if not sample_path.exists():
        raise DataIngestionError(f"Sample dataset missing at {sample_path}")

    df = pd.read_csv(sample_path)
    metadata = DatasetMetadata(
        source_name="GeoNexus Sample Dataset (Development / Offline Fallback)",
        source_type="sample_dataset",
        source_url=str(sample_path),
        is_real_nasa_data=False,
        retrieved_at_utc=utc_now_iso(),
        from_cache=False,
        raw_row_count=len(df),
        disclaimer=(
            "Clearly labelled SAMPLE dataset for development, testing, and offline demonstration. "
            "These records are NOT live NASA satellite observations."
        ),
    )
    return df, metadata


def save_raw_dataset(df: pd.DataFrame, filename: str) -> Path:
    """Persist a raw dataset snapshot into data/raw/."""
    ensure_data_directories()
    target = RAW_DATA_DIR / filename
    df.to_csv(target, index=False)
    return target


def save_processed_dataset(df: pd.DataFrame, filename: str) -> Path:
    """Persist a cleaned or analytical dataset into data/processed/."""
    ensure_data_directories()
    target = PROCESSED_DATA_DIR / filename
    df.to_csv(target, index=False)
    return target
