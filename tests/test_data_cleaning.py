"""Unit tests for Day 1 data ingestion, validation, and cleaning pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_cleaner import clean_observations, prepare_observation_pipeline
from src.data_loader import (
    DataIngestionError,
    load_from_csv,
    load_from_firms_api,
    load_local_firms_datasets,
    load_sample_dataset,
)
from src.data_validator import validate_raw_dataframe


def test_sample_dataset_loads_with_honest_metadata() -> None:
    df, metadata = load_sample_dataset()
    assert not df.empty
    assert metadata.is_real_nasa_data is False
    assert metadata.source_type == "sample_dataset"
    assert "SAMPLE" in metadata.disclaimer.upper()


def test_validate_empty_dataframe() -> None:
    report = validate_raw_dataframe(pd.DataFrame())
    assert report.is_valid is False
    assert report.total_rows == 0
    assert report.errors


def test_validate_detects_missing_columns_and_invalid_coords() -> None:
    raw = pd.DataFrame(
        {
            "latitude": [35.0, 95.0, -91.0],
            "longitude": [-120.0, 10.0, 185.0],
            "bright_ti4": [330.0, 340.0, 350.0],
            "frp": [25.0, -5.0, 12.0],
            "acq_date": ["2026-12-01", "2026-12-01", "2026-12-01"],
        }
    )
    report = validate_raw_dataframe(raw)
    assert report.is_valid is True
    assert report.invalid_lat_count == 2
    assert report.invalid_lon_count == 1
    assert report.negative_frp_count == 1


def test_clean_observations_normalizes_viirs_and_modis_fields() -> None:
    raw = pd.DataFrame(
        {
            "lat": [39.75, 39.75, 95.0, -8.82],
            "lon": [-121.62, -121.62, 10.0, -63.88],
            "bright_ti4": [342.4, 342.4, 330.0, 334.7],
            "bright_ti5": [298.2, 298.2, 290.0, 297.6],
            "frp": [48.6, 48.6, 20.0, -3.0],
            "acq_date": ["2026-12-01", "2026-12-01", "2026-12-01", "2026-12-02"],
            "acq_time": [45, 45, 1200, "17:45"],
            "satellite": ["N", "N", "Terra", "Aqua"],
            "confidence": ["h", "h", "85", "l"],
            "daynight": ["day", "day", "N", "N"],
        }
    )
    cleaned, report = clean_observations(raw)

    # Row with lat=95 dropped; duplicate row (39.75, -121.62) dropped -> 2 rows left
    assert report.input_rows == 4
    assert report.dropped_invalid_coords == 1
    assert report.dropped_duplicates == 1
    assert len(cleaned) == 2

    # Check normalized fields
    assert "brightness" in cleaned.columns
    assert "bright_t31" in cleaned.columns
    assert cleaned.loc[0, "acq_time"] == "0045"
    assert cleaned.loc[1, "acq_time"] == "1745"
    assert cleaned.loc[0, "confidence_level"] == "high"
    assert cleaned.loc[0, "confidence_numeric"] == pytest.approx(90.0)
    assert cleaned.loc[1, "confidence_level"] == "low"
    assert cleaned.loc[1, "confidence_numeric"] == pytest.approx(25.0)
    assert cleaned.loc[0, "daynight"] == "D"
    assert cleaned.loc[1, "daynight"] == "N"
    assert cleaned.loc[0, "region"] == "North America"
    assert cleaned.loc[1, "region"] == "South America"
    # Negative FRP on row index 1 was sanitized and imputed from remaining valid FRP
    assert cleaned.loc[1, "frp"] >= 0


def test_prepare_observation_pipeline_default_sample() -> None:
    raw_df, cleaned_df, metadata, val_report, clean_report = prepare_observation_pipeline()
    assert not raw_df.empty
    assert not cleaned_df.empty
    assert val_report.is_valid is True
    assert clean_report.output_rows == len(cleaned_df)
    assert metadata.is_real_nasa_data is False


def test_firms_api_requires_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FIRMS_MAP_KEY", raising=False)
    with pytest.raises(DataIngestionError, match="FIRMS_MAP_KEY"):
        load_from_firms_api(use_cache=False)


def test_load_from_csv_missing_file() -> None:
    with pytest.raises(DataIngestionError, match="not found"):
        load_from_csv("non_existent_firms_file.csv")


def test_load_from_csv_file_like_upload() -> None:
    import io

    csv_buf = io.StringIO(
        "latitude,longitude,brightness,frp,acq_date\n"
        "10.5,20.5,330.1,42.0,2026-12-01\n"
    )
    csv_buf.name = "uploaded_test.csv"
    df, metadata = load_from_csv(csv_buf, source_name="Test Upload")
    assert len(df) == 1
    assert metadata.source_type == "csv_upload"
    assert metadata.source_url == "uploaded_test.csv"
    assert metadata.is_real_nasa_data is False


def test_firms_api_handles_401_and_429_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import src.data_loader as dl

    monkeypatch.setattr(dl, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(dl, "RETRY_BACKOFF_SECONDS", 0.01)

    class DummyResponse:
        def __init__(self, status_code: int, text: str) -> None:
            self.status_code = status_code
            self.text = text

    # 1. Test 401 auth failure
    monkeypatch.setattr(
        dl.requests,
        "get",
        lambda url, timeout: DummyResponse(401, "Invalid key"),
    )
    with pytest.raises(DataIngestionError, match="Authentication failed"):
        load_from_firms_api(map_key="BADKEY", use_cache=False)

    # 2. Test 429 retry followed by 200 success and cache hit
    attempts = {"count": 0}
    sample_csv = (
        "latitude,longitude,brightness,frp,acq_date,acq_time,satellite,confidence,daynight\n"
        "35.1,-120.5,335.0,45.2,2026-12-01,1200,N,h,D\n"
    )

    def flaky_get(url: str, timeout: int) -> DummyResponse:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return DummyResponse(429, "Rate limit exceeded")
        return DummyResponse(200, sample_csv)

    monkeypatch.setattr(dl.requests, "get", flaky_get)
    df1, meta1 = load_from_firms_api(map_key="VALIDKEY", use_cache=True)
    assert attempts["count"] == 2
    assert len(df1) == 1
    assert meta1.from_cache is False
    assert meta1.is_real_nasa_data is True
    assert "<REDACTED_KEY>" in (meta1.source_url or "")

    # Subsequent call should hit cache without calling requests.get again
    df2, meta2 = load_from_firms_api(map_key="VALIDKEY", use_cache=True)
    assert attempts["count"] == 2
    assert len(df2) == 1
    assert meta2.from_cache is True


def test_load_local_firms_datasets_combines_all_three_files() -> None:
    raw_df, metadata = load_local_firms_datasets()
    assert len(raw_df) == 57860
    assert metadata.is_real_nasa_data is True
    assert metadata.source_type == "local_firms_multi"
    assert set(raw_df["satellite_source"].unique()) == {
        "VIIRS NOAA-20 (J1V-C2)",
        "VIIRS NOAA-21 (J2V-C2)",
        "MODIS C6.1 (M-C61)",
    }

    cleaned, report = clean_observations(raw_df)
    assert report.input_rows == 57860
    assert report.output_rows == len(cleaned)
    assert "satellite_source" in cleaned.columns
    assert cleaned["confidence_numeric"].notna().all()


def test_load_local_firms_datasets_raises_on_missing_files(tmp_path) -> None:
    # Only create one of the three files; must raise explicit error instead of sample fallback
    (tmp_path / "fire_nrt_J1V-C2_862426.csv").write_text(
        "latitude,longitude,brightness,frp,acq_date\n10.0,20.0,330.0,12.0,2026-12-08\n",
        encoding="utf-8",
    )
    with pytest.raises(DataIngestionError, match="not found"):
        load_local_firms_datasets(raw_dir=tmp_path)


