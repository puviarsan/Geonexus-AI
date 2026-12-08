"""Unit tests for Isolation Forest anomaly detection and analytical summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics import (
    compute_global_kpis,
    run_full_analysis_pipeline,
    summarize_by_region,
    summarize_by_satellite,
    summarize_daily_trends,
)
from src.anomaly_detector import run_anomaly_detection
from src.data_cleaner import prepare_observation_pipeline


def test_isolation_forest_flags_extreme_thermal_outlier_with_explanation() -> None:
    rng = np.random.default_rng(42)
    n_normal = 30
    df = pd.DataFrame(
        {
            "latitude": rng.uniform(-30, 30, size=n_normal + 1),
            "longitude": rng.uniform(-60, 60, size=n_normal + 1),
            "brightness": np.append(rng.normal(330.0, 5.0, size=n_normal), 435.0),
            "bright_t31": np.append(rng.normal(296.0, 2.0, size=n_normal), 342.0),
            "frp": np.append(rng.normal(35.0, 8.0, size=n_normal), 850.0),
            "confidence_numeric": np.append(rng.normal(70.0, 10.0, size=n_normal), 99.0),
        }
    )

    result = run_anomaly_detection(df, contamination=0.05)
    assert result.n_anomalies >= 1
    # The extreme outlier at the last index must be flagged and have the highest anomaly score
    assert bool(result.scored_df.loc[n_normal, "is_anomaly"]) is True
    assert result.scored_df.loc[n_normal, "anomaly_label"] == -1
    assert result.scored_df["anomaly_score"].idxmax() == n_normal
    assert result.scored_df.loc[n_normal, "top_contributing_feature"] in {
        "brightness",
        "frp",
        "bright_t31",
        "confidence_numeric",
    }
    assert "driver" in result.scored_df.loc[n_normal, "anomaly_explanation"]
    assert not result.feature_contribution_summary.empty
    assert result.model_limitations


def test_contamination_parameter_changes_flagged_proportion() -> None:
    _, cleaned_df, _, _, _ = prepare_observation_pipeline()
    low_res = run_anomaly_detection(cleaned_df, contamination=0.05)
    high_res = run_anomaly_detection(cleaned_df, contamination=0.20)
    assert high_res.n_anomalies > low_res.n_anomalies


def test_anomaly_detection_handles_missing_values_and_small_frames() -> None:
    empty_res = run_anomaly_detection(pd.DataFrame())
    assert empty_res.n_observations == 0
    assert empty_res.n_anomalies == 0

    tiny_df = pd.DataFrame({"brightness": [330.0, 335.0], "frp": [20.0, 25.0]})
    tiny_res = run_anomaly_detection(tiny_df)
    assert tiny_res.n_observations == 2
    assert tiny_res.n_anomalies == 0

    with_nans = pd.DataFrame(
        {
            "brightness": [330.0, 332.0, np.nan, 329.0, 331.0, 395.0, 333.0, 328.0],
            "frp": [25.0, 28.0, 30.0, np.nan, 26.0, 410.0, 29.0, 24.0],
            "confidence_numeric": [60.0, 65.0, 70.0, 60.0, np.nan, 95.0, 62.0, 58.0],
        }
    )
    nan_res = run_anomaly_detection(with_nans, contamination=0.15)
    assert nan_res.n_observations == 8
    assert nan_res.n_anomalies >= 1

    with pytest.raises(ValueError, match="contamination"):
        run_anomaly_detection(with_nans, contamination=0.8)


def test_full_analysis_pipeline_handles_empty_dataframe() -> None:
    analyzed_df, clustering_res, anomaly_res, kpis = run_full_analysis_pipeline(pd.DataFrame())
    assert analyzed_df.empty
    assert clustering_res.n_clusters == 0
    assert anomaly_res.n_anomalies == 0
    assert kpis.total_observations == 0


def test_full_analysis_pipeline_and_aggregations_on_sample_data() -> None:
    _, cleaned_df, _, _, _ = prepare_observation_pipeline()
    analyzed_df, clustering_res, anomaly_res, kpis = run_full_analysis_pipeline(
        cleaned_df, eps_km=50.0, min_samples=3, contamination=0.08
    )

    assert len(analyzed_df) == len(cleaned_df)
    assert "display_category" in analyzed_df.columns
    assert kpis.total_observations == len(cleaned_df)
    assert kpis.spatial_cluster_count == clustering_res.n_clusters
    assert kpis.anomaly_count == anomaly_res.n_anomalies
    assert kpis.total_frp == pytest.approx(float(analyzed_df["frp"].sum()), rel=1e-3)

    region_df = summarize_by_region(analyzed_df)
    sat_df = summarize_by_satellite(analyzed_df)
    daily_df = summarize_daily_trends(analyzed_df)
    assert region_df["observations"].sum() == len(analyzed_df)
    assert sat_df["observations"].sum() == len(analyzed_df)
    assert daily_df["observations"].sum() == len(analyzed_df)


def test_sensor_aware_anomaly_detection_prevents_modis_vs_viirs_bias() -> None:
    rng = np.random.default_rng(7)
    n_viirs = 200
    n_modis = 20

    # VIIRS has lower FRP (~5 MW) and discrete categorical midpoints (25/60/90)
    viirs_df = pd.DataFrame(
        {
            "satellite_source": ["VIIRS NOAA-21 (J2V-C2)"] * n_viirs,
            "satellite": ["N21"] * n_viirs,
            "instrument": ["VIIRS"] * n_viirs,
            "brightness": rng.normal(337.0, 6.0, size=n_viirs),
            "bright_t31": rng.normal(300.0, 4.0, size=n_viirs),
            "frp": rng.normal(6.0, 2.0, size=n_viirs).clip(min=0.5),
            "confidence": rng.choice(["l", "n", "h"], size=n_viirs, p=[0.1, 0.8, 0.1]),
            "confidence_numeric": [60.0] * n_viirs,
        }
    )
    # MODIS has larger 1 km pixel FRP (~60 MW) and continuous confidence (40-95)
    modis_df = pd.DataFrame(
        {
            "satellite_source": ["MODIS C6.1 (M-C61)"] * n_modis,
            "satellite": ["Aqua"] * n_modis,
            "instrument": ["MODIS"] * n_modis,
            "brightness": rng.normal(322.0, 5.0, size=n_modis),
            "bright_t31": rng.normal(298.0, 3.0, size=n_modis),
            "frp": rng.normal(60.0, 12.0, size=n_modis),
            "confidence": [str(int(v)) for v in rng.integers(40, 96, size=n_modis)],
            "confidence_numeric": rng.uniform(40.0, 95.0, size=n_modis),
        }
    )

    combined = pd.concat([viirs_df, modis_df], ignore_index=True)
    res = run_anomaly_detection(combined, contamination=0.05, sensor_aware=True)

    assert res.sensor_aware is True
    assert set(res.scored_df["anomaly_model_group"].unique()) == {"VIIRS", "MODIS"}
    assert not res.sensor_summary.empty

    modis_row = res.sensor_summary[res.sensor_summary["instrument"] == "MODIS"].iloc[0]
    viirs_row = res.sensor_summary[res.sensor_summary["instrument"] == "VIIRS"].iloc[0]

    # Sensor-aware scoring avoids flagging ~50-100% of MODIS; keeps rate near contamination (~5%)
    assert modis_row["anomaly_rate_pct"] <= 15.0
    assert viirs_row["anomaly_rate_pct"] <= 15.0
    # VIIRS must NOT use categorical confidence_numeric midpoints
    assert "confidence_numeric" not in viirs_row["features_used"]
    assert "confidence_numeric" in modis_row["features_used"]

