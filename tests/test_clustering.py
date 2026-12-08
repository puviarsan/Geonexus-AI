"""Unit tests for DBSCAN Haversine spatial hotspot clustering."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_cleaner import prepare_observation_pipeline
from src.hotspot_clustering import run_spatial_clustering


def test_haversine_dbscan_groups_nearby_points_and_flags_noise() -> None:
    # Cluster A: 4 points within ~2 km in Northern California
    # Cluster B: 3 points within ~2 km in Amazonia
    # Noise: 1 isolated point in Europe
    df = pd.DataFrame(
        {
            "latitude": [39.750, 39.755, 39.760, 39.752, -8.820, -8.825, -8.830, 48.856],
            "longitude": [-121.620, -121.622, -121.618, -121.625, -63.880, -63.884, -63.876, 2.352],
            "brightness": [340.0, 345.0, 338.0, 350.0, 332.0, 336.0, 341.0, 315.0],
            "frp": [45.0, 60.0, 38.0, 75.0, 30.0, 42.0, 50.0, 12.0],
            "region": [
                "North America",
                "North America",
                "North America",
                "North America",
                "South America",
                "South America",
                "South America",
                "Europe",
            ],
        }
    )

    result = run_spatial_clustering(df, eps_km=25.0, min_samples=3)
    assert result.n_clusters == 2
    assert result.n_clustered == 7
    assert result.n_noise == 1
    assert result.clustered_df.loc[7, "cluster_id"] == -1
    assert bool(result.clustered_df.loc[7, "is_noise"]) is True
    assert len(result.cluster_summary) == 2
    assert set(result.cluster_summary["dominant_region"]) == {"North America", "South America"}


def test_haversine_distance_scale_separates_50km_points_when_eps_is_10km() -> None:
    # 0.45 degrees latitude is ~50 km
    df = pd.DataFrame(
        {
            "latitude": [0.0, 0.01, 0.02, 0.45, 0.46, 0.47],
            "longitude": [0.0, 0.01, 0.02, 0.0, 0.01, 0.02],
            "brightness": [330.0] * 6,
            "frp": [20.0] * 6,
            "region": ["Other / Oceanic"] * 6,
        }
    )
    tight = run_spatial_clustering(df, eps_km=10.0, min_samples=3)
    wide = run_spatial_clustering(df, eps_km=75.0, min_samples=3)
    assert tight.n_clusters == 2
    assert wide.n_clusters == 1


def test_clustering_handles_empty_and_invalid_params() -> None:
    empty_res = run_spatial_clustering(pd.DataFrame(), eps_km=50.0, min_samples=3)
    assert empty_res.n_clusters == 0
    assert empty_res.n_noise == 0

    with pytest.raises(ValueError, match="eps_km"):
        run_spatial_clustering(pd.DataFrame({"latitude": [1.0], "longitude": [1.0]}), eps_km=0.0)

    with pytest.raises(ValueError, match="min_samples"):
        run_spatial_clustering(pd.DataFrame({"latitude": [1.0], "longitude": [1.0]}), min_samples=0)


def test_clustering_on_sample_dataset() -> None:
    _, cleaned_df, _, _, _ = prepare_observation_pipeline()
    result = run_spatial_clustering(
        cleaned_df, eps_km=50.0, min_samples=3, time_window_hours=None
    )
    assert result.n_clusters >= 4
    assert result.n_clustered + result.n_noise == len(cleaned_df)
    assert not result.regional_distribution.empty


def test_time_aware_clustering_assigns_unique_ids_across_windows() -> None:
    # Same coordinates across two distinct UTC hours (02:00 and 06:00)
    df = pd.DataFrame(
        {
            "latitude": [10.00, 10.01, 10.02, 10.00, 10.01, 10.02],
            "longitude": [20.00, 20.01, 20.02, 20.00, 20.01, 20.02],
            "acq_date": ["2026-12-08"] * 6,
            "acq_time": ["0205", "0210", "0215", "0605", "0610", "0615"],
            "satellite_source": ["VIIRS NOAA-20 (J1V-C2)"] * 3 + ["VIIRS NOAA-21 (J2V-C2)"] * 3,
            "region": ["Africa"] * 6,
            "brightness": [330.0] * 6,
            "frp": [15.0] * 6,
        }
    )

    res = run_spatial_clustering(df, eps_km=10.0, min_samples=3, time_window_hours=1.0)
    assert res.n_clusters == 2
    assert res.n_time_windows == 2
    assert res.clustered_df["cluster_id"].nunique() == 2
    assert set(res.clustered_df.loc[:2, "cluster_id"]) != set(res.clustered_df.loc[3:, "cluster_id"])
    assert {"time_window", "time_start_utc", "time_end_utc", "satellite_sources"}.issubset(
        set(res.cluster_summary.columns)
    )


def test_smaller_radii_5km_and_10km_break_density_chaining() -> None:
    # Chain of points spaced ~0.18 deg (~20 km) apart along equator
    lats = [0.0] * 9
    lons = [0.00, 0.01, 0.02, 0.18, 0.19, 0.20, 0.36, 0.37, 0.38]
    df = pd.DataFrame(
        {
            "latitude": lats,
            "longitude": lons,
            "acq_date": ["2026-12-08"] * 9,
            "acq_time": ["1000"] * 9,
            "region": ["Other / Oceanic"] * 9,
        }
    )
    chained_50 = run_spatial_clustering(df, eps_km=50.0, min_samples=3, time_window_hours=1.0)
    split_10 = run_spatial_clustering(df, eps_km=10.0, min_samples=3, time_window_hours=1.0)
    split_5 = run_spatial_clustering(df, eps_km=5.0, min_samples=3, time_window_hours=1.0)

    assert chained_50.n_clusters == 1
    assert split_10.n_clusters == 3
    assert split_5.n_clusters == 3

