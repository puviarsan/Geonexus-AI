"""Spatial hotspot clustering using DBSCAN with geographic Haversine distance."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

EARTH_RADIUS_KM: float = 6371.0088


@dataclass
class ClusteringResult:
    """Outputs and diagnostics from Haversine DBSCAN spatial clustering."""

    clustered_df: pd.DataFrame
    cluster_summary: pd.DataFrame
    regional_distribution: pd.DataFrame
    n_clusters: int
    n_noise: int
    n_clustered: int
    eps_km: float
    min_samples: int
    notes: List[str] = field(default_factory=list)
    scientific_disclaimer: str = (
        "DBSCAN spatial clusters reflect geographic proximity of satellite thermal "
        "detections under the chosen radius (eps_km) and density threshold (min_samples). "
        "High spatial density does not necessarily imply greater wildfire severity."
    )


def _summarize_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """Build per-cluster summary table excluding noise (-1)."""
    summary_cols = [
        "cluster_id",
        "observation_count",
        "center_lat",
        "center_lon",
        "dominant_region",
        "mean_brightness",
        "mean_frp",
        "max_frp",
        "total_frp",
        "anomaly_count",
    ]
    if df is None or df.empty or "cluster_id" not in df.columns:
        return pd.DataFrame(columns=summary_cols)

    clustered = df.loc[df["cluster_id"] >= 0]
    if clustered.empty:
        return pd.DataFrame(columns=summary_cols)

    agg_spec: dict[str, tuple[str, str]] = {
        "observation_count": ("latitude", "count"),
        "center_lat": ("latitude", "mean"),
        "center_lon": ("longitude", "mean"),
    }
    if "brightness" in clustered.columns:
        agg_spec["mean_brightness"] = ("brightness", "mean")
    if "frp" in clustered.columns:
        agg_spec["mean_frp"] = ("frp", "mean")
        agg_spec["max_frp"] = ("frp", "max")
        agg_spec["total_frp"] = ("frp", "sum")

    summary = clustered.groupby("cluster_id", as_index=False).agg(**agg_spec)

    if "region" in clustered.columns:
        dominant_regions = (
            clustered.groupby("cluster_id")["region"]
            .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown")
            .rename("dominant_region")
        )
        summary = summary.merge(dominant_regions, on="cluster_id", how="left")
    else:
        summary["dominant_region"] = "Unknown"

    if "is_anomaly" in clustered.columns:
        anom_counts = (
            clustered.groupby("cluster_id")["is_anomaly"]
            .sum()
            .astype(int)
            .rename("anomaly_count")
        )
        summary = summary.merge(anom_counts, on="cluster_id", how="left")
    else:
        summary["anomaly_count"] = 0

    for col in ("mean_brightness", "mean_frp", "max_frp", "total_frp", "center_lat", "center_lon"):
        if col in summary.columns:
            summary[col] = summary[col].round(3)

    summary = summary.sort_values(
        by=["observation_count", "total_frp"] if "total_frp" in summary.columns else ["observation_count"],
        ascending=[False, False] if "total_frp" in summary.columns else [False],
    ).reset_index(drop=True)
    return summary


def _summarize_regional_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """Compute clustered vs noise counts and distinct cluster counts per region."""
    if df.empty or "region" not in df.columns:
        return pd.DataFrame(
            columns=[
                "region",
                "total_observations",
                "clustered_observations",
                "noise_observations",
                "distinct_clusters",
            ]
        )

    rows = []
    for region, group in df.groupby("region"):
        clustered_mask = group["cluster_id"] >= 0
        rows.append(
            {
                "region": region,
                "total_observations": int(len(group)),
                "clustered_observations": int(clustered_mask.sum()),
                "noise_observations": int((~clustered_mask).sum()),
                "distinct_clusters": int(group.loc[clustered_mask, "cluster_id"].nunique()),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(by="total_observations", ascending=False)
        .reset_index(drop=True)
    )


def run_spatial_clustering(
    df: pd.DataFrame,
    eps_km: float = 50.0,
    min_samples: int = 3,
) -> ClusteringResult:
    """
    Identify dense spatial hotspot clusters using Haversine DBSCAN.

    Args:
        df: Cleaned observation DataFrame containing 'latitude' and 'longitude'.
        eps_km: Neighborhood search radius in kilometers (> 0).
        min_samples: Minimum observations required to form a dense cluster (>= 1).

    Returns:
        ClusteringResult containing labeled DataFrame, cluster summary, and regional distribution.
    """
    if eps_km <= 0:
        raise ValueError("eps_km must be strictly positive.")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1.")

    if df is None or df.empty:
        empty_df = pd.DataFrame() if df is None else df.copy()
        for col, default in (("cluster_id", pd.Series(dtype=int)), ("is_noise", pd.Series(dtype=bool)), ("cluster_label", pd.Series(dtype=str))):
            if col not in empty_df.columns:
                empty_df[col] = default
        return ClusteringResult(
            clustered_df=empty_df,
            cluster_summary=_summarize_clusters(empty_df),
            regional_distribution=_summarize_regional_clusters(empty_df),
            n_clusters=0,
            n_noise=0,
            n_clustered=0,
            eps_km=float(eps_km),
            min_samples=int(min_samples),
            notes=["Empty input DataFrame; no spatial clustering performed."],
        )

    if "latitude" not in df.columns or "longitude" not in df.columns:
        raise ValueError("Input DataFrame must contain 'latitude' and 'longitude' columns.")

    result_df = df.copy()
    valid_mask = result_df["latitude"].notna() & result_df["longitude"].notna()
    notes: List[str] = []

    if not valid_mask.any():
        result_df["cluster_id"] = -1
        result_df["is_noise"] = True
        result_df["cluster_label"] = "Noise / Isolated"
        notes.append("No valid coordinate pairs available for clustering.")
        return ClusteringResult(
            clustered_df=result_df,
            cluster_summary=_summarize_clusters(result_df),
            regional_distribution=_summarize_regional_clusters(result_df),
            n_clusters=0,
            n_noise=len(result_df),
            n_clustered=0,
            eps_km=float(eps_km),
            min_samples=int(min_samples),
            notes=notes,
        )

    coords_deg = result_df.loc[valid_mask, ["latitude", "longitude"]].to_numpy(dtype=float)
    coords_rad = np.radians(coords_deg)
    eps_radians = float(eps_km) / EARTH_RADIUS_KM

    model = DBSCAN(eps=eps_radians, min_samples=int(min_samples), metric="haversine", algorithm="ball_tree")
    labels = model.fit_predict(coords_rad)

    result_df["cluster_id"] = -1
    result_df.loc[valid_mask, "cluster_id"] = labels
    result_df["cluster_id"] = result_df["cluster_id"].astype(int)
    result_df["is_noise"] = result_df["cluster_id"] == -1
    result_df["cluster_label"] = np.where(
        result_df["cluster_id"] >= 0,
        "Cluster " + result_df["cluster_id"].astype(str),
        "Noise / Isolated",
    )

    n_clusters = int(len({lbl for lbl in labels if lbl >= 0}))
    n_noise = int((result_df["cluster_id"] == -1).sum())
    n_clustered = int((result_df["cluster_id"] >= 0).sum())

    if n_clusters == 0:
        notes.append(
            f"No spatial clusters met min_samples={min_samples} within {eps_km:.1f} km; "
            "all detections were labeled as isolated noise."
        )

    cluster_summary = _summarize_clusters(result_df)
    regional_distribution = _summarize_regional_clusters(result_df)

    return ClusteringResult(
        clustered_df=result_df,
        cluster_summary=cluster_summary,
        regional_distribution=regional_distribution,
        n_clusters=n_clusters,
        n_noise=n_noise,
        n_clustered=n_clustered,
        eps_km=float(eps_km),
        min_samples=int(min_samples),
        notes=notes,
    )
