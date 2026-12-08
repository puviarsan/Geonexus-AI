"""Time-aware spatial hotspot clustering using DBSCAN with geographic Haversine distance."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

EARTH_RADIUS_KM: float = 6371.0088


@dataclass
class ClusteringResult:
    """Outputs and diagnostics from time-aware Haversine DBSCAN spatial clustering."""

    clustered_df: pd.DataFrame
    cluster_summary: pd.DataFrame
    regional_distribution: pd.DataFrame
    n_clusters: int
    n_noise: int
    n_clustered: int
    eps_km: float
    min_samples: int
    time_window_hours: Optional[float] = 1.0
    n_time_windows: int = 1
    notes: List[str] = field(default_factory=list)
    scientific_disclaimer: str = (
        "DBSCAN spatial clusters reflect spatio-temporal proximity of thermal detections "
        "within the selected radius (eps_km) and UTC time window. A large cluster does NOT "
        "represent a single confirmed wildfire—dense agricultural or seasonal burning belts can "
        "chain neighboring detections across wide areas."
    )


def _summarize_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """Build per-cluster summary table excluding noise (-1), including time range and sources."""
    summary_cols = [
        "cluster_id",
        "observation_count",
        "center_lat",
        "center_lon",
        "dominant_region",
        "time_window",
        "time_start_utc",
        "time_end_utc",
        "satellite_sources",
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

    if "time_window" in clustered.columns:
        win_col = (
            clustered.groupby("cluster_id")["time_window"]
            .agg(lambda s: s.iloc[0])
            .rename("time_window")
        )
        summary = summary.merge(win_col, on="cluster_id", how="left")
    else:
        summary["time_window"] = "All Timestamps"

    if "acq_datetime" in clustered.columns and clustered["acq_datetime"].notna().any():
        time_bounds = clustered.groupby("cluster_id")["acq_datetime"].agg(["min", "max"])
        time_bounds["time_start_utc"] = time_bounds["min"].dt.strftime("%Y-%m-%d %H:%M")
        time_bounds["time_end_utc"] = time_bounds["max"].dt.strftime("%Y-%m-%d %H:%M")
        summary = summary.merge(
            time_bounds[["time_start_utc", "time_end_utc"]], on="cluster_id", how="left"
        )
    elif "acq_date" in clustered.columns:
        date_bounds = clustered.groupby("cluster_id")["acq_date"].agg(["min", "max"])
        date_bounds = date_bounds.rename(columns={"min": "time_start_utc", "max": "time_end_utc"})
        summary = summary.merge(date_bounds, on="cluster_id", how="left")
    else:
        summary["time_start_utc"] = "N/A"
        summary["time_end_utc"] = "N/A"

    src_col = "satellite_source" if "satellite_source" in clustered.columns else (
        "satellite" if "satellite" in clustered.columns else None
    )
    if src_col:
        sat_sources = (
            clustered.groupby("cluster_id")[src_col]
            .agg(lambda s: ", ".join(sorted(s.dropna().astype(str).unique())))
            .rename("satellite_sources")
        )
        summary = summary.merge(sat_sources, on="cluster_id", how="left")
    else:
        summary["satellite_sources"] = "Unknown"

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
    """Compute clustered vs noise counts and distinct cluster counts per approximate macro-region."""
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


def _resolve_timestamps_utc(df: pd.DataFrame) -> Optional[pd.Series]:
    """Resolve UTC timestamps from acq_datetime or acq_date + acq_time if available."""
    if "acq_datetime" in df.columns:
        parsed = pd.to_datetime(df["acq_datetime"], errors="coerce", utc=True)
        if parsed.notna().any():
            return parsed

    if "acq_date" in df.columns:
        date_str = df["acq_date"].fillna("1970-01-01").astype(str)
        if "acq_time" in df.columns:
            time_str = df["acq_time"].fillna("0000").astype(str).str.replace(":", "").str.zfill(4).str[:4]
        else:
            time_str = "0000"
        parsed = pd.to_datetime(date_str + " " + time_str, format="%Y-%m-%d %H%M", errors="coerce", utc=True)
        if parsed.notna().any():
            return parsed

    return None


def _assign_time_windows(
    df: pd.DataFrame,
    valid_mask: pd.Series,
    time_window_hours: Optional[float],
) -> Tuple[pd.Series, pd.Series]:
    """
    Assign integer bucket IDs and formatted UTC labels for time-aware clustering.
    """
    if time_window_hours is None or time_window_hours <= 0:
        ids = pd.Series(0, index=df.index, dtype="int64")
        labels = pd.Series("All Timestamps", index=df.index, dtype="object")
        return ids, labels

    timestamps = _resolve_timestamps_utc(df)
    if timestamps is None:
        ids = pd.Series(0, index=df.index, dtype="int64")
        labels = pd.Series("All Timestamps", index=df.index, dtype="object")
        return ids, labels

    window_sec = int(round(float(time_window_hours) * 3600))
    if window_sec <= 0:
        window_sec = 3600

    epoch_origin = pd.Timestamp("1970-01-01", tz="UTC")
    valid_ts = timestamps.loc[valid_mask]
    # Fill any unparseable timestamps into a dedicated fallback bucket (-1)
    ids = pd.Series(-1, index=df.index, dtype="int64")
    labels = pd.Series("Unknown Time", index=df.index, dtype="object")

    parseable = valid_ts.notna()
    if parseable.any():
        parseable_idx = valid_ts.index[parseable]
        # Safe across pandas 2.x (ns) and pandas 3.x (us/s) datetime resolutions
        epoch_s = (valid_ts.loc[parseable_idx] - epoch_origin).dt.total_seconds().astype("int64")
        bucket_ids = (epoch_s // window_sec).astype("int64")
        ids.loc[parseable_idx] = bucket_ids

        start_ts = pd.to_datetime(bucket_ids * window_sec, unit="s", utc=True)
        end_ts = pd.to_datetime((bucket_ids + 1) * window_sec, unit="s", utc=True)
        labels.loc[parseable_idx] = (
            start_ts.dt.strftime("%Y-%m-%d %H:%M") + "–" + end_ts.dt.strftime("%H:%M UTC")
        )

    return ids, labels


def run_spatial_clustering(
    df: pd.DataFrame,
    eps_km: float = 10.0,
    min_samples: int = 3,
    time_window_hours: Optional[float] = 1.0,
) -> ClusteringResult:
    """
    Identify dense spatio-temporal hotspot clusters using Haversine DBSCAN.

    When `time_window_hours` is provided and timestamps exist, observations are first
    partitioned into UTC time windows and DBSCAN runs independently inside each window,
    producing globally unique `cluster_id`s across time windows to reduce cross-pass
    density chaining.
    """
    if eps_km <= 0:
        raise ValueError("eps_km must be strictly positive.")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1.")
    if time_window_hours is not None and time_window_hours <= 0:
        raise ValueError("time_window_hours must be positive when specified.")

    if df is None or df.empty:
        empty_df = pd.DataFrame() if df is None else df.copy()
        for col, default in (
            ("cluster_id", pd.Series(dtype=int)),
            ("is_noise", pd.Series(dtype=bool)),
            ("cluster_label", pd.Series(dtype=str)),
            ("time_window", pd.Series(dtype=str)),
        ):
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
            time_window_hours=time_window_hours,
            n_time_windows=0,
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
        result_df["time_window"] = "N/A"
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
            time_window_hours=time_window_hours,
            n_time_windows=0,
            notes=notes,
        )

    bucket_ids, bucket_labels = _assign_time_windows(result_df, valid_mask, time_window_hours)
    result_df["time_window"] = bucket_labels
    result_df["cluster_id"] = -1

    eps_radians = float(eps_km) / EARTH_RADIUS_KM
    next_cluster_id = 0
    valid_indices = result_df.index[valid_mask]
    unique_buckets = sorted(bucket_ids.loc[valid_indices].unique().tolist())

    for bucket_id in unique_buckets:
        sub_mask = valid_mask & (bucket_ids == bucket_id)
        sub_idx = result_df.index[sub_mask]
        if len(sub_idx) < min_samples:
            # Too few points in this time window to form any cluster; stays -1 (noise)
            continue

        coords_deg = result_df.loc[sub_idx, ["latitude", "longitude"]].to_numpy(dtype=float)
        coords_rad = np.radians(coords_deg)

        model = DBSCAN(
            eps=eps_radians,
            min_samples=int(min_samples),
            metric="haversine",
            algorithm="ball_tree",
        )
        local_labels = model.fit_predict(coords_rad)

        positive_labels = sorted({int(lbl) for lbl in local_labels if lbl >= 0})
        if positive_labels:
            remap = {old: next_cluster_id + offset for offset, old in enumerate(positive_labels)}
            global_labels = np.array(
                [remap[int(lbl)] if lbl >= 0 else -1 for lbl in local_labels],
                dtype=int,
            )
            result_df.loc[sub_idx, "cluster_id"] = global_labels
            next_cluster_id += len(positive_labels)

    result_df["cluster_id"] = result_df["cluster_id"].astype(int)
    result_df["is_noise"] = result_df["cluster_id"] == -1
    result_df["cluster_label"] = np.where(
        result_df["cluster_id"] >= 0,
        "Cluster " + result_df["cluster_id"].astype(str),
        "Noise / Isolated",
    )

    n_clusters = next_cluster_id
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
        time_window_hours=time_window_hours,
        n_time_windows=len(unique_buckets),
        notes=notes,
    )
