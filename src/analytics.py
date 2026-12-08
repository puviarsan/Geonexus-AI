"""Analytical KPI and aggregation summaries for GeoNexus AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.anomaly_detector import AnomalyDetectionResult, run_anomaly_detection
from src.hotspot_clustering import ClusteringResult, run_spatial_clustering


@dataclass
class GlobalKPIs:
    """Dataset-derived global summary indicators."""

    total_observations: int
    spatial_cluster_count: int
    noise_observation_count: int
    anomaly_count: int
    anomaly_rate_pct: float
    total_frp: float
    mean_frp: float
    max_frp: float
    mean_brightness: float
    date_min: str
    date_max: str
    unique_satellites: int
    unique_regions: int
    time_min: str = "0000"
    time_max: str = "2359"
    unique_satellite_sources: int = 0


def assign_display_category(
    df: pd.DataFrame,
    high_intensity_frp_quantile: float = 0.85,
) -> pd.DataFrame:
    """
    Assign display-only visual categories for 3D Earth rendering.

    Categories:
      - 'Model-Flagged Anomaly' (Purple)
      - 'High-Intensity Thermal' (Red)
      - 'Thermal Observation' (Orange)

    These are visual display categories, not confirmed wildfire classifications.
    """
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    out = df.copy()
    is_anom = out["is_anomaly"].fillna(False) if "is_anomaly" in out.columns else pd.Series(False, index=out.index)

    if "frp" in out.columns and out["frp"].notna().any():
        frp_threshold = float(out["frp"].quantile(high_intensity_frp_quantile))
        is_high = out["frp"].fillna(0.0) >= frp_threshold
    else:
        is_high = pd.Series(False, index=out.index)

    out["display_category"] = np.where(
        is_anom,
        "Model-Flagged Anomaly",
        np.where(is_high, "High-Intensity Thermal", "Thermal Observation"),
    )
    return out


def compute_global_kpis(df: pd.DataFrame) -> GlobalKPIs:
    """Compute all global dashboard KPIs directly from the active DataFrame."""
    if df is None or df.empty:
        return GlobalKPIs(
            total_observations=0,
            spatial_cluster_count=0,
            noise_observation_count=0,
            anomaly_count=0,
            anomaly_rate_pct=0.0,
            total_frp=0.0,
            mean_frp=0.0,
            max_frp=0.0,
            mean_brightness=0.0,
            date_min="N/A",
            date_max="N/A",
            unique_satellites=0,
            unique_regions=0,
        )

    total = int(len(df))

    if "cluster_id" in df.columns:
        cluster_count = int(df.loc[df["cluster_id"] >= 0, "cluster_id"].nunique())
        noise_count = int((df["cluster_id"] == -1).sum())
    else:
        cluster_count = 0
        noise_count = total

    anomaly_count = int(df["is_anomaly"].sum()) if "is_anomaly" in df.columns else 0
    anomaly_rate = round((anomaly_count / total) * 100.0, 2) if total > 0 else 0.0

    total_frp = float(df["frp"].sum()) if "frp" in df.columns and df["frp"].notna().any() else 0.0
    mean_frp = float(df["frp"].mean()) if "frp" in df.columns and df["frp"].notna().any() else 0.0
    max_frp = float(df["frp"].max()) if "frp" in df.columns and df["frp"].notna().any() else 0.0
    mean_brightness = (
        float(df["brightness"].mean())
        if "brightness" in df.columns and df["brightness"].notna().any()
        else 0.0
    )

    if "acq_date" in df.columns and df["acq_date"].notna().any():
        valid_dates = df["acq_date"].dropna().astype(str)
        date_min = str(valid_dates.min())
        date_max = str(valid_dates.max())
    else:
        date_min = "N/A"
        date_max = "N/A"

    unique_sats = int(df["satellite"].nunique()) if "satellite" in df.columns else 0
    unique_regions = int(df["region"].nunique()) if "region" in df.columns else 0
    unique_sources = int(df["satellite_source"].nunique()) if "satellite_source" in df.columns else unique_sats

    if "acq_time" in df.columns and df["acq_time"].notna().any():
        valid_times = df["acq_time"].dropna().astype(str).str.zfill(4)
        time_min = str(valid_times.min())
        time_max = str(valid_times.max())
    else:
        time_min = "0000"
        time_max = "2359"

    return GlobalKPIs(
        total_observations=total,
        spatial_cluster_count=cluster_count,
        noise_observation_count=noise_count,
        anomaly_count=anomaly_count,
        anomaly_rate_pct=anomaly_rate,
        total_frp=round(total_frp, 2),
        mean_frp=round(mean_frp, 2),
        max_frp=round(max_frp, 2),
        mean_brightness=round(mean_brightness, 2),
        date_min=date_min,
        date_max=date_max,
        unique_satellites=unique_sats,
        unique_regions=unique_regions,
        time_min=time_min,
        time_max=time_max,
        unique_satellite_sources=unique_sources,
    )


def summarize_by_region(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate observation counts, FRP, brightness, clusters, and anomalies by region."""
    if df is None or df.empty or "region" not in df.columns:
        return pd.DataFrame(
            columns=[
                "region",
                "observations",
                "total_frp",
                "mean_frp",
                "max_frp",
                "mean_brightness",
                "anomalies",
                "clusters",
            ]
        )

    rows = []
    for region, grp in df.groupby("region"):
        clusters = int(grp.loc[grp["cluster_id"] >= 0, "cluster_id"].nunique()) if "cluster_id" in grp.columns else 0
        anomalies = int(grp["is_anomaly"].sum()) if "is_anomaly" in grp.columns else 0
        rows.append(
            {
                "region": region,
                "observations": int(len(grp)),
                "total_frp": round(float(grp["frp"].sum()), 2) if "frp" in grp.columns else 0.0,
                "mean_frp": round(float(grp["frp"].mean()), 2) if "frp" in grp.columns else 0.0,
                "max_frp": round(float(grp["frp"].max()), 2) if "frp" in grp.columns else 0.0,
                "mean_brightness": round(float(grp["brightness"].mean()), 2) if "brightness" in grp.columns else 0.0,
                "anomalies": anomalies,
                "clusters": clusters,
            }
        )
    return pd.DataFrame(rows).sort_values(by="observations", ascending=False).reset_index(drop=True)


def summarize_by_satellite(df: pd.DataFrame) -> pd.DataFrame:
    """Compare observation counts and thermal distributions across satellite sources and instruments."""
    if df is None or df.empty or "satellite" not in df.columns:
        return pd.DataFrame(
            columns=[
                "satellite_source",
                "satellite",
                "instrument",
                "observations",
                "share_pct",
                "total_frp",
                "mean_frp",
                "max_frp",
                "mean_brightness",
                "anomalies",
                "anomaly_rate_pct",
            ]
        )

    total_obs = max(len(df), 1)
    has_source = "satellite_source" in df.columns
    has_inst = "instrument" in df.columns

    if has_source and has_inst:
        group_cols = ["satellite_source", "satellite", "instrument"]
    elif has_inst:
        group_cols = ["satellite", "instrument"]
    else:
        group_cols = ["satellite"]

    rows = []
    for keys, grp in df.groupby(group_cols):
        if has_source and has_inst:
            sat_source, sat, inst = keys
        elif has_inst:
            sat, inst = keys
            sat_source = f"{inst} {sat}"
        else:
            sat = keys if not isinstance(keys, tuple) else keys[0]
            inst = "Unknown"
            sat_source = str(sat)

        anomalies = int(grp["is_anomaly"].sum()) if "is_anomaly" in grp.columns else 0
        obs_count = int(len(grp))
        rows.append(
            {
                "satellite_source": sat_source,
                "satellite": sat,
                "instrument": inst,
                "observations": obs_count,
                "share_pct": round((obs_count / total_obs) * 100.0, 2),
                "total_frp": round(float(grp["frp"].sum()), 2) if "frp" in grp.columns else 0.0,
                "mean_frp": round(float(grp["frp"].mean()), 2) if "frp" in grp.columns else 0.0,
                "max_frp": round(float(grp["frp"].max()), 2) if "frp" in grp.columns else 0.0,
                "mean_brightness": round(float(grp["brightness"].mean()), 2) if "brightness" in grp.columns else 0.0,
                "anomalies": anomalies,
                "anomaly_rate_pct": round((anomalies / max(obs_count, 1)) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows).sort_values(by="observations", ascending=False).reset_index(drop=True)


def summarize_hourly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate observation frequency and FRP by UTC acquisition hour (00-23)."""
    if df is None or df.empty or "acq_time" not in df.columns:
        return pd.DataFrame(columns=["acq_hour_utc", "observations", "total_frp", "anomalies"])

    temp = df.copy()
    temp["acq_hour_utc"] = temp["acq_time"].astype(str).str.zfill(4).str[:2] + ":00"
    rows = []
    for hour_str, grp in temp.groupby("acq_hour_utc"):
        anomalies = int(grp["is_anomaly"].sum()) if "is_anomaly" in grp.columns else 0
        rows.append(
            {
                "acq_hour_utc": hour_str,
                "observations": int(len(grp)),
                "total_frp": round(float(grp["frp"].sum()), 2) if "frp" in grp.columns else 0.0,
                "anomalies": anomalies,
            }
        )
    return pd.DataFrame(rows).sort_values(by="acq_hour_utc", ascending=True).reset_index(drop=True)


def summarize_daily_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily observation frequency, FRP, and anomaly counts."""
    if df is None or df.empty or "acq_date" not in df.columns:
        return pd.DataFrame(
            columns=["acq_date", "observations", "total_frp", "mean_frp", "mean_brightness", "anomalies"]
        )

    rows = []
    for acq_date, grp in df.groupby("acq_date"):
        obs_count = int(len(grp))
        anomalies = int(grp["is_anomaly"].sum()) if "is_anomaly" in grp.columns else 0
        rows.append(
            {
                "acq_date": str(acq_date),
                "observations": obs_count,
                "total_frp": round(float(grp["frp"].sum()), 2) if "frp" in grp.columns else 0.0,
                "mean_frp": round(float(grp["frp"].mean()), 2) if "frp" in grp.columns else 0.0,
                "mean_brightness": round(float(grp["brightness"].mean()), 2) if "brightness" in grp.columns else 0.0,
                "anomalies": anomalies,
                "anomaly_rate_pct": round((anomalies / max(obs_count, 1)) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows).sort_values(by="acq_date", ascending=True).reset_index(drop=True)


def run_full_analysis_pipeline(
    cleaned_df: pd.DataFrame,
    eps_km: float = 10.0,
    min_samples: int = 3,
    contamination: float = 0.05,
    anomaly_features: Optional[Sequence[str]] = None,
    time_window_hours: Optional[float] = 1.0,
) -> Tuple[pd.DataFrame, ClusteringResult, AnomalyDetectionResult, GlobalKPIs]:
    """
    Execute time-aware spatial hotspot clustering, sensor-aware Isolation Forest
    anomaly detection, display category assignment, and global KPI computation.
    """
    clustering_result = run_spatial_clustering(
        cleaned_df,
        eps_km=eps_km,
        min_samples=min_samples,
        time_window_hours=time_window_hours,
    )
    # Pass cleaned_df (without cluster_id) to anomaly detection to prevent any feature leakage,
    # then merge anomaly columns onto the clustered DataFrame.
    anomaly_result = run_anomaly_detection(
        cleaned_df,
        feature_columns=anomaly_features,
        contamination=contamination,
    )

    analyzed_df = clustering_result.clustered_df.copy()
    if not anomaly_result.scored_df.empty:
        for col in (
            "anomaly_label",
            "is_anomaly",
            "anomaly_score",
            "decision_function_score",
            "top_contributing_feature",
            "anomaly_explanation",
            "anomaly_model_group",
        ):
            if col in anomaly_result.scored_df.columns:
                analyzed_df[col] = anomaly_result.scored_df[col].values

    analyzed_df = assign_display_category(analyzed_df)

    # Recompute cluster summary now that is_anomaly is attached so anomaly_count per cluster is accurate
    from src.hotspot_clustering import _summarize_clusters

    clustering_result.clustered_df = analyzed_df
    if not analyzed_df.empty:
        clustering_result.cluster_summary = _summarize_clusters(analyzed_df)

    kpis = compute_global_kpis(analyzed_df)
    return analyzed_df, clustering_result, anomaly_result, kpis
