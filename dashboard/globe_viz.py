"""Interactive 3D Earth globe and dark-theme Plotly chart builders."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Region rotation centers (lon, lat) for orthographic globe focus
REGION_ROTATION_PRESETS: Dict[str, Tuple[float, float]] = {
    "Global": (15.0, 18.0),
    "North America": (-100.0, 40.0),
    "South America": (-60.0, -15.0),
    "Europe": (15.0, 50.0),
    "Africa": (20.0, 5.0),
    "Asia": (95.0, 32.0),
    "Oceania": (135.0, -25.0),
    "Middle East & North Africa": (38.0, 24.0),
}

# Display-category color encoding (display categories only, not verified classifications)
CATEGORY_COLORS: Dict[str, str] = {
    "Thermal Observation": "#fb923c",      # Orange
    "High-Intensity Thermal": "#ef4444",   # Red
    "Model-Flagged Anomaly": "#a855f7",    # Purple
}

CATEGORY_ORDER: Tuple[str, ...] = (
    "Thermal Observation",
    "High-Intensity Thermal",
    "Model-Flagged Anomaly",
)


def _build_hover_text(df: pd.DataFrame) -> pd.Series:
    """Build rich scientific hover tooltips for individual satellite observations."""
    lat_s = df["latitude"].map(lambda v: f"{v:.3f}°")
    lon_s = df["longitude"].map(lambda v: f"{v:.3f}°")
    bt_s = df["brightness"].map(lambda v: f"{v:.1f} K" if pd.notna(v) else "N/A")
    frp_s = df["frp"].map(lambda v: f"{v:.1f} MW" if pd.notna(v) else "N/A")
    conf_s = df["confidence"].astype(str) if "confidence" in df.columns else "N/A"
    sat_s = df["satellite"].astype(str) if "satellite" in df.columns else "N/A"
    inst_s = df["instrument"].astype(str) if "instrument" in df.columns else "N/A"
    src_s = df["satellite_source"].astype(str) if "satellite_source" in df.columns else (inst_s + " " + sat_s)
    date_s = df["acq_date"].astype(str) if "acq_date" in df.columns else "N/A"
    time_s = df["acq_time"].astype(str) if "acq_time" in df.columns else "N/A"
    reg_s = df["region"].astype(str) if "region" in df.columns else "Unknown"
    clust_s = df["cluster_label"].astype(str) if "cluster_label" in df.columns else "Unclustered"
    cat_s = df["display_category"].astype(str) if "display_category" in df.columns else "Thermal Observation"
    anom_s = (
        df["anomaly_score"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "N/A")
        if "anomaly_score" in df.columns
        else "N/A"
    )

    return (
        "<b>" + cat_s + "</b><br>"
        + "Source: " + src_s + "<br>"
        + "Coords: " + lat_s + ", " + lon_s + "<br>"
        + "Region: " + reg_s + "<br>"
        + "Brightness: " + bt_s + " | FRP: " + frp_s + "<br>"
        + "Satellite: " + sat_s + " (" + inst_s + ")<br>"
        + "Confidence: " + conf_s + "<br>"
        + "Acquired: " + date_s + " " + time_s + " UTC<br>"
        + "Spatial Cluster: " + clust_s + "<br>"
        + "Anomaly Score: " + anom_s
    )


def create_3d_earth_figure(
    df: pd.DataFrame,
    cluster_summary: Optional[pd.DataFrame] = None,
    show_clusters_overlay: bool = True,
    focus_region: str = "Global",
    height: int = 620,
    max_points: int = 8000,
) -> go.Figure:
    """
    Build an interactive 3D spherical Earth globe using Plotly Orthographic projection.

    Color encoding (display categories only):
      - Orange: Thermal Observation
      - Red: High-Intensity Thermal
      - Purple: Model-Flagged Anomaly
      - Blue: Spatial Cluster Centroid Overlay
    """
    fig = go.Figure()

    rot_lon, rot_lat = REGION_ROTATION_PRESETS.get(focus_region, (15.0, 18.0))

    if df is not None and not df.empty:
        plot_df = df.copy()
        # Preserve all model-flagged anomalies and highest-FRP observations if downsampling for smooth FPS
        if len(plot_df) > max_points:
            anom_rows = plot_df[plot_df.get("is_anomaly", False) == True]  # noqa: E712
            remaining_quota = max(100, max_points - len(anom_rows))
            non_anom = plot_df[plot_df.get("is_anomaly", False) != True]  # noqa: E712
            if len(non_anom) > remaining_quota:
                non_anom = non_anom.sample(n=remaining_quota, random_state=42)
            plot_df = pd.concat([anom_rows, non_anom], ignore_index=True)

        plot_df["hover_text"] = _build_hover_text(plot_df)

        # Marker sizing scaled gently by log1p(FRP)
        frp_vals = pd.to_numeric(plot_df.get("frp", 10.0), errors="coerce").fillna(10.0).clip(lower=0.0)
        marker_sizes = np.clip(5.0 + 2.4 * np.log1p(frp_vals), 5.0, 18.0)
        plot_df["_marker_size"] = marker_sizes

        categories = (
            plot_df["display_category"]
            if "display_category" in plot_df.columns
            else pd.Series("Thermal Observation", index=plot_df.index)
        )

        for cat in CATEGORY_ORDER:
            sub = plot_df.loc[categories == cat]
            if sub.empty:
                continue
            is_anom = cat == "Model-Flagged Anomaly"
            fig.add_trace(
                go.Scattergeo(
                    lon=sub["longitude"],
                    lat=sub["latitude"],
                    text=sub["hover_text"],
                    hoverinfo="text",
                    name=f"{cat} ({len(sub):,})",
                    mode="markers",
                    marker=dict(
                        size=sub["_marker_size"] + (2.0 if is_anom else 0.0),
                        color=CATEGORY_COLORS[cat],
                        opacity=0.92 if is_anom else 0.78,
                        symbol="diamond" if is_anom else "circle",
                        line=dict(width=0.8 if is_anom else 0.3, color="#f8fafc" if is_anom else "#050814"),
                    ),
                )
            )

    if show_clusters_overlay and cluster_summary is not None and not cluster_summary.empty:
        cluster_hover = [
            (
                f"<b>Spatial Cluster {int(row.cluster_id)}</b><br>"
                f"Region: {row.dominant_region}<br>"
                f"Observations: {int(row.observation_count)}<br>"
                f"Total FRP: {row.total_frp:,.1f} MW<br>"
                f"Flagged Anomalies: {int(row.anomaly_count)}"
            )
            for row in cluster_summary.itertuples()
        ]
        sizes = np.clip(11.0 + np.log1p(cluster_summary["observation_count"]) * 3.2, 12.0, 28.0)
        fig.add_trace(
            go.Scattergeo(
                lon=cluster_summary["center_lon"],
                lat=cluster_summary["center_lat"],
                text=cluster_hover,
                hoverinfo="text",
                name=f"DBSCAN Cluster Centroids ({len(cluster_summary)})",
                mode="markers",
                marker=dict(
                    size=sizes,
                    color="rgba(56, 189, 248, 0.24)",  # Electric blue translucent ring
                    symbol="circle",
                    line=dict(width=1.8, color="#38bdf8"),
                ),
            )
        )

    fig.update_geos(
        projection_type="orthographic",
        projection_rotation=dict(lon=rot_lon, lat=rot_lat, roll=0),
        showland=True,
        landcolor="#111a2e",
        showocean=True,
        oceancolor="#060b18",
        showlakes=True,
        lakecolor="#081226",
        showcountries=True,
        countrycolor="#243554",
        countrywidth=0.6,
        showcoastlines=True,
        coastlinecolor="#33527d",
        coastlinewidth=0.8,
        showframe=True,
        framecolor="rgba(56, 189, 248, 0.35)",
        framewidth=1.2,
        bgcolor="#040711",
        lataxis=dict(showgrid=True, gridcolor="rgba(56, 189, 248, 0.11)", dtick=30),
        lonaxis=dict(showgrid=True, gridcolor="rgba(56, 189, 248, 0.11)", dtick=30),
    )

    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=28, b=0),
        paper_bgcolor="#040711",
        plot_bgcolor="#040711",
        font=dict(color="#e2e8f0", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.04,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(9, 15, 32, 0.85)",
            bordercolor="rgba(56, 189, 248, 0.25)",
            borderwidth=1,
            font=dict(size=11, color="#e2e8f0"),
        ),
        title=dict(
            text="Interactive 3D Earth — Satellite Thermal Detections (Display Categories Only)",
            x=0.5,
            font=dict(size=14, color="#cbd5e1"),
        ),
    )
    return fig


def apply_dark_chart_theme(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply consistent mission-control dark theme styling to standard Plotly figures."""
    fig.update_layout(
        height=height,
        paper_bgcolor="#0b1224",
        plot_bgcolor="#080e1d",
        font=dict(color="#cbd5e1", size=12),
        margin=dict(l=35, r=20, t=42, b=35),
        xaxis=dict(gridcolor="rgba(56, 189, 248, 0.10)", zerolinecolor="rgba(56, 189, 248, 0.18)"),
        yaxis=dict(gridcolor="rgba(56, 189, 248, 0.10)", zerolinecolor="rgba(56, 189, 248, 0.18)"),
        legend=dict(bgcolor="rgba(11, 18, 36, 0.8)", bordercolor="rgba(56, 189, 248, 0.2)", borderwidth=1),
    )
    return fig
