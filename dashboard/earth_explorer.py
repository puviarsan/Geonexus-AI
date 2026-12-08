"""Page 2 — Interactive 3D Earth Explorer for GeoNexus AI."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from dashboard.globe_viz import (
    CATEGORY_ORDER,
    REGION_ROTATION_PRESETS,
    create_3d_earth_figure,
)
from dashboard.styles import render_kpi_card
from src.hotspot_clustering import ClusteringResult, run_spatial_clustering


def render_earth_explorer_page(
    analyzed_df: pd.DataFrame,
    clustering_result: ClusteringResult,
    eps_km: float,
    min_samples: int,
    time_window_hours: Optional[float] = 1.0,
) -> None:
    """Render interactive 3D Earth with satellite, date, region, and category filters."""
    st.subheader("3D Earth Explorer")
    st.caption(
        "Drag the globe to rotate in 3D, scroll to zoom, and hover over markers for satellite telemetry."
    )

    if analyzed_df is None or analyzed_df.empty:
        st.warning("No observations loaded. Please select a dataset from the sidebar or upload a CSV.")
        return

    # Filter Controls
    f_col1, f_col2, f_col3, f_col4 = st.columns([1.2, 1.2, 1.2, 1.2])

    with f_col1:
        focus_region = st.selectbox(
            "Globe Focus Region",
            options=list(REGION_ROTATION_PRESETS.keys()),
            index=0,
            key="explorer_focus_region",
        )
        filter_to_region = st.checkbox(
            "Filter observations to focus region",
            value=False,
            key="explorer_filter_region_only",
        )

    with f_col2:
        sat_sources = (
            sorted(analyzed_df["satellite_source"].dropna().astype(str).unique().tolist())
            if "satellite_source" in analyzed_df.columns
            else []
        )
        selected_sources = (
            st.multiselect(
                "Satellite Sources",
                options=sat_sources,
                default=sat_sources,
                key="explorer_sat_sources",
            )
            if sat_sources
            else []
        )
        satellites = sorted(analyzed_df["satellite"].dropna().astype(str).unique().tolist())
        selected_sats = st.multiselect(
            "Satellites",
            options=satellites,
            default=satellites,
            key="explorer_satellites",
        )
        daynight_opts = sorted(analyzed_df["daynight"].dropna().astype(str).unique().tolist())
        selected_dn = st.multiselect(
            "Day / Night Pass",
            options=daynight_opts,
            default=daynight_opts,
            key="explorer_daynight",
        )

    with f_col3:
        dates = sorted(analyzed_df["acq_date"].dropna().astype(str).unique().tolist())
        if len(dates) > 1:
            start_date, end_date = st.select_slider(
                "Acquisition Date Range",
                options=dates,
                value=(dates[0], dates[-1]),
                key="explorer_date_range",
            )
        elif len(dates) == 1:
            start_date = end_date = dates[0]
            st.text_input("Acquisition Date", value=dates[0], disabled=True, key="explorer_single_date")
        else:
            start_date = end_date = None

        min_frp_val = float(analyzed_df["frp"].min()) if analyzed_df["frp"].notna().any() else 0.0
        max_frp_val = float(analyzed_df["frp"].max()) if analyzed_df["frp"].notna().any() else 100.0
        frp_floor = st.number_input(
            "Minimum FRP (MW)",
            min_value=0.0,
            max_value=max(max_frp_val, 1.0),
            value=min_frp_val if min_frp_val >= 0 else 0.0,
            step=5.0,
            key="explorer_min_frp",
        )

    with f_col4:
        selected_cats = st.multiselect(
            "Display Categories",
            options=list(CATEGORY_ORDER),
            default=list(CATEGORY_ORDER),
            key="explorer_categories",
        )
        show_cluster_overlay = st.checkbox(
            "Show Spatial Cluster Centroids",
            value=True,
            key="explorer_cluster_overlay",
        )

    # Apply filters safely
    filtered = analyzed_df.copy()
    if sat_sources:
        if selected_sources:
            filtered = filtered[filtered["satellite_source"].astype(str).isin(selected_sources)]
        else:
            filtered = filtered.iloc[0:0]

    if selected_sats:
        filtered = filtered[filtered["satellite"].astype(str).isin(selected_sats)]
    else:
        filtered = filtered.iloc[0:0]

    if selected_dn:
        filtered = filtered[filtered["daynight"].astype(str).isin(selected_dn)]
    else:
        filtered = filtered.iloc[0:0]

    if start_date and end_date and not filtered.empty:
        filtered = filtered[(filtered["acq_date"] >= start_date) & (filtered["acq_date"] <= end_date)]

    if not filtered.empty:
        filtered = filtered[filtered["frp"].fillna(0.0) >= frp_floor]

    if filter_to_region and focus_region != "Global" and not filtered.empty:
        filtered = filtered[filtered["region"] == focus_region]

    if selected_cats and not filtered.empty:
        filtered = filtered[filtered["display_category"].isin(selected_cats)]
    elif not selected_cats:
        filtered = filtered.iloc[0:0]

    # Filtered metrics strip
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Filtered Observations", f"{len(filtered):,}", f"of {len(analyzed_df):,} total")
    with m2:
        filt_anom = int(filtered["is_anomaly"].sum()) if "is_anomaly" in filtered.columns and not filtered.empty else 0
        render_kpi_card("Anomalies in View", f"{filt_anom:,}", "Isolation Forest flagged", "#c084fc")
    with m3:
        filt_frp = float(filtered["frp"].sum()) if not filtered.empty else 0.0
        render_kpi_card("Filtered Total FRP", f"{filt_frp:,.1f} MW", "Radiative power sum", "#fb923c")
    with m4:
        filt_clusters = (
            int(filtered.loc[filtered["cluster_id"] >= 0, "cluster_id"].nunique())
            if "cluster_id" in filtered.columns and not filtered.empty
            else 0
        )
        render_kpi_card("Active Clusters", f"{filt_clusters:,}", f"DBSCAN ({eps_km:.0f} km, min {min_samples})", "#22d3ee")

    # Reuse precomputed cluster centroids when unfiltered for instant rendering
    if show_cluster_overlay and not filtered.empty:
        if len(filtered) == len(analyzed_df):
            cluster_summary_view = clustering_result.cluster_summary
        else:
            filtered_clusters = run_spatial_clustering(
                filtered,
                eps_km=eps_km,
                min_samples=min_samples,
                time_window_hours=time_window_hours,
            )
            if "is_anomaly" in filtered.columns and not filtered_clusters.cluster_summary.empty:
                anom_map = filtered.groupby("cluster_id")["is_anomaly"].sum().to_dict()
                filtered_clusters.cluster_summary["anomaly_count"] = (
                    filtered_clusters.cluster_summary["cluster_id"].map(anom_map).fillna(0).astype(int)
                )
            cluster_summary_view = filtered_clusters.cluster_summary
    else:
        cluster_summary_view = clustering_result.cluster_summary.iloc[0:0]

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    if filtered.empty:
        st.info("No observations match the selected filter criteria. Adjust filters to display markers.")

    globe_fig = create_3d_earth_figure(
        filtered,
        cluster_summary=cluster_summary_view,
        show_clusters_overlay=show_cluster_overlay,
        focus_region=focus_region,
        height=560,
    )
    st.plotly_chart(globe_fig, use_container_width=True)

    # Top observations inspector
    if not filtered.empty:
        with st.expander("Inspect Top Filtered Observations by FRP", expanded=False):
            cols_to_show = [
                c
                for c in (
                    "satellite_source",
                    "acq_date",
                    "acq_time",
                    "region",
                    "latitude",
                    "longitude",
                    "brightness",
                    "frp",
                    "confidence",
                    "satellite",
                    "instrument",
                    "cluster_label",
                    "display_category",
                    "anomaly_score",
                )
                if c in filtered.columns
            ]
            st.dataframe(
                filtered.sort_values(by="frp", ascending=False)[cols_to_show].head(100),
                use_container_width=True,
                hide_index=True,
            )
