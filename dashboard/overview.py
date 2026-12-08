"""Page 1 — Global Overview for GeoNexus AI."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from dashboard.globe_viz import apply_dark_chart_theme, create_3d_earth_figure
from dashboard.styles import render_kpi_card
from src.analytics import GlobalKPIs, summarize_by_region
from src.data_loader import DatasetMetadata
from src.hotspot_clustering import ClusteringResult


def render_overview_page(
    analyzed_df,
    clustering_result: ClusteringResult,
    kpis: GlobalKPIs,
    metadata: DatasetMetadata,
) -> None:
    """Render Global KPIs, centerpiece 3D Earth globe, regional summary, and source card."""
    st.subheader("Global Earth Observation Overview")

    # 1. KPI Row (strictly derived from loaded dataset)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        render_kpi_card(
            "Satellite Observations",
            f"{kpis.total_observations:,}",
            f"{kpis.unique_satellites} satellite(s) · {kpis.unique_regions} region(s)",
            accent_color="#38bdf8",
        )
    with col2:
        render_kpi_card(
            "Spatial Clusters (DBSCAN)",
            f"{kpis.spatial_cluster_count:,}",
            f"{kpis.noise_observation_count:,} isolated noise detections",
            accent_color="#22d3ee",
        )
    with col3:
        render_kpi_card(
            "Flagged Anomalies",
            f"{kpis.anomaly_count:,}",
            f"{kpis.anomaly_rate_pct:.2f}% statistical outlier rate",
            accent_color="#c084fc",
        )
    with col4:
        render_kpi_card(
            "Total Observed FRP",
            f"{kpis.total_frp:,.1f} MW",
            f"Mean {kpis.mean_frp:.1f} MW · Max {kpis.max_frp:,.1f} MW",
            accent_color="#fb923c",
        )
    with col5:
        date_span = (
            kpis.date_min if kpis.date_min == kpis.date_max else f"{kpis.date_min} to {kpis.date_max}"
        )
        time_span = f"{kpis.time_min[:2]}:{kpis.time_min[2:]}–{kpis.time_max[:2]}:{kpis.time_max[2:]} UTC"
        render_kpi_card(
            "Observation Date Range",
            date_span,
            f"{time_span} · Mean BT {kpis.mean_brightness:.1f} K",
            accent_color="#94a3b8",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    if analyzed_df is None or analyzed_df.empty:
        st.warning("No valid observations are currently loaded. Load a dataset in the sidebar or Data Center.")
        return

    # 2. 3D Earth Globe Centerpiece + Regional Breakdown
    globe_col, side_col = st.columns([1.65, 1.0], gap="medium")

    with globe_col:
        st.markdown("#### Interactive 3D Earth — Thermal Detections (Display Categories)")
        show_overlay = st.checkbox(
            "Overlay Top DBSCAN Cluster Centroids (Blue Rings)",
            value=True,
            key="overview_cluster_overlay",
        )
        globe_fig = create_3d_earth_figure(
            analyzed_df,
            cluster_summary=clustering_result.cluster_summary,
            show_clusters_overlay=show_overlay,
            focus_region="Global",
            height=540,
        )
        st.plotly_chart(globe_fig, use_container_width=True)

    with side_col:
        st.markdown("#### Approximate Macro-Region Summary")
        region_df = summarize_by_region(analyzed_df)
        if not region_df.empty:
            fig_reg = px.bar(
                region_df.sort_values("observations", ascending=True),
                x="observations",
                y="region",
                orientation="h",
                color="total_frp",
                color_continuous_scale=["#38bdf8", "#fb923c", "#ef4444"],
                labels={"observations": "Observations", "region": "", "total_frp": "Total FRP (MW)"},
                title="Detections & Total FRP by Approximate Macro-Region",
            )
            apply_dark_chart_theme(fig_reg, height=300)
            st.plotly_chart(fig_reg, use_container_width=True)
            st.dataframe(
                region_df[["region", "observations", "clusters", "anomalies", "total_frp"]],
                use_container_width=True,
                hide_index=True,
                height=230,
            )
        else:
            st.info("Regional breakdown unavailable for current dataset.")

    # 3. Data-Source & Scientific Transparency Card
    with st.expander("Dataset Source & Scientific Limitations", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            source_breakdown = ""
            if "satellite_source" in analyzed_df.columns:
                counts = analyzed_df["satellite_source"].value_counts()
                source_breakdown = "\n                - **Satellite Sources:** " + ", ".join(
                    f"`{src}` ({cnt:,})" for src, cnt in counts.items()
                )
            st.markdown(
                f"""
                **Source Information**
                - **Dataset:** `{metadata.source_name}`
                - **Ingestion Type:** `{metadata.source_type}`
                - **Real NASA Telemetry:** `{'Yes' if metadata.is_real_nasa_data else 'No (Sample / Uploaded)'}`
                - **Loaded (UTC):** `{metadata.retrieved_at_utc}`
                - **Raw Records:** `{metadata.raw_row_count:,}`{source_breakdown}
                """
            )
        with c2:
            st.markdown(
                """
                **Scientific Interpretation & Sensor Notes**
                - **Thermal Observations ≠ Confirmed Fires:** Detections measure elevated infrared radiance and can include agricultural burns, industrial flares, or volcanic activity.
                - **Spatial Clusters ≠ Single Fires:** Time-aware DBSCAN groups nearby detections in space and UTC time; large clusters reflect dense regional activity, not single fires.
                - **Model Anomalies ≠ Fire Severity:** Sensor-aware Isolation Forest flags statistical outliers within VIIRS and MODIS separately without ground-truth accuracy claims.
                - **MODIS (~1 km) vs. VIIRS (~375 m):** Different pixel footprints, FRP scales, and confidence encodings (`0–100` vs. `l`/`n`/`h`).
                - **Macro-Regions:** Geographic regions are approximate bounding-box macro-regions derived from coordinates.
                """
            )
