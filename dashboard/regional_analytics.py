"""Page 4 — Regional Analytics for GeoNexus AI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.globe_viz import apply_dark_chart_theme
from dashboard.styles import render_kpi_card
from src.analytics import (
    summarize_by_region,
    summarize_by_satellite,
    summarize_daily_trends,
    summarize_hourly_trends,
)


def render_regional_analytics_page(analyzed_df: pd.DataFrame) -> None:
    """Render regional comparisons, FRP distributions, daily trends, and satellite comparisons."""
    st.subheader("Regional & Temporal Analytics")

    if analyzed_df is None or analyzed_df.empty:
        st.warning("No observations loaded. Load a dataset from the sidebar or Data Center.")
        return

    # Use country_id if present and populated, otherwise macro-region
    has_country = "country_id" in analyzed_df.columns and analyzed_df["country_id"].notna().any()
    geo_col = "region"
    if has_country:
        geo_mode = st.radio(
            "Geographic Grouping",
            options=["Approximate Macro-Region", "Country Code (country_id)"],
            horizontal=True,
            key="reg_geo_grouping",
        )
        if geo_mode == "Country Code (country_id)":
            geo_col = "country_id"

    region_summary = (
        summarize_by_region(analyzed_df)
        if geo_col == "region"
        else summarize_by_region(analyzed_df.assign(region=analyzed_df["country_id"].fillna("Unknown")))
        .rename(columns={"region": "country_id"})
    )
    sat_summary = summarize_by_satellite(analyzed_df)
    daily_summary = summarize_daily_trends(analyzed_df)
    hourly_summary = summarize_hourly_trends(analyzed_df)

    # Top Regional Highlights
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        top_group = str(region_summary.iloc[0][geo_col]) if not region_summary.empty else "N/A"
        top_count = int(region_summary.iloc[0]["observations"]) if not region_summary.empty else 0
        render_kpi_card("Most Active Area", top_group, f"{top_count:,} observations", "#38bdf8")
    with c2:
        max_frp_row = region_summary.sort_values("total_frp", ascending=False).iloc[0] if not region_summary.empty else None
        render_kpi_card(
            "Highest Cumulative FRP",
            str(max_frp_row[geo_col]) if max_frp_row is not None else "N/A",
            f"{float(max_frp_row['total_frp']):,.1f} MW" if max_frp_row is not None else "",
            "#fb923c",
        )
    with c3:
        day_pct = (
            float((analyzed_df["daynight"] == "D").mean() * 100.0)
            if "daynight" in analyzed_df.columns
            else 0.0
        )
        render_kpi_card("Daytime Detections", f"{day_pct:.1f}%", f"{100.0 - day_pct:.1f}% night / other", "#22d3ee")
    with c4:
        render_kpi_card(
            "Observation Days",
            f"{len(daily_summary):,}",
            f"{len(sat_summary):,} satellite/instrument pair(s)",
            "#c084fc",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # 1. Region Comparisons & FRP Distributions
    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        top_reg = region_summary.head(15)
        geo_label = "Approximate Macro-Region" if geo_col == "region" else "Country Code"
        fig_obs = px.bar(
            top_reg,
            x=geo_col,
            y="observations",
            color="mean_frp",
            color_continuous_scale=["#38bdf8", "#fb923c", "#ef4444"],
            title=f"Observation Frequency by {geo_label}",
            labels={"observations": "Observations", geo_col: "", "mean_frp": "Mean FRP (MW)"},
        )
        apply_dark_chart_theme(fig_obs, height=370)
        st.plotly_chart(fig_obs, use_container_width=True)

    with col_b:
        top_names = top_reg[geo_col].tolist()
        dist_df = analyzed_df[analyzed_df[geo_col].isin(top_names)].copy()
        fig_box = px.box(
            dist_df,
            x=geo_col,
            y="frp",
            color=geo_col,
            log_y=bool((dist_df["frp"] > 0).all() and dist_df["frp"].max() > 100),
            title="Fire Radiative Power (FRP) Distribution",
            labels={"frp": "FRP (MW)", geo_col: ""},
        )
        apply_dark_chart_theme(fig_box, height=370)
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    # 2. Daily / Hourly Trends & Satellite Source Comparisons
    col_c, col_d = st.columns(2, gap="medium")
    with col_c:
        if len(daily_summary) > 1:
            fig_daily = px.line(
                daily_summary,
                x="acq_date",
                y="observations",
                markers=True,
                title="Daily Thermal Observation Trend",
                labels={"acq_date": "Acquisition Date", "observations": "Observations"},
            )
            fig_daily.update_traces(line_color="#22d3ee", marker_color="#38bdf8")
            apply_dark_chart_theme(fig_daily, height=350)
            st.plotly_chart(fig_daily, use_container_width=True)
        elif not hourly_summary.empty:
            date_lbl = str(daily_summary.iloc[0]["acq_date"]) if not daily_summary.empty else "UTC"
            fig_hourly = px.line(
                hourly_summary,
                x="acq_hour_utc",
                y="observations",
                markers=True,
                title=f"Hourly UTC Observation Trend ({date_lbl})",
                labels={"acq_hour_utc": "Acquisition Hour (UTC)", "observations": "Observations"},
            )
            fig_hourly.update_traces(line_color="#22d3ee", marker_color="#38bdf8")
            apply_dark_chart_theme(fig_hourly, height=350)
            st.plotly_chart(fig_hourly, use_container_width=True)

    with col_d:
        if not sat_summary.empty:
            fig_sat = px.bar(
                sat_summary,
                x="satellite_source",
                y="observations",
                color="mean_frp",
                color_continuous_scale=["#38bdf8", "#a855f7"],
                title="Satellite Source Comparison",
                labels={
                    "satellite_source": "Satellite Source",
                    "observations": "Observations",
                    "mean_frp": "Mean FRP (MW)",
                },
            )
            apply_dark_chart_theme(fig_sat, height=350)
            st.plotly_chart(fig_sat, use_container_width=True)

    if not sat_summary.empty:
        st.markdown("#### Satellite Source & Instrument Comparison (MODIS vs. VIIRS)")
        st.caption(
            "MODIS (~1 km pixels, numeric confidence 0–100) and VIIRS (~375 m pixels, categorical l/n/h confidence) "
            "exhibit different mean FRP scales due to sensor pixel footprint differences."
        )
        st.dataframe(sat_summary, use_container_width=True, hide_index=True)

    # 3. Interactive Flat Regional Density Map + Full Table
    st.markdown("#### Global Spatial Distribution Map")
    map_df = analyzed_df.sample(n=min(len(analyzed_df), 4000), random_state=42)
    fig_map = px.scatter_geo(
        map_df,
        lat="latitude",
        lon="longitude",
        color="display_category" if "display_category" in map_df.columns else "region",
        color_discrete_map={
            "Thermal Observation": "#fb923c",
            "High-Intensity Thermal": "#ef4444",
            "Model-Flagged Anomaly": "#a855f7",
        },
        hover_data=["region", "brightness", "frp", "acq_date", "satellite"],
        projection="natural earth",
        title="2D Equirectangular / Natural Earth Detection Distribution",
    )
    fig_map.update_geos(
        showland=True,
        landcolor="#111a2e",
        showocean=True,
        oceancolor="#060b18",
        showcountries=True,
        countrycolor="#243554",
        bgcolor="#080e1d",
    )
    apply_dark_chart_theme(fig_map, height=430)
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown("#### Approximate Macro-Region Summary Table")
    st.caption("Macro-regions are approximate coordinate-derived geographic zones, not political country boundaries.")
    st.dataframe(region_summary, use_container_width=True, hide_index=True)
