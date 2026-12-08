"""GeoNexus AI — Main Streamlit Application Entry Point."""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd
import streamlit as st

from dashboard.ai_intelligence import render_ai_intelligence_page
from dashboard.data_center import render_data_center_page
from dashboard.earth_explorer import render_earth_explorer_page
from dashboard.overview import render_overview_page
from dashboard.regional_analytics import render_regional_analytics_page
from dashboard.styles import inject_custom_css, render_provenance_bar
from src.analytics import run_full_analysis_pipeline
from src.data_cleaner import prepare_observation_pipeline
from src.data_loader import (
    DataIngestionError,
    DatasetMetadata,
    load_from_firms_api,
    load_from_public_firms_feed,
    load_local_firms_datasets,
    load_sample_dataset,
)
from utils.config import FIRMS_API_SOURCES, FIRMS_PUBLIC_FEEDS, get_firms_map_key

st.set_page_config(
    page_title="GeoNexus AI | Earth Thermal Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_load_local_firms() -> Tuple[pd.DataFrame, DatasetMetadata]:
    return load_local_firms_datasets()


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_load_sample() -> Tuple[pd.DataFrame, DatasetMetadata]:
    return load_sample_dataset()


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_load_public_feed(feed_key: str) -> Tuple[pd.DataFrame, DatasetMetadata]:
    return load_from_public_firms_feed(feed_key=feed_key, use_cache=True)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_load_firms_api(
    source: str, area_coords: str, day_range: int, map_key: str
) -> Tuple[pd.DataFrame, DatasetMetadata]:
    return load_from_firms_api(
        source=source,
        area_coords=area_coords,
        day_range=day_range,
        map_key=map_key,
        use_cache=True,
    )


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_run_pipeline(
    raw_df: pd.DataFrame,
    meta_dict: dict,
    eps_km: float,
    min_samples: int,
    contamination: float,
    time_window_hours: Optional[float],
):
    metadata = DatasetMetadata(**meta_dict)
    raw_out, cleaned_df, metadata_out, val_report, clean_report = prepare_observation_pipeline(
        raw_df=raw_df, metadata=metadata
    )
    analyzed_df, clustering_res, anomaly_res, kpis = run_full_analysis_pipeline(
        cleaned_df=cleaned_df,
        eps_km=eps_km,
        min_samples=min_samples,
        contamination=contamination,
        time_window_hours=time_window_hours,
    )
    return raw_out, cleaned_df, analyzed_df, metadata_out, val_report, clean_report, clustering_res, anomaly_res, kpis


def _render_header() -> None:
    st.markdown(
        """
        <div class="gn-hero">
            <p class="gn-hero-title">GEONEXUS AI — Satellite Earth Monitoring &amp; Anomaly Intelligence</p>
            <p class="gn-hero-sub">
                Interactive 3D Earth thermal hotspot analysis powered by NASA FIRMS telemetry,
                Haversine DBSCAN clustering, and explainable Isolation Forest anomaly detection.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _load_active_raw_data(source_mode: str) -> Tuple[pd.DataFrame, DatasetMetadata]:
    """Load raw observations according to sidebar selection."""
    if source_mode == "NASA FIRMS Local Raw Datasets (3 Files)":
        try:
            with st.spinner("Loading combined NASA FIRMS datasets from data/raw/..."):
                return _cached_load_local_firms()
        except DataIngestionError as exc:
            st.error(
                f"Unable to load required NASA FIRMS raw datasets from `data/raw/`: {exc}"
            )
            st.info(
                "Ensure `fire_nrt_J1V-C2_862426.csv`, `fire_nrt_J2V-C2_862427.csv`, and "
                "`fire_nrt_M-C61_862425.csv` exist inside `d:\\geonexus\\data\\raw\\`."
            )
            st.stop()

    if source_mode == "NASA FIRMS Public 24h Feed":
        feed_key = st.session_state.get("public_feed_key", "MODIS_24H")
        try:
            with st.spinner(f"Retrieving {FIRMS_PUBLIC_FEEDS[feed_key]['label']}..."):
                return _cached_load_public_feed(feed_key)
        except DataIngestionError as exc:
            st.error(f"NASA FIRMS public feed unavailable: {exc}")
            st.stop()

    if source_mode == "NASA FIRMS API (MAP_KEY)":
        env_key = get_firms_map_key()
        session_key = st.session_state.get("session_firms_key", "").strip()
        resolved_key = session_key or env_key
        api_source = st.session_state.get("api_source", "VIIRS_SNPP_NRT")
        api_area = st.session_state.get("api_area", "world")
        api_days = int(st.session_state.get("api_days", 1))
        if not resolved_key:
            st.error("No `FIRMS_MAP_KEY` found in environment variables or session input.")
            st.stop()
        try:
            with st.spinner(f"Querying NASA FIRMS API ({api_source})..."):
                return _cached_load_firms_api(api_source, api_area, api_days, resolved_key)
        except DataIngestionError as exc:
            st.error(f"FIRMS API error: {exc}")
            st.stop()

    if source_mode == "Uploaded CSV":
        custom_df: Optional[pd.DataFrame] = st.session_state.get("custom_raw_df")
        custom_meta: Optional[DatasetMetadata] = st.session_state.get("custom_metadata")
        if custom_df is not None and custom_meta is not None:
            return custom_df, custom_meta
        st.warning("No CSV uploaded yet. Upload a CSV on the Data Center page.")
        st.stop()

    return _cached_load_sample()


def main() -> None:
    _render_header()

    with st.sidebar:
        st.markdown("### Mission Control")
        page = st.radio(
            "Navigation",
            options=[
                "Global Overview",
                "3D Earth Explorer",
                "AI Intelligence",
                "Regional Analytics",
                "Data Center",
            ],
            key="nav_page",
        )

        st.markdown("---")
        st.markdown("### Satellite Data Source")
        source_options = [
            "NASA FIRMS Local Raw Datasets (3 Files)",
            "NASA FIRMS Public 24h Feed",
            "NASA FIRMS API (MAP_KEY)",
            "Uploaded CSV",
            "Sample Dataset (Offline Dev)",
        ]
        if st.session_state.get("source_mode") not in source_options:
            st.session_state["source_mode"] = source_options[0]
        source_mode = st.selectbox(
            "Active Source",
            options=source_options,
            key="source_mode",
        )

        if source_mode == "NASA FIRMS Public 24h Feed":
            st.selectbox(
                "Public 24h Product",
                options=list(FIRMS_PUBLIC_FEEDS.keys()),
                format_func=lambda k: FIRMS_PUBLIC_FEEDS[k]["label"],
                key="public_feed_key",
            )
        elif source_mode == "NASA FIRMS API (MAP_KEY)":
            env_present = bool(get_firms_map_key())
            st.caption(
                "Environment `FIRMS_MAP_KEY`: " + ("Detected" if env_present else "Not set")
            )
            st.text_input(
                "Optional Session MAP_KEY (not saved)",
                type="password",
                key="session_firms_key",
            )
            st.selectbox("Product", options=list(FIRMS_API_SOURCES), key="api_source")
            st.text_input("Area ('world' or W,S,E,N)", value="world", key="api_area")
            st.slider("Day Range", min_value=1, max_value=10, value=1, key="api_days")

        st.markdown("---")
        st.markdown("### AI Model Controls")
        eps_km = st.slider(
            "DBSCAN Radius (eps km)",
            min_value=2.0,
            max_value=200.0,
            value=10.0,
            step=1.0,
            key="ctrl_eps_km",
        )
        min_samples = st.slider(
            "DBSCAN Min Samples",
            min_value=2,
            max_value=20,
            value=3,
            step=1,
            key="ctrl_min_samples",
        )
        time_window_options = {
            "1 hour": 1.0,
            "3 hours": 3.0,
            "6 hours": 6.0,
            "24 hours": 24.0,
            "Spatial Only (No Time Split)": None,
        }
        selected_win_label = st.selectbox(
            "DBSCAN UTC Time Window",
            options=list(time_window_options.keys()),
            index=0,
            key="ctrl_time_window",
        )
        time_window_hours = time_window_options[selected_win_label]
        contamination = st.slider(
            "Isolation Forest Contamination",
            min_value=0.01,
            max_value=0.25,
            value=0.05,
            step=0.01,
            format="%.2f",
            key="ctrl_contamination",
        )

    raw_df, metadata = _load_active_raw_data(source_mode)

    if raw_df is None or raw_df.empty:
        st.warning(
            f"The selected source ({metadata.source_name}) returned 0 observations. "
            "Try switching to 'NASA FIRMS Local Raw Datasets (3 Files)', 'NASA FIRMS VIIRS NOAA-20 (Global 24h)', "
            "or 'NASA FIRMS MODIS C6.1 (Global 24h)'."
        )

    with st.spinner("Running validation, DBSCAN clustering, and Isolation Forest..."):
        (
            raw_out,
            cleaned_df,
            analyzed_df,
            metadata_out,
            val_report,
            clean_report,
            clustering_res,
            anomaly_res,
            kpis,
        ) = _cached_run_pipeline(
            raw_df=raw_df,
            meta_dict=metadata.to_dict(),
            eps_km=float(eps_km),
            min_samples=int(min_samples),
            contamination=float(contamination),
            time_window_hours=time_window_hours,
        )

    render_provenance_bar(
        source_name=metadata_out.source_name,
        source_type=metadata_out.source_type,
        is_real_nasa_data=metadata_out.is_real_nasa_data,
        retrieved_at_utc=metadata_out.retrieved_at_utc,
        from_cache=metadata_out.from_cache,
        disclaimer=metadata_out.disclaimer,
    )

    if page == "Global Overview":
        render_overview_page(analyzed_df, clustering_res, kpis, metadata_out)
    elif page == "3D Earth Explorer":
        render_earth_explorer_page(
            analyzed_df, clustering_res, float(eps_km), int(min_samples), time_window_hours
        )
    elif page == "AI Intelligence":
        render_ai_intelligence_page(analyzed_df, clustering_res, anomaly_res)
    elif page == "Regional Analytics":
        render_regional_analytics_page(analyzed_df)
    elif page == "Data Center":
        render_data_center_page(
            raw_out,
            cleaned_df,
            analyzed_df,
            metadata_out,
            val_report,
            clean_report,
        )


if __name__ == "__main__":
    main()
