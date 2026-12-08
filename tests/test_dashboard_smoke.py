"""Smoke and Streamlit AppTest verification for GeoNexus AI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.globe_viz import create_3d_earth_figure
from src.analytics import (
    run_full_analysis_pipeline,
    summarize_by_region,
    summarize_by_satellite,
)
from src.data_cleaner import prepare_observation_pipeline
from src.data_loader import load_local_firms_datasets


def test_3d_earth_figure_renders_sample_and_empty_safely() -> None:
    _, cleaned_df, _, _, _ = prepare_observation_pipeline()
    analyzed_df, clustering_res, _, _ = run_full_analysis_pipeline(cleaned_df)

    fig_full = create_3d_earth_figure(
        analyzed_df,
        cluster_summary=clustering_res.cluster_summary,
        show_clusters_overlay=True,
        focus_region="Global",
    )
    assert len(fig_full.data) >= 2
    assert fig_full.layout.geo.projection.type == "orthographic"

    fig_empty = create_3d_earth_figure(
        pd.DataFrame(),
        cluster_summary=pd.DataFrame(),
        show_clusters_overlay=True,
        focus_region="Africa",
    )
    assert fig_empty.layout.geo.projection.type == "orthographic"


def test_dashboard_modules_import_cleanly() -> None:
    import app  # noqa: F401
    import dashboard.ai_intelligence  # noqa: F401
    import dashboard.data_center  # noqa: F401
    import dashboard.earth_explorer  # noqa: F401
    import dashboard.overview  # noqa: F401
    import dashboard.regional_analytics  # noqa: F401
    import dashboard.styles  # noqa: F401


def test_streamlit_apptest_all_five_pages_render_without_exceptions() -> None:
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=60)
    at.run()
    assert not at.exception
    assert not at.error

    # Verify default source is the 3 local NASA FIRMS datasets and no sample label appears
    assert at.sidebar.selectbox(key="source_mode").value == "NASA FIRMS Local Raw Datasets (3 Files)"

    for page_name in (
        "Global Overview",
        "3D Earth Explorer",
        "AI Intelligence",
        "Regional Analytics",
        "Data Center",
    ):
        at.sidebar.radio(key="nav_page").set_value(page_name).run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"
        assert not at.error, f"Error on page {page_name}: {at.error}"


def test_real_three_datasets_57860_records_integrity_and_kpis() -> None:
    raw_df, metadata = load_local_firms_datasets()
    assert len(raw_df) == 57860
    assert metadata.is_real_nasa_data is True

    _, cleaned_df, _, val_report, clean_report = prepare_observation_pipeline(raw_df, metadata)
    assert val_report.is_valid is True
    assert clean_report.input_rows == 57860
    assert clean_report.output_rows == 57860

    analyzed_df, clustering_res, anomaly_res, kpis = run_full_analysis_pipeline(
        cleaned_df, eps_km=10.0, min_samples=3, contamination=0.05, time_window_hours=1.0
    )

    assert len(analyzed_df) == 57860
    assert kpis.total_observations == 57860
    assert clustering_res.n_clustered + clustering_res.n_noise == 57860
    assert summarize_by_region(analyzed_df)["observations"].sum() == 57860
    assert summarize_by_satellite(analyzed_df)["observations"].sum() == 57860

    # Verify sensor-aware Isolation Forest removes the ~48.6% MODIS bias
    modis_stats = anomaly_res.sensor_summary[anomaly_res.sensor_summary["instrument"] == "MODIS"].iloc[0]
    assert modis_stats["observations"] == 969
    assert modis_stats["anomaly_rate_pct"] < 10.0

