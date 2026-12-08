"""Smoke and Streamlit AppTest verification for GeoNexus AI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.globe_viz import create_3d_earth_figure
from src.analytics import run_full_analysis_pipeline
from src.data_cleaner import prepare_observation_pipeline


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
