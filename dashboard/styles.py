"""Mission-control UI styling and reusable HTML card components for GeoNexus AI."""

from __future__ import annotations

import html
import streamlit as st

CUSTOM_CSS = """
<style>
    /* Global Dark Space Canvas */
    .stApp {
        background-color: #050814;
        color: #e2e8f0;
    }

    section[data-testid="stSidebar"] {
        background-color: #080d1d;
        border-right: 1px solid rgba(56, 189, 248, 0.16);
    }

    h1, h2, h3, h4 {
        color: #f1f5f9;
        letter-spacing: 0.01em;
    }

    /* Mission Control Top Header */
    .gn-hero {
        background: linear-gradient(135deg, #0b1329 0%, #090f20 100%);
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 10px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1rem;
    }
    .gn-hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
    }
    .gn-hero-sub {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-top: 0.25rem;
        margin-bottom: 0;
    }

    /* Provenance / Telemetry Status Strip */
    .gn-status-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
        align-items: center;
        background-color: #091022;
        border: 1px solid rgba(34, 211, 238, 0.20);
        border-radius: 8px;
        padding: 0.6rem 1rem;
        margin-bottom: 1rem;
        font-size: 0.82rem;
        color: #cbd5e1;
    }
    .gn-badge {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.74rem;
        letter-spacing: 0.03em;
    }
    .gn-badge-live {
        background-color: rgba(34, 211, 238, 0.14);
        color: #22d3ee;
        border: 1px solid rgba(34, 211, 238, 0.4);
    }
    .gn-badge-sample {
        background-color: rgba(251, 146, 60, 0.14);
        color: #fb923c;
        border: 1px solid rgba(251, 146, 60, 0.4);
    }
    .gn-badge-csv {
        background-color: rgba(168, 85, 247, 0.14);
        color: #c084fc;
        border: 1px solid rgba(168, 85, 247, 0.4);
    }

    /* Metric KPI Cards */
    .gn-kpi-card {
        background-color: #0b1224;
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 10px;
        padding: 0.9rem 1rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28);
        height: 100%;
    }
    .gn-kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.35rem;
    }
    .gn-kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.15;
    }
    .gn-kpi-delta {
        font-size: 0.76rem;
        color: #38bdf8;
        margin-top: 0.3rem;
    }

    /* Scientific Disclaimer Box */
    .gn-disclaimer {
        background-color: #0c1428;
        border-left: 3px solid #38bdf8;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        font-size: 0.84rem;
        color: #cbd5e1;
        margin: 0.6rem 0 1rem 0;
    }

    /* Compact Anomaly Alert Card */
    .gn-alert-card {
        background-color: #0b1224;
        border: 1px solid rgba(168, 85, 247, 0.30);
        border-left: 3px solid #ef4444;
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.55rem;
        font-size: 0.80rem;
        color: #cbd5e1;
    }
    .gn-alert-header {
        display: flex;
        justify-content: space-between;
        font-weight: 600;
        color: #f8fafc;
        margin-bottom: 0.2rem;
    }
    .gn-alert-score {
        color: #f87171;
        font-family: monospace;
    }
    .gn-alert-meta {
        color: #94a3b8;
        font-size: 0.75rem;
    }

    /* Clean Streamlit Tabs & Dataframes */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #0b1224;
        border: 1px solid rgba(56, 189, 248, 0.16);
        border-radius: 6px;
        padding: 0.4rem 0.9rem;
        color: #cbd5e1;
    }
    .stTabs [aria-selected="true"] {
        border-color: #38bdf8;
        color: #38bdf8;
    }
</style>
"""


def inject_custom_css() -> None:
    """Apply the GeoNexus AI dark mission-control stylesheet."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtitle: str = "", accent_color: str = "#38bdf8") -> None:
    """Render a consistent styled metric card."""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_sub = html.escape(subtitle)
    sub_html = (
        f'<div class="gn-kpi-delta" style="color: {accent_color};">{safe_sub}</div>'
        if safe_sub
        else ""
    )
    st.markdown(
        f"""
        <div class="gn-kpi-card">
            <div class="gn-kpi-label">{safe_label}</div>
            <div class="gn-kpi-value">{safe_value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_provenance_bar(
    source_name: str,
    source_type: str,
    is_real_nasa_data: bool,
    retrieved_at_utc: str,
    from_cache: bool,
    disclaimer: str,
) -> None:
    """Render dataset provenance, cache status, and scientific disclaimer banner."""
    if is_real_nasa_data:
        if source_type == "local_firms_multi":
            badge = '<span class="gn-badge gn-badge-live">NASA FIRMS NRT TELEMETRY (3 DATASETS)</span>'
            mode_label = "Combined Raw Files (data/raw/)"
        else:
            badge = '<span class="gn-badge gn-badge-live">LIVE / CACHED NASA FIRMS</span>'
            mode_label = "Cached snapshot" if from_cache else "Fresh retrieval"
    elif source_type == "sample_dataset":
        badge = '<span class="gn-badge gn-badge-sample">SAMPLE DATASET (OFFLINE DEV)</span>'
        mode_label = "Offline sample fallback"
    else:
        badge = '<span class="gn-badge gn-badge-csv">USER CSV UPLOAD</span>'
        mode_label = "Uploaded CSV"

    st.markdown(
        f"""
        <div class="gn-status-bar">
            {badge}
            <span><strong>Source:</strong> {html.escape(source_name)}</span>
            <span>|</span>
            <span><strong>Loaded (UTC):</strong> {html.escape(retrieved_at_utc)}</span>
            <span>|</span>
            <span><strong>Mode:</strong> {html.escape(mode_label)}</span>
        </div>
        <div class="gn-disclaimer">
            <strong>Scientific Context:</strong> {html.escape(disclaimer)}
        </div>
        """,
        unsafe_allow_html=True,
    )
