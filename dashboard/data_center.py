"""Page 5 — Data Center (Upload, Quality Inspection, Export, Documentation) for GeoNexus AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.styles import render_kpi_card
from src.data_cleaner import CleaningReport
from src.data_loader import DatasetMetadata, load_from_csv, save_processed_dataset
from src.data_validator import ValidationReport
from utils.helpers import utc_now_iso


def render_data_center_page(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    analyzed_df: pd.DataFrame,
    metadata: DatasetMetadata,
    validation_report: ValidationReport,
    cleaning_report: CleaningReport,
) -> None:
    """Render CSV upload, raw/cleaned inspection, data quality checks, exports, and docs."""
    st.subheader("Data Center — Ingestion, Quality Audit & Export")

    # 1. CSV Upload Section
    with st.container():
        st.markdown("#### Upload Custom Satellite CSV Dataset")
        uploaded_file = st.file_uploader(
            "Upload a NASA FIRMS MODIS/VIIRS CSV (or compatible thermal observation CSV)",
            type=["csv"],
            key="data_center_csv_uploader",
        )
        col_up1, col_up2 = st.columns([1.2, 1.0])
        with col_up1:
            is_nasa_origin = st.checkbox(
                "This CSV is an official NASA FIRMS export",
                value=False,
                key="data_center_is_nasa",
            )
        with col_up2:
            if uploaded_file is not None and st.button(
                "Load Uploaded CSV into Active Pipeline", type="primary", key="data_center_load_btn"
            ):
                try:
                    up_raw, up_meta = load_from_csv(
                        uploaded_file,
                        source_name=f"Uploaded CSV ({uploaded_file.name})",
                        is_real_nasa_data=is_nasa_origin,
                    )
                    st.session_state["custom_raw_df"] = up_raw
                    st.session_state["custom_metadata"] = up_meta
                    st.session_state["source_mode"] = "Uploaded CSV"
                    st.success(f"Loaded {len(up_raw):,} rows from {uploaded_file.name}.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to load uploaded CSV: {exc}")

    st.markdown("---")

    # 2. Data Quality KPIs
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        render_kpi_card("Raw Records", f"{cleaning_report.input_rows:,}", metadata.source_type, "#38bdf8")
    with q2:
        render_kpi_card(
            "Cleaned Records",
            f"{cleaning_report.output_rows:,}",
            f"Retained {((cleaning_report.output_rows / max(cleaning_report.input_rows, 1)) * 100):.1f}%",
            "#22d3ee",
        )
    with q3:
        render_kpi_card(
            "Dropped Invalid / Missing",
            f"{cleaning_report.dropped_invalid_coords + cleaning_report.dropped_missing_core:,}",
            f"Coords: {cleaning_report.dropped_invalid_coords} · Core: {cleaning_report.dropped_missing_core}",
            "#fb923c",
        )
    with q4:
        render_kpi_card(
            "Deduplicated Rows",
            f"{cleaning_report.dropped_duplicates:,}",
            "Exact spatio-temporal matches",
            "#c084fc",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # 3. Tabs for Quality Checks, Raw Data, Cleaned Data, Exports, Docs
    t_qual, t_raw, t_clean, t_docs = st.tabs(
        [
            "Quality Checks & Missing Values",
            "Inspect Raw Data",
            "Inspect Cleaned & Analyzed Data",
            "NASA FIRMS Documentation",
        ]
    )

    with t_qual:
        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            st.markdown("##### Validation Checklist")
            st.dataframe(
                validation_report.to_summary_dataframe(),
                use_container_width=True,
                hide_index=True,
            )
            if validation_report.errors:
                for err in validation_report.errors:
                    st.error(err)
            if validation_report.warnings:
                for warn in validation_report.warnings:
                    st.warning(warn)

        with c_right:
            st.markdown("##### Missing Values (Raw Dataset)")
            if validation_report.missing_value_counts:
                mv_df = pd.DataFrame(
                    [
                        {"Column": k, "Missing Count": v}
                        for k, v in validation_report.missing_value_counts.items()
                    ]
                )
                st.dataframe(mv_df, use_container_width=True, hide_index=True)
            else:
                st.success("No missing values detected in the raw dataset.")

            if cleaning_report.imputed_fields:
                st.markdown("##### Median Imputations Applied")
                imp_df = pd.DataFrame(
                    [
                        {"Field": k, "Imputed Values": v}
                        for k, v in cleaning_report.imputed_fields.items()
                    ]
                )
                st.dataframe(imp_df, use_container_width=True, hide_index=True)

    with t_raw:
        st.caption(f"Showing up to 500 raw records from `{metadata.source_name}` ({len(raw_df):,} total).")
        st.dataframe(raw_df.head(500), use_container_width=True, hide_index=True, height=380)

    with t_clean:
        active_out = analyzed_df if analyzed_df is not None and not analyzed_df.empty else cleaned_df
        st.caption(f"Showing up to 500 cleaned & analyzed records ({len(active_out):,} total).")
        st.dataframe(active_out.head(500), use_container_width=True, hide_index=True, height=380)

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "Download Cleaned Dataset (CSV)",
                data=cleaned_df.to_csv(index=False).encode("utf-8"),
                file_name="geonexus_cleaned_observations.csv",
                mime="text/csv",
            )
        with col_dl2:
            if st.button("Save Snapshot to data/processed/", key="save_processed_btn"):
                stamp = utc_now_iso().replace(":", "").replace("-", "")
                saved_path = save_processed_dataset(active_out, f"geonexus_processed_{stamp}.csv")
                st.success(f"Saved processed snapshot to `{saved_path}`.")

    with t_docs:
        st.markdown(
            """
            ### NASA FIRMS Data Source & Scientific Reference

            - **Primary Satellite Platform:** NASA FIRMS (Fire Information for Resource Management System) — [firms.modaps.eosdis.nasa.gov](https://firms.modaps.eosdis.nasa.gov/)
            - **API Reference:** [firms.modaps.eosdis.nasa.gov/api](https://firms.modaps.eosdis.nasa.gov/api/)

            #### MODIS vs VIIRS Instrument Comparison
            | Attribute | MODIS (Terra / Aqua) | VIIRS (Suomi-NPP / NOAA-20 / NOAA-21) |
            | :--- | :--- | :--- |
            | Nominal Spatial Resolution | ~1 km at nadir | ~375 m I-band at nadir |
            | Brightness Channel | `brightness` (Band 21/22, K) & `bright_t31` | `bright_ti4` (I-4, K) & `bright_ti5` |
            | Confidence Encoding | Numeric percentage (`0–100`) | Categorical (`l` low, `n` nominal, `h` high) |
            | Sensitivity | Detects larger thermal anomalies | Higher sensitivity to smaller/cooler thermal signatures |

            #### Scientific & Operational Disclaimer
            - **Thermal Anomaly ≠ Confirmed Wildfire:** Satellite sensors measure mid-infrared brightness temperature and Fire Radiative Power (FRP). Active detections can include agricultural burning, industrial flares, steel plants, volcanic vents, or solar reflection artifacts.
            - **Non-Predictive Prototype:** GeoNexus AI performs spatial clustering and unsupervised outlier detection on historical or near-real-time observations; it does **not** forecast future wildfires.
            """
        )
