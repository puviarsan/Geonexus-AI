"""Page 3 — AI Intelligence (Anomaly Detection Command Center & DBSCAN Clustering) for GeoNexus AI."""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.globe_viz import apply_dark_chart_theme
from dashboard.styles import render_kpi_card
from src.anomaly_detector import AnomalyDetectionResult
from src.hotspot_clustering import ClusteringResult


def _build_anomaly_timeline_chart(analyzed_df: pd.DataFrame) -> go.Figure:
    """
    Build the centerpiece Anomaly Detection signal chart using real observation data:
    - Plots hourly/time-ordered mean FRP & max FRP (or observation index if single timestamp),
      comparing baseline thermal signal (cyan) against model-flagged anomaly peaks (red/purple).
    """
    temp = analyzed_df.copy()
    if "acq_time" in temp.columns and temp["acq_time"].nunique() > 1:
        temp["time_bucket"] = temp["acq_date"].astype(str) + " " + temp["acq_time"].astype(str).str.zfill(4).str[:2] + ":00"
        grouped = (
            temp.groupby("time_bucket", as_index=False)
            .agg(
                baseline_frp=("frp", "mean"),
                peak_anomaly_frp=("frp", "max"),
                anomaly_count=("is_anomaly", "sum"),
                total_count=("frp", "count"),
            )
            .sort_values("time_bucket")
        )
        x_vals = grouped["time_bucket"]
        x_label = "Acquisition Window (UTC)"
        anom_points = grouped[grouped["anomaly_count"] > 0]
    else:
        sampled = temp.reset_index(drop=True).head(250)
        grouped = pd.DataFrame(
            {
                "time_bucket": sampled.index,
                "baseline_frp": sampled["frp"].rolling(window=5, min_periods=1).median(),
                "peak_anomaly_frp": sampled["frp"],
                "anomaly_count": sampled["is_anomaly"].astype(int),
                "total_count": 1,
            }
        )
        x_vals = grouped["time_bucket"]
        x_label = "Observation Index"
        anom_points = grouped[grouped["anomaly_count"] > 0]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=grouped["baseline_frp"],
            mode="lines",
            name="Baseline Mean FRP (MW)",
            line=dict(color="#22d3ee", width=2.2, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(34, 211, 238, 0.08)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=grouped["peak_anomaly_frp"],
            mode="lines",
            name="Peak Observed FRP (MW)",
            line=dict(color="#ef4444", width=2.2, shape="spline"),
            fill="tonexty",
            fillcolor="rgba(239, 68, 68, 0.12)",
        )
    )
    if not anom_points.empty:
        # Highlight top anomaly windows
        top_peaks = anom_points.sort_values("peak_anomaly_frp", ascending=False).head(6)
        fig.add_trace(
            go.Scatter(
                x=top_peaks["time_bucket"],
                y=top_peaks["peak_anomaly_frp"],
                mode="markers+text",
                name="Anomaly Detected",
                text=[f"{int(n)} flagged" for n in top_peaks["anomaly_count"]],
                textposition="top center",
                textfont=dict(size=10, color="#f8fafc"),
                marker=dict(
                    size=13,
                    color="#ef4444",
                    line=dict(width=2, color="#f8fafc"),
                ),
            )
        )

    fig.update_layout(
        title="Thermal Anomaly Signal — Peak FRP vs Baseline",
        xaxis_title=x_label,
        yaxis_title="Fire Radiative Power (MW)",
        hovermode="x unified",
    )
    return apply_dark_chart_theme(fig, height=340)


def _render_anomaly_command_center(
    analyzed_df: pd.DataFrame,
    anomaly_result: AnomalyDetectionResult,
) -> None:
    """Render 3-column Anomaly Detection command center inspired by mission-control telemetry."""
    st.info(anomaly_result.scientific_disclaimer)

    anomalies_only = analyzed_df[analyzed_df.get("is_anomaly", False) == True].copy()  # noqa: E712
    if not anomalies_only.empty:
        anomalies_only = anomalies_only.sort_values(by="anomaly_score", ascending=False)

    # 3-Column Command Center: Left (Distributions) | Center (Main Signal & Table) | Right (Alerts & Drivers)
    col_left, col_center, col_right = st.columns([1.0, 1.75, 1.05], gap="medium")

    with col_left:
        # 1. Anomaly Count by Top Contributing Feature / Driver
        if not anomalies_only.empty and "top_contributing_feature" in anomalies_only.columns:
            driver_counts = (
                anomalies_only["top_contributing_feature"]
                .value_counts()
                .reset_index()
            )
            driver_counts.columns = ["driver", "count"]
            fig_type = px.bar(
                driver_counts,
                x="driver",
                y="count",
                color="count",
                color_continuous_scale=["#38bdf8", "#a855f7"],
                title="Anomalies by Primary Driver",
                labels={"driver": "", "count": "Flagged"},
            )
            apply_dark_chart_theme(fig_type, height=220)
            fig_type.update_layout(coloraxis_showscale=False, margin=dict(l=25, r=10, t=36, b=28))
            st.plotly_chart(fig_type, use_container_width=True)

        # 2. Anomaly Count by Region
        if not anomalies_only.empty and "region" in anomalies_only.columns:
            reg_counts = anomalies_only["region"].value_counts().head(6).reset_index()
            reg_counts.columns = ["region", "count"]
            fig_reg_a = px.bar(
                reg_counts,
                x="region",
                y="count",
                color_discrete_sequence=["#3b82f6"],
                title="Anomaly Count by Region",
                labels={"region": "", "count": "Anomalies"},
            )
            apply_dark_chart_theme(fig_reg_a, height=220)
            fig_reg_a.update_layout(margin=dict(l=25, r=10, t=36, b=32))
            st.plotly_chart(fig_reg_a, use_container_width=True)

        # 3. Distribution of Anomaly Scores
        if "anomaly_score" in analyzed_df.columns:
            fig_dist = px.histogram(
                analyzed_df,
                x="anomaly_score",
                color="is_anomaly",
                nbins=32,
                color_discrete_map={False: "#38bdf8", True: "#ef4444"},
                title="Distribution of Anomaly Scores",
                labels={"anomaly_score": "Anomaly Score", "is_anomaly": "Flagged"},
            )
            apply_dark_chart_theme(fig_dist, height=230)
            fig_dist.update_layout(showlegend=False, margin=dict(l=25, r=10, t=36, b=30))
            st.plotly_chart(fig_dist, use_container_width=True)

    with col_center:
        # Main Anomaly Detection Chart
        fig_main = _build_anomaly_timeline_chart(analyzed_df)
        st.plotly_chart(fig_main, use_container_width=True)

        # Summary Card + Detected Anomalies Table
        anom_pct = (
            (len(anomalies_only) / max(len(analyzed_df), 1)) * 100.0
            if not analyzed_df.empty
            else 0.0
        )
        max_score = (
            float(anomalies_only["anomaly_score"].max())
            if not anomalies_only.empty
            else 0.0
        )
        s1, s2, s3 = st.columns(3)
        with s1:
            render_kpi_card("Anomaly Rate", f"{anom_pct:.2f}%", f"{len(anomalies_only):,} flagged", "#ef4444")
        with s2:
            render_kpi_card("Peak Anomaly Score", f"{max_score:.4f}", "Higher = more unusual", "#c084fc")
        with s3:
            mean_anom_frp = float(anomalies_only["frp"].mean()) if not anomalies_only.empty else 0.0
            render_kpi_card("Anomaly Mean FRP", f"{mean_anom_frp:,.1f} MW", "Flagged subset mean", "#fb923c")

        st.markdown("##### Anomaly Counts & Rates by Satellite Source (Sensor-Aware)")
        if not anomaly_result.sensor_summary.empty:
            st.dataframe(
                anomaly_result.sensor_summary[
                    [
                        "satellite_source",
                        "model_group",
                        "observations",
                        "anomalies",
                        "anomaly_rate_pct",
                        "features_used",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("##### Detected Anomalies & Observation-Level Explanations")
        if anomalies_only.empty:
            st.info("No observations were flagged under the current contamination threshold.")
        else:
            display_cols = [
                c
                for c in (
                    "satellite_source",
                    "anomaly_model_group",
                    "region",
                    "acq_date",
                    "acq_time",
                    "latitude",
                    "longitude",
                    "brightness",
                    "frp",
                    "anomaly_score",
                    "top_contributing_feature",
                    "anomaly_explanation",
                )
                if c in anomalies_only.columns
            ]
            st.dataframe(
                anomalies_only[display_cols].head(100),
                use_container_width=True,
                hide_index=True,
                height=265,
            )

    with col_right:
        st.markdown("##### Top Flagged Anomaly Alerts")
        if anomalies_only.empty:
            st.info("No active anomaly alerts.")
        else:
            for row in anomalies_only.head(5).itertuples():
                acq_time_s = str(getattr(row, "acq_time", "0000")).zfill(4)
                hhmm = f"{acq_time_s[:2]}:{acq_time_s[2:]} UTC"
                region_s = html.escape(str(getattr(row, "region", "Unknown")))
                src_s = html.escape(str(getattr(row, "satellite_source", getattr(row, "satellite", "Unknown"))))
                score_val = float(getattr(row, "anomaly_score", 0.0))
                frp_val = float(getattr(row, "frp", 0.0))
                bt_val = float(getattr(row, "brightness", 0.0))
                lat_val = float(getattr(row, "latitude", 0.0))
                lon_val = float(getattr(row, "longitude", 0.0))
                top_drv = html.escape(str(getattr(row, "top_contributing_feature", "N/A")))

                st.markdown(
                    f"""
                    <div class="gn-alert-card">
                        <div class="gn-alert-header">
                            <span>{region_s} · {hhmm}</span>
                            <span class="gn-alert-score">Score {score_val:.3f}</span>
                        </div>
                        <div><strong>{src_s}</strong> · FRP {frp_val:,.1f} MW · {bt_val:.1f} K</div>
                        <div class="gn-alert-meta">
                            Coords ({lat_val:.2f}, {lon_val:.2f}) · Top driver: <code>{top_drv}</code>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("##### Feature Attribution (Model Drivers)")
        contrib_df = anomaly_result.feature_contribution_summary
        if not contrib_df.empty:
            for row in contrib_df.itertuples():
                fname = html.escape(str(row.feature))
                impact = float(row.mean_perturbation_impact)
                anom_z = float(getattr(row, "anomaly_mean_abs_z", 0.0))
                st.markdown(
                    f"- **`{fname}`** — impact `{impact:.4f}` · mean `|z|` on anomalies `{anom_z:.2f}σ`"
                )
        else:
            st.caption("Feature attribution unavailable.")

        with st.expander("Model Evaluation & Limitations", expanded=False):
            st.markdown(
                "Isolation Forest is unsupervised; without verified ground-truth labels, "
                "accuracy, precision, recall, and F1 are not fabricated."
            )
            for lim in anomaly_result.model_limitations:
                st.markdown(f"- {lim}")


def render_ai_intelligence_page(
    analyzed_df: pd.DataFrame,
    clustering_result: ClusteringResult,
    anomaly_result: AnomalyDetectionResult,
) -> None:
    """Render Anomaly Detection Command Center, DBSCAN Clustering, and CSV Export."""
    st.subheader("AI Intelligence — Anomaly Detection & Spatial Clustering")

    if analyzed_df is None or analyzed_df.empty:
        st.warning("No observations loaded. Load a dataset to run DBSCAN and Isolation Forest.")
        return

    # Summary Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Isolation Forest Anomalies",
            f"{anomaly_result.n_anomalies:,}",
            f"Contamination setting: {anomaly_result.contamination:.1%}",
            "#ef4444",
        )
    with c2:
        top_feat = (
            str(anomaly_result.feature_contribution_summary.iloc[0]["feature"])
            if not anomaly_result.feature_contribution_summary.empty
            else "N/A"
        )
        render_kpi_card(
            "Primary Outlier Driver",
            top_feat,
            f"Features used: {len(anomaly_result.feature_columns)}",
            "#c084fc",
        )
    with c3:
        win_text = (
            f"{clustering_result.time_window_hours:g}h UTC ({clustering_result.n_time_windows} win)"
            if clustering_result.time_window_hours
            else "Spatial Only"
        )
        render_kpi_card(
            "DBSCAN Clusters",
            f"{clustering_result.n_clusters:,}",
            f"eps = {clustering_result.eps_km:.0f} km · min {clustering_result.min_samples} · {win_text}",
            "#38bdf8",
        )
    with c4:
        render_kpi_card(
            "Clustered vs Noise",
            f"{clustering_result.n_clustered:,} / {clustering_result.n_noise:,}",
            "Grouped detections vs isolated noise (-1)",
            "#22d3ee",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    tab_anomaly, tab_cluster, tab_export = st.tabs(
        [
            "Isolation Forest Anomaly Detection & Explainability",
            "DBSCAN Spatial Hotspot Clustering",
            "Export Analytical Outputs",
        ]
    )

    with tab_anomaly:
        _render_anomaly_command_center(analyzed_df, anomaly_result)

    with tab_cluster:
        st.info(clustering_result.scientific_disclaimer)
        csum = clustering_result.cluster_summary
        if csum.empty:
            st.warning(
                "No spatial clusters met the current DBSCAN density threshold. "
                "Try increasing `eps_km` or reducing `min_samples` in the sidebar."
            )
        else:
            left, right = st.columns([1.15, 1.0], gap="medium")
            with left:
                top_clusters = csum.head(15).copy()
                top_clusters["cluster_name"] = "Cluster " + top_clusters["cluster_id"].astype(str)
                fig_clust = px.scatter(
                    top_clusters,
                    x="observation_count",
                    y="total_frp",
                    size="max_frp",
                    color="dominant_region",
                    hover_name="cluster_name",
                    hover_data=[
                        c
                        for c in (
                            "center_lat",
                            "center_lon",
                            "time_window",
                            "time_start_utc",
                            "time_end_utc",
                            "satellite_sources",
                            "mean_brightness",
                            "anomaly_count",
                        )
                        if c in top_clusters.columns
                    ],
                    title="Top Spatial Clusters: Detection Count vs Total FRP",
                    labels={
                        "observation_count": "Cluster Size (Observations)",
                        "total_frp": "Total Cluster FRP (MW)",
                        "dominant_region": "Region",
                    },
                )
                apply_dark_chart_theme(fig_clust, height=380)
                st.plotly_chart(fig_clust, use_container_width=True)

            with right:
                reg_dist = clustering_result.regional_distribution
                if not reg_dist.empty:
                    fig_reg_c = px.bar(
                        reg_dist,
                        x="region",
                        y=["clustered_observations", "noise_observations"],
                        barmode="stack",
                        color_discrete_map={
                            "clustered_observations": "#38bdf8",
                            "noise_observations": "#475569",
                        },
                        title="Clustered vs Isolated Noise Detections by Region",
                        labels={"value": "Observations", "region": "", "variable": "Assignment"},
                    )
                    apply_dark_chart_theme(fig_reg_c, height=380)
                    st.plotly_chart(fig_reg_c, use_container_width=True)

            st.markdown("#### Cluster Summary Table")
            st.dataframe(csum, use_container_width=True, hide_index=True, height=280)

    with tab_export:
        st.markdown(
            "Download the complete analyzed dataset including DBSCAN cluster labels, "
            "Isolation Forest scores, and observation-level explanations."
        )
        csv_bytes = analyzed_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Analytical Results (CSV)",
            data=csv_bytes,
            file_name="geonexus_analytical_results.csv",
            mime="text/csv",
            type="primary",
        )
        if not anomalies_only_export(analyzed_df).empty:
            anom_bytes = anomalies_only_export(analyzed_df).to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Flagged Anomalies Only (CSV)",
                data=anom_bytes,
                file_name="geonexus_flagged_anomalies.csv",
                mime="text/csv",
            )
        if not clustering_result.cluster_summary.empty:
            clust_bytes = clustering_result.cluster_summary.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Cluster Summary (CSV)",
                data=clust_bytes,
                file_name="geonexus_cluster_summary.csv",
                mime="text/csv",
            )


def anomalies_only_export(analyzed_df: pd.DataFrame) -> pd.DataFrame:
    """Return sorted subset of model-flagged anomalies for export."""
    if analyzed_df is None or analyzed_df.empty or "is_anomaly" not in analyzed_df.columns:
        return pd.DataFrame()
    return analyzed_df[analyzed_df["is_anomaly"] == True].sort_values(  # noqa: E712
        by="anomaly_score", ascending=False
    )
