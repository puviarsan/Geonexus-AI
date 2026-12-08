"""Unsupervised anomaly detection using sensor-aware Isolation Forest with feature explanations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Sensor-specific feature profiles:
# - MODIS reports continuous numeric confidence (0-100), so confidence_numeric is meaningful.
# - VIIRS reports categorical confidence ('l', 'n', 'h'); its mapped midpoints are discrete
#   and NOT equivalent to continuous MODIS confidence, so VIIRS uses physical radiometry only.
MODIS_ANOMALY_FEATURES: Tuple[str, ...] = (
    "brightness",
    "frp",
    "confidence_numeric",
    "bright_t31",
)
VIIRS_ANOMALY_FEATURES: Tuple[str, ...] = (
    "brightness",
    "frp",
    "bright_t31",
)
DEFAULT_ANOMALY_FEATURES: Tuple[str, ...] = MODIS_ANOMALY_FEATURES


@dataclass
class AnomalyDetectionResult:
    """Outputs, sensor-aware summaries, feature explanations, and documented limitations."""

    scored_df: pd.DataFrame
    feature_columns: List[str]
    n_observations: int
    n_anomalies: int
    contamination: float
    feature_contribution_summary: pd.DataFrame
    sensor_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    sensor_aware: bool = True
    notes: List[str] = field(default_factory=list)
    scientific_disclaimer: str = (
        "Model-flagged anomalies are within-sensor statistical outliers in satellite thermal "
        "measurements (brightness, FRP, and MODIS confidence where continuous) relative to "
        "observations from the same instrument family. They are NOT confirmed wildfires or "
        "verified environmental emergencies."
    )
    model_limitations: List[str] = field(
        default_factory=lambda: [
            "Isolation Forest is unsupervised; without verified ground-truth labels, accuracy, precision, recall, and F1 cannot be computed.",
            "Separate models are fit per sensor family (VIIRS vs. MODIS) because MODIS (~1 km pixels, higher FRP, continuous 0-100 confidence) and VIIRS (~375 m pixels, categorical l/n/h confidence) are not directly comparable in a single uncalibrated feature space.",
            "VIIRS categorical confidence flags (l/n/h) are excluded from Isolation Forest numeric inputs to avoid equating discrete categories with continuous MODIS confidence.",
            "The contamination hyperparameter controls the target outlier fraction per sensor model rather than physical fire severity.",
            "Cloud edges, solar glint, industrial gas flares, and volcanic vents can produce legitimate statistical outliers.",
        ]
    )


def _select_valid_features(
    df: pd.DataFrame,
    candidate_features: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """Select numeric columns that exist, have non-null values, and exhibit variance."""
    selected: List[str] = []
    skipped: List[str] = []

    for col in candidate_features:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        valid = series.dropna()
        if valid.empty:
            skipped.append(f"{col} (all missing)")
            continue
        if float(valid.std(ddof=0)) <= 1e-12:
            skipped.append(f"{col} (zero variance)")
            continue
        selected.append(col)

    return selected, skipped


def _compute_feature_explanations(
    model: IsolationForest,
    scaled_matrix: np.ndarray,
    raw_imputed_matrix: np.ndarray,
    feature_names: List[str],
    base_decision_scores: np.ndarray,
    group_label: Optional[str] = None,
) -> Tuple[List[str], List[str], pd.DataFrame, np.ndarray]:
    """
    Explain per-observation unusual profiles within a sensor model using:
    1. Model perturbation sensitivity: change in Isolation Forest decision score when a
       feature is replaced by the sensor-group median.
    2. Standardized z-score magnitude & direction relative to that sensor group's mean.
    """
    n_rows, n_cols = scaled_matrix.shape
    medians_scaled = np.median(scaled_matrix, axis=0)
    means_raw = np.mean(raw_imputed_matrix, axis=0)
    stds_raw = np.std(raw_imputed_matrix, axis=0)
    stds_raw = np.where(stds_raw <= 1e-12, 1.0, stds_raw)

    z_scores = (raw_imputed_matrix - means_raw) / stds_raw
    abs_z = np.abs(z_scores)

    perturbation_deltas = np.zeros((n_rows, n_cols), dtype=float)
    for j in range(n_cols):
        perturbed = scaled_matrix.copy()
        perturbed[:, j] = medians_scaled[j]
        perturbed_scores = model.decision_function(perturbed)
        perturbation_deltas[:, j] = np.maximum(0.0, perturbed_scores - base_decision_scores)

    row_sums = perturbation_deltas.sum(axis=1, keepdims=True)
    z_sums = abs_z.sum(axis=1, keepdims=True)
    use_perturb = row_sums > 1e-9

    safe_row_sums = np.where(use_perturb, row_sums, 1.0)
    safe_z_sums = np.where(z_sums > 1e-9, z_sums, 1.0)
    weights_matrix = np.where(
        use_perturb,
        perturbation_deltas / safe_row_sums,
        np.where(z_sums > 1e-9, abs_z / safe_z_sums, 1.0 / max(n_cols, 1)),
    )
    rankings = np.argsort(-weights_matrix, axis=1)

    scope_text = f"{group_label} mean" if group_label else "mean"
    top_k = min(3, n_cols)
    top_features = [feature_names[int(rankings[i, 0])] for i in range(n_rows)]

    explanations: List[str] = []
    for i in range(n_rows):
        parts = []
        for idx in rankings[i, :top_k]:
            col_idx = int(idx)
            z_val = float(z_scores[i, col_idx])
            share_pct = float(weights_matrix[i, col_idx] * 100.0)
            direction = "above" if z_val >= 0 else "below"
            parts.append(f"{feature_names[col_idx]} ({z_val:+.2f}σ {direction} {scope_text}, {share_pct:.0f}% driver)")
        explanations.append("; ".join(parts))

    summary_rows: List[Dict[str, float | str]] = []
    for j, fname in enumerate(feature_names):
        summary_rows.append(
            {
                "feature": fname,
                "mean_perturbation_impact": float(np.mean(perturbation_deltas[:, j])),
                "mean_abs_z_score": float(np.mean(abs_z[:, j])),
            }
        )
    contrib_df = (
        pd.DataFrame(summary_rows)
        .sort_values(by="mean_perturbation_impact", ascending=False)
        .reset_index(drop=True)
    )
    return top_features, explanations, contrib_df, abs_z


def _score_single_group(
    group_df: pd.DataFrame,
    candidate_features: Sequence[str],
    contamination: float,
    random_state: int,
    group_label: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[str], pd.DataFrame, List[str]]:
    """Fit and score Isolation Forest on one homogeneous sensor group."""
    selected_features, skipped_notes = _select_valid_features(group_df, candidate_features)
    notes = [f"{group_label or 'Dataset'} skipped feature: {item}" for item in skipped_notes]
    out = group_df.copy()

    if len(out) < 5 or not selected_features:
        out["anomaly_label"] = 1
        out["is_anomaly"] = False
        out["anomaly_score"] = 0.0
        out["decision_function_score"] = 0.0
        out["top_contributing_feature"] = "N/A"
        out["anomaly_explanation"] = (
            "Insufficient observations or valid numeric features for Isolation Forest."
        )
        out["anomaly_model_group"] = group_label or "Combined"
        notes.append(
            f"{group_label or 'Dataset'} has fewer than 5 observations or no varying numeric features; "
            "all rows marked normal by default."
        )
        empty_contrib = pd.DataFrame(
            columns=["feature", "mean_perturbation_impact", "mean_abs_z_score", "anomaly_mean_abs_z"]
        )
        return out, selected_features, empty_contrib, notes

    raw_matrix = out[selected_features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    imputer = SimpleImputer(strategy="median")
    imputed_matrix = imputer.fit_transform(raw_matrix)

    scaler = StandardScaler()
    scaled_matrix = scaler.fit_transform(imputed_matrix)

    model = IsolationForest(
        n_estimators=200,
        contamination=float(contamination),
        random_state=int(random_state),
    )
    preds = model.fit_predict(scaled_matrix)
    decision_scores = model.decision_function(scaled_matrix)
    anomaly_scores = -decision_scores

    top_features, explanations, contrib_df, abs_z = _compute_feature_explanations(
        model=model,
        scaled_matrix=scaled_matrix,
        raw_imputed_matrix=imputed_matrix,
        feature_names=selected_features,
        base_decision_scores=decision_scores,
        group_label=group_label,
    )

    out["anomaly_label"] = preds.astype(int)
    out["is_anomaly"] = out["anomaly_label"] == -1
    out["anomaly_score"] = np.round(anomaly_scores, 5)
    out["decision_function_score"] = np.round(decision_scores, 5)
    out["top_contributing_feature"] = top_features
    out["anomaly_explanation"] = explanations
    out["anomaly_model_group"] = group_label or "Combined"

    if out["is_anomaly"].any():
        anom_mask = out["is_anomaly"].to_numpy()
        anom_abs_z = abs_z[anom_mask]
        feat_to_idx = {f: idx for idx, f in enumerate(selected_features)}
        contrib_df["anomaly_mean_abs_z"] = [
            round(float(np.mean(anom_abs_z[:, feat_to_idx[fname]])), 3)
            for fname in contrib_df["feature"]
        ]
    else:
        contrib_df["anomaly_mean_abs_z"] = 0.0

    contrib_df["mean_perturbation_impact"] = contrib_df["mean_perturbation_impact"].round(5)
    contrib_df["mean_abs_z_score"] = contrib_df["mean_abs_z_score"].round(3)
    return out, selected_features, contrib_df, notes


def _build_sensor_summary(
    scored_df: pd.DataFrame,
    group_features_map: Dict[str, List[str]],
) -> pd.DataFrame:
    """Summarize observation counts, anomaly counts, and anomaly percentages per satellite source."""
    if scored_df.empty:
        return pd.DataFrame(
            columns=[
                "satellite_source",
                "instrument",
                "model_group",
                "observations",
                "anomalies",
                "anomaly_rate_pct",
                "mean_anomaly_score",
                "features_used",
            ]
        )

    src_col = "satellite_source" if "satellite_source" in scored_df.columns else (
        "satellite" if "satellite" in scored_df.columns else None
    )
    inst_col = "instrument" if "instrument" in scored_df.columns else None

    rows = []
    if src_col and inst_col:
        grouped = scored_df.groupby([src_col, inst_col, "anomaly_model_group"], sort=False)
        for (src_val, inst_val, grp_val), sub in grouped:
            obs = int(len(sub))
            anom = int(sub["is_anomaly"].sum())
            rows.append(
                {
                    "satellite_source": str(src_val),
                    "instrument": str(inst_val),
                    "model_group": str(grp_val),
                    "observations": obs,
                    "anomalies": anom,
                    "anomaly_rate_pct": round((anom / max(obs, 1)) * 100.0, 2),
                    "mean_anomaly_score": round(float(sub["anomaly_score"].mean()), 5),
                    "features_used": ", ".join(group_features_map.get(str(grp_val), [])),
                }
            )
    else:
        for grp_val, sub in scored_df.groupby("anomaly_model_group", sort=False):
            obs = int(len(sub))
            anom = int(sub["is_anomaly"].sum())
            rows.append(
                {
                    "satellite_source": str(grp_val),
                    "instrument": str(grp_val),
                    "model_group": str(grp_val),
                    "observations": obs,
                    "anomalies": anom,
                    "anomaly_rate_pct": round((anom / max(obs, 1)) * 100.0, 2),
                    "mean_anomaly_score": round(float(sub["anomaly_score"].mean()), 5),
                    "features_used": ", ".join(group_features_map.get(str(grp_val), [])),
                }
            )

    return pd.DataFrame(rows).sort_values(by="observations", ascending=False).reset_index(drop=True)


def run_anomaly_detection(
    df: pd.DataFrame,
    feature_columns: Optional[Sequence[str]] = None,
    contamination: float = 0.05,
    random_state: int = 42,
    sensor_aware: bool = True,
) -> AnomalyDetectionResult:
    """
    Detect statistically unusual thermal observations using sensor-aware Isolation Forest.

    When `sensor_aware=True` and `feature_columns` is None, observations are partitioned
    by instrument family (VIIRS vs. MODIS) so each sensor is scored against its own physical
    distribution and radiometric scale without cross-sensor footprint bias or equating
    categorical VIIRS confidence flags with continuous MODIS confidence.
    """
    if not (0.0 < float(contamination) <= 0.5):
        raise ValueError("contamination must be in the interval (0.0, 0.5].")

    if df is None or df.empty:
        empty_df = pd.DataFrame() if df is None else df.copy()
        return AnomalyDetectionResult(
            scored_df=empty_df,
            feature_columns=[],
            n_observations=0,
            n_anomalies=0,
            contamination=float(contamination),
            feature_contribution_summary=pd.DataFrame(
                columns=["feature", "mean_perturbation_impact", "mean_abs_z_score", "anomaly_mean_abs_z"]
            ),
            sensor_summary=_build_sensor_summary(empty_df, {}),
            sensor_aware=sensor_aware,
            notes=["Empty input DataFrame; no anomaly detection performed."],
        )

    has_known_instruments = (
        sensor_aware
        and feature_columns is None
        and "instrument" in df.columns
        and df["instrument"].dropna().astype(str).str.upper().isin(["VIIRS", "MODIS"]).any()
    )

    if not has_known_instruments:
        candidates = list(feature_columns) if feature_columns is not None else list(DEFAULT_ANOMALY_FEATURES)
        scored_df, selected_features, contrib_df, notes = _score_single_group(
            group_df=df,
            candidate_features=candidates,
            contamination=float(contamination),
            random_state=int(random_state),
            group_label=None,
        )
        sensor_summary = _build_sensor_summary(scored_df, {"Combined": selected_features})
        return AnomalyDetectionResult(
            scored_df=scored_df,
            feature_columns=selected_features,
            n_observations=len(scored_df),
            n_anomalies=int(scored_df["is_anomaly"].sum()),
            contamination=float(contamination),
            feature_contribution_summary=contrib_df,
            sensor_summary=sensor_summary,
            sensor_aware=False,
            notes=notes,
        )

    # Partition by normalized instrument group (VIIRS vs MODIS vs any other)
    work_df = df.copy()
    inst_norm = work_df["instrument"].fillna("Unknown").astype(str).str.strip().str.upper()

    scored_parts: List[pd.DataFrame] = []
    contrib_parts: List[pd.DataFrame] = []
    all_notes: List[str] = []
    group_features_map: Dict[str, List[str]] = {}

    for inst_group, idx in work_df.groupby(inst_norm, sort=False).groups.items():
        group_sub = work_df.loc[idx]
        if inst_group == "VIIRS":
            cand_feats: Sequence[str] = VIIRS_ANOMALY_FEATURES
        elif inst_group == "MODIS":
            cand_feats = MODIS_ANOMALY_FEATURES
        else:
            cand_feats = VIIRS_ANOMALY_FEATURES

        scored_sub, used_feats, contrib_sub, sub_notes = _score_single_group(
            group_df=group_sub,
            candidate_features=cand_feats,
            contamination=float(contamination),
            random_state=int(random_state),
            group_label=str(inst_group),
        )
        group_features_map[str(inst_group)] = used_feats
        scored_parts.append(scored_sub)
        all_notes.extend(sub_notes)
        if not contrib_sub.empty:
            contrib_sub = contrib_sub.copy()
            contrib_sub["sensor_group"] = str(inst_group)
            contrib_sub["_weight"] = len(group_sub)
            contrib_parts.append(contrib_sub)

    # Restore original row ordering
    scored_df = pd.concat(scored_parts, axis=0).loc[work_df.index].reset_index(drop=True)

    # Weighted aggregate feature contribution summary across sensor models
    if contrib_parts:
        combined_c = pd.concat(contrib_parts, ignore_index=True)
        agg_rows = []
        for fname, fgrp in combined_c.groupby("feature"):
            weights = fgrp["_weight"].to_numpy(dtype=float)
            w_sum = max(float(weights.sum()), 1.0)
            agg_rows.append(
                {
                    "feature": fname,
                    "mean_perturbation_impact": round(
                        float(np.sum(fgrp["mean_perturbation_impact"] * weights) / w_sum), 5
                    ),
                    "mean_abs_z_score": round(
                        float(np.sum(fgrp["mean_abs_z_score"] * weights) / w_sum), 3
                    ),
                    "anomaly_mean_abs_z": round(
                        float(np.sum(fgrp["anomaly_mean_abs_z"] * weights) / w_sum), 3
                    ),
                }
            )
        feature_contrib = (
            pd.DataFrame(agg_rows)
            .sort_values(by="mean_perturbation_impact", ascending=False)
            .reset_index(drop=True)
        )
    else:
        feature_contrib = pd.DataFrame(
            columns=["feature", "mean_perturbation_impact", "mean_abs_z_score", "anomaly_mean_abs_z"]
        )

    # Union of used features across models preserving readable order
    used_union: List[str] = []
    for feats in group_features_map.values():
        for f in feats:
            if f not in used_union:
                used_union.append(f)

    sensor_summary = _build_sensor_summary(scored_df, group_features_map)

    return AnomalyDetectionResult(
        scored_df=scored_df,
        feature_columns=used_union,
        n_observations=len(scored_df),
        n_anomalies=int(scored_df["is_anomaly"].sum()),
        contamination=float(contamination),
        feature_contribution_summary=feature_contrib,
        sensor_summary=sensor_summary,
        sensor_aware=True,
        notes=all_notes,
    )
