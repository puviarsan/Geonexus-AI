"""Unsupervised anomaly detection using Isolation Forest with feature-level explanations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

DEFAULT_ANOMALY_FEATURES: Tuple[str, ...] = (
    "brightness",
    "frp",
    "confidence_numeric",
    "bright_t31",
)


@dataclass
class AnomalyDetectionResult:
    """Outputs, feature explanations, and documented model limitations."""

    scored_df: pd.DataFrame
    feature_columns: List[str]
    n_observations: int
    n_anomalies: int
    contamination: float
    feature_contribution_summary: pd.DataFrame
    notes: List[str] = field(default_factory=list)
    scientific_disclaimer: str = (
        "Model-flagged anomalies represent statistical outliers in satellite thermal "
        "measurements (brightness, FRP, confidence) relative to the loaded dataset. "
        "They are NOT confirmed wildfires or verified environmental emergencies."
    )
    model_limitations: List[str] = field(
        default_factory=lambda: [
            "Isolation Forest is unsupervised; without verified ground-truth labels, precision, recall, and F1 cannot be computed.",
            "The contamination hyperparameter controls the expected outlier proportion rather than physical fire severity.",
            "MODIS (1 km nominal) and VIIRS (375 m nominal) have different pixel footprints and confidence encodings.",
            "Cloud cover, solar glint, industrial gas flares, and volcanic activity can produce elevated thermal signatures.",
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
) -> Tuple[List[str], List[str], pd.DataFrame]:
    """
    Explain per-observation unusual profiles using:
    1. Model perturbation sensitivity: change in Isolation Forest decision score when a
       feature is replaced by the dataset median (0 in standardized space).
    2. Standardized z-score magnitude & direction relative to the dataset mean.
    """
    n_rows, n_cols = scaled_matrix.shape
    medians_scaled = np.median(scaled_matrix, axis=0)
    means_raw = np.mean(raw_imputed_matrix, axis=0)
    stds_raw = np.std(raw_imputed_matrix, axis=0)
    stds_raw = np.where(stds_raw <= 1e-12, 1.0, stds_raw)

    z_scores = (raw_imputed_matrix - means_raw) / stds_raw

    # Positive delta means replacing feature j with median increases decision_function
    # (makes the point look MORE normal), so feature j contributed to its anomaly score.
    perturbation_deltas = np.zeros((n_rows, n_cols), dtype=float)
    for j in range(n_cols):
        perturbed = scaled_matrix.copy()
        perturbed[:, j] = medians_scaled[j]
        perturbed_scores = model.decision_function(perturbed)
        perturbation_deltas[:, j] = np.maximum(0.0, perturbed_scores - base_decision_scores)

    # Fallback combined importance if perturbation deltas are all zero for a row
    abs_z = np.abs(z_scores)

    top_features: List[str] = []
    explanations: List[str] = []

    for i in range(n_rows):
        row_deltas = perturbation_deltas[i]
        if float(row_deltas.sum()) > 1e-9:
            weights = row_deltas / row_deltas.sum()
            ranking = np.argsort(-weights)
        else:
            row_z = abs_z[i]
            total_z = float(row_z.sum())
            weights = row_z / total_z if total_z > 1e-9 else np.ones(n_cols) / n_cols
            ranking = np.argsort(-weights)

        top_idx = int(ranking[0])
        top_features.append(feature_names[top_idx])

        parts = []
        for idx in ranking[: min(3, n_cols)]:
            fname = feature_names[int(idx)]
            z_val = float(z_scores[i, int(idx)])
            share_pct = float(weights[int(idx)] * 100.0)
            direction = "above" if z_val >= 0 else "below"
            parts.append(f"{fname} ({z_val:+.2f}σ {direction} mean, {share_pct:.0f}% driver)")
        explanations.append("; ".join(parts))

    # Global summary across flagged anomalies (populated cleanly)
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
    return top_features, explanations, contrib_df


def run_anomaly_detection(
    df: pd.DataFrame,
    feature_columns: Optional[Sequence[str]] = None,
    contamination: float = 0.05,
    random_state: int = 42,
) -> AnomalyDetectionResult:
    """
    Detect statistically unusual thermal observations using Isolation Forest.

    Args:
        df: Cleaned observation DataFrame.
        feature_columns: Numeric feature columns to use (defaults to brightness, frp,
            confidence_numeric, bright_t31). Target/clustering labels are never included
            to avoid leakage.
        contamination: Expected proportion of anomalies in (0.0, 0.5].
        random_state: Deterministic random seed.

    Returns:
        AnomalyDetectionResult with scored DataFrame, per-row explanations, and limitations.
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
                columns=["feature", "mean_perturbation_impact", "mean_abs_z_score"]
            ),
            notes=["Empty input DataFrame; no anomaly detection performed."],
        )

    candidates = list(feature_columns) if feature_columns is not None else list(DEFAULT_ANOMALY_FEATURES)
    selected_features, skipped_notes = _select_valid_features(df, candidates)
    notes: List[str] = [f"Skipped feature: {item}" for item in skipped_notes]

    result_df = df.copy()

    if len(result_df) < 5 or not selected_features:
        result_df["anomaly_label"] = 1
        result_df["is_anomaly"] = False
        result_df["anomaly_score"] = 0.0
        result_df["decision_function_score"] = 0.0
        result_df["top_contributing_feature"] = "N/A"
        result_df["anomaly_explanation"] = (
            "Insufficient observations or valid numeric features for Isolation Forest."
        )
        notes.append(
            "Dataset has fewer than 5 observations or no varying numeric features; "
            "all rows marked normal by default."
        )
        return AnomalyDetectionResult(
            scored_df=result_df,
            feature_columns=selected_features,
            n_observations=len(result_df),
            n_anomalies=0,
            contamination=float(contamination),
            feature_contribution_summary=pd.DataFrame(
                columns=["feature", "mean_perturbation_impact", "mean_abs_z_score"]
            ),
            notes=notes,
        )

    # Build numeric feature matrix without any target or cluster-label leakage
    raw_matrix = result_df[selected_features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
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
    # Invert decision_function so higher anomaly_score means more unusual
    anomaly_scores = -decision_scores

    top_features, explanations, contrib_df = _compute_feature_explanations(
        model=model,
        scaled_matrix=scaled_matrix,
        raw_imputed_matrix=imputed_matrix,
        feature_names=selected_features,
        base_decision_scores=decision_scores,
    )

    result_df["anomaly_label"] = preds.astype(int)
    result_df["is_anomaly"] = result_df["anomaly_label"] == -1
    result_df["anomaly_score"] = np.round(anomaly_scores, 5)
    result_df["decision_function_score"] = np.round(decision_scores, 5)
    result_df["top_contributing_feature"] = top_features
    result_df["anomaly_explanation"] = explanations

    # Compute anomaly-specific feature impact summary when anomalies exist
    if result_df["is_anomaly"].any():
        anom_mask = result_df["is_anomaly"].to_numpy()
        anom_raw = imputed_matrix[anom_mask]
        full_means = np.mean(imputed_matrix, axis=0)
        full_stds = np.where(np.std(imputed_matrix, axis=0) <= 1e-12, 1.0, np.std(imputed_matrix, axis=0))
        anom_abs_z = np.abs((anom_raw - full_means) / full_stds)
        contrib_df["anomaly_mean_abs_z"] = [
            round(float(np.mean(anom_abs_z[:, j])), 3) for j in range(len(selected_features))
        ]
    else:
        contrib_df["anomaly_mean_abs_z"] = 0.0

    contrib_df["mean_perturbation_impact"] = contrib_df["mean_perturbation_impact"].round(5)
    contrib_df["mean_abs_z_score"] = contrib_df["mean_abs_z_score"].round(3)

    n_anomalies = int(result_df["is_anomaly"].sum())
    return AnomalyDetectionResult(
        scored_df=result_df,
        feature_columns=selected_features,
        n_observations=len(result_df),
        n_anomalies=n_anomalies,
        contamination=float(contamination),
        feature_contribution_summary=contrib_df,
        notes=notes,
    )
