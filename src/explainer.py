"""Explainable AI module using SHAP TreeExplainer.

Computes per-feature Shapley contributions, renders SHAP waterfall charts
(both Matplotlib PNG for PDF reporting and Plotly for interactive Streamlit UI),
and translates acoustic biomarker deviations into plain-English clinical drivers.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.feature_extractor import FEATURE_METADATA, FEATURE_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


@dataclass
class ExplanationResult:
    """Structured SHAP explanation for a single patient screening."""

    probability: float
    risk_tier: str
    base_value: float
    output_space: str  # "probability" or "log_odds"
    shap_values: Dict[str, float]
    raw_features: Dict[str, float]
    drivers: List[Dict[str, Any]]
    summary_text: str


def classify_risk_tier(
    probability: float, low_max: float = 0.40, moderate_max: float = 0.70
) -> str:
    """Map risk probability in [0, 1] to clinical screening tier."""
    if probability < low_max:
        return "Low Risk"
    if probability < moderate_max:
        return "Moderate Risk — Follow-Up / Quiet Retake Recommended"
    return "Elevated Risk — Neurological Evaluation Advised"


def _extract_positive_class_shap(
    explainer: shap.TreeExplainer, X_scaled: pd.DataFrame
) -> Tuple[np.ndarray, float, str]:
    """Normalize SHAP values & expected_value across RF/ET/GB/XGB/LGBM TreeExplainer outputs."""
    raw_sv = explainer.shap_values(X_scaled)
    ev = explainer.expected_value

    if isinstance(raw_sv, list):
        sv = np.asarray(raw_sv[1][0], dtype=float)
        base = float(ev[1]) if hasattr(ev, "__len__") and len(ev) > 1 else float(np.ravel(ev)[0])
        space = "probability"
    else:
        arr = np.asarray(raw_sv, dtype=float)
        if arr.ndim == 3:
            # shape (n_samples, n_features, 2) -> class 1
            sv = arr[0, :, 1]
            base = float(ev[1]) if hasattr(ev, "__len__") and len(ev) > 1 else float(np.ravel(ev)[0])
            space = "probability"
        else:
            # shape (n_samples, n_features) -> margin/log-odds for GB/XGB/LGBM
            sv = arr[0, :]
            base = float(np.ravel(ev)[0])
            space = "log_odds"

    return sv, base, space


def _format_feature_value(feat: str, val: float) -> str:
    """Human-friendly numeric formatting based on feature scale."""
    if feat == "jitter_abs":
        return f"{val * 1e6:.1f} us ({val:.6f} s)"
    if feat in {"fo_hz", "hnr"}:
        return f"{val:.2f}"
    if feat == "shimmer_db":
        return f"{val:.3f}"
    return f"{val:.5f} ({val * 100:.2f}%)"


def _biomarker_status(feat: str, val: float, meta: Dict[str, Any]) -> str:
    """Compare raw biomarker against clinical healthy reference interval."""
    low, high = meta["healthy_range"]
    direction = meta["pd_direction"]
    if direction == "higher":
        if val > high * 1.25:
            return "Elevated"
        if val > high:
            return "Borderline High"
        return "Normal"
    if feat == "hnr":
        if val < low - 2.0:
            return "Reduced"
        if val < low:
            return "Borderline Low"
        return "Normal"
    # fo_hz
    if val < low:
        return "Low"
    if val > high:
        return "High"
    return "Normal"


class VoiceScreeningExplainer:
    """Loads serialized model artifacts and produces SHAP & clinical explanations."""

    def __init__(self, models_dir: Path = DEFAULT_MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.model = joblib.load(self.models_dir / "best_model.pkl")
        self.scaler = joblib.load(self.models_dir / "scaler.pkl")
        with open(self.models_dir / "feature_config.json", "r", encoding="utf-8") as f:
            self.feature_config = json.load(f)

        self.feature_order: List[str] = self.feature_config.get("feature_order", FEATURE_NAMES)
        self.model_features: List[str] = self.feature_config.get(
            "model_features", self.feature_order
        )
        self.thresholds = self.feature_config.get(
            "risk_thresholds", {"low_max": 0.40, "moderate_max": 0.70}
        )
        self.explainer = shap.TreeExplainer(self.model)

    def predict_and_explain(self, features: Dict[str, float]) -> ExplanationResult:
        """Run scaled inference and SHAP TreeExplainer attribution for one recording."""
        row_values = [float(features[k]) for k in self.model_features]
        X_raw = pd.DataFrame([row_values], columns=self.model_features)
        X_scaled = pd.DataFrame(self.scaler.transform(X_raw), columns=self.model_features)

        prob = float(self.model.predict_proba(X_scaled)[:, 1][0])
        tier = classify_risk_tier(
            prob,
            low_max=float(self.thresholds.get("low_max", 0.40)),
            moderate_max=float(self.thresholds.get("moderate_max", 0.70)),
        )

        sv, base_val, space = _extract_positive_class_shap(self.explainer, X_scaled)
        model_shap = {feat: float(val) for feat, val in zip(self.model_features, sv)}
        shap_dict = {feat: model_shap.get(feat, 0.0) for feat in self.feature_order}

        # Build plain-English clinical drivers sorted by |SHAP| descending
        drivers: List[Dict[str, Any]] = []
        feat_meta_map = self.feature_config.get("features", FEATURE_METADATA)

        for feat, shap_val in sorted(shap_dict.items(), key=lambda kv: abs(kv[1]), reverse=True):
            meta = feat_meta_map.get(feat, FEATURE_METADATA[feat])
            val = float(features[feat])
            low, high = meta["healthy_range"]
            status = _biomarker_status(feat, val, meta)

            if feat not in self.model_features:
                direction = "neutral"
                detail = (
                    f"{meta['display_name']} is {_format_feature_value(feat, val)} "
                    f"(reference [{low}, {high}] {meta['unit']}) — reported for pitch context "
                    "and excluded from risk scoring to avoid male-vs-female F0 bias."
                )
            elif shap_val > 0:
                direction = "risk_increasing"
                if status in {"Elevated", "Borderline High"}:
                    detail = (
                        f"{meta['display_name']} is {_format_feature_value(feat, val)} "
                        f"(healthy upper bound {high}), indicating increased vocal perturbation "
                        f"(+{shap_val:.3f} SHAP impact)."
                    )
                elif status in {"Reduced", "Borderline Low", "Low"}:
                    detail = (
                        f"{meta['display_name']} is {_format_feature_value(feat, val)} "
                        f"(below healthy lower bound {low} {meta['unit']}), contributing to "
                        f"elevated screening risk (+{shap_val:.3f} SHAP impact)."
                    )
                else:
                    detail = (
                        f"{meta['display_name']} is {_format_feature_value(feat, val)}, which "
                        f"interacts with other acoustic cues to nudge risk upward (+{shap_val:.3f} SHAP)."
                    )
            else:
                direction = "protective"
                detail = (
                    f"{meta['display_name']} is {_format_feature_value(feat, val)} "
                    f"(within healthy reference [{low}, {high}] {meta['unit']}), acting as a "
                    f"protective stabilizing signal ({shap_val:.3f} SHAP)."
                )

            drivers.append(
                {
                    "feature": feat,
                    "display_name": meta["display_name"],
                    "short_name": meta.get("short_name", meta["display_name"]),
                    "value": val,
                    "formatted_value": _format_feature_value(feat, val),
                    "unit": meta["unit"],
                    "healthy_range": [float(low), float(high)],
                    "status": status,
                    "shap_impact": float(shap_val),
                    "direction": direction,
                    "explanation_text": detail,
                }
            )

        top_risk = [d for d in drivers if d["shap_impact"] > 0][:2]
        top_prot = [d for d in drivers if d["shap_impact"] < 0][:2]
        risk_str = ", ".join(d["short_name"] for d in top_risk) if top_risk else "none"
        prot_str = ", ".join(d["short_name"] for d in top_prot) if top_prot else "none"
        summary_text = (
            f"Screening estimate: {prob * 100:.1f}% ({tier}). "
            f"Primary risk-elevating acoustic cues: {risk_str}. "
            f"Primary stabilizing cues: {prot_str}."
        )

        return ExplanationResult(
            probability=prob,
            risk_tier=tier,
            base_value=base_val,
            output_space=space,
            shap_values=shap_dict,
            raw_features={k: float(features[k]) for k in self.feature_order},
            drivers=drivers,
            summary_text=summary_text,
        )


def build_waterfall_plotly(result: ExplanationResult) -> go.Figure:
    """Create an interactive Plotly waterfall chart of SHAP feature contributions."""
    ordered = sorted(result.shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True)
    # Reverse so largest drivers appear at top of horizontal waterfall or standard sequential waterfall
    names = [FEATURE_METADATA[k]["short_name"] for k, _ in ordered]
    vals = [float(v) for _, v in ordered]
    raw_texts = [f"{k}: {result.raw_features[k]:.4g} (SHAP {v:+.4f})" for k, v in ordered]

    measures = ["absolute"] + ["relative"] * len(vals) + ["total"]
    x_labels = ["Cohort Baseline"] + names + ["Final Output"]
    total_val = result.base_value + sum(vals)
    y_vals = [result.base_value] + vals + [total_val]
    texts = (
        [f"{result.base_value:.3f}"]
        + [f"{v:+.4f}" for v in vals]
        + [f"{total_val:.3f}"]
    )
    hover = (
        [f"Baseline expected output: {result.base_value:.4f}"]
        + raw_texts
        + [f"Model PD probability: {result.probability * 100:.1f}%"]
    )

    fig = go.Figure(
        go.Waterfall(
            name="SHAP",
            orientation="v",
            measure=measures,
            x=x_labels,
            y=y_vals,
            text=texts,
            textposition="outside",
            hovertext=hover,
            hoverinfo="text",
            connector={"line": {"color": "rgba(148, 163, 184, 0.5)"}},
            increasing={"marker": {"color": "#ef4444"}},
            decreasing={"marker": {"color": "#10b981"}},
            totals={"marker": {"color": "#3b82f6"}},
        )
    )
    unit_label = "Probability Contribution" if result.output_space == "probability" else "Log-Odds Contribution"
    fig.update_layout(
        title=f"SHAP Feature Attribution Waterfall ({unit_label})",
        yaxis_title=unit_label,
        xaxis_tickangle=-35,
        height=440,
        margin=dict(l=40, r=20, t=55, b=95),
        template="plotly_white",
    )
    return fig


def render_waterfall_png(result: ExplanationResult) -> bytes:
    """Render a high-DPI Matplotlib horizontal SHAP attribution chart as PNG bytes for PDF export."""
    ordered = sorted(result.shap_values.items(), key=lambda kv: abs(kv[1]))
    labels = [
        f"{FEATURE_METADATA[k]['short_name']} ({result.raw_features[k]:.4g})"
        for k, _ in ordered
    ]
    vals = [float(v) for _, v in ordered]
    colors = ["#dc2626" if v >= 0 else "#059669" for v in vals]

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=180)
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, height=0.68, edgecolor="none")
    ax.axvline(0.0, color="#334155", linewidth=1.0, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("SHAP Impact on PD Screening Risk (+ increases risk, - lowers risk)", fontsize=9)
    ax.set_title(
        f"SHAP Acoustic Biomarker Drivers (Baseline={result.base_value:.3f}, PD Risk={result.probability*100:.1f}%)",
        fontsize=10,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", alpha=0.25)
    for bar, v in zip(bars, vals):
        offset = 0.002 if v >= 0 else -0.002
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.3f}", va="center", ha=ha, fontsize=7.5)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180)
    plt.close(fig)
    buf.seek(0)
    return buf.read()
