"""Anti-leakage ML training, SMOTE pipeline, benchmarking, and artifact export.

Uses StratifiedGroupKFold (grouped by ``subject_id``) with RobustScaler and
SMOTE strictly inside each fold pipeline so zero subject or scaling leakage
occurs. Benchmarks 6 models, selects the winning TreeExplainer-compatible
classifier, and exports ``best_model.pkl``, ``scaler.pkl``,
``feature_config.json``, and ``metrics_summary.json``.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from src.dataset_harmonizer import (
    DEFAULT_PROCESSED_PATH,
    harmonize_all,
    summarize_master_dataset,
)
from src.feature_extractor import FEATURE_METADATA, FEATURE_NAMES

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

PRIMARY_TRAIN_SOURCES = {"oxford", "sakar", "uams_wav", "mdvr_kcl_wav"}
TREE_EXPLAINER_COMPATIBLE = {
    "Random Forest",
    "Extra Trees",
    "Gradient Boosting",
    "XGBoost",
    "LightGBM",
}


def _build_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """Instantiate candidate classifiers for benchmarking."""
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1500, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=8,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.04,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=150,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.04,
            min_child_samples=15,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1,
        ),
    }


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 80) -> Tuple[List[float], List[float]]:
    """Downsample ROC/PR curve arrays cleanly for compact JSON serialization."""
    if len(x) <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 5) for i in idx]


def _evaluate_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    estimator: Any,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run leakage-free StratifiedGroupKFold CV with RobustScaler + SMOTE inside each fold."""
    cv = StratifiedGroupKFold(n_splits=n_splits)
    oof_probs = np.zeros(len(y), dtype=float)

    fold_metrics: Dict[str, List[float]] = {
        "roc_auc": [],
        "pr_auc": [],
        "f1": [],
        "accuracy": [],
        "balanced_accuracy": [],
        "sensitivity": [],
        "specificity": [],
        "precision": [],
    }

    for train_idx, val_idx in cv.split(X, y, groups):
        pipe = ImbPipeline(
            steps=[
                ("scaler", RobustScaler()),
                ("smote", SMOTE(random_state=random_state)),
                ("clf", clone(estimator)),
            ]
        )
        pipe.fit(X.iloc[train_idx], y[train_idx])
        probs = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)
        y_val = y[val_idx]

        oof_probs[val_idx] = probs
        tn, fp, fn, tp = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        fold_metrics["roc_auc"].append(float(roc_auc_score(y_val, probs)))
        fold_metrics["pr_auc"].append(float(average_precision_score(y_val, probs)))
        fold_metrics["f1"].append(float(f1_score(y_val, preds, zero_division=0)))
        fold_metrics["accuracy"].append(float(accuracy_score(y_val, preds)))
        fold_metrics["balanced_accuracy"].append(float(balanced_accuracy_score(y_val, preds)))
        fold_metrics["sensitivity"].append(float(recall_score(y_val, preds, zero_division=0)))
        fold_metrics["specificity"].append(spec)
        fold_metrics["precision"].append(float(precision_score(y_val, preds, zero_division=0)))

    oof_preds = (oof_probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, oof_preds, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y, oof_probs)
    prec_c, rec_c, _ = precision_recall_curve(y, oof_probs)
    fpr_s, tpr_s = _downsample_curve(fpr, tpr)
    rec_s, prec_s = _downsample_curve(rec_c[::-1], prec_c[::-1])

    summary = {f"{k}_mean": round(float(np.mean(v)), 4) for k, v in fold_metrics.items()}
    summary.update({f"{k}_std": round(float(np.std(v)), 4) for k, v in fold_metrics.items()})
    summary["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    summary["roc_curve"] = {"fpr": fpr_s, "tpr": tpr_s}
    summary["pr_curve"] = {"recall": rec_s, "precision": prec_s}
    return summary


def train_and_export(
    master_csv_path: Path = DEFAULT_PROCESSED_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train, benchmark, select, and export the winning Parkinson's voice classifier."""
    if not master_csv_path.exists():
        master_df = harmonize_all(output_path=master_csv_path)
    else:
        master_df = pd.read_csv(master_csv_path)

    dataset_summary = summarize_master_dataset(master_df)

    # Primary binary sustained-/a/ classification cohort (all 12 Praat features present)
    train_df = master_df[
        master_df["dataset_source"].isin(PRIMARY_TRAIN_SOURCES)
        & (master_df["task_type"] == "sustained_vowel")
    ].dropna(subset=FEATURE_NAMES + ["label", "subject_id"]).reset_index(drop=True)

    if train_df.empty:
        raise RuntimeError("No training rows available after filtering primary sustained-vowel cohorts.")

    X = train_df[FEATURE_NAMES].copy()
    y = train_df["label"].astype(int).to_numpy()
    groups = train_df["subject_id"].astype(str).to_numpy()

    candidates = _build_candidate_models(random_state=random_state)
    benchmarks: Dict[str, Dict[str, Any]] = {}

    for name, est in candidates.items():
        logger.info("Evaluating %s via 5-fold StratifiedGroupKFold...", name)
        benchmarks[name] = _evaluate_cv(X, y, groups, est, n_splits=5, random_state=random_state)

    # Select winning TreeExplainer-compatible classifier by CV ROC-AUC (F1 tie-break)
    eligible = [n for n in benchmarks if n in TREE_EXPLAINER_COMPATIBLE]
    best_name = max(
        eligible,
        key=lambda n: (benchmarks[n]["roc_auc_mean"], benchmarks[n]["f1_mean"]),
    )
    best_estimator = clone(candidates[best_name])

    # Fit final RobustScaler + SMOTE + winning model on full training cohort
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_scaled, y)
    X_res_df = pd.DataFrame(X_res, columns=FEATURE_NAMES)
    best_estimator.fit(X_res_df, y_res)

    # Feature importances from winning tree classifier
    raw_imp = getattr(best_estimator, "feature_importances_", None)
    if raw_imp is not None:
        total_imp = float(np.sum(raw_imp)) or 1.0
        feature_importances = {
            feat: round(float(val / total_imp), 4)
            for feat, val in zip(FEATURE_NAMES, raw_imp)
        }
    else:
        feature_importances = {feat: round(1.0 / len(FEATURE_NAMES), 4) for feat in FEATURE_NAMES}

    # Auxiliary evaluations on Telemonitoring (PD sensitivity) & Istanbul sustained vowels
    auxiliary_eval: Dict[str, Any] = {}
    fo_median = float(X["fo_hz"].median())

    tel_df = master_df[master_df["dataset_source"] == "telemonitoring"].copy()
    if not tel_df.empty:
        tel_X = tel_df[FEATURE_NAMES].copy()
        tel_X["fo_hz"] = tel_X["fo_hz"].fillna(fo_median)
        tel_probs = best_estimator.predict_proba(pd.DataFrame(scaler.transform(tel_X), columns=FEATURE_NAMES))[:, 1]
        auxiliary_eval["telemonitoring_pd_cohort"] = {
            "samples": int(len(tel_df)),
            "subjects": int(tel_df["subject_id"].nunique()),
            "predicted_pd_rate": round(float(np.mean(tel_probs >= 0.5)), 4),
            "mean_risk_probability": round(float(np.mean(tel_probs)), 4),
        }

    ist_v_df = master_df[
        (master_df["dataset_source"] == "istanbul") & (master_df["task_type"] == "sustained_vowel")
    ].dropna(subset=FEATURE_NAMES + ["label"])
    if not ist_v_df.empty:
        ist_X = pd.DataFrame(scaler.transform(ist_v_df[FEATURE_NAMES]), columns=FEATURE_NAMES)
        ist_probs = best_estimator.predict_proba(ist_X)[:, 1]
        ist_y = ist_v_df["label"].astype(int).to_numpy()
        auxiliary_eval["istanbul_sustained_vowels"] = {
            "samples": int(len(ist_v_df)),
            "subjects": int(ist_v_df["subject_id"].nunique()),
            "roc_auc": round(float(roc_auc_score(ist_y, ist_probs)), 4),
            "f1": round(float(f1_score(ist_y, (ist_probs >= 0.5).astype(int))), 4),
        }

    # Compute cohort medians (HC vs PD) for radar/clinical comparisons
    hc_medians = {
        f: round(float(train_df.loc[train_df["label"] == 0, f].median()), 6) for f in FEATURE_NAMES
    }
    pd_medians = {
        f: round(float(train_df.loc[train_df["label"] == 1, f].median()), 6) for f in FEATURE_NAMES
    }
    cohort_iqr = {
        f: {
            "q25": round(float(train_df[f].quantile(0.25)), 6),
            "median": round(float(train_df[f].median()), 6),
            "q75": round(float(train_df[f].quantile(0.75)), 6),
        }
        for f in FEATURE_NAMES
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_estimator, models_dir / "best_model.pkl")
    joblib.dump(scaler, models_dir / "scaler.pkl")

    feature_config = {
        "feature_order": FEATURE_NAMES,
        "risk_thresholds": {"low_max": 0.35, "moderate_max": 0.65},
        "features": FEATURE_METADATA,
        "cohort_reference": {
            "hc_medians": hc_medians,
            "pd_medians": pd_medians,
            "overall_iqr": cohort_iqr,
        },
    }
    with open(models_dir / "feature_config.json", "w", encoding="utf-8") as f:
        json.dump(feature_config, f, indent=2)

    metrics_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cv_strategy": "StratifiedGroupKFold (5 splits, grouped by subject_id, SMOTE inside fold)",
        "winning_model": best_name,
        "training_cohort": {
            "sources": sorted(list(PRIMARY_TRAIN_SOURCES & set(train_df["dataset_source"].unique()))),
            "samples": int(len(train_df)),
            "subjects": int(train_df["subject_id"].nunique()),
            "pd_samples": int((y == 1).sum()),
            "hc_samples": int((y == 0).sum()),
            "smote_resampled_samples": int(len(y_res)),
        },
        "all_harmonized_datasets": dataset_summary,
        "benchmarks": benchmarks,
        "winning_feature_importances": feature_importances,
        "auxiliary_evaluations": auxiliary_eval,
    }
    with open(models_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    return metrics_summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    summary = train_and_export()
    win = summary["winning_model"]
    print(f"Winning model: {win}")
    for mname, m in summary["benchmarks"].items():
        print(
            f"  {mname:20s} | ROC-AUC={m['roc_auc_mean']:.4f}±{m['roc_auc_std']:.4f} "
            f"| F1={m['f1_mean']:.4f} | BalAcc={m['balanced_accuracy_mean']:.4f} "
            f"| Sens={m['sensitivity_mean']:.4f} | Spec={m['specificity_mean']:.4f}"
        )
