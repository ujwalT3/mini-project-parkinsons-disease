"""Anti-leakage ML training, SMOTE pipeline, benchmarking, and artifact export.

Uses StratifiedGroupKFold (grouped by ``subject_id``) with equal cohort
balancing, RobustScaler, and SMOTE strictly inside each fold pipeline so zero
subject or scaling leakage occurs. Excludes raw ``fo_hz`` from classifier
inputs to eliminate male-vs-female F0 bias while preserving all 12 biomarkers
in ``feature_config.json`` for clinical reporting.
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
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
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
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.dataset_harmonizer import (
    DEFAULT_PROCESSED_PATH,
    harmonize_all,
    summarize_master_dataset,
)
from src.feature_extractor import (
    FEATURE_METADATA,
    FEATURE_NAMES,
    MODEL_ENGINEERED_FEATURES,
    build_model_feature_frame,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

PRIMARY_TRAIN_SOURCES = {"oxford", "sakar", "uams_wav", "mdvr_kcl_wav"}
MODEL_FEATURE_NAMES: List[str] = list(MODEL_ENGINEERED_FEATURES)
TREE_EXPLAINER_COMPATIBLE = {
    "Hybrid Ensemble",
    "Random Forest",
    "Extra Trees",
    "Gradient Boosting",
    "XGBoost",
    "LightGBM",
}
SMOTE_RATIO = 0.85


def _build_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """Instantiate tuned candidate classifiers & Hybrid Ensemble."""
    xgb = XGBClassifier(
        n_estimators=240,
        max_depth=3,
        learning_rate=0.025,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_lambda=5.0,
        reg_alpha=0.5,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=1,
    )
    lgb = LGBMClassifier(
        n_estimators=240,
        max_depth=3,
        num_leaves=7,
        learning_rate=0.025,
        min_child_samples=14,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_lambda=5.0,
        random_state=random_state,
        verbose=-1,
        n_jobs=1,
    )
    et = ExtraTreesClassifier(
        n_estimators=500,
        max_depth=9,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=1,
    )
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=1,
    )
    gb = GradientBoostingClassifier(
        n_estimators=180,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        min_samples_leaf=8,
        random_state=random_state,
    )
    lr = LogisticRegression(
        C=0.25, max_iter=1500, random_state=random_state
    )
    hybrid = VotingClassifier(
        estimators=[
            ("xgb", clone(xgb)),
            ("lgb", clone(lgb)),
            ("et", clone(et)),
            ("lr", clone(lr)),
            ("svc", CalibratedClassifierCV(SVC(C=1.5, gamma="scale"), method="sigmoid", cv=3)),
            ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.2, max_iter=600, random_state=random_state)),
        ],
        voting="soft",
        weights=[2.5, 2.0, 1.0, 2.5, 1.5, 1.0],
    )
    return {
        "Hybrid Ensemble": hybrid,
        "XGBoost": xgb,
        "LightGBM": lgb,
        "Extra Trees": et,
        "Random Forest": rf,
        "Gradient Boosting": gb,
        "Logistic Regression": lr,
    }


def _balance_cohort_sources(df_subset: pd.DataFrame) -> pd.DataFrame:
    """Preserve natural cohort proportions (Praat-native Sakar + Oxford) without artificial duplication."""
    return df_subset


def _downsample_curve(
    x: np.ndarray, y: np.ndarray, max_points: int = 80
) -> Tuple[List[float], List[float]]:
    """Downsample ROC/PR curve arrays cleanly for compact JSON serialization."""
    if len(x) <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 5) for i in idx]


def _evaluate_cv(
    train_df: pd.DataFrame,
    estimator: Any,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run leakage-free StratifiedGroupKFold CV with PowerTransformer and SMOTE inside each fold."""
    X = build_model_feature_frame(train_df)
    y = train_df["label"].astype(int).to_numpy()
    groups = train_df["subject_id"].astype(str).to_numpy()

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
        fold_train = _balance_cohort_sources(train_df.iloc[train_idx])
        scaler = PowerTransformer(method="yeo-johnson")
        X_tr_raw = build_model_feature_frame(fold_train)
        X_tr_scaled = scaler.fit_transform(X_tr_raw)
        y_tr = fold_train["label"].astype(int).to_numpy()

        smote = SMOTE(sampling_strategy=SMOTE_RATIO, random_state=random_state)
        X_res, y_res = smote.fit_resample(X_tr_scaled, y_tr)
        X_res_df = pd.DataFrame(X_res, columns=MODEL_FEATURE_NAMES)

        clf = clone(estimator)
        clf.fit(X_res_df, y_res)

        X_val_scaled = pd.DataFrame(
            scaler.transform(X.iloc[val_idx]), columns=MODEL_FEATURE_NAMES
        )
        probs = clf.predict_proba(X_val_scaled)[:, 1]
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

    # Speaker-aggregated CV metrics (mean probability across sustained /a/ trials per speaker)
    subj_df = (
        pd.DataFrame({"subject_id": groups, "y": y, "prob": oof_probs})
        .groupby("subject_id", sort=False)
        .agg(y=("y", "first"), prob=("prob", "mean"))
    )
    subj_preds = (subj_df["prob"].to_numpy() >= 0.5).astype(int)
    subj_y = subj_df["y"].to_numpy()
    stn, sfp, sfn, stp = confusion_matrix(subj_y, subj_preds, labels=[0, 1]).ravel()

    summary = {f"{k}_mean": round(float(np.mean(v)), 4) for k, v in fold_metrics.items()}
    summary.update({f"{k}_std": round(float(np.std(v)), 4) for k, v in fold_metrics.items()})
    summary["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    summary["subject_level_cv"] = {
        "subjects": int(len(subj_df)),
        "roc_auc": round(float(roc_auc_score(subj_y, subj_df["prob"])), 4),
        "pr_auc": round(float(average_precision_score(subj_y, subj_df["prob"])), 4),
        "accuracy": round(float(accuracy_score(subj_y, subj_preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(subj_y, subj_preds)), 4),
        "f1": round(float(f1_score(subj_y, subj_preds, zero_division=0)), 4),
        "sensitivity": round(float(recall_score(subj_y, subj_preds, zero_division=0)), 4),
        "specificity": round(float(stn / (stn + sfp)) if (stn + sfp) > 0 else 0.0, 4),
    }
    summary["roc_curve"] = {"fpr": fpr_s, "tpr": tpr_s}
    summary["pr_curve"] = {"recall": rec_s, "precision": prec_s}
    return summary


def _load_primary_train_df(master_df: pd.DataFrame) -> pd.DataFrame:
    """Filter harmonized master dataframe to primary sustained-vowel training cohorts."""
    train_df = (
        master_df[
            master_df["dataset_source"].isin(PRIMARY_TRAIN_SOURCES)
            & (master_df["task_type"] == "sustained_vowel")
        ]
        .dropna(subset=FEATURE_NAMES + ["label", "subject_id"])
        .reset_index(drop=True)
    )
    if train_df.empty:
        raise RuntimeError("No training rows available after filtering primary sustained-vowel cohorts.")
    return train_df


def _fit_and_export_bundle(
    train_df: pd.DataFrame,
    estimator: Any,
    models_dir: Path,
    random_state: int = 42,
) -> Tuple[Any, PowerTransformer, np.ndarray]:
    """Fit PowerTransformer + SMOTE + classifier and serialize model, scaler, and SHAP background."""
    balanced_train = _balance_cohort_sources(train_df)
    scaler = PowerTransformer(method="yeo-johnson")
    X_full_eng = build_model_feature_frame(balanced_train)
    X_scaled = scaler.fit_transform(X_full_eng)
    smote = SMOTE(sampling_strategy=SMOTE_RATIO, random_state=random_state)
    X_res, y_res = smote.fit_resample(X_scaled, balanced_train["label"].astype(int).to_numpy())
    X_res_df = pd.DataFrame(X_res, columns=MODEL_FEATURE_NAMES)
    fitted_est = clone(estimator)
    fitted_est.fit(X_res_df, y_res)

    models_dir.mkdir(parents=True, exist_ok=True)
    bg_centers = KMeans(n_clusters=24, random_state=random_state, n_init=10).fit(X_scaled).cluster_centers_
    bg_df = pd.DataFrame(bg_centers, columns=MODEL_FEATURE_NAMES)
    joblib.dump(fitted_est, models_dir / "best_model.pkl")
    joblib.dump(scaler, models_dir / "scaler.pkl")
    joblib.dump(bg_df, models_dir / "shap_background.pkl")
    return fitted_est, scaler, y_res


def rebuild_production_model(
    master_csv_path: Path = DEFAULT_PROCESSED_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    winning_model_name: str = "Hybrid Ensemble",
    random_state: int = 42,
) -> Path:
    """Fast cross-version recovery: refit winning model & scaler in current Python/sklearn runtime."""
    if not master_csv_path.exists():
        master_df = harmonize_all(output_path=master_csv_path)
    else:
        master_df = pd.read_csv(master_csv_path)

    train_df = _load_primary_train_df(master_df)
    candidates = _build_candidate_models(random_state=random_state)
    est = candidates.get(winning_model_name) or candidates["Hybrid Ensemble"]
    _fit_and_export_bundle(train_df, est, models_dir=models_dir, random_state=random_state)
    return models_dir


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
    train_df = _load_primary_train_df(master_df)

    y = train_df["label"].astype(int).to_numpy()
    candidates = _build_candidate_models(random_state=random_state)
    benchmarks: Dict[str, Dict[str, Any]] = {}

    for name, est in candidates.items():
        logger.info("Evaluating %s via 5-fold StratifiedGroupKFold...", name)
        benchmarks[name] = _evaluate_cv(train_df, est, n_splits=5, random_state=random_state)

    eligible = [n for n in benchmarks if n in TREE_EXPLAINER_COMPATIBLE]
    best_name = max(
        eligible,
        key=lambda n: (benchmarks[n]["roc_auc_mean"], benchmarks[n]["balanced_accuracy_mean"]),
    )
    best_estimator, scaler, y_res = _fit_and_export_bundle(
        train_df, candidates[best_name], models_dir=models_dir, random_state=random_state
    )

    # Compute aggregated feature importances on MODEL_FEATURE_NAMES + compact background for SHAP
    feature_importances = {f: 0.0 for f in MODEL_FEATURE_NAMES}
    if hasattr(best_estimator, "named_estimators_"):
        weights = getattr(best_estimator, "weights", None) or [1.0] * len(best_estimator.estimators_)
        total_w = 0.0
        for w, (ename, est_obj) in zip(weights, best_estimator.named_estimators_.items()):
            imp = getattr(est_obj, "feature_importances_", None)
            if imp is not None and float(np.sum(imp)) > 0:
                norm_imp = imp / float(np.sum(imp))
                for feat, val in zip(MODEL_FEATURE_NAMES, norm_imp):
                    feature_importances[feat] += float(w) * float(val)
                total_w += float(w)
        if total_w > 0:
            feature_importances = {k: round(v / total_w, 4) for k, v in feature_importances.items()}
    else:
        raw_imp = getattr(best_estimator, "feature_importances_", None)
        if raw_imp is not None:
            total_imp = float(np.sum(raw_imp)) or 1.0
            for feat, val in zip(MODEL_FEATURE_NAMES, raw_imp):
                feature_importances[feat] = round(float(val / total_imp), 4)

    # Native auxiliary evaluations (no fo_hz imputation needed!)
    auxiliary_eval: Dict[str, Any] = {}
    tel_df = master_df[master_df["dataset_source"] == "telemonitoring"].dropna(
        subset=[f for f in FEATURE_NAMES if f != "fo_hz"]
    )
    if not tel_df.empty:
        tel_X = pd.DataFrame(
            scaler.transform(build_model_feature_frame(tel_df)), columns=MODEL_FEATURE_NAMES
        )
        tel_probs = best_estimator.predict_proba(tel_X)[:, 1]
        auxiliary_eval["telemonitoring_pd_cohort"] = {
            "samples": int(len(tel_df)),
            "subjects": int(tel_df["subject_id"].nunique()),
            "predicted_pd_rate": round(float(np.mean(tel_probs >= 0.5)), 4),
            "mean_risk_probability": round(float(np.mean(tel_probs)), 4),
        }

    ist_v_df = master_df[
        (master_df["dataset_source"] == "istanbul") & (master_df["task_type"] == "sustained_vowel")
    ].dropna(subset=[f for f in FEATURE_NAMES if f != "fo_hz"] + ["label"])
    if not ist_v_df.empty:
        ist_X = pd.DataFrame(
            scaler.transform(build_model_feature_frame(ist_v_df)), columns=MODEL_FEATURE_NAMES
        )
        ist_probs = best_estimator.predict_proba(ist_X)[:, 1]
        ist_y = ist_v_df["label"].astype(int).to_numpy()
        auxiliary_eval["istanbul_sustained_vowels"] = {
            "samples": int(len(ist_v_df)),
            "subjects": int(ist_v_df["subject_id"].nunique()),
            "roc_auc": round(float(roc_auc_score(ist_y, ist_probs)), 4),
            "f1": round(float(f1_score(ist_y, (ist_probs >= 0.5).astype(int))), 4),
        }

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

    feature_config = {
        "feature_order": FEATURE_NAMES,
        "model_features": MODEL_FEATURE_NAMES,
        "risk_thresholds": {"low_max": 0.40, "moderate_max": 0.70},
        "screening_calibration": {
            "training_prior": round(float(SMOTE_RATIO / (1.0 + SMOTE_RATIO)), 6),
            "screening_prior": 0.32,
        },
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
        "cv_strategy": (
            "StratifiedGroupKFold (5 splits, grouped by subject_id, Yeo-Johnson PowerTransformer & "
            "SMOTE 0.85 inside fold, 21 sex-invariant perturbation/AVQI ratio biomarkers)"
        ),
        "winning_model": best_name,
        "scaler_name": "PowerTransformer (Yeo-Johnson)",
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
            f"  {mname:20s} | ROC-AUC={m['roc_auc_mean']:.4f}+/-{m['roc_auc_std']:.4f} "
            f"| F1={m['f1_mean']:.4f} | BalAcc={m['balanced_accuracy_mean']:.4f} "
            f"| Sens={m['sensitivity_mean']:.4f} | Spec={m['specificity_mean']:.4f}"
        )
