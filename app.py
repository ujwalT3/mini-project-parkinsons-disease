"""neurova — Parkinson's Screening Through Voice Analysis (Clinical Workspace UI).

Institution: Department of Computer Science & Engineering,
             B.M.S. College of Engineering, Bangalore
Guide:       Prof. Namitha S J (Assistant Professor)
Team:        Natali Pawar (1WN24CS169), Om Chaurasia (1WN24CS188),
             Nayansikha Jain (1WN24CS172), Ujwal Kotennavar (1BM25CS534)
SDG:         UN SDG 3 – Good Health and Well-Being
"""

from __future__ import annotations

import importlib
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.audio_preprocess import PreprocessedAudio, preprocess_audio
from src.database import (
    DEFAULT_DB_PATH,
    delete_screening,
    get_all_screenings,
    get_patient_history,
    init_db,
    save_screening,
)
from src.dataset_harmonizer import (
    DEFAULT_DEMO_DIR,
    DEFAULT_PROCESSED_PATH,
    generate_sample_demo_audio,
    harmonize_all,
)
from src.explainer import (
    ExplanationResult,
    VoiceScreeningExplainer,
    build_waterfall_plotly,
)
from src.feature_extractor import (
    FEATURE_METADATA,
    FEATURE_NAMES,
    LibrosaVisuals,
    extract_librosa_visuals,
    extract_praat_features,
)
import src.train_pipeline as _train_pipeline
from src.report_generator import generate_clinical_pdf
from src.train_pipeline import DEFAULT_MODELS_DIR, train_and_export

PAGES = [
    "Overview",
    "New assessment",
    "Patient registry",
    "Reports & risk",
    "System status",
]

PAGE_ICONS = {
    "Overview": ":material/grid_view:",
    "New assessment": ":material/assignment:",
    "Patient registry": ":material/group:",
    "Reports & risk": ":material/description:",
    "System status": ":material/hub:",
}

_SVG = {
    "logo_bars": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "heart_pulse": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0f5c54" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/><path d="M3.22 12H9.5l.5-1 2 4.5 2-7 1.5 3.5h5.27"/></svg>',
    "users": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "trending": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>',
    "activity": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>',
    "clock": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "stethoscope": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4.8 2.3A.3.3 0 1 0 5 2H4a2 2 0 0 0-2 2v5a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6V4a2 2 0 0 0-2-2h-1a.2.2 0 1 0 .3.3"/><path d="M8 15v1a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6v-4"/><circle cx="20" cy="10" r="2"/></svg>',
    "calendar": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="18" x="3" y="4" rx="2" ry="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>',
    "mic": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>',
    "check_circle": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "wifi": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M5 13a10 10 0 0 1 14 0"/><path d="M8.5 16.5a5 5 0 0 1 7 0"/><path d="M2 8.82a15 15 0 0 1 20 0"/><line x1="12" y1="20" x2="12.01" y2="20"/></svg>',
    "cpu": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/></svg>',
    "database": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>',
    "file_text": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
}

st.set_page_config(
    page_title="neurova | Parkinson's Voice Screening Lab",
    page_icon=":material/ecg_heart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: #0f172a;
    }

    .stApp {
        background-color: #f7f9f9;
    }

    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e5e7eb;
    }

    /* Sidebar nav buttons styled like clean Lucide drawer pills */
    section[data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.52rem 0.85rem !important;
        border-radius: 10px !important;
        font-size: 0.9rem !important;
        box-shadow: none !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: #e8f3f1 !important;
        color: #0f5c54 !important;
        border: 1px solid #e8f3f1 !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
        background-color: #dceee9 !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background-color: transparent !important;
        color: #64748b !important;
        border: 1px solid transparent !important;
        font-weight: 500 !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background-color: #f8fafb !important;
        color: #0f172a !important;
    }

    /* Hide default Streamlit footer & header decoration while preserving sidebar toggle */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1120px;
    }

    /* Primary & secondary buttons */
    .stButton > button[kind="primary"],
    .stDownloadButton > button[kind="primary"] {
        background-color: #0f5c54 !important;
        color: #ffffff !important;
        border: 1px solid #0f5c54 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1.1rem !important;
        transition: all 0.15s ease;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #0a4640 !important;
        border-color: #0a4640 !important;
    }
    .stButton > button[kind="secondary"],
    .stDownloadButton > button[kind="secondary"] {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
    }
    .stButton > button[kind="secondary"]:hover {
        border-color: #0f5c54 !important;
        color: #0f5c54 !important;
    }

    /* Top workspace breadcrumb */
    .nv-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 0.9rem;
        border-bottom: 1px solid #e5e7eb;
        margin-bottom: 1.4rem;
    }
    .nv-breadcrumb {
        font-size: 0.92rem;
        color: #64748b;
        font-weight: 500;
    }
    .nv-breadcrumb strong {
        color: #0f172a;
        font-weight: 600;
    }

    .nv-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #0f5c54;
        margin-bottom: 0.25rem;
    }
    .nv-h1 {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0f172a;
        letter-spacing: -0.02em;
        margin: 0 0 0.25rem 0;
        line-height: 1.2;
    }
    .nv-sub {
        font-size: 0.94rem;
        color: #64748b;
        margin: 0 0 1.15rem 0;
    }

    /* Cards & Banners */
    .nv-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .nv-kpi-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        min-height: 140px;
    }
    .nv-kpi-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.75rem;
    }
    .nv-icon-badge {
        width: 34px;
        height: 34px;
        border-radius: 9px;
        background: #e8f3f1;
        color: #0f5c54;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1rem;
        font-weight: 600;
    }
    .nv-icon-badge-amber {
        background: #fef3c7;
        color: #b45309;
    }
    .nv-kpi-label {
        font-size: 0.84rem;
        color: #64748b;
        font-weight: 500;
        margin-bottom: 0.15rem;
    }
    .nv-kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0f172a;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .nv-kpi-foot {
        font-size: 0.76rem;
        color: #94a3b8;
        margin-top: 0.35rem;
    }

    .nv-banner {
        background: #f0f9f7;
        border: 1px solid #cde6e0;
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin: 0.85rem 0 1.15rem 0;
    }
    .nv-banner-title {
        font-size: 0.93rem;
        font-weight: 600;
        color: #0f172a;
        margin: 0 0 0.12rem 0;
    }
    .nv-banner-sub {
        font-size: 0.82rem;
        color: #475569;
        margin: 0;
    }

    /* Status Pills */
    .nv-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 0.2rem 0.62rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        border: 1px solid transparent;
        white-space: nowrap;
    }
    .nv-pill-green {
        background: #ecfdf5; color: #0f766e; border-color: #bbf7d0;
    }
    .nv-pill-amber {
        background: #fffbeb; color: #b45309; border-color: #fde68a;
    }
    .nv-pill-red {
        background: #fef2f2; color: #b91c1c; border-color: #fecaca;
    }
    .nv-pill-slate {
        background: #f1f5f9; color: #475569; border-color: #e2e8f0;
    }

    /* Patient avatar & rows */
    .nv-avatar {
        width: 34px;
        height: 34px;
        border-radius: 999px;
        background: #eef2f3;
        color: #334155;
        font-size: 0.76rem;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        justify-content: center;
    }

    /* Domain horizontal bar */
    .nv-domain-row {
        margin-bottom: 1.05rem;
    }
    .nv-domain-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.3rem;
    }
    .nv-domain-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #0f172a;
    }
    .nv-domain-sub {
        font-size: 0.75rem;
        color: #94a3b8;
    }
    .nv-domain-score {
        font-size: 0.85rem;
        font-weight: 600;
        color: #0f172a;
    }
    .nv-track {
        width: 100%;
        height: 8px;
        background: #eef2f3;
        border-radius: 999px;
        overflow: hidden;
    }
    .nv-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* Sidebar brand & workspace card */
    .nv-brand-wrap {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        margin-bottom: 1rem;
    }
    .nv-brand-logo {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        background: #0f5c54;
        color: #ffffff;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 1.05rem;
    }
    .nv-ws-box {
        background: #f8fafb;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 0.72rem 0.85rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .nv-dot-live {
        width: 8px; height: 8px; border-radius: 999px; background: #10b981; display: inline-block;
    }
    .nv-sidebar-note {
        background: #f8fafb;
        border: 1px solid #e5e7eb;
        border-radius: 11px;
        padding: 0.75rem 0.85rem;
        font-size: 0.76rem;
        color: #475569;
        margin-top: 1.1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _writable_models_dir() -> Path:
    """Return DEFAULT_MODELS_DIR if writable, otherwise a temp directory seeded with JSON configs."""
    try:
        DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        probe = DEFAULT_MODELS_DIR / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return DEFAULT_MODELS_DIR
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "neurova_models_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        for jname in ("feature_config.json", "metrics_summary.json"):
            src = DEFAULT_MODELS_DIR / jname
            dst = fallback / jname
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
        return fallback


def _probe_models_loadable(mdir: Path) -> bool:
    """Verify serialized ML pickles unpickle cleanly under the active Python/sklearn runtime."""
    needed = ("best_model.pkl", "scaler.pkl", "feature_config.json", "metrics_summary.json")
    if not all((mdir / fname).exists() for fname in needed):
        return False
    try:
        VoiceScreeningExplainer(mdir)
        return True
    except Exception:
        return False


def _ensure_artifacts_ready() -> Path:
    """Ensure harmonized dataset, demo audio, and runtime-compatible model artifacts exist."""
    if not DEFAULT_PROCESSED_PATH.exists():
        with st.spinner("Harmonizing multi-cohort UCI Parkinson's datasets..."):
            harmonize_all(output_path=DEFAULT_PROCESSED_PATH, demo_dir=DEFAULT_DEMO_DIR)
    if not any(DEFAULT_DEMO_DIR.glob("*.wav")):
        generate_sample_demo_audio(demo_dir=DEFAULT_DEMO_DIR)

    if _probe_models_loadable(DEFAULT_MODELS_DIR):
        active_dir = DEFAULT_MODELS_DIR
    else:
        fallback_dir = Path(tempfile.gettempdir()) / "neurova_models_cache"
        if _probe_models_loadable(fallback_dir):
            active_dir = fallback_dir
        else:
            target_dir = _writable_models_dir()
            importlib.reload(_train_pipeline)
            metrics_path = target_dir / "metrics_summary.json"
            cfg_path = target_dir / "feature_config.json"
            if metrics_path.exists() and cfg_path.exists() and hasattr(_train_pipeline, "rebuild_production_model"):
                with open(metrics_path, "r", encoding="utf-8") as f:
                    win_name = json.load(f).get("winning_model", "Hybrid Ensemble")
                with st.spinner("Rebuilding ML model binaries for this Python/scikit-learn runtime..."):
                    _train_pipeline.rebuild_production_model(
                        master_csv_path=DEFAULT_PROCESSED_PATH,
                        models_dir=target_dir,
                        winning_model_name=win_name,
                    )
            else:
                with st.spinner("Training & benchmarking leakage-free voice screening models..."):
                    _train_pipeline.train_and_export(master_csv_path=DEFAULT_PROCESSED_PATH, models_dir=target_dir)
            active_dir = target_dir
            load_explainer.clear()
    init_db(DEFAULT_DB_PATH)
    return active_dir


@st.cache_resource
def load_explainer(models_dir_str: str = str(DEFAULT_MODELS_DIR)) -> VoiceScreeningExplainer:
    return VoiceScreeningExplainer(Path(models_dir_str))


@st.cache_data
def load_metrics_summary(models_dir_str: str = str(DEFAULT_MODELS_DIR)) -> Dict[str, Any]:
    with open(Path(models_dir_str) / "metrics_summary.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_master_dataset() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_PROCESSED_PATH)


def _init_session_state() -> None:
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Overview"
    if "assessment_step" not in st.session_state:
        st.session_state["assessment_step"] = 1
    if "intake" not in st.session_state:
        st.session_state["intake"] = {
            "patient_name": "Screening Subject A",
            "patient_id": "PT-BMS-001",
            "age": 62,
            "sex": "Male",
            "years_symptoms": "0",
            "notes": "",
        }


def _go(page: str, step: Optional[int] = None) -> None:
    st.session_state["nav_page"] = page
    if step is not None:
        st.session_state["assessment_step"] = step
    st.rerun()


def _triage_badge(prob: float) -> tuple[str, str, str]:
    """Return (short_label, pill_css_class, next_step_recommendation)."""
    if prob < 0.40:
        return "Low risk", "nv-pill-green", "Routine monitoring"
    if prob < 0.70:
        return "Monitor", "nv-pill-amber", "Quiet retake / follow-up"
    return "Elevated", "nv-pill-red", "Neurology review"


def _initials(name: str) -> str:
    parts = [p[0].upper() for p in (name or "PT").split() if p]
    return ("".join(parts[:2]) or "PT").ljust(2, "X")[:2]


def _load_record_into_session(record: Dict[str, Any], explainer: VoiceScreeningExplainer) -> None:
    """Rehydrate a saved SQLite screening into session_state['current_screening'] for Reports & risk."""
    exp = ExplanationResult(
        probability=float(record["risk_probability"]),
        risk_tier=record["risk_tier"],
        base_value=0.0,
        output_space="log_odds",
        shap_values=record["shap_values"],
        raw_features=record["features"],
        drivers=record["drivers"],
        summary_text=(
            f"Screening recorded on {record['created_at']} via {record['audio_source']}. "
            f"Estimated acoustic risk index: {record['risk_probability']*100:.1f}%."
        ),
    )
    st.session_state["current_screening"] = {
        "prep": None,
        "features": record["features"],
        "visuals": None,
        "explanation": exp,
        "quality": {
            "raw_duration_s": record.get("audio_duration_s") or 0.0,
            "trimmed_duration_s": record.get("audio_duration_s") or 0.0,
            "rms_db": None,
            "snr_estimate_db": None,
            "clipping_ratio": 0.0,
            "quality_ok": True,
            "quality_warnings": [],
        },
        "audio_bytes": None,
        "audio_source": record["audio_source"],
        "patient_info": {
            "patient_id": record["patient_id"],
            "patient_name": record["patient_name"],
            "age": record["age"],
            "sex": record["sex"],
            "notes": record.get("notes", ""),
            "audio_source": record["audio_source"],
        },
        "saved_id": record["id"],
        "created_at": record["created_at"],
    }


def _run_screening(
    audio_bytes: bytes,
    audio_source: str,
    patient_info: Dict[str, Any],
    explainer: VoiceScreeningExplainer,
    winning_model_name: str,
    auto_save: bool = True,
    extra_trials: Optional[List[bytes]] = None,
) -> Dict[str, Any]:
    """Execute full preprocessing -> Praat/Librosa -> ML+SHAP -> SQLite persistence."""
    trials = [audio_bytes] + list(extra_trials or [])
    preps = [preprocess_audio(b) for b in trials]
    feat_list = [extract_praat_features(p.y, sr=p.sr) for p in preps]

    # Pick highest-SNR trial for waveform/spectrogram display; average features across multi-trial takes
    best_idx = int(np.argmax([p.snr_estimate_db for p in preps]))
    prep = preps[best_idx]
    display_bytes = trials[best_idx]
    features = (
        {k: float(np.mean([f[k] for f in feat_list])) for k in feat_list[0]}
        if len(feat_list) > 1
        else feat_list[0]
    )
    visuals = extract_librosa_visuals(prep.y, sr=prep.sr)
    explanation = explainer.predict_and_explain(features)

    # When multiple trials are given, also reflect mean ensemble probability across individual trials
    if len(feat_list) > 1:
        trial_probs = [explainer.predict_and_explain(f).probability for f in feat_list]
        mean_prob = float(np.mean(trial_probs))
        explanation.probability = mean_prob
        explanation.risk_tier = classify_risk_tier(
            mean_prob,
            low_max=float(explainer.thresholds.get("low_max", 0.40)),
            moderate_max=float(explainer.thresholds.get("moderate_max", 0.70)),
        )

    quality_dict = {
        "raw_duration_s": prep.raw_duration_s,
        "trimmed_duration_s": float(np.mean([p.trimmed_duration_s for p in preps])),
        "rms_db": prep.rms_db,
        "snr_estimate_db": float(np.mean([p.snr_estimate_db for p in preps])),
        "clipping_ratio": prep.clipping_ratio,
        "quality_ok": all(p.quality_ok for p in preps),
        "quality_warnings": prep.quality_warnings,
    }

    saved_id: Optional[int] = None
    if auto_save:
        saved_id = save_screening(
            patient_id=patient_info["patient_id"],
            patient_name=patient_info["patient_name"],
            age=patient_info["age"],
            sex=patient_info["sex"],
            audio_source=audio_source,
            audio_duration_s=prep.trimmed_duration_s,
            risk_probability=explanation.probability,
            risk_tier=explanation.risk_tier,
            model_name=winning_model_name,
            features=features,
            shap_values=explanation.shap_values,
            drivers=explanation.drivers,
            notes=patient_info.get("notes", ""),
            db_path=DEFAULT_DB_PATH,
        )

    return {
        "prep": prep,
        "features": features,
        "visuals": visuals,
        "explanation": explanation,
        "quality": quality_dict,
        "audio_bytes": display_bytes,
        "audio_source": audio_source,
        "patient_info": dict(patient_info, audio_source=audio_source),
        "saved_id": saved_id,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def _compute_domain_scores(features: Dict[str, float]) -> List[Dict[str, Any]]:
    """Convert the 12 Praat biomarkers into normalized 0–4 clinical domain severity indices."""
    jit_ratio = float(features["jitter_local"]) / 0.0045
    jit_rap_r = float(features["jitter_rap"]) / 0.0025
    instability = float(np.clip(1.6 * np.mean([jit_ratio, jit_rap_r]), 0.15, 4.0))

    shim_r = float(features["shimmer_local"]) / 0.035
    shim_db_r = float(features["shimmer_db"]) / 0.35
    apq11_r = float(features["shimmer_apq11"]) / 0.030
    softness = float(np.clip(1.5 * np.mean([shim_r, shim_db_r, apq11_r]), 0.15, 4.0))

    hnr_val = float(features["hnr"])
    nhr_val = float(features["nhr"])
    hnr_sev = max(0.0, (25.0 - hnr_val) / 3.5)
    nhr_sev = nhr_val / 0.015 * 1.5
    harmonic = float(np.clip(0.5 * (hnr_sev + nhr_sev), 0.15, 4.0))

    fo = float(features["fo_hz"])
    pitch_dev = 0.6 if 95.0 <= fo <= 240.0 else 2.0

    def _color(score: float) -> str:
        if score < 1.6:
            return "#0f766e"
        if score < 2.6:
            return "#d97706"
        return "#dc2626"

    return [
        {
            "title": "Frequency instability",
            "sub": f"Jitter local {features['jitter_local']*100:.2f}% · RAP {features['jitter_rap']*100:.2f}%",
            "score": round(instability, 1),
            "color": _color(instability),
        },
        {
            "title": "Amplitude perturbation",
            "sub": f"Shimmer {features['shimmer_local']*100:.2f}% · {features['shimmer_db']:.2f} dB · APQ11 {features['shimmer_apq11']*100:.2f}%",
            "score": round(softness, 1),
            "color": _color(softness),
        },
        {
            "title": "Harmonic clarity",
            "sub": f"HNR {hnr_val:.1f} dB · NHR {nhr_val:.4f}",
            "score": round(harmonic, 1),
            "color": _color(harmonic),
        },
        {
            "title": "Pitch baseline context",
            "sub": f"Mean F0 {fo:.1f} Hz (neutralized from risk scoring)",
            "score": round(pitch_dev, 1),
            "color": "#0f766e",
        },
    ]


def _build_donut_ring(prob: float) -> go.Figure:
    pct = round(prob * 100.0, 1)
    color = "#0f766e" if prob < 0.40 else ("#d97706" if prob < 0.70 else "#c25e50")
    track = "#f1f5f9"
    fig = go.Figure(
        data=[
            go.Pie(
                values=[pct, max(0.0, 100.0 - pct)],
                hole=0.72,
                sort=False,
                direction="clockwise",
                rotation=0,
                marker=dict(colors=[color, track], line=dict(width=0)),
                textinfo="none",
                hoverinfo="skip",
            )
        ]
    )
    fig.update_layout(
        showlegend=False,
        margin=dict(l=5, r=5, t=5, b=5),
        height=135,
        width=135,
        paper_bgcolor="rgba(0,0,0,0)",
        annotations=[
            dict(
                text=f"<b>{pct:.0f}%</b><br><span style='font-size:10px;color:#64748b'>signal index</span>",
                x=0.5,
                y=0.5,
                font=dict(size=18, color="#0f172a"),
                showarrow=False,
            )
        ],
    )
    return fig


def _build_overview_trend_chart(records: List[Dict[str, Any]], master_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if len(records) >= 2:
        chron = list(reversed(records[:20]))
        x_vals = [f"#{r['id']} ({r['patient_id']})" for r in chron]
        risk_vals = [round(r["risk_probability"] * 100.0, 1) for r in chron]
        jit_vals = [round(r["features"].get("jitter_local", 0.0) * 10000.0, 1) for r in chron]
        hnr_vals = [round(r["features"].get("hnr", 0.0), 1) for r in chron]
        fig.add_trace(go.Scatter(x=x_vals, y=risk_vals, mode="lines+markers", name="PD Risk (%)", line=dict(color="#0f5c54", width=2.6)))
        fig.add_trace(go.Scatter(x=x_vals, y=hnr_vals, mode="lines+markers", name="HNR (dB)", line=dict(color="#d97706", width=2.2)))
        fig.add_trace(go.Scatter(x=x_vals, y=jit_vals, mode="lines+markers", name="Jitter (×0.01%)", line=dict(color="#64748b", width=1.8, dash="dot")))
        title_txt = "Recent Clinical Screening Signal Trajectory"
    else:
        tel = master_df[master_df["dataset_source"] == "telemonitoring"].copy()
        tel["bin"] = pd.qcut(tel.index, q=8, labels=[f"W{i+1}" for i in range(8)])
        agg = tel.groupby("bin", observed=False).agg(
            updrs=("motor_updrs", "median"),
            hnr=("hnr", "median"),
            shim=("shimmer_local", lambda s: float(np.median(s) * 1000.0)),
        ).reset_index()
        fig.add_trace(go.Scatter(x=agg["bin"], y=agg["updrs"], mode="lines+markers", name="Motor UPDRS", line=dict(color="#0f5c54", width=2.6)))
        fig.add_trace(go.Scatter(x=agg["bin"], y=agg["hnr"], mode="lines+markers", name="HNR (dB)", line=dict(color="#d97706", width=2.2)))
        fig.add_trace(go.Scatter(x=agg["bin"], y=agg["shim"], mode="lines+markers", name="Shimmer (‰)", line=dict(color="#64748b", width=1.8)))
        title_txt = "Cohort Baseline Signal Reference (Telemonitoring UCI 189)"

    fig.update_layout(
        title=dict(text=title_txt, font=dict(size=13, color="#64748b")),
        height=265,
        margin=dict(l=30, r=15, t=38, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor="#f1f5f9"),
    )
    return fig


def _build_symptom_radar(features: Optional[Dict[str, float]], feature_config: Dict[str, Any]) -> go.Figure:
    ref = features or feature_config["cohort_reference"]["pd_medians"]
    domains = _compute_domain_scores(ref)
    # 6 clinical acoustic axes scaled 0–4
    axes = [
        "Jitter",
        "Shimmer",
        "HNR Loss",
        "Noise (NHR)",
        "APQ11",
        "Pitch Dev",
    ]
    vals = [
        domains[0]["score"],
        domains[1]["score"],
        domains[2]["score"],
        float(np.clip(float(ref["nhr"]) / 0.015 * 1.5, 0.2, 4.0)),
        float(np.clip(float(ref["shimmer_apq11"]) / 0.030 * 1.5, 0.2, 4.0)),
        domains[3]["score"],
    ]
    fig = go.Figure(
        go.Scatterpolar(
            r=vals + [vals[0]],
            theta=axes + [axes[0]],
            fill="toself",
            line=dict(color="#0f5c54", width=2.2),
            fillcolor="rgba(15, 92, 84, 0.16)",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 4], tickvals=[1, 2, 3, 4], gridcolor="#e2e8f0", tickfont=dict(size=9)),
            angularaxis=dict(gridcolor="#e2e8f0", tickfont=dict(size=11, color="#475569")),
        ),
        showlegend=False,
        height=255,
        margin=dict(l=35, r=35, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _build_waveform_plot(prep: PreprocessedAudio) -> go.Figure:
    t_raw = np.arange(len(prep.y_raw)) / float(prep.sr)
    t_clean = np.arange(len(prep.y)) / float(prep.sr)
    step_r = max(1, len(t_raw) // 2500)
    step_c = max(1, len(t_clean) // 2500)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=t_raw[::step_r], y=prep.y_raw[::step_r], mode="lines", name="Raw (16 kHz Mono)", line=dict(color="#cbd5e1", width=1))
    )
    fig.add_trace(
        go.Scatter(x=t_clean[::step_c], y=prep.y[::step_c], mode="lines", name="Denoised & Steady-Core", line=dict(color="#0f5c54", width=1.2))
    )
    fig.update_layout(
        title="Voice Waveform (Raw vs Preprocessed)",
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        height=245,
        margin=dict(l=35, r=15, t=38, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        template="plotly_white",
    )
    return fig


def _build_spectrogram_plot(visuals: LibrosaVisuals) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(x=visuals.mel_times, y=visuals.mel_freqs, z=visuals.mel_spec_db, colorscale="Tealrose", colorbar=dict(title="dB"))
    )
    valid = ~np.isnan(visuals.f0_contour)
    if np.any(valid):
        fig.add_trace(
            go.Scatter(x=visuals.f0_times[valid], y=visuals.f0_contour[valid], mode="lines", name="F0 Pitch (Hz)", line=dict(color="#0f172a", width=2.2))
        )
    fig.update_layout(
        title=f"Mel-Spectrogram & F0 Contour (std = {visuals.f0_std_hz:.2f} Hz)",
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        yaxis=dict(range=[0, 4000]),
        height=275,
        margin=dict(l=40, r=15, t=38, b=30),
        template="plotly_white",
    )
    return fig


def _build_mfcc_plot(visuals: LibrosaVisuals) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            x=visuals.mfcc_times,
            y=[f"MFCC {i + 1}" for i in range(visuals.mfcc.shape[0])],
            z=visuals.mfcc,
            colorscale="RdBu",
            zmid=0,
            colorbar=dict(title="Coeff"),
        )
    )
    fig.update_layout(
        title="13-Band MFCC Spectral Envelope",
        xaxis_title="Time (s)",
        height=275,
        margin=dict(l=60, r=15, t=38, b=30),
        template="plotly_white",
    )
    return fig


# =============================================================================
# PAGE RENDERERS
# =============================================================================


def _render_overview(
    records: List[Dict[str, Any]],
    metrics_summary: Dict[str, Any],
    master_df: pd.DataFrame,
    explainer: VoiceScreeningExplainer,
) -> None:
    today_str = datetime.now().strftime("%A, %d %B %Y").upper()
    winning_model = metrics_summary["winning_model"]
    win_m = metrics_summary["benchmarks"][winning_model]

    st.markdown(f'<div class="nv-eyebrow">{today_str}</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="nv-h1">Parkinson\'s Voice Screening Lab</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="nv-sub">A clear view of your clinical voice screening program, at a glance.</p>',
        unsafe_allow_html=True,
    )

    if st.button("New assessment", icon=":material/assignment:", type="primary", width="stretch", key="ov_new_btn"):
        _go("New assessment", step=1)

    flagged = [r for r in records if r["risk_probability"] >= 0.40]
    total_screenings = len(records)
    unique_patients = len({r["patient_id"] for r in records})

    banner_col1, banner_col2 = st.columns([4, 1.4])
    with banner_col1:
        if total_screenings == 0:
            st.markdown(
                """
                <div class="nv-banner">
                    <div>
                        <p class="nv-banner-title">Your screening workspace is ready.</p>
                        <p class="nv-banner-sub">No patient recordings stored yet. Start a live assessment or run a clinical demo sample.</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="nv-banner">
                    <div>
                        <p class="nv-banner-title">Your screening queue is active.</p>
                        <p class="nv-banner-sub">{total_screenings} screenings recorded across {unique_patients} patients. {len(flagged)} case(s) flagged for review.</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with banner_col2:
        st.write("")
        if st.button("Review flagged →", width="stretch", key="ov_flag_btn"):
            _go("Patient registry")

    # 2x2 KPI Grid
    avg_hnr = (
        float(np.mean([r["features"].get("hnr", 21.0) for r in records]))
        if records
        else float(master_df[master_df["dataset_source"].isin(["oxford", "sakar"])]["hnr"].median())
    )
    hnr_pill = "nv-pill-green" if avg_hnr >= 20.0 else "nv-pill-amber"
    hnr_status = "Stable" if avg_hnr >= 20.0 else "Borderline"

    k1, k2 = st.columns(2)
    with k1:
        st.markdown(
            f"""
            <div class="nv-kpi-card">
                <div class="nv-kpi-top">
                    <span class="nv-icon-badge">{_SVG["users"]}</span>
                    <span class="nv-pill nv-pill-green">↗ {metrics_summary['training_cohort']['subjects']} cohort speakers</span>
                </div>
                <div class="nv-kpi-label">Screened patients</div>
                <div class="nv-kpi-value">{unique_patients}</div>
                <div class="nv-kpi-foot">{total_screenings} total sessions in SQLite registry</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="nv-kpi-card">
                <div class="nv-kpi-top">
                    <span class="nv-icon-badge">{_SVG["trending"]}</span>
                    <span class="nv-pill nv-pill-slate">{winning_model}</span>
                </div>
                <div class="nv-kpi-label">5-Fold Group CV ROC-AUC</div>
                <div class="nv-kpi-value">{win_m['roc_auc_mean']:.3f}</div>
                <div class="nv-kpi-foot">Sens {win_m['sensitivity_mean']*100:.1f}% · F1 {win_m['f1_mean']:.3f} · BalAcc {win_m['balanced_accuracy_mean']*100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    k3, k4 = st.columns(2)
    with k3:
        st.markdown(
            f"""
            <div class="nv-kpi-card">
                <div class="nv-kpi-top">
                    <span class="nv-icon-badge">{_SVG["activity"]}</span>
                    <span class="nv-pill {hnr_pill}">• {hnr_status}</span>
                </div>
                <div class="nv-kpi-label">Mean harmonic clarity (HNR)</div>
                <div class="nv-kpi-value">{avg_hnr:.1f} dB</div>
                <div class="nv-kpi-foot">Healthy reference threshold >= 20.0 dB</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        flag_pill = "nv-pill-amber" if len(flagged) > 0 else "nv-pill-green"
        flag_txt = f"• {len(flagged)} flagged" if len(flagged) > 0 else "• Clear"
        st.markdown(
            f"""
            <div class="nv-kpi-card">
                <div class="nv-kpi-top">
                    <span class="nv-icon-badge nv-icon-badge-amber">{_SVG["clock"]}</span>
                    <span class="nv-pill {flag_pill}">{flag_txt}</span>
                </div>
                <div class="nv-kpi-label">Completed assessments</div>
                <div class="nv-kpi-value">{total_screenings}</div>
                <div class="nv-kpi-foot">Monitor (>=40%) or Elevated (>=70%) cases</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Trend + Symptom Radar side-by-side
    c_trend, c_radar = st.columns([1.35, 1.0])
    with c_trend:
        with st.container(border=True):
            st.markdown('<div class="nv-eyebrow">LONGITUDINAL SIGNAL</div>', unsafe_allow_html=True)
            st.markdown("**Motor & voice trend**")
            st.plotly_chart(_build_overview_trend_chart(records, master_df), width="stretch")

    with c_radar:
        with st.container(border=True):
            st.markdown('<div class="nv-eyebrow">ACOUSTIC PROFILE</div>', unsafe_allow_html=True)
            latest_feats = records[0]["features"] if records else None
            st.markdown("**Symptom & voice profile** *(0–4 scale)*")
            st.plotly_chart(_build_symptom_radar(latest_feats, explainer.feature_config), width="stretch")
            if st.button("View detail →", key="ov_detail_btn", width="stretch"):
                if records and "current_screening" not in st.session_state:
                    _load_record_into_session(records[0], explainer)
                _go("Reports & risk")

    # Recent Assessments Review Queue
    with st.container(border=True):
        h_left, h_right = st.columns([3, 1])
        with h_left:
            st.markdown('<div class="nv-eyebrow">REVIEW QUEUE</div>', unsafe_allow_html=True)
            st.markdown("### Recent assessments")
        with h_right:
            if st.button("View patient registry →", key="ov_reg_btn", width="stretch"):
                _go("Patient registry")

        if not records:
            st.info("No screenings recorded yet. Click **New assessment** above to record or upload a voice sample.")
        else:
            for r in records[:5]:
                triage_lbl, pill_cls, _ = _triage_badge(r["risk_probability"])
                cols = st.columns([0.55, 1.9, 0.7, 1.0, 1.1, 1.3, 0.9])
                cols[0].markdown(f'<span class="nv-avatar">{_initials(r["patient_name"])}</span>', unsafe_allow_html=True)
                cols[1].markdown(f"**{r['patient_id']}**  \n<span style='font-size:0.78rem;color:#64748b'>{r['patient_name']}</span>", unsafe_allow_html=True)
                cols[2].markdown(f"<span style='color:#475569'>{r['age'] or '—'}</span>", unsafe_allow_html=True)
                cols[3].markdown(f"**{r['risk_probability']*100:.1f}** <span style='color:#94a3b8;font-size:0.8rem'>/ 100</span>", unsafe_allow_html=True)
                cols[4].markdown(f'<span class="nv-pill {pill_cls}">• {triage_lbl}</span>', unsafe_allow_html=True)
                cols[5].markdown(f"<span style='font-size:0.82rem;color:#64748b'>{r['created_at'][:16]}</span>", unsafe_allow_html=True)
                if cols[6].button("Review →", key=f"ov_rev_{r['id']}"):
                    _load_record_into_session(r, explainer)
                    _go("Reports & risk")


def _render_new_assessment(explainer: VoiceScreeningExplainer, winning_model: str) -> None:
    step = st.session_state.get("assessment_step", 1)
    intake = st.session_state["intake"]

    if step == 1:
        with st.container(border=True):
            st.markdown('<div class="nv-eyebrow">STEP 01 · PATIENT CONTEXT</div>', unsafe_allow_html=True)
            st.markdown('<h2 class="nv-h1" style="font-size:1.45rem;">Tell us about this patient</h2>', unsafe_allow_html=True)
            st.markdown(
                '<p class="nv-sub">A few details help clinicians read the voice signal in context.</p>',
                unsafe_allow_html=True,
            )

            pname = st.text_input("Patient name or alias", value=intake["patient_name"], placeholder="e.g. Alex Morgan")
            pid = st.text_input("Patient ID", value=intake["patient_id"], placeholder="PT-BMS-001")
            age = st.number_input("Age", min_value=18, max_value=105, value=int(intake["age"]), step=1)
            sex_opts = ["Male", "Female", "Other", "Unspecified"]
            sex = st.selectbox("Sex at birth", sex_opts, index=sex_opts.index(intake["sex"]) if intake["sex"] in sex_opts else 0)
            yrs = st.text_input("Years since first symptom (optional)", value=intake.get("years_symptoms", "0"), placeholder="e.g. 2")
            notes = st.text_area("Clinical notes (optional)", value=intake.get("notes", ""), placeholder="Add relevant context for the reviewing clinician...", height=85)

            c_back, c_sp, c_next = st.columns([1.2, 2.5, 1.3])
            with c_back:
                if st.button("‹ Cancel", key="step1_cancel", width="stretch"):
                    _go("Overview")
            with c_next:
                if st.button("Continue  ›", type="primary", key="step1_next", width="stretch"):
                    st.session_state["intake"] = {
                        "patient_name": pname,
                        "patient_id": pid,
                        "age": int(age),
                        "sex": sex,
                        "years_symptoms": yrs,
                        "notes": notes,
                    }
                    st.session_state["assessment_step"] = 2
                    st.rerun()
    else:
        with st.container(border=True):
            st.markdown('<div class="nv-eyebrow">STEP 02 · VOICE PHONATION CAPTURE</div>', unsafe_allow_html=True)
            st.markdown(
                f'<h2 class="nv-h1" style="font-size:1.45rem;">Record or upload sustained /a/ for {intake["patient_name"]}</h2>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p class="nv-sub">Ask the patient to speak in a quiet room and sustain a steady "aaaah" vowel for 3–5 seconds.</p>',
                unsafe_allow_html=True,
            )

            input_mode = st.radio(
                "Capture method",
                [
                    ":material/science: Sample Demo Audio (.wav)",
                    ":material/mic: Live Microphone Recording",
                    ":material/upload_file: Upload Audio File",
                ],
                horizontal=True,
                key="capture_method",
            )

            audio_bytes: Optional[bytes] = None
            extra_trials: List[bytes] = []
            audio_source_label: str = ""
            audio_mime: str = "audio/wav"

            if input_mode == ":material/mic: Live Microphone Recording":
                mic_audio = st.audio_input("Record sustained /a/ vowel (3–5 seconds)")
                if mic_audio is not None:
                    audio_bytes = mic_audio.getvalue()
                    audio_source_label = "Live Microphone"
                    audio_mime = getattr(mic_audio, "type", None) or "audio/wav"
            elif input_mode == ":material/upload_file: Upload Audio File":
                uploaded_list = st.file_uploader(
                    "Upload 1–3 sustained /a/ recordings (.wav, .mp3, .m4a, .flac, .ogg, .webm)",
                    type=["wav", "mp3", "m4a", "aac", "flac", "ogg", "webm"],
                    accept_multiple_files=True,
                )
                if uploaded_list:
                    selected_uploads = uploaded_list[:3]
                    audio_bytes = selected_uploads[0].getvalue()
                    extra_trials = [f.getvalue() for f in selected_uploads[1:]]
                    audio_mime = selected_uploads[0].type or "audio/mpeg"
                    if len(selected_uploads) == 1:
                        audio_source_label = f"Upload: {selected_uploads[0].name}"
                    else:
                        names = ", ".join(f.name for f in selected_uploads)
                        audio_source_label = f"Multi-Trial ({len(selected_uploads)} takes): {names}"
                        st.caption(f"Multi-trial screening enabled ({len(selected_uploads)} sustained /a/ takes averaged).")
            else:
                demo_files = sorted(DEFAULT_DEMO_DIR.glob("*.wav"))
                if demo_files:
                    demo_names = [p.name for p in demo_files]
                    selected_demo = st.selectbox("Choose a sustained-/a/ sample", demo_names)
                    demo_path = DEFAULT_DEMO_DIR / selected_demo
                    audio_bytes = demo_path.read_bytes()
                    audio_source_label = f"Demo: {selected_demo}"

            auto_save = st.checkbox("Save screening result to SQLite patient registry", value=True)

            if audio_bytes is not None:
                st.audio(audio_bytes, format=audio_mime)

            c_back, c_sp, c_run = st.columns([1.2, 2.0, 1.8])
            with c_back:
                if st.button("‹ Back to details", key="step2_back", width="stretch"):
                    st.session_state["assessment_step"] = 1
                    st.rerun()
            with c_run:
                run_clicked = st.button(
                    "Run Voice Screening",
                    icon=":material/biotech:",
                    type="primary",
                    key="step2_run",
                    width="stretch",
                    disabled=(audio_bytes is None),
                )

            if run_clicked and audio_bytes is not None:
                try:
                    with st.spinner("Applying vocal bandpass, noise gating, Praat biomarker extraction & SHAP..."):
                        result = _run_screening(
                            audio_bytes=audio_bytes,
                            audio_source=audio_source_label,
                            patient_info=intake,
                            explainer=explainer,
                            winning_model_name=winning_model,
                            auto_save=auto_save,
                            extra_trials=extra_trials,
                        )
                        st.session_state["current_screening"] = result
                        st.session_state["assessment_step"] = 1
                        _go("Reports & risk")
                except Exception as exc:
                    st.error(f"Audio screening failed: {exc}")


def _render_patient_registry(records: List[Dict[str, Any]], explainer: VoiceScreeningExplainer) -> None:
    st.markdown('<div class="nv-eyebrow">PATIENT REGISTRY</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="nv-h1">Patients & longitudinal care</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="nv-sub">Keep the next clinical conversation visible, without losing the human context.</p>',
        unsafe_allow_html=True,
    )

    if st.button("New assessment", icon=":material/assignment:", type="primary", width="stretch", key="reg_new_btn"):
        _go("New assessment", step=1)

    c_search, c_filt = st.columns([2.2, 1.0])
    with c_search:
        query = st.text_input("Search by name or patient ID", value="", placeholder="Search by name or patient ID", label_visibility="collapsed")
    with c_filt:
        triage_filter = st.selectbox("Filter triage", ["All", "Elevated", "Monitor", "Low risk"], label_visibility="collapsed")

    filtered = []
    for r in records:
        lbl, _, _ = _triage_badge(r["risk_probability"])
        matches_q = (
            not query.strip()
            or query.strip().lower() in r["patient_name"].lower()
            or query.strip().lower() in r["patient_id"].lower()
        )
        matches_t = triage_filter == "All" or lbl == triage_filter
        if matches_q and matches_t:
            filtered.append(r)

    st.caption(f"{len(filtered)} of {len(records)} screening records")

    if not filtered:
        st.info("No matching patient records found. Run a new assessment or clear filters.")
    else:
        with st.container(border=True):
            hdr = st.columns([0.5, 2.0, 0.7, 1.2, 1.1, 1.4, 1.1, 0.5])
            hdr[1].markdown("<span style='font-size:0.72rem;font-weight:700;color:#94a3b8'>PATIENT</span>", unsafe_allow_html=True)
            hdr[2].markdown("<span style='font-size:0.72rem;font-weight:700;color:#94a3b8'>AGE</span>", unsafe_allow_html=True)
            hdr[3].markdown("<span style='font-size:0.72rem;font-weight:700;color:#94a3b8'>LAST SCREENED</span>", unsafe_allow_html=True)
            hdr[4].markdown("<span style='font-size:0.72rem;font-weight:700;color:#94a3b8'>RISK TRIAGE</span>", unsafe_allow_html=True)
            hdr[5].markdown("<span style='font-size:0.72rem;font-weight:700;color:#94a3b8'>NEXT BEST STEP</span>", unsafe_allow_html=True)
            st.divider()

            for r in filtered:
                lbl, pill_cls, next_step = _triage_badge(r["risk_probability"])
                row = st.columns([0.5, 2.0, 0.7, 1.2, 1.1, 1.4, 1.1, 0.5])
                row[0].markdown(f'<span class="nv-avatar">{_initials(r["patient_name"])}</span>', unsafe_allow_html=True)
                row[1].markdown(f"**{r['patient_name']}**  \n<span style='font-size:0.76rem;color:#64748b'>{r['patient_id']} · {r['risk_probability']*100:.0f}/100</span>", unsafe_allow_html=True)
                row[2].write(r["age"] if r["age"] is not None else "—")
                row[3].markdown(f"<span style='font-size:0.84rem;color:#475569'>{r['created_at'][:10]}</span>", unsafe_allow_html=True)
                row[4].markdown(f'<span class="nv-pill {pill_cls}">• {lbl}</span>', unsafe_allow_html=True)
                row[5].markdown(f"<span style='font-size:0.84rem;color:#334155'>{next_step}</span>", unsafe_allow_html=True)
                if row[6].button("Open profile →", key=f"reg_open_{r['id']}"):
                    _load_record_into_session(r, explainer)
                    _go("Reports & risk")
                if row[7].button("", icon=":material/delete:", key=f"reg_del_{r['id']}", help="Delete record"):
                    delete_screening(r["id"], db_path=DEFAULT_DB_PATH)
                    st.rerun()

        # Longitudinal patient trajectory viewer
        unique_pids = sorted({r["patient_id"] for r in records})
        with st.container(border=True):
            st.markdown('<div class="nv-eyebrow">LONGITUDINAL TRACKER</div>', unsafe_allow_html=True)
            sel_pid = st.selectbox("Track patient acoustic biomarkers across visits", unique_pids)
            hist = get_patient_history(sel_pid, db_path=DEFAULT_DB_PATH)
            if hist:
                tdf = pd.DataFrame(
                    [
                        {
                            "Visit": f"#{h['id']} ({h['created_at'][:16]})",
                            "Signal Index (%)": round(h["risk_probability"] * 100.0, 1),
                            "HNR (dB)": round(h["features"].get("hnr", 0.0), 2),
                            "Jitter (%)": round(h["features"].get("jitter_local", 0.0) * 100.0, 3),
                        }
                        for h in hist
                    ]
                )
                lfig = px.line(tdf, x="Visit", y=["Signal Index (%)", "HNR (dB)"], markers=True, color_discrete_sequence=["#0f5c54", "#d97706"])
                lfig.update_layout(height=270, margin=dict(l=30, r=15, t=25, b=30), template="plotly_white")
                st.plotly_chart(lfig, width="stretch")


def _render_reports_and_risk(
    records: List[Dict[str, Any]],
    explainer: VoiceScreeningExplainer,
    winning_model: str,
) -> None:
    current = st.session_state.get("current_screening")
    if not current and records:
        _load_record_into_session(records[0], explainer)
        current = st.session_state.get("current_screening")

    st.markdown('<div class="nv-eyebrow">ASSESSMENT REPORT</div>', unsafe_allow_html=True)

    if not current:
        st.markdown('<h1 class="nv-h1">A clear next step, not a conclusion</h1>', unsafe_allow_html=True)
        st.info("No screening result selected yet. Start a **New assessment** or run a demo recording below.")
        demo_path = DEFAULT_DEMO_DIR / "healthy_male_control.wav"
        if demo_path.exists() and st.button("Analyze Demo Voice Sample", icon=":material/play_arrow:", type="primary"):
            st.session_state["current_screening"] = _run_screening(
                audio_bytes=demo_path.read_bytes(),
                audio_source=f"Demo: {demo_path.name}",
                patient_info=st.session_state["intake"],
                explainer=explainer,
                winning_model_name=winning_model,
                auto_save=True,
            )
            st.rerun()
        return

    exp: ExplanationResult = current["explanation"]
    pinfo = current["patient_info"]
    qual = current["quality"]
    prep: Optional[PreprocessedAudio] = current.get("prep")
    visuals: Optional[LibrosaVisuals] = current.get("visuals")

    st.markdown('<h1 class="nv-h1">A clear next step, not a conclusion</h1>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="nv-sub">Screening summary for {pinfo["patient_name"]} · {pinfo["patient_id"]}</p>',
        unsafe_allow_html=True,
    )

    pdf_bytes = generate_clinical_pdf(
        explanation=exp,
        patient_info=pinfo,
        model_name=winning_model,
        y_clean=prep.y if prep else None,
        sr=prep.sr if prep else 16000,
        visuals=visuals,
        quality_metrics=qual,
    )

    btn_c1, btn_c2, _ = st.columns([1.2, 1.2, 3.0])
    with btn_c1:
        st.download_button(
            label="Download PDF",
            icon=":material/download:",
            data=pdf_bytes,
            file_name=f"PD_Voice_Report_{pinfo['patient_id']}.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with btn_c2:
        if st.button("New screening", icon=":material/assignment:", width="stretch", key="rep_new"):
            _go("New assessment", step=1)

    st.caption(
        f":material/check_circle: Completed {current.get('created_at', 'just now')}   ·   "
        f":material/verified_user: Praat + {winning_model} ML   ·   "
        f":material/mic: Source: {current['audio_source']}"
    )

    if qual.get("quality_warnings"):
        for w in qual["quality_warnings"]:
            st.warning(w, icon=":material/warning:")

    # Composite Screening Score Card
    score_100 = int(round(exp.probability * 100.0))
    triage_lbl, pill_cls, _ = _triage_badge(exp.probability)
    top_border = "#0f766e" if exp.probability < 0.40 else ("#d97706" if exp.probability < 0.70 else "#c25e50")

    with st.container(border=True):
        st.markdown(
            f'<div style="height:4px;background:{top_border};border-radius:4px;margin:-1rem -1rem 1rem -1rem;"></div>',
            unsafe_allow_html=True,
        )
        sc_left, sc_right = st.columns([2.2, 1.0])
        with sc_left:
            st.markdown('<div class="nv-eyebrow">COMPOSITE SCREENING SCORE</div>', unsafe_allow_html=True)
            st.markdown(
                f"<div style='font-size:2.4rem;font-weight:700;color:#0f172a;line-height:1.1'>{score_100} <span style='font-size:1.1rem;color:#94a3b8;font-weight:500'>/100</span></div>",
                unsafe_allow_html=True,
            )
            st.markdown(f'<div style="margin:0.45rem 0 0.75rem 0;"><span class="nv-pill {pill_cls}">• {exp.risk_tier}</span></div>', unsafe_allow_html=True)
            st.write(exp.summary_text)
        with sc_right:
            st.plotly_chart(_build_donut_ring(exp.probability), width="stretch")

        st.divider()
        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#64748b;margin-bottom:0.3rem;">
                <span>Acoustic risk spectrum</span>
                <span>0–40 Low · 40–70 Monitor · 70–100 Elevated</span>
            </div>
            <div style="position:relative;height:7px;border-radius:999px;background:linear-gradient(90deg,#10b981 0%,#f59e0b 50%,#ef4444 100%);">
                <div style="position:absolute;left:calc({min(98, max(1, score_100))}% - 3px);top:-4px;width:4px;height:15px;background:#0f172a;border-radius:2px;"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Acoustic Domains Card ("What shaped the score")
    with st.container(border=True):
        st.markdown('<div class="nv-eyebrow">ACOUSTIC DOMAINS</div>', unsafe_allow_html=True)
        st.markdown("### What shaped the score")
        st.caption("Relative signal strength across the 12 extracted Praat vocal biomarkers (0–4 clinical index).")

        for dom in _compute_domain_scores(current["features"]):
            pct_w = min(100.0, max(4.0, dom["score"] / 4.0 * 100.0))
            st.markdown(
                f"""
                <div class="nv-domain-row">
                    <div class="nv-domain-head">
                        <div>
                            <div class="nv-domain-title">{dom['title']}</div>
                            <div class="nv-domain-sub">{dom['sub']}</div>
                        </div>
                        <div class="nv-domain-score">{dom['score']}<span style="color:#94a3b8;font-weight:400">/4</span></div>
                    </div>
                    <div class="nv-track">
                        <div class="nv-fill" style="width:{pct_w:.1f}%;background:{dom['color']};"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Deep Dive Tabs: SHAP Explainability, Biomarker Table, Audio Waveforms
    t_shap, t_bio, t_sig = st.tabs(
        [
            ":material/psychology: SHAP Attribution & Drivers",
            ":material/table_chart: 12-Biomarker Reference Table",
            ":material/graphic_eq: Audio Waveforms & Spectrogram",
        ]
    )
    with t_shap:
        st.plotly_chart(build_waterfall_plotly(exp), width="stretch")
        dc1, dc2 = st.columns(2)
        with dc1:
            st.markdown("**Risk-elevating vocal cues**")
            pos = [d for d in exp.drivers if d["shap_impact"] > 0]
            if not pos:
                st.success("No biomarkers pushed screening risk upward.")
            for d in pos[:5]:
                st.markdown(f"- **{d['display_name']}** (`{d['shap_impact']:+.4f}`): {d['explanation_text']}")
        with dc2:
            st.markdown("**Stabilizing / protective cues**")
            neg = [d for d in exp.drivers if d["shap_impact"] < 0]
            if not neg:
                st.info("No strong negative-SHAP stabilizing biomarkers.")
            for d in neg[:5]:
                st.markdown(f"- **{d['display_name']}** (`{d['shap_impact']:+.4f}`): {d['explanation_text']}")

    with t_bio:
        driver_map = {d["feature"]: d for d in exp.drivers}
        rows = []
        for f in FEATURE_NAMES:
            d = driver_map[f]
            low, high = d["healthy_range"]
            ref = f"{low*1e6:.0f}–{high*1e6:.0f} µs" if f == "jitter_abs" else f"{low:.4g}–{high:.4g} {d['unit']}"
            rows.append(
                {
                    "Biomarker": d["display_name"],
                    "Measured": d["formatted_value"],
                    "Healthy Reference": ref,
                    "Status": d["status"],
                    "SHAP Impact": round(d["shap_impact"], 4),
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with t_sig:
        if prep is not None and visuals is not None:
            st.plotly_chart(_build_waveform_plot(prep), width="stretch")
            sc1, sc2 = st.columns(2)
            with sc1:
                st.plotly_chart(_build_spectrogram_plot(visuals), width="stretch")
            with sc2:
                st.plotly_chart(_build_mfcc_plot(visuals), width="stretch")
        else:
            st.info("Time-frequency waveforms are available immediately after running a live/uploaded voice screening.")

    # Suggested Next Steps Card
    with st.container(border=True):
        st.markdown('<div class="nv-eyebrow">SUGGESTED NEXT STEPS</div>', unsafe_allow_html=True)
        st.markdown("### Bring this into the conversation")
        if exp.probability >= 0.70:
            steps = [
                (_SVG["stethoscope"], "Discuss with a neurologist", "Consider a full clinical movement examination (MDS-UPDRS III) and follow-up diagnostics."),
                (_SVG["activity"], "Repeat in a quiet environment", "Verify whether background noise or vocal fatigue affected sustained phonation clarity."),
                (_SVG["calendar"], "Track pattern longitudinally", "Log repeat voice samples over 4–6 weeks to monitor biomarker consistency."),
            ]
        elif exp.probability >= 0.40:
            steps = [
                (_SVG["mic"], "Repeat in a quiet room (WAV / Live Mic)", "Moderate scores can reflect room noise or lossy MP3 compression rather than vocal pathology."),
                (_SVG["activity"], "Track the pattern over time", "Repeat a steady 4-second /a/ vowel sample in 2–4 weeks to establish a personal baseline."),
                (_SVG["stethoscope"], "Consult a clinician if motor symptoms exist", "Share this report with a physician if tremor, rigidity, or bradykinesia are present."),
            ]
        else:
            steps = [
                (_SVG["check_circle"], "Acoustic biomarkers within low-risk range", "Vocal perturbation and harmonic clarity markers align with healthy sustained-vowel baselines."),
                (_SVG["calendar"], "Routine baseline tracking", "Save this session to track vocal stability over future checkups."),
            ]
        for icon, title, desc in steps:
            st.markdown(
                f"""
                <div style="display:flex;align-items:flex-start;gap:0.85rem;padding:0.65rem 0;border-bottom:1px solid #f1f5f9;">
                    <span class="nv-icon-badge">{icon}</span>
                    <div>
                        <div style="font-weight:600;font-size:0.9rem;color:#0f172a;">{title}</div>
                        <div style="font-size:0.82rem;color:#64748b;">{desc}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="nv-sidebar-note">
            <strong>Clinical context matters.</strong> This is an academic, non-invasive voice screening aid developed at
            B.M.S. College of Engineering (Dept. of CSE) under UN SDG 3. It is not a standalone medical diagnosis.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_system_status(
    records: List[Dict[str, Any]],
    metrics_summary: Dict[str, Any],
    master_df: pd.DataFrame,
) -> None:
    st.markdown('<div class="nv-eyebrow">SYSTEM & BENCHMARKS</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="nv-h1">System status & model validation</h1>', unsafe_allow_html=True)

    if st.button("Run connectivity & pipeline check", icon=":material/refresh:", type="primary", width="stretch", key="sys_chk_btn"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

    winning_model = metrics_summary["winning_model"]
    win_m = metrics_summary["benchmarks"][winning_model]

    st.markdown(
        f"""
        <div class="nv-banner">
            <div style="display:flex;align-items:center;gap:0.85rem;">
                <span class="nv-icon-badge">{_SVG["wifi"]}</span>
                <div>
                    <div class="nv-eyebrow" style="margin:0;">ML PIPELINE · CONNECTED</div>
                    <p class="nv-banner-title">Your workspace is ready for screening.</p>
                    <p class="nv-banner-sub">Praat-Parselmouth, PyAV, {winning_model}, SHAP TreeExplainer, and SQLite are all operational.</p>
                </div>
            </div>
            <span class="nv-pill nv-pill-green">• Operational</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("### Service checks")
        st.caption("Live status of local biomedical signal processing, ML artifacts, and persistence.")
        scaler_label = metrics_summary.get("scaler_name", "PowerTransformer")
        checks = [
            (_SVG["mic"], "Audio Preprocessing & PyAV Decoder", "16 kHz mono, 75–4500 Hz bandpass, spectral noise gate, despiker", "Connected"),
            (_SVG["cpu"], f"Serialized Classifier ({winning_model} + {scaler_label})", f"5-fold Group CV ROC-AUC {win_m['roc_auc_mean']:.3f} | Acc {win_m['accuracy_mean'] * 100:.1f}%", "Loaded"),
            (_SVG["database"], "SQLite Patient Registry", f"{len(records)} screening session(s) stored", "Available"),
            (_SVG["file_text"], "fpdf2 Clinical PDF Generator", "Structured multi-page report export", "Ready"),
        ]
        for icon, name, sub, status in checks:
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;justify-content:space-between;padding:0.7rem 0;border-bottom:1px solid #f1f5f9;">
                    <div style="display:flex;align-items:center;gap:0.75rem;">
                        <span class="nv-icon-badge">{icon}</span>
                        <div>
                            <div style="font-weight:600;font-size:0.9rem;">{name}</div>
                            <div style="font-size:0.78rem;color:#64748b;">{sub}</div>
                        </div>
                    </div>
                    <span class="nv-pill nv-pill-green">• {status}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Multi-Dataset Corpus & Benchmark Comparison
    with st.container(border=True):
        st.markdown("### Harmonized multi-dataset corpus & CV benchmarks")
        st.caption(metrics_summary["cv_strategy"])

        ds_stats = metrics_summary["all_harmonized_datasets"]
        ds_cols = st.columns(len(ds_stats))
        pretty = {
            "oxford": "Oxford (UCI 174)",
            "sakar": "Sakar (UCI 470)",
            "istanbul": "Istanbul (UCI 301)",
            "telemonitoring": "Telemonitoring (UCI 189)",
        }
        for col, (src, st_d) in zip(ds_cols, ds_stats.items()):
            col.metric(pretty.get(src, src), f"{st_d['samples']:,} rows", f"{st_d['subjects']} speakers")

        bench_rows = [
            {
                "Classifier": f"★ {m}" if m == winning_model else m,
                "ROC-AUC": d["roc_auc_mean"],
                "Accuracy": d["accuracy_mean"],
                "F1-Score": d["f1_mean"],
                "Balanced Acc": d["balanced_accuracy_mean"],
                "Sensitivity": d["sensitivity_mean"],
                "Specificity": d["specificity_mean"],
                "Subj-Agg AUC": d.get("subject_level_cv", {}).get("roc_auc", d["roc_auc_mean"]),
                "Subj-Agg Acc": d.get("subject_level_cv", {}).get("accuracy", d["accuracy_mean"]),
            }
            for m, d in metrics_summary["benchmarks"].items()
        ]
        st.dataframe(pd.DataFrame(bench_rows).sort_values("ROC-AUC", ascending=False), width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            roc_fig = go.Figure()
            for mname, m in metrics_summary["benchmarks"].items():
                rc = m["roc_curve"]
                roc_fig.add_trace(
                    go.Scatter(
                        x=rc["fpr"],
                        y=rc["tpr"],
                        mode="lines",
                        name=f"{mname} ({m['roc_auc_mean']:.3f})",
                        line=dict(width=3 if mname == winning_model else 1.5),
                    )
                )
            roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="#94a3b8")))
            roc_fig.update_layout(title="Subject-Disjoint ROC Curves", xaxis_title="FPR", yaxis_title="TPR", height=320, template="plotly_white")
            st.plotly_chart(roc_fig, width="stretch")

        with c2:
            cm = win_m["confusion_matrix"]
            cm_fig = go.Figure(
                go.Heatmap(
                    z=[[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                    x=["Pred Healthy", "Pred PD"],
                    y=["Actual Healthy", "Actual PD"],
                    text=[[f"TN: {cm['tn']}", f"FP: {cm['fp']}"], [f"FN: {cm['fn']}", f"TP: {cm['tp']}"]],
                    texttemplate="%{text}",
                    colorscale="Teal",
                    showscale=False,
                )
            )
            cm_fig.update_layout(title=f"OOF Confusion Matrix — {winning_model}", height=320, template="plotly_white")
            st.plotly_chart(cm_fig, width="stretch")


# =============================================================================
# MAIN APP ENTRYPOINT
# =============================================================================


def main() -> None:
    active_models_dir = _ensure_artifacts_ready()
    _init_session_state()

    explainer = load_explainer(str(active_models_dir))
    metrics_summary = load_metrics_summary(str(active_models_dir))
    master_df = load_master_dataset()
    records = get_all_screenings(limit=250, db_path=DEFAULT_DB_PATH)
    winning_model = metrics_summary["winning_model"]

    # Sidebar Navigation Drawer (Neurova Style)
    with st.sidebar:
        st.markdown(
            f"""
            <div class="nv-brand-wrap">
                <div class="nv-brand-logo">{_SVG["logo_bars"]}</div>
                <div>
                    <div style="font-weight:700;font-size:1.08rem;line-height:1.1;color:#0f172a;">neurova</div>
                    <div style="font-size:0.68rem;letter-spacing:0.08em;color:#64748b;font-weight:600;">VOICE SCREENING LAB</div>
                </div>
            </div>
            <div class="nv-ws-box">
                <div style="display:flex;align-items:center;gap:0.65rem;">
                    <span class="nv-icon-badge" style="width:32px;height:32px;border-radius:8px;">{_SVG["heart_pulse"]}</span>
                    <div>
                        <div style="font-weight:600;font-size:0.84rem;color:#0f172a;">Clinical workspace</div>
                        <div style="font-size:0.74rem;color:#64748b;">BMS Neurology · Live ML</div>
                    </div>
                </div>
                <span class="nv-dot-live" title="Online"></span>
            </div>
            <div style="font-size:0.7rem;letter-spacing:0.08em;color:#94a3b8;font-weight:700;margin-bottom:0.4rem;">WORKSPACE</div>
            """,
            unsafe_allow_html=True,
        )

        current_page = st.session_state["nav_page"]
        for p in PAGES:
            is_active = p == current_page
            if st.button(
                p,
                icon=PAGE_ICONS[p],
                key=f"nav_{p}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                _go(p, step=1 if p == "New assessment" else None)

        st.markdown(
            """
            <div class="nv-sidebar-note">
                <strong>Decision support only</strong><br/>
                This screening is not a diagnosis. Clinical judgment remains essential.<br/><br/>
                <span style="color:#64748b;">
                <strong>BMSCE Dept. of CSE</strong><br/>
                Guide: Prof. Namitha S J<br/>
                Natali · Om · Nayansikha · Ujwal<br/>
                UN SDG 3 Aligned
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Top Breadcrumb + Quick Screen Pill
    top_l, top_r = st.columns([4, 1.15])
    with top_l:
        st.markdown(
            f'<div class="nv-breadcrumb">Workspace &nbsp;/&nbsp; <strong>{current_page}</strong></div>',
            unsafe_allow_html=True,
        )
    with top_r:
        if st.button("Quick screen", icon=":material/auto_awesome:", type="primary", key="top_quick_screen", width="stretch"):
            _go("New assessment", step=2)

    st.markdown("<hr style='margin:0.35rem 0 1.25rem 0;border:none;border-top:1px solid #e5e7eb;'/>", unsafe_allow_html=True)

    if current_page == "Overview":
        _render_overview(records, metrics_summary, master_df, explainer)
    elif current_page == "New assessment":
        _render_new_assessment(explainer, winning_model)
    elif current_page == "Patient registry":
        _render_patient_registry(records, explainer)
    elif current_page == "Reports & risk":
        _render_reports_and_risk(records, explainer, winning_model)
    else:
        _render_system_status(records, metrics_summary, master_df)


if __name__ == "__main__":
    main()
