"""Parkinson's Screening Through Voice Analysis — Production Streamlit Application.

Institution: Department of Computer Science & Engineering,
             B.M.S. College of Engineering, Bangalore
Guide:       Prof. Namitha S J (Assistant Professor)
Team:        Natali Pawar (1WN24CS169), Om Chaurasia (1WN24CS188),
             Nayansikha Jain (1WN24CS172), Ujwal Kotennavar (1BM25CS534)
SDG:         UN SDG 3 – Good Health and Well-Being
"""

from __future__ import annotations

import json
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
from src.report_generator import generate_clinical_pdf
from src.train_pipeline import DEFAULT_MODELS_DIR, train_and_export

APP_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Parkinson's Screening Through Voice Analysis",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0f766e 100%);
        padding: 1.35rem 1.75rem;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 1.0rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.01em;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #cbd5e1;
        margin: 0;
    }
    .sdg-pill {
        display: inline-block;
        background: rgba(16, 185, 129, 0.22);
        border: 1px solid rgba(52, 211, 153, 0.55);
        color: #a7f3d0;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.55rem;
    }
    .risk-card-low {
        background: #ecfdf5; border-left: 6px solid #10b981;
        padding: 1rem; border-radius: 8px; color: #064e3b;
    }
    .risk-card-mod {
        background: #fffbeb; border-left: 6px solid #f59e0b;
        padding: 1rem; border-radius: 8px; color: #78350f;
    }
    .risk-card-high {
        background: #fef2f2; border-left: 6px solid #ef4444;
        padding: 1rem; border-radius: 8px; color: #7f1d1d;
    }
    .driver-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.6rem;
        color: #0f172a;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _ensure_artifacts_ready() -> None:
    """Ensure harmonized dataset, demo audio, and trained model artifacts exist."""
    needed_models = [
        DEFAULT_MODELS_DIR / "best_model.pkl",
        DEFAULT_MODELS_DIR / "scaler.pkl",
        DEFAULT_MODELS_DIR / "feature_config.json",
        DEFAULT_MODELS_DIR / "metrics_summary.json",
    ]
    if not DEFAULT_PROCESSED_PATH.exists():
        with st.spinner("Harmonizing multi-cohort UCI Parkinson's datasets..."):
            harmonize_all(output_path=DEFAULT_PROCESSED_PATH, demo_dir=DEFAULT_DEMO_DIR)
    if not any(DEFAULT_DEMO_DIR.glob("*.wav")):
        generate_sample_demo_audio(demo_dir=DEFAULT_DEMO_DIR)
    if not all(p.exists() for p in needed_models):
        with st.spinner("Training & benchmarking leakage-free voice screening models..."):
            train_and_export(master_csv_path=DEFAULT_PROCESSED_PATH, models_dir=DEFAULT_MODELS_DIR)
    init_db(DEFAULT_DB_PATH)


@st.cache_resource
def load_explainer() -> VoiceScreeningExplainer:
    return VoiceScreeningExplainer(DEFAULT_MODELS_DIR)


@st.cache_data
def load_metrics_summary() -> Dict[str, Any]:
    with open(DEFAULT_MODELS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_master_dataset() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_PROCESSED_PATH)


def _build_risk_gauge(prob: float, risk_tier: str) -> go.Figure:
    pct = prob * 100.0
    bar_color = "#10b981" if prob < 0.40 else ("#f59e0b" if prob < 0.70 else "#ef4444")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": f"<b>PD Acoustic Risk Score</b><br><span style='font-size:13px'>{risk_tier}</span>"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color, "thickness": 0.32},
                "steps": [
                    {"range": [0, 40], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [40, 70], "color": "rgba(245, 158, 11, 0.20)"},
                    {"range": [70, 100], "color": "rgba(239, 68, 68, 0.20)"},
                ],
                "threshold": {"line": {"color": "#0f172a", "width": 3}, "thickness": 0.75, "value": 50},
            },
        )
    )
    fig.update_layout(height=275, margin=dict(l=20, r=20, t=55, b=10))
    return fig


def _build_waveform_plot(prep: PreprocessedAudio) -> go.Figure:
    t_raw = np.arange(len(prep.y_raw)) / float(prep.sr)
    t_clean = np.arange(len(prep.y)) / float(prep.sr)
    step_r = max(1, len(t_raw) // 2500)
    step_c = max(1, len(t_clean) // 2500)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_raw[::step_r],
            y=prep.y_raw[::step_r],
            mode="lines",
            name="Raw (16 kHz Mono)",
            line=dict(color="#94a3b8", width=1),
            opacity=0.65,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_clean[::step_c],
            y=prep.y[::step_c],
            mode="lines",
            name="Preprocessed (20 dB Trim + Median Filter)",
            line=dict(color="#2563eb", width=1.2),
        )
    )
    fig.update_layout(
        title="Voice Waveform: Raw vs Preprocessed",
        xaxis_title="Time (s)",
        yaxis_title="Normalized Amplitude",
        height=270,
        margin=dict(l=40, r=20, t=45, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        template="plotly_white",
    )
    return fig


def _build_spectrogram_plot(visuals: LibrosaVisuals) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=visuals.mel_times,
            y=visuals.mel_freqs,
            z=visuals.mel_spec_db,
            colorscale="Magma",
            colorbar=dict(title="dB"),
            name="Mel-Spectrogram",
        )
    )
    valid = ~np.isnan(visuals.f0_contour)
    if np.any(valid):
        fig.add_trace(
            go.Scatter(
                x=visuals.f0_times[valid],
                y=visuals.f0_contour[valid],
                mode="lines",
                name="F0 Pitch Contour (Hz)",
                line=dict(color="#22d3ee", width=2.2),
            )
        )
    fig.update_layout(
        title=f"Mel-Spectrogram & Fundamental Frequency (F0) Contour (F0 std = {visuals.f0_std_hz:.2f} Hz)",
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        yaxis=dict(range=[0, 4000]),
        height=310,
        margin=dict(l=45, r=20, t=45, b=35),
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
        title="13-Band MFCC Spectral Envelope Dynamics",
        xaxis_title="Time (s)",
        yaxis_title="Cepstral Coefficient",
        height=290,
        margin=dict(l=65, r=20, t=45, b=35),
        template="plotly_white",
    )
    return fig


def _build_cohort_comparison_chart(
    features: Dict[str, float], feature_config: Dict[str, Any]
) -> go.Figure:
    """Compare patient's biomarkers (log/IQ-normalized) against HC and PD cohort medians."""
    hc_med = feature_config["cohort_reference"]["hc_medians"]
    pd_med = feature_config["cohort_reference"]["pd_medians"]
    iqr = feature_config["cohort_reference"]["overall_iqr"]

    labels = [FEATURE_METADATA[f]["short_name"] for f in FEATURE_NAMES]

    def _robust_z(d: Dict[str, float]) -> List[float]:
        vals = []
        for f in FEATURE_NAMES:
            med = float(iqr[f]["median"])
            span = max(float(iqr[f]["q75"]) - float(iqr[f]["q25"]), 1e-8)
            vals.append(float(np.clip((float(d[f]) - med) / span, -3.0, 4.0)))
        return vals

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=_robust_z(hc_med) + [_robust_z(hc_med)[0]],
            theta=labels + [labels[0]],
            fill="toself",
            name="Healthy Control Median",
            line=dict(color="#10b981", width=2),
            fillcolor="rgba(16, 185, 129, 0.15)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=_robust_z(pd_med) + [_robust_z(pd_med)[0]],
            theta=labels + [labels[0]],
            fill="toself",
            name="Parkinson's Cohort Median",
            line=dict(color="#ef4444", width=2, dash="dash"),
            fillcolor="rgba(239, 68, 68, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=_robust_z(features) + [_robust_z(features)[0]],
            theta=labels + [labels[0]],
            fill="toself",
            name="Current Patient Voice",
            line=dict(color="#2563eb", width=3),
            fillcolor="rgba(37, 99, 235, 0.18)",
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[-2.5, 3.5])),
        title="Biomarker Footprint vs Cohort Medians (Robust IQR Z-Scores)",
        height=440,
        margin=dict(l=55, r=55, t=55, b=35),
    )
    return fig


def _run_screening(
    audio_bytes: bytes,
    audio_source: str,
    patient_info: Dict[str, Any],
    explainer: VoiceScreeningExplainer,
    winning_model_name: str,
    auto_save: bool,
) -> Dict[str, Any]:
    """Execute full preprocessing -> Praat/Librosa -> ML+SHAP -> optional SQLite persistence."""
    prep = preprocess_audio(audio_bytes)
    features = extract_praat_features(prep.y, sr=prep.sr)
    visuals = extract_librosa_visuals(prep.y, sr=prep.sr)
    explanation = explainer.predict_and_explain(features)

    quality_dict = {
        "raw_duration_s": prep.raw_duration_s,
        "trimmed_duration_s": prep.trimmed_duration_s,
        "rms_db": prep.rms_db,
        "snr_estimate_db": prep.snr_estimate_db,
        "clipping_ratio": prep.clipping_ratio,
        "quality_ok": prep.quality_ok,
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
            notes=patient_info["notes"],
            db_path=DEFAULT_DB_PATH,
        )

    return {
        "prep": prep,
        "features": features,
        "visuals": visuals,
        "explanation": explanation,
        "quality": quality_dict,
        "audio_bytes": audio_bytes,
        "audio_source": audio_source,
        "patient_info": dict(patient_info, audio_source=audio_source),
        "saved_id": saved_id,
    }


def main() -> None:
    _ensure_artifacts_ready()
    explainer = load_explainer()
    metrics_summary = load_metrics_summary()
    master_df = load_master_dataset()
    winning_model = metrics_summary["winning_model"]
    win_metrics = metrics_summary["benchmarks"][winning_model]

    # Top Hero Banner
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🎙️ Parkinson's Screening Through Voice Analysis</div>
            <p class="hero-sub">
                Identifying Voice Patterns Associated with Parkinson's Disease &nbsp;|&nbsp;
                Department of Computer Science &amp; Engineering, B.M.S. College of Engineering, Bangalore
            </p>
            <span class="sdg-pill">UN SDG 3 &ndash; Good Health &amp; Well-Being (Non-Invasive Early Neurological Screening)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar: Patient Intake + Model Summary + Team Info
    with st.sidebar:
        st.header("🧑‍⚕️ Patient Intake")
        patient_id = st.text_input("Patient ID", value="PT-BMS-001")
        patient_name = st.text_input("Patient Name / Alias", value="Screening Subject A")
        col_a, col_s = st.columns(2)
        with col_a:
            age = st.number_input("Age", min_value=18, max_value=105, value=62, step=1)
        with col_s:
            sex = st.selectbox("Sex", ["Male", "Female", "Other", "Unspecified"])
        notes = st.text_area("Clinical Notes", value="", placeholder="e.g., Sustained /a/ phonation, morning session", height=70)
        auto_save = st.checkbox("Auto-save screenings to SQLite history", value=True)

        patient_info = {
            "patient_id": patient_id,
            "patient_name": patient_name,
            "age": int(age),
            "sex": sex,
            "notes": notes,
        }

        st.divider()
        st.subheader("🤖 Active Classifier")
        st.markdown(
            f"**Model:** `{winning_model}`  \n"
            f"**5-Fold Group CV ROC-AUC:** `{win_metrics['roc_auc_mean']:.3f} ± {win_metrics['roc_auc_std']:.3f}`  \n"
            f"**Sensitivity / F1:** `{win_metrics['sensitivity_mean']*100:.1f}%` / `{win_metrics['f1_mean']:.3f}`  \n"
            f"**Training Cohort:** `{metrics_summary['training_cohort']['samples']}` samples "
            f"(`{metrics_summary['training_cohort']['subjects']}` speakers)"
        )

        st.divider()
        st.caption(
            "**Project Guide:** Prof. Namitha S J (Assistant Professor)  \n"
            "**Team Members:** Natali Pawar (1WN24CS169), Om Chaurasia (1WN24CS188), "
            "Nayansikha Jain (1WN24CS172), Ujwal Kotennavar (1BM25CS534)"
        )
        st.warning(
            "**Medical Disclaimer:** Early non-invasive acoustic screening aid only. "
            "Not a standalone diagnosis for Parkinson's disease.",
            icon="⚠️",
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎙️ 1. Live Voice Screening",
            "🧠 2. Explainable AI (SHAP)",
            "📊 3. Model Benchmarks & Datasets",
            "🗂️ 4. Patient History & Trends",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE VOICE SCREENING & RECORDING
    # =========================================================================
    with tab1:
        st.info(
            "**Clinical Recording Protocol:** Speak in a quiet room, hold the microphone 15–20 cm away, "
            "take a comfortable breath, and sustain a steady **`/a/`** vowel (*\"aaaah\"*) for **3–5 seconds**.",
            icon="🗣️",
        )

        input_mode = st.radio(
            "Select Audio Input Source",
            ["🧪 Sample Demo Audio (.wav)", "🎙️ Live Microphone Recording", "📁 Upload Audio File"],
            horizontal=True,
        )

        audio_bytes: Optional[bytes] = None
        audio_source_label: str = ""
        audio_mime: str = "audio/wav"

        if input_mode == "🎙️ Live Microphone Recording":
            mic_audio = st.audio_input("Record sustained /a/ vowel (3–5 seconds)")
            if mic_audio is not None:
                audio_bytes = mic_audio.getvalue()
                audio_source_label = "Live Microphone"
                audio_mime = getattr(mic_audio, "type", None) or "audio/wav"
        elif input_mode == "📁 Upload Audio File":
            uploaded = st.file_uploader(
                "Upload voice recording (.wav, .mp3, .m4a, .flac, .ogg, .webm)",
                type=["wav", "mp3", "m4a", "aac", "flac", "ogg", "webm"],
            )
            if uploaded is not None:
                audio_bytes = uploaded.getvalue()
                audio_source_label = f"Upload: {uploaded.name}"
                audio_mime = uploaded.type or "audio/mpeg"
        else:
            demo_files = sorted(DEFAULT_DEMO_DIR.glob("*.wav"))
            if demo_files:
                demo_names = [p.name for p in demo_files]
                selected_demo = st.selectbox("Choose a synthetic / demo sustained-/a/ sample", demo_names)
                demo_path = DEFAULT_DEMO_DIR / selected_demo
                audio_bytes = demo_path.read_bytes()
                audio_source_label = f"Demo: {selected_demo}"
            else:
                st.warning("No .wav files found in data/sample_demo_audio/.")

        col_play, col_btn = st.columns([3, 1])
        with col_play:
            if audio_bytes is not None:
                st.audio(audio_bytes, format=audio_mime)
        with col_btn:
            analyze_clicked = st.button(
                "🔬 Run Voice Screening",
                type="primary",
                width="stretch",
                disabled=(audio_bytes is None),
            )

        if analyze_clicked and audio_bytes is not None:
            try:
                with st.spinner("Preprocessing 16 kHz audio, extracting Praat biomarkers, and computing SHAP..."):
                    result = _run_screening(
                        audio_bytes=audio_bytes,
                        audio_source=audio_source_label,
                        patient_info=patient_info,
                        explainer=explainer,
                        winning_model_name=winning_model,
                        auto_save=auto_save,
                    )
                    st.session_state["current_screening"] = result
            except Exception as exc:
                st.error(f"Audio screening failed: {exc}")

        current = st.session_state.get("current_screening")
        if current:
            prep: PreprocessedAudio = current["prep"]
            exp: ExplanationResult = current["explanation"]
            visuals: LibrosaVisuals = current["visuals"]
            qual: Dict[str, Any] = current["quality"]

            if current.get("saved_id"):
                st.success(f"Screening saved to SQLite registry (Record ID #{current['saved_id']}).")

            if qual["quality_warnings"]:
                for w in qual["quality_warnings"]:
                    st.warning(w, icon="⚠️")

            # Top Metrics Row
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Voiced Duration", f"{qual['trimmed_duration_s']:.2f} s", f"Raw {qual['raw_duration_s']:.2f} s")
            q2.metric("Estimated SNR", f"{qual['snr_estimate_db']:.1f} dB")
            q3.metric("Mean Pitch (F0)", f"{current['features']['fo_hz']:.1f} Hz")
            q4.metric("Harmonics-to-Noise (HNR)", f"{current['features']['hnr']:.2f} dB")

            col_gauge, col_summary = st.columns([1.15, 1.85])
            with col_gauge:
                st.plotly_chart(_build_risk_gauge(exp.probability, exp.risk_tier), width="stretch")

            with col_summary:
                card_cls = (
                    "risk-card-low"
                    if exp.probability < 0.40
                    else ("risk-card-mod" if exp.probability < 0.70 else "risk-card-high")
                )
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <h4 style="margin:0 0 0.4rem 0;">{exp.risk_tier} ({exp.probability*100:.1f}% Risk Score)</h4>
                        <p style="margin:0;">{exp.summary_text}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown("##### Actions")
                act_c1, act_c2 = st.columns(2)
                with act_c1:
                    if not current.get("saved_id"):
                        if st.button("💾 Save Screening to History", width="stretch"):
                            new_id = save_screening(
                                patient_id=patient_info["patient_id"],
                                patient_name=patient_info["patient_name"],
                                age=patient_info["age"],
                                sex=patient_info["sex"],
                                audio_source=current["audio_source"],
                                audio_duration_s=prep.trimmed_duration_s,
                                risk_probability=exp.probability,
                                risk_tier=exp.risk_tier,
                                model_name=winning_model,
                                features=current["features"],
                                shap_values=exp.shap_values,
                                drivers=exp.drivers,
                                notes=patient_info["notes"],
                                db_path=DEFAULT_DB_PATH,
                            )
                            current["saved_id"] = new_id
                            st.rerun()
                    else:
                        st.caption(f"Stored in SQLite DB as Record #{current['saved_id']}")
                with act_c2:
                    pdf_bytes = generate_clinical_pdf(
                        explanation=exp,
                        patient_info=current["patient_info"],
                        model_name=winning_model,
                        y_clean=prep.y,
                        sr=prep.sr,
                        visuals=visuals,
                        quality_metrics=qual,
                    )
                    st.download_button(
                        label="📄 Download Clinical PDF Report",
                        data=pdf_bytes,
                        file_name=f"PD_Voice_Report_{current['patient_info']['patient_id']}.pdf",
                        mime="application/pdf",
                        width="stretch",
                    )

            # Time-frequency Visualizations
            st.subheader("Acoustic Signal & Time-Frequency Diagnostics")
            st.plotly_chart(_build_waveform_plot(prep), width="stretch")
            vcol1, vcol2 = st.columns(2)
            with vcol1:
                st.plotly_chart(_build_spectrogram_plot(visuals), width="stretch")
            with vcol2:
                st.plotly_chart(_build_mfcc_plot(visuals), width="stretch")

            # 12-Biomarker Table
            st.subheader("12-Biomarker Clinical Reference Comparison")
            table_rows = []
            driver_map = {d["feature"]: d for d in exp.drivers}
            for f in FEATURE_NAMES:
                d = driver_map[f]
                low, high = d["healthy_range"]
                ref = f"{low*1e6:.0f}–{high*1e6:.0f} µs" if f == "jitter_abs" else f"{low:.4g}–{high:.4g} {d['unit']}"
                table_rows.append(
                    {
                        "Biomarker": d["display_name"],
                        "Measured Value": d["formatted_value"],
                        "Healthy Reference": ref,
                        "Clinical Status": d["status"],
                        "SHAP Impact": round(d["shap_impact"], 4),
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    # =========================================================================
    # TAB 2: EXPLAINABLE AI (SHAP) & ACOUSTIC BIOMARKERS
    # =========================================================================
    with tab2:
        current = st.session_state.get("current_screening")
        if not current:
            st.info(
                "Run a voice screening in **Tab 1 (Live Voice Screening)** first to inspect SHAP attributions, "
                "or click below to analyze a demo Parkinson's sample immediately."
            )
            demo_path = DEFAULT_DEMO_DIR / "parkinsons_early_dysphonia.wav"
            if demo_path.exists() and st.button("🚀 Analyze Demo Sample Now"):
                st.session_state["current_screening"] = _run_screening(
                    audio_bytes=demo_path.read_bytes(),
                    audio_source=f"Demo: {demo_path.name}",
                    patient_info=patient_info,
                    explainer=explainer,
                    winning_model_name=winning_model,
                    auto_save=False,
                )
                st.rerun()
        else:
            exp = current["explanation"]
            st.subheader(f"SHAP TreeExplainer Attribution — {winning_model}")
            st.caption(
                f"Source: `{current['audio_source']}` | Predicted PD Risk: **{exp.probability*100:.1f}%** ({exp.risk_tier})"
            )

            c_wat, c_rad = st.columns([1.25, 1.0])
            with c_wat:
                st.plotly_chart(build_waterfall_plotly(exp), width="stretch")
            with c_rad:
                st.plotly_chart(
                    _build_cohort_comparison_chart(current["features"], explainer.feature_config),
                    width="stretch",
                )

            st.subheader("Plain-English Clinical Acoustic Drivers")
            pos_drivers = [d for d in exp.drivers if d["shap_impact"] > 0]
            neg_drivers = [d for d in exp.drivers if d["shap_impact"] < 0]

            dc1, dc2 = st.columns(2)
            with dc1:
                st.markdown("#### 🔺 Risk-Elevating Vocal Cues")
                if not pos_drivers:
                    st.success("No biomarkers pushed screening risk upward.")
                for d in pos_drivers[:6]:
                    st.markdown(
                        f"""
                        <div class="driver-card">
                            <strong>{d['display_name']}</strong> &nbsp;
                            <span style="color:#dc2626;font-weight:700;">({d['shap_impact']:+.4f} SHAP | {d['status']})</span><br/>
                            <span style="font-size:0.88rem;color:#334155;">{d['explanation_text']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            with dc2:
                st.markdown("#### 🟢 Stabilizing / Healthy Vocal Cues")
                if not neg_drivers:
                    st.warning("No biomarkers contributed negatively toward healthy baseline.")
                for d in neg_drivers[:6]:
                    st.markdown(
                        f"""
                        <div class="driver-card">
                            <strong>{d['display_name']}</strong> &nbsp;
                            <span style="color:#059669;font-weight:700;">({d['shap_impact']:+.4f} SHAP | {d['status']})</span><br/>
                            <span style="font-size:0.88rem;color:#334155;">{d['explanation_text']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # =========================================================================
    # TAB 3: MODEL BENCHMARKS & MULTI-DATASET INSIGHTS
    # =========================================================================
    with tab3:
        st.subheader("Harmonized Multi-Dataset Corpus")
        ds_stats = metrics_summary["all_harmonized_datasets"]
        ds_cols = st.columns(len(ds_stats))
        pretty_names = {
            "oxford": "Oxford (UCI 174)",
            "sakar": "Sakar (UCI 470)",
            "istanbul": "Istanbul (UCI 301)",
            "telemonitoring": "Telemonitoring (UCI 189)",
            "uams_wav": "UAMS Audio (.wav)",
            "mdvr_kcl_wav": "MDVR-KCL Audio (.wav)",
        }
        for col, (src, stats) in zip(ds_cols, ds_stats.items()):
            col.metric(
                pretty_names.get(src, src),
                f"{stats['samples']:,} rows",
                f"{stats['subjects']} speakers ({stats['pd_samples']} PD / {stats['hc_samples']} HC)",
            )

        st.caption(
            f"**Validation Protocol:** `{metrics_summary['cv_strategy']}` on sustained `/a/` cohorts "
            f"({metrics_summary['training_cohort']['samples']} samples across {metrics_summary['training_cohort']['subjects']} unique speakers)."
        )

        # Model Comparison Table & Bar Chart
        bench_rows = []
        for mname, m in metrics_summary["benchmarks"].items():
            bench_rows.append(
                {
                    "Classifier": f"🏆 {mname}" if mname == winning_model else mname,
                    "ROC-AUC": m["roc_auc_mean"],
                    "ROC-AUC Std": m["roc_auc_std"],
                    "PR-AUC": m["pr_auc_mean"],
                    "F1-Score": m["f1_mean"],
                    "Balanced Acc": m["balanced_accuracy_mean"],
                    "Sensitivity": m["sensitivity_mean"],
                    "Specificity": m["specificity_mean"],
                }
            )
        bench_df = pd.DataFrame(bench_rows).sort_values("ROC-AUC", ascending=False)
        st.dataframe(bench_df, width="stretch", hide_index=True)

        # ROC Curve, PR Curve, Confusion Matrix, Feature Importances
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            roc_fig = go.Figure()
            for mname, m in metrics_summary["benchmarks"].items():
                rc = m["roc_curve"]
                width = 3.0 if mname == winning_model else 1.5
                roc_fig.add_trace(
                    go.Scatter(
                        x=rc["fpr"],
                        y=rc["tpr"],
                        mode="lines",
                        name=f"{mname} (AUC={m['roc_auc_mean']:.3f})",
                        line=dict(width=width),
                    )
                )
            roc_fig.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="gray"))
            )
            roc_fig.update_layout(
                title="Out-of-Fold ROC Curves (Subject-Disjoint 5-Fold CV)",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate (Sensitivity)",
                height=370,
                template="plotly_white",
            )
            st.plotly_chart(roc_fig, width="stretch")

        with r1c2:
            cm = win_metrics["confusion_matrix"]
            z_cm = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            cm_fig = go.Figure(
                go.Heatmap(
                    z=z_cm,
                    x=["Predicted Healthy", "Predicted PD"],
                    y=["Actual Healthy", "Actual PD"],
                    text=[[f"TN: {cm['tn']}", f"FP: {cm['fp']}"], [f"FN: {cm['fn']}", f"TP: {cm['tp']}"]],
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False,
                )
            )
            cm_fig.update_layout(
                title=f"OOF Confusion Matrix — {winning_model}",
                height=370,
                template="plotly_white",
            )
            st.plotly_chart(cm_fig, width="stretch")

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            imp_items = sorted(metrics_summary["winning_feature_importances"].items(), key=lambda kv: kv[1])
            imp_fig = go.Figure(
                go.Bar(
                    x=[v for _, v in imp_items],
                    y=[FEATURE_METADATA[k]["short_name"] for k, _ in imp_items],
                    orientation="h",
                    marker_color="#2563eb",
                )
            )
            imp_fig.update_layout(
                title=f"Global Acoustic Feature Importance — {winning_model}",
                xaxis_title="Normalized Importance",
                height=360,
                template="plotly_white",
            )
            st.plotly_chart(imp_fig, width="stretch")

        with r2c2:
            st.markdown("##### Cross-Cohort External Evaluation")
            aux = metrics_summary.get("auxiliary_evaluations", {})
            if "telemonitoring_pd_cohort" in aux:
                tel = aux["telemonitoring_pd_cohort"]
                st.success(
                    f"**Telemonitoring PD Cohort (UCI 189):** {tel['samples']:,} recordings ({tel['subjects']} PD patients) — "
                    f"Model PD Detection Sensitivity: **{tel['predicted_pd_rate']*100:.1f}%** "
                    f"(mean risk score {tel['mean_risk_probability']*100:.1f}%)."
                )
            if "istanbul_sustained_vowels" in aux:
                ist = aux["istanbul_sustained_vowels"]
                st.info(
                    f"**Istanbul Sustained Vowels (UCI 301):** {ist['samples']} recordings ({ist['subjects']} subjects) — "
                    f"Cross-cohort ROC-AUC: **{ist['roc_auc']:.3f}**, F1: **{ist['f1']:.3f}**."
                )

            feat_explore = st.selectbox(
                "Explore Feature Distribution Across Cohorts",
                FEATURE_NAMES,
                format_func=lambda k: FEATURE_METADATA[k]["display_name"],
            )
            sub_df = master_df[master_df["task_type"] == "sustained_vowel"].dropna(subset=[feat_explore]).copy()
            sub_df["Class"] = sub_df["label"].map({0: "Healthy Control", 1: "Parkinson's Disease"})
            dist_fig = px.box(
                sub_df,
                x="dataset_source",
                y=feat_explore,
                color="Class",
                points=False,
                title=f"{FEATURE_METADATA[feat_explore]['short_name']} Across Sustained-Vowel Cohorts",
                color_discrete_map={"Healthy Control": "#10b981", "Parkinson's Disease": "#ef4444"},
            )
            dist_fig.update_layout(height=275, margin=dict(l=35, r=15, t=40, b=30), template="plotly_white")
            st.plotly_chart(dist_fig, width="stretch")

    # =========================================================================
    # TAB 4: PATIENT HISTORY & LONGITUDINAL TRACKING
    # =========================================================================
    with tab4:
        st.subheader("SQLite Patient Screening Registry")
        records = get_all_screenings(limit=250, db_path=DEFAULT_DB_PATH)
        if not records:
            st.info("No screenings recorded yet. Run a screening in Tab 1 with auto-save enabled.")
        else:
            fcol1, fcol2 = st.columns(2)
            with fcol1:
                search_pid = st.text_input("Filter by Patient ID / Name", value="")
            with fcol2:
                tier_filter = st.selectbox(
                    "Filter by Risk Tier",
                    [
                        "All",
                        "Low Risk",
                        "Moderate Risk — Follow-Up / Quiet Retake Recommended",
                        "Elevated Risk — Neurological Evaluation Advised",
                    ],
                )

            filtered = [
                r
                for r in records
                if (
                    not search_pid.strip()
                    or search_pid.strip().lower() in r["patient_id"].lower()
                    or search_pid.strip().lower() in r["patient_name"].lower()
                )
                and (tier_filter == "All" or r["risk_tier"] == tier_filter)
            ]

            reg_df = pd.DataFrame(
                [
                    {
                        "ID": r["id"],
                        "Timestamp": r["created_at"],
                        "Patient ID": r["patient_id"],
                        "Name": r["patient_name"],
                        "Age": r["age"],
                        "Sex": r["sex"],
                        "Source": r["audio_source"],
                        "Duration (s)": round(r["audio_duration_s"] or 0.0, 2),
                        "PD Risk (%)": round(r["risk_probability"] * 100.0, 1),
                        "Risk Tier": r["risk_tier"],
                    }
                    for r in filtered
                ]
            )
            st.dataframe(reg_df, width="stretch", hide_index=True)

            # Longitudinal Trend Viewer
            unique_pids = sorted({r["patient_id"] for r in records})
            st.subheader("Longitudinal Patient Biomarker Trends")
            sel_pid = st.selectbox("Select Patient ID for Longitudinal Tracking", unique_pids)
            pat_hist = get_patient_history(sel_pid, db_path=DEFAULT_DB_PATH)
            if pat_hist:
                trend_df = pd.DataFrame(
                    [
                        {
                            "Visit": f"#{r['id']} ({r['created_at'][:16]})",
                            "PD Risk (%)": r["risk_probability"] * 100.0,
                            "Jitter Local (%)": r["features"].get("jitter_local", 0.0) * 100.0,
                            "Shimmer Local (%)": r["features"].get("shimmer_local", 0.0) * 100.0,
                            "HNR (dB)": r["features"].get("hnr", 0.0),
                        }
                        for r in pat_hist
                    ]
                )
                t_fig = px.line(
                    trend_df,
                    x="Visit",
                    y=["PD Risk (%)", "HNR (dB)"],
                    markers=True,
                    title=f"Longitudinal Screening Trajectory — {sel_pid}",
                )
                t_fig.update_layout(height=300, template="plotly_white")
                st.plotly_chart(t_fig, width="stretch")

            # Record Inspector + PDF Re-export + Delete
            st.subheader("Inspect / Export / Manage Record")
            rec_ids = [r["id"] for r in records]
            sel_rec_id = st.selectbox("Select Record ID", rec_ids)
            sel_rec = next((r for r in records if r["id"] == sel_rec_id), None)
            if sel_rec:
                ic1, ic2 = st.columns([2, 1])
                with ic1:
                    st.json({"patient": sel_rec["patient_id"], "risk_tier": sel_rec["risk_tier"], "features": sel_rec["features"]})
                with ic2:
                    hist_exp = ExplanationResult(
                        probability=sel_rec["risk_probability"],
                        risk_tier=sel_rec["risk_tier"],
                        base_value=0.5,
                        output_space="probability",
                        shap_values=sel_rec["shap_values"],
                        raw_features=sel_rec["features"],
                        drivers=sel_rec["drivers"],
                        summary_text=f"Archived screening #{sel_rec['id']} recorded on {sel_rec['created_at']}.",
                    )
                    hist_pdf = generate_clinical_pdf(
                        explanation=hist_exp,
                        patient_info={
                            "patient_id": sel_rec["patient_id"],
                            "patient_name": sel_rec["patient_name"],
                            "age": sel_rec["age"],
                            "sex": sel_rec["sex"],
                            "audio_source": sel_rec["audio_source"],
                            "notes": sel_rec["notes"],
                        },
                        model_name=sel_rec["model_name"],
                    )
                    st.download_button(
                        "📄 Re-download PDF Report",
                        data=hist_pdf,
                        file_name=f"PD_Voice_Report_{sel_rec['patient_id']}_{sel_rec['id']}.pdf",
                        mime="application/pdf",
                        width="stretch",
                    )
                    if st.button("🗑️ Delete Selected Record", width="stretch"):
                        delete_screening(sel_rec["id"], db_path=DEFAULT_DB_PATH)
                        st.rerun()


if __name__ == "__main__":
    main()
