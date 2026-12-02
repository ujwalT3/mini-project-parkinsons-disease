"""Automated end-to-end verification tests for Parkinson's Voice Screening."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest

from src.audio_preprocess import TARGET_SR, preprocess_audio
from src.database import (
    delete_screening,
    get_all_screenings,
    get_patient_history,
    get_screening_by_id,
    init_db,
    save_screening,
)
from src.dataset_harmonizer import (
    DEFAULT_DEMO_DIR,
    DEFAULT_PROCESSED_PATH,
    MASTER_COLUMNS,
    generate_sample_demo_audio,
    harmonize_all,
)
from src.explainer import (
    VoiceScreeningExplainer,
    build_waterfall_plotly,
    render_waterfall_png,
)
from src.feature_extractor import (
    FEATURE_NAMES,
    extract_librosa_visuals,
    extract_praat_features,
)
from src.report_generator import generate_clinical_pdf
from src.train_pipeline import DEFAULT_MODELS_DIR


def test_audio_preprocess_resampling_and_trimming() -> None:
    """Stereo 44.1 kHz signal with silence padding resamples to 16 kHz mono and trims."""
    sr_in = 44100
    t = np.linspace(0, 2.0, 2 * sr_in, endpoint=False)
    voiced = 0.5 * np.sin(2 * np.pi * 150.0 * t)
    silence = np.zeros(int(0.5 * sr_in), dtype=np.float32)
    mono = np.concatenate([silence, voiced, silence]).astype(np.float32)
    stereo = np.column_stack([mono, mono * 0.8])

    prep = preprocess_audio((stereo, sr_in))
    assert prep.sr == TARGET_SR
    assert prep.y.ndim == 1
    assert 1.7 <= prep.trimmed_duration_s <= 2.3
    assert prep.trimmed_duration_s < prep.raw_duration_s


def test_audio_preprocess_rejects_silence() -> None:
    """Pure silence must raise a descriptive ValueError."""
    silence = np.zeros(TARGET_SR * 2, dtype=np.float32)
    with pytest.raises(ValueError, match="silence"):
        preprocess_audio((silence, TARGET_SR))


def test_audio_preprocess_decodes_mp3_and_m4a_bytes() -> None:
    """In-memory ID3-tagged MP3 and M4A/AAC streams decode cleanly via PyAV fallback."""
    import io
    import av

    sr_in = 44100
    t = np.linspace(0, 1.5, int(1.5 * sr_in), endpoint=False)
    samples = (0.4 * np.sin(2 * np.pi * 160.0 * t)).astype(np.float32)[None, :]

    for fmt, codec in [("mp3", "mp3"), ("mp4", "aac")]:
        buf = io.BytesIO()
        with av.open(buf, mode="w", format=fmt) as container:
            stream = container.add_stream(codec, rate=sr_in)
            frame = av.AudioFrame.from_ndarray(samples, format="flt", layout="mono")
            frame.sample_rate = sr_in
            for pkt in stream.encode(frame):
                container.mux(pkt)
            for pkt in stream.encode(None):
                container.mux(pkt)
        raw_bytes = buf.getvalue()
        if fmt == "mp3":
            raw_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00" + raw_bytes

        prep = preprocess_audio(raw_bytes)
        assert prep.sr == TARGET_SR
        assert prep.trimmed_duration_s >= 1.2


def test_feature_extractor_and_librosa_visuals() -> None:
    """Demo audio extracts all 12 finite Praat features and Librosa time-frequency matrices."""
    demo_files = generate_sample_demo_audio(DEFAULT_DEMO_DIR)
    assert len(demo_files) >= 4

    hc_prep = preprocess_audio(DEFAULT_DEMO_DIR / "healthy_female_control.wav")
    pd_prep = preprocess_audio(DEFAULT_DEMO_DIR / "parkinsons_moderate_dysphonia.wav")

    hc_feats = extract_praat_features(hc_prep.y, sr=hc_prep.sr)
    pd_feats = extract_praat_features(pd_prep.y, sr=pd_prep.sr)

    assert list(hc_feats.keys()) == FEATURE_NAMES
    assert all(np.isfinite(v) for v in hc_feats.values())
    assert pd_feats["jitter_local"] > hc_feats["jitter_local"]
    assert pd_feats["shimmer_local"] > hc_feats["shimmer_local"]
    assert hc_feats["hnr"] > pd_feats["hnr"]

    visuals = extract_librosa_visuals(hc_prep.y, sr=hc_prep.sr)
    assert visuals.mel_spec_db.shape[0] == 64
    assert visuals.mfcc.shape[0] == 13
    assert len(visuals.f0_contour) == len(visuals.f0_times)


def test_dataset_harmonizer_schema_and_units() -> None:
    """Master dataset includes all 4 UCI datasets with aligned units and schema."""
    if not DEFAULT_PROCESSED_PATH.exists():
        df = harmonize_all()
    else:
        df = pd.read_csv(DEFAULT_PROCESSED_PATH)

    assert list(df.columns) == MASTER_COLUMNS
    sources = set(df["dataset_source"].unique())
    assert {"oxford", "sakar", "istanbul", "telemonitoring"}.issubset(sources)

    # Verify Istanbul unit alignment (% -> ratio) brings sustained vowels into Praat ratio scale
    ist_v = df[(df["dataset_source"] == "istanbul") & (df["task_type"] == "sustained_vowel")]
    assert 0.001 < ist_v["jitter_local"].median() < 0.05
    assert 0.01 < ist_v["shimmer_local"].median() < 0.25


def test_model_artifacts_and_clinical_separation() -> None:
    """Trained artifacts exist and separate synthetic healthy vs PD sustained vowels."""
    for fname in ["best_model.pkl", "scaler.pkl", "feature_config.json", "metrics_summary.json"]:
        assert (DEFAULT_MODELS_DIR / fname).exists(), f"Missing model artifact: {fname}"

    with open(DEFAULT_MODELS_DIR / "feature_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    assert cfg["feature_order"] == FEATURE_NAMES

    explainer = VoiceScreeningExplainer(DEFAULT_MODELS_DIR)

    for hc_name in ["healthy_female_control.wav", "healthy_male_control.wav"]:
        prep = preprocess_audio(DEFAULT_DEMO_DIR / hc_name)
        feats = extract_praat_features(prep.y, sr=prep.sr)
        res = explainer.predict_and_explain(feats)
        assert res.probability < 0.45, f"Expected low risk for {hc_name}, got {res.probability}"

    for pd_name in ["parkinsons_early_dysphonia.wav", "parkinsons_moderate_dysphonia.wav"]:
        prep = preprocess_audio(DEFAULT_DEMO_DIR / pd_name)
        feats = extract_praat_features(prep.y, sr=prep.sr)
        res = explainer.predict_and_explain(feats)
        assert res.probability > 0.65, f"Expected high risk for {pd_name}, got {res.probability}"
        assert len(res.drivers) == len(FEATURE_NAMES)
        assert set(res.shap_values.keys()) == set(FEATURE_NAMES)

        fig = build_waterfall_plotly(res)
        assert len(fig.data) == 1
        png_bytes = render_waterfall_png(res)
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def test_pdf_report_generation() -> None:
    """Clinical PDF report renders valid PDF bytes with embedded plots."""
    explainer = VoiceScreeningExplainer(DEFAULT_MODELS_DIR)
    prep = preprocess_audio(DEFAULT_DEMO_DIR / "parkinsons_early_dysphonia.wav")
    feats = extract_praat_features(prep.y, sr=prep.sr)
    visuals = extract_librosa_visuals(prep.y, sr=prep.sr)
    res = explainer.predict_and_explain(feats)

    pdf_bytes = generate_clinical_pdf(
        explanation=res,
        patient_info={
            "patient_id": "PT-TEST-01",
            "patient_name": "Test Patient",
            "age": 65,
            "sex": "Male",
            "audio_source": "parkinsons_early_dysphonia.wav",
            "notes": "Sustained /a/ test — unicode check µs -> OK",
        },
        model_name="Extra Trees",
        y_clean=prep.y,
        sr=prep.sr,
        visuals=visuals,
        quality_metrics={
            "trimmed_duration_s": prep.trimmed_duration_s,
            "snr_estimate_db": prep.snr_estimate_db,
            "rms_db": prep.rms_db,
        },
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 10_000


def test_sqlite_database_crud(tmp_path: Path) -> None:
    """SQLite CRUD operations persist, filter, track longitudinally, and delete cleanly."""
    db_file = tmp_path / "test_screenings.db"
    init_db(db_file)

    dummy_feats = {k: 0.01 for k in FEATURE_NAMES}
    dummy_shap = {k: 0.002 for k in FEATURE_NAMES}
    dummy_drivers = [{"feature": "jitter_local", "explanation_text": "Test driver"}]

    row_id_1 = save_screening(
        patient_id="PT-100",
        patient_name="Alice",
        age=60,
        sex="Female",
        audio_source="mic",
        audio_duration_s=3.1,
        risk_probability=0.22,
        risk_tier="Low Risk",
        model_name="Extra Trees",
        features=dummy_feats,
        shap_values=dummy_shap,
        drivers=dummy_drivers,
        notes="Baseline visit",
        db_path=db_file,
    )
    row_id_2 = save_screening(
        patient_id="PT-100",
        patient_name="Alice",
        age=60,
        sex="Female",
        audio_source="mic",
        audio_duration_s=3.4,
        risk_probability=0.41,
        risk_tier="Moderate Risk — Follow-Up Recommended",
        model_name="Extra Trees",
        features=dummy_feats,
        shap_values=dummy_shap,
        drivers=dummy_drivers,
        notes="Follow-up visit",
        db_path=db_file,
    )

    all_rows = get_all_screenings(db_path=db_file)
    assert len(all_rows) == 2
    assert all_rows[0]["id"] == row_id_2

    fetched = get_screening_by_id(row_id_1, db_path=db_file)
    assert fetched is not None
    assert fetched["features"] == dummy_feats

    history = get_patient_history("PT-100", db_path=db_file)
    assert [r["id"] for r in history] == [row_id_1, row_id_2]

    assert delete_screening(row_id_1, db_path=db_file) is True
    assert get_screening_by_id(row_id_1, db_path=db_file) is None
