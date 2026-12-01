"""Multi-dataset ingestion, unit alignment, synthetic demo audio, & .wav batch extraction.

Harmonizes Oxford (UCI 174), Sakar (UCI 470), Istanbul (UCI 301), Telemonitoring
(UCI 189), and optional raw .wav cohorts (UAMS, MDVR-KCL) into a unified 12-feature
clinical contract stored at ``data/processed/master_dataset.csv``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import lfilter

from src.audio_preprocess import preprocess_audio
from src.feature_extractor import FEATURE_NAMES, extract_praat_features

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "master_dataset.csv"
DEFAULT_DEMO_DIR = PROJECT_ROOT / "data" / "sample_demo_audio"

METADATA_COLUMNS = [
    "subject_id",
    "dataset_source",
    "task_type",
    "label",
    "motor_updrs",
    "total_updrs",
]
MASTER_COLUMNS = METADATA_COLUMNS + FEATURE_NAMES


def ingest_oxford(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Ingest Oxford Parkinson's Dataset (UCI 174): 195 sustained /a/ phonations, 32 subjects."""
    path = raw_dir / "oxford" / "parkinsons.data"
    if not path.exists():
        logger.warning("Oxford dataset not found at %s", path)
        return pd.DataFrame(columns=MASTER_COLUMNS)

    df = pd.read_csv(path)
    subj = df["name"].astype(str).str.extract(r"_(S\d+)_")[0].fillna(df["name"].astype(str))
    out = pd.DataFrame(
        {
            "subject_id": "ox_" + subj,
            "dataset_source": "oxford",
            "task_type": "sustained_vowel",
            "label": df["status"].astype(int),
            "motor_updrs": np.nan,
            "total_updrs": np.nan,
            "fo_hz": df["MDVP:Fo(Hz)"].astype(float),
            "jitter_local": df["MDVP:Jitter(%)"].astype(float),
            "jitter_abs": df["MDVP:Jitter(Abs)"].astype(float),
            "jitter_rap": df["MDVP:RAP"].astype(float),
            "jitter_ppq5": df["MDVP:PPQ"].astype(float),
            "shimmer_local": df["MDVP:Shimmer"].astype(float),
            "shimmer_db": df["MDVP:Shimmer(dB)"].astype(float),
            "shimmer_apq3": df["Shimmer:APQ3"].astype(float),
            "shimmer_apq5": df["Shimmer:APQ5"].astype(float),
            "shimmer_apq11": df["MDVP:APQ"].astype(float),
            "nhr": df["NHR"].astype(float),
            "hnr": df["HNR"].astype(float),
        }
    )
    return out[MASTER_COLUMNS]


def ingest_sakar(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Ingest Sakar PD Speech Features Dataset (UCI 470): 756 sustained /a/ samples, 252 subjects."""
    path = raw_dir / "sakar" / "pd_speech_features.csv"
    if not path.exists():
        logger.warning("Sakar dataset not found at %s", path)
        return pd.DataFrame(columns=MASTER_COLUMNS)

    df = pd.read_csv(path, header=1)
    period = df["meanPeriodPulses"].replace(0, np.nan).astype(float)
    out = pd.DataFrame(
        {
            "subject_id": "sk_" + df["id"].astype(str),
            "dataset_source": "sakar",
            "task_type": "sustained_vowel",
            "label": df["class"].astype(int),
            "motor_updrs": np.nan,
            "total_updrs": np.nan,
            "fo_hz": 1.0 / period,
            "jitter_local": df["locPctJitter"].astype(float),
            "jitter_abs": df["locAbsJitter"].astype(float),
            "jitter_rap": df["rapJitter"].astype(float),
            "jitter_ppq5": df["ppq5Jitter"].astype(float),
            "shimmer_local": df["locShimmer"].astype(float),
            "shimmer_db": df["locDbShimmer"].astype(float),
            "shimmer_apq3": df["apq3Shimmer"].astype(float),
            "shimmer_apq5": df["apq5Shimmer"].astype(float),
            "shimmer_apq11": df["apq11Shimmer"].astype(float),
            "nhr": df["meanNoiseToHarmHarmonicity"].astype(float),
            "hnr": df["meanHarmToNoiseHarmonicity"].astype(float),
        }
    )
    return out[MASTER_COLUMNS]


def ingest_istanbul(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Ingest Istanbul Parkinson's Speech Dataset (UCI 301) with %->ratio unit alignment.

    In ``train_data.txt``, columns 1, 3, 4, 6, 8, 9, 10 are stored in percent
    (e.g., 1.488 meaning 1.488%), so they are divided by 100.0 to align with
    Praat/Oxford/Sakar ratio units. Samples 1-3 per subject are sustained vowels;
    samples 4-26 are numbers, words, and short sentences (running speech).
    """
    train_path = raw_dir / "istanbul" / "train_data.txt"
    if not train_path.exists():
        logger.warning("Istanbul dataset not found at %s", train_path)
        return pd.DataFrame(columns=MASTER_COLUMNS)

    df = pd.read_csv(train_path, header=None)
    sample_idx = df.groupby(0).cumcount() + 1
    task_type = np.where(sample_idx <= 3, "sustained_vowel", "running_speech")

    out = pd.DataFrame(
        {
            "subject_id": "ist_" + df[0].astype(int).astype(str),
            "dataset_source": "istanbul",
            "task_type": task_type,
            "label": df[28].astype(int),
            "motor_updrs": np.nan,
            "total_updrs": df[27].astype(float),
            "fo_hz": df[16].astype(float),
            "jitter_local": df[1].astype(float) / 100.0,
            "jitter_abs": df[2].astype(float),
            "jitter_rap": df[3].astype(float) / 100.0,
            "jitter_ppq5": df[4].astype(float) / 100.0,
            "shimmer_local": df[6].astype(float) / 100.0,
            "shimmer_db": df[7].astype(float),
            "shimmer_apq3": df[8].astype(float) / 100.0,
            "shimmer_apq5": df[9].astype(float) / 100.0,
            "shimmer_apq11": df[10].astype(float) / 100.0,
            "nhr": df[13].astype(float),
            "hnr": df[14].astype(float),
        }
    )
    return out[MASTER_COLUMNS]


def ingest_telemonitoring(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Ingest Oxford/Intel Parkinson's Telemonitoring Dataset (UCI 189).

    Contains 5,875 voice recordings from 42 PD patients (all label=1) with
    ``motor_UPDRS`` and ``total_UPDRS`` severity scores. ``fo_hz`` is absent
    in this schema and left as NaN so downstream pipelines can handle it cleanly.
    """
    path = raw_dir / "telemonitoring" / "parkinsons_updrs.data"
    if not path.exists():
        logger.warning("Telemonitoring dataset not found at %s", path)
        return pd.DataFrame(columns=MASTER_COLUMNS)

    df = pd.read_csv(path)
    out = pd.DataFrame(
        {
            "subject_id": "tel_" + df["subject#"].astype(int).astype(str),
            "dataset_source": "telemonitoring",
            "task_type": "sustained_vowel",
            "label": 1,
            "motor_updrs": df["motor_UPDRS"].astype(float),
            "total_updrs": df["total_UPDRS"].astype(float),
            "fo_hz": np.nan,
            "jitter_local": df["Jitter(%)"].astype(float),
            "jitter_abs": df["Jitter(Abs)"].astype(float),
            "jitter_rap": df["Jitter:RAP"].astype(float),
            "jitter_ppq5": df["Jitter:PPQ5"].astype(float),
            "shimmer_local": df["Shimmer"].astype(float),
            "shimmer_db": df["Shimmer(dB)"].astype(float),
            "shimmer_apq3": df["Shimmer:APQ3"].astype(float),
            "shimmer_apq5": df["Shimmer:APQ5"].astype(float),
            "shimmer_apq11": df["Shimmer:APQ11"].astype(float),
            "nhr": df["NHR"].astype(float),
            "hnr": df["HNR"].astype(float),
        }
    )
    return out[MASTER_COLUMNS]


def _extract_wav_folder(
    wav_files: List[tuple[Path, int, str]], dataset_source: str
) -> pd.DataFrame:
    """Batch-extract 12 Praat features from labeled local .wav files."""
    rows: List[Dict[str, object]] = []
    for wav_path, label, subject_id in wav_files:
        try:
            prep = preprocess_audio(wav_path)
            feats = extract_praat_features(prep.y, sr=prep.sr)
            row: Dict[str, object] = {
                "subject_id": subject_id,
                "dataset_source": dataset_source,
                "task_type": "sustained_vowel",
                "label": int(label),
                "motor_updrs": np.nan,
                "total_updrs": np.nan,
            }
            row.update(feats)
            rows.append(row)
        except Exception as exc:
            logger.warning("Skipping %s during batch extraction: %s", wav_path, exc)
    return pd.DataFrame(rows, columns=MASTER_COLUMNS) if rows else pd.DataFrame(columns=MASTER_COLUMNS)


def ingest_wav_cohorts(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Ingest optional raw .wav cohorts from ``uams_wav/`` and ``mdvr_kcl_wav/``."""
    frames: List[pd.DataFrame] = []

    uams_dir = raw_dir / "uams_wav"
    if uams_dir.exists():
        uams_files: List[tuple[Path, int, str]] = []
        for sub, label in [("PD_AH", 1), ("HC_AH", 0)]:
            folder = uams_dir / sub
            if folder.exists():
                for p in sorted(folder.rglob("*.wav")):
                    subj = f"uams_{p.stem.split('_')[0]}"
                    uams_files.append((p, label, subj))
        if uams_files:
            frames.append(_extract_wav_folder(uams_files, "uams_wav"))

    mdvr_dir = raw_dir / "mdvr_kcl_wav"
    if mdvr_dir.exists():
        mdvr_files: List[tuple[Path, int, str]] = []
        for p in sorted(mdvr_dir.rglob("*.wav")):
            low = p.name.lower()
            if "_pd_" in low:
                mdvr_files.append((p, 1, f"mdvr_{p.stem}"))
            elif "_hc_" in low:
                mdvr_files.append((p, 0, f"mdvr_{p.stem}"))
        if mdvr_files:
            frames.append(_extract_wav_folder(mdvr_files, "mdvr_kcl_wav"))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=MASTER_COLUMNS)


def _synthesize_sustained_vowel_a(
    fo_hz: float,
    duration_s: float = 3.2,
    sr: int = 16000,
    jitter_std: float = 0.0025,
    shimmer_std: float = 0.015,
    noise_std: float = 0.010,
    tremor_hz: float = 0.0,
    tremor_depth: float = 0.0,
    amp_tremor_depth: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a physiologically realistic sustained /a/ vowel via continuous-phase
    glottal pulses filtered through vocal-tract formants (F1=730, F2=1090, F3=2440 Hz).
    """
    rng = np.random.default_rng(seed)
    n_total = int(duration_s * sr)
    t = np.arange(n_total, dtype=np.float64) / sr

    # Build smooth cycle-by-cycle frequency & amplitude modulation for natural jitter/shimmer
    approx_cycles = int(duration_s * fo_hz) + 20
    cycle_f0 = fo_hz * (1.0 + rng.normal(0.0, jitter_std, size=approx_cycles))
    cycle_amp = 1.0 + rng.normal(0.0, shimmer_std, size=approx_cycles)

    # Integrate instantaneous frequency continuously (avoids sample-quantization jitter artifacts)
    cycle_times = np.cumsum(1.0 / np.clip(cycle_f0, 60.0, 400.0))
    cycle_times = np.insert(cycle_times, 0, 0.0)[:-1]
    inst_f0 = np.interp(t, cycle_times, cycle_f0)
    if tremor_hz > 0 and tremor_depth > 0:
        inst_f0 = inst_f0 * (1.0 + tremor_depth * np.sin(2.0 * np.pi * tremor_hz * t))

    phase = np.cumsum(inst_f0 / sr)
    frac_phase = phase % 1.0

    # Smooth Rosenberg glottal pulse shape
    glottal = np.where(
        frac_phase < 0.42,
        np.sin(np.pi * frac_phase / 0.42),
        np.where(frac_phase < 0.58, -0.45 * np.sin(np.pi * (frac_phase - 0.42) / 0.16), 0.0),
    )

    inst_amp = np.interp(t, cycle_times, cycle_amp)
    if tremor_hz > 0 and amp_tremor_depth > 0:
        inst_amp = inst_amp * (1.0 + amp_tremor_depth * np.sin(2.0 * np.pi * (tremor_hz + 0.4) * t))

    y = glottal * inst_amp

    # Vocal tract /a/ resonance formants
    for freq, bw in [(730.0, 80.0), (1090.0, 110.0), (2440.0, 150.0)]:
        r = np.exp(-np.pi * bw / sr)
        w = 2.0 * np.pi * freq / sr
        y = lfilter([1.0 - r], [1.0, -2.0 * r * np.cos(w), r * r], y)

    y = y / (np.max(np.abs(y)) + 1e-9) * 0.72
    y = y + noise_std * rng.standard_normal(n_total)

    # Gentle fade-in / fade-out with 0.2s quiet padding for realistic trim testing
    fade_n = int(0.05 * sr)
    envelope = np.ones(n_total, dtype=np.float64)
    envelope[:fade_n] = np.linspace(0.0, 1.0, fade_n)
    envelope[-fade_n:] = np.linspace(1.0, 0.0, fade_n)
    y = y * envelope

    pad = 0.002 * rng.standard_normal(int(0.2 * sr))
    full = np.concatenate([pad, y, pad])
    full = np.clip(full, -0.95, 0.95).astype(np.float32)
    return full


def generate_sample_demo_audio(demo_dir: Path = DEFAULT_DEMO_DIR, overwrite: bool = False) -> List[Path]:
    """Generate 4 realistic synthetic sustained-/a/ demo .wav files for screening verification."""
    demo_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "healthy_female_control.wav",
            dict(
                fo_hz=205.0,
                jitter_std=0.0020,
                shimmer_std=0.014,
                noise_std=0.010,
                tremor_hz=0.0,
                tremor_depth=0.0,
                amp_tremor_depth=0.0,
                seed=101,
            ),
        ),
        (
            "healthy_male_control.wav",
            dict(
                fo_hz=128.0,
                jitter_std=0.0022,
                shimmer_std=0.015,
                noise_std=0.011,
                tremor_hz=0.0,
                tremor_depth=0.0,
                amp_tremor_depth=0.0,
                seed=102,
            ),
        ),
        (
            "parkinsons_early_dysphonia.wav",
            dict(
                fo_hz=144.0,
                jitter_std=0.011,
                shimmer_std=0.055,
                noise_std=0.032,
                tremor_hz=5.2,
                tremor_depth=0.025,
                amp_tremor_depth=0.06,
                seed=201,
            ),
        ),
        (
            "parkinsons_moderate_dysphonia.wav",
            dict(
                fo_hz=122.0,
                jitter_std=0.018,
                shimmer_std=0.082,
                noise_std=0.055,
                tremor_hz=5.8,
                tremor_depth=0.040,
                amp_tremor_depth=0.10,
                seed=202,
            ),
        ),
    ]
    generated: List[Path] = []
    for filename, kwargs in specs:
        out_path = demo_dir / filename
        if overwrite or not out_path.exists():
            wav = _synthesize_sustained_vowel_a(**kwargs)
            sf.write(out_path, wav, 16000, subtype="PCM_16")
        generated.append(out_path)
    return generated


def harmonize_all(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_path: Path = DEFAULT_PROCESSED_PATH,
    demo_dir: Path = DEFAULT_DEMO_DIR,
) -> pd.DataFrame:
    """Ingest, unit-align, and merge all datasets into ``data/processed/master_dataset.csv``."""
    frames = [
        ingest_oxford(raw_dir),
        ingest_sakar(raw_dir),
        ingest_istanbul(raw_dir),
        ingest_telemonitoring(raw_dir),
        ingest_wav_cohorts(raw_dir),
    ]
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        raise RuntimeError(f"No datasets could be ingested from {raw_dir}")

    master = pd.concat(non_empty, ignore_index=True)

    # Drop invalid infinite rows while preserving Telemonitoring's missing fo_hz
    non_fo = [c for c in FEATURE_NAMES if c != "fo_hz"]
    master = master.replace([np.inf, -np.inf], np.nan)
    master = master.dropna(subset=non_fo + ["label"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(output_path, index=False)

    generate_sample_demo_audio(demo_dir=demo_dir, overwrite=False)
    return master


def summarize_master_dataset(df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    """Return per-dataset record, unique subject, PD, and HC counts."""
    summary: Dict[str, Dict[str, int]] = {}
    for source, grp in df.groupby("dataset_source"):
        summary[str(source)] = {
            "samples": int(len(grp)),
            "subjects": int(grp["subject_id"].nunique()),
            "pd_samples": int((grp["label"] == 1).sum()),
            "hc_samples": int((grp["label"] == 0).sum()),
        }
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    master_df = harmonize_all()
    print("Harmonized master dataset shape:", master_df.shape)
    print("Per-dataset summary:", summarize_master_dataset(master_df))
