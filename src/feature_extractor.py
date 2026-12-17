"""Biomedical acoustic feature extraction using Praat-Parselmouth and Librosa.

Extracts the canonical 12 clinical voice perturbation & harmonicity biomarkers
via Praat-Parselmouth along with time-frequency representations (Mel-spectrogram,
MFCCs, and F0 pitch contour) via Librosa for visual diagnostics.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple, Union

import librosa
import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

FEATURE_NAMES: List[str] = [
    "fo_hz",
    "jitter_local",
    "jitter_abs",
    "jitter_rap",
    "jitter_ppq5",
    "shimmer_local",
    "shimmer_db",
    "shimmer_apq3",
    "shimmer_apq5",
    "shimmer_apq11",
    "nhr",
    "hnr",
]

FEATURE_METADATA: Dict[str, Dict[str, object]] = {
    "fo_hz": {
        "display_name": "Fundamental Frequency (F0)",
        "short_name": "Mean Pitch (F0)",
        "unit": "Hz",
        "healthy_range": [85.0, 255.0],
        "pd_direction": "lower",
        "description": "Average vocal fold vibration rate; reduced modulation (monopitch) or altered baseline often accompanies hypokinetic dysarthria.",
    },
    "jitter_local": {
        "display_name": "Jitter (Local)",
        "short_name": "Jitter Local",
        "unit": "ratio",
        "healthy_range": [0.0002, 0.0045],
        "pd_direction": "higher",
        "description": "Cycle-to-cycle frequency perturbation relative to mean period; elevated values reflect vocal fold micro-instability.",
    },
    "jitter_abs": {
        "display_name": "Jitter (Absolute)",
        "short_name": "Jitter Abs",
        "unit": "s",
        "healthy_range": [0.000001, 0.000040],
        "pd_direction": "higher",
        "description": "Average absolute period-to-period difference in seconds across consecutive glottal cycles.",
    },
    "jitter_rap": {
        "display_name": "Jitter (RAP)",
        "short_name": "Jitter RAP",
        "unit": "ratio",
        "healthy_range": [0.0001, 0.0025],
        "pd_direction": "higher",
        "description": "3-point Relative Average Perturbation measuring short-term pitch period irregularity.",
    },
    "jitter_ppq5": {
        "display_name": "Jitter (PPQ5)",
        "short_name": "Jitter PPQ5",
        "unit": "ratio",
        "healthy_range": [0.0001, 0.0028],
        "pd_direction": "higher",
        "description": "5-point Period Perturbation Quotient capturing smoothed frequency instability across five consecutive cycles.",
    },
    "shimmer_local": {
        "display_name": "Shimmer (Local)",
        "short_name": "Shimmer Local",
        "unit": "ratio",
        "healthy_range": [0.005, 0.035],
        "pd_direction": "higher",
        "description": "Cycle-to-cycle peak-to-peak amplitude perturbation; increases with vocal fold rigidity and incomplete glottal closure.",
    },
    "shimmer_db": {
        "display_name": "Shimmer (dB)",
        "short_name": "Shimmer dB",
        "unit": "dB",
        "healthy_range": [0.04, 0.35],
        "pd_direction": "higher",
        "description": "Logarithmic cycle-to-cycle amplitude variability in decibels.",
    },
    "shimmer_apq3": {
        "display_name": "Shimmer (APQ3)",
        "short_name": "Shimmer APQ3",
        "unit": "ratio",
        "healthy_range": [0.002, 0.018],
        "pd_direction": "higher",
        "description": "3-point Amplitude Perturbation Quotient reflecting short-window vocal loudness instability.",
    },
    "shimmer_apq5": {
        "display_name": "Shimmer (APQ5)",
        "short_name": "Shimmer APQ5",
        "unit": "ratio",
        "healthy_range": [0.003, 0.022],
        "pd_direction": "higher",
        "description": "5-point Amplitude Perturbation Quotient measuring medium-window glottal amplitude irregularity.",
    },
    "shimmer_apq11": {
        "display_name": "Shimmer (APQ11)",
        "short_name": "Shimmer APQ11",
        "unit": "ratio",
        "healthy_range": [0.004, 0.030],
        "pd_direction": "higher",
        "description": "11-point Amplitude Perturbation Quotient sensitive to vocal tremor and sustained phonation decay.",
    },
    "nhr": {
        "display_name": "Noise-to-Harmonics Ratio (NHR)",
        "short_name": "NHR",
        "unit": "ratio",
        "healthy_range": [0.0005, 0.015],
        "pd_direction": "higher",
        "description": "Ratio of inharmonic turbulent airflow noise to harmonic vocal energy; rises with breathiness and dysphonia.",
    },
    "hnr": {
        "display_name": "Harmonics-to-Noise Ratio (HNR)",
        "short_name": "HNR",
        "unit": "dB",
        "healthy_range": [20.0, 35.0],
        "pd_direction": "lower",
        "description": "Acoustic periodicity vs noise in dB; reduced HNR reflects hoarseness and reduced glottal closure efficiency.",
    },
}

_NHR_PATTERN = re.compile(r"Mean noise-to-harmonics ratio:\s*([0-9eE.+\-]+)")


@dataclass
class LibrosaVisuals:
    """Time-frequency acoustic representations for visualization."""

    mel_spec_db: np.ndarray
    mel_times: np.ndarray
    mel_freqs: np.ndarray
    mfcc: np.ndarray
    mfcc_times: np.ndarray
    f0_contour: np.ndarray
    f0_times: np.ndarray
    f0_std_hz: float
    rms_contour: np.ndarray
    rms_times: np.ndarray
    spectral_centroid_mean_hz: float


def _safe_float(val: float, name: str) -> float:
    """Validate that a Praat-extracted scalar is finite and non-NaN."""
    fval = float(val)
    if math.isnan(fval) or math.isinf(fval):
        raise ValueError(
            f"Praat returned an undefined value for '{name}'. "
            "Ensure the audio contains clear voiced sustained phonation (e.g., '/a/')."
        )
    return fval


def extract_praat_features(
    y: np.ndarray,
    sr: int = 16000,
    f0_min: float = 75.0,
    f0_max: float = 600.0,
) -> Dict[str, float]:
    """Extract the 12 core clinical acoustic features via Praat-Parselmouth.

    Returns a dictionary ordered according to ``FEATURE_NAMES`` using standard
    Praat units (ratios for local/RAP/PPQ5/APQ jitter & shimmer, seconds for
    jitter_abs, dB for shimmer_db & HNR, Hz for F0).
    """
    if y is None or len(y) == 0:
        raise ValueError("Cannot extract features from an empty signal.")

    sound = parselmouth.Sound(np.asarray(y, dtype=np.float64), sampling_frequency=float(sr))
    pitch = call(sound, "To Pitch", 0.0, f0_min, f0_max)
    fo_hz = _safe_float(call(pitch, "Get mean", 0, 0, "Hertz"), "fo_hz")

    point_process = call(sound, "To PointProcess (periodic, cc)", f0_min, f0_max)
    num_pulses = int(call(point_process, "Get number of points"))
    if num_pulses < 15:
        raise ValueError(
            f"Insufficient glottal pulses detected ({num_pulses}). "
            "Please provide a steady voiced vowel recording."
        )

    jitter_local = _safe_float(
        call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3), "jitter_local"
    )
    jitter_abs = _safe_float(
        call(point_process, "Get jitter (local, absolute)", 0, 0, 0.0001, 0.02, 1.3),
        "jitter_abs",
    )
    jitter_rap = _safe_float(
        call(point_process, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3), "jitter_rap"
    )
    jitter_ppq5 = _safe_float(
        call(point_process, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3), "jitter_ppq5"
    )

    shimmer_local = _safe_float(
        call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6),
        "shimmer_local",
    )
    shimmer_db = _safe_float(
        call([sound, point_process], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6),
        "shimmer_db",
    )
    shimmer_apq3 = _safe_float(
        call([sound, point_process], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6),
        "shimmer_apq3",
    )
    shimmer_apq5 = _safe_float(
        call([sound, point_process], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6),
        "shimmer_apq5",
    )
    shimmer_apq11 = _safe_float(
        call([sound, point_process], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6),
        "shimmer_apq11",
    )

    harmonicity = call(sound, "To Harmonicity (cc)", 0.01, f0_min, 0.1, 1.0)
    hnr = _safe_float(call(harmonicity, "Get mean", 0, 0), "hnr")

    nhr: Optional[float] = None
    try:
        voice_report = call(
            [sound, pitch, point_process],
            "Voice report",
            0,
            0,
            f0_min,
            f0_max,
            1.3,
            1.6,
            0.03,
            0.45,
        )
        match = _NHR_PATTERN.search(voice_report)
        if match:
            nhr = float(match.group(1))
    except Exception:
        nhr = None

    if nhr is None or math.isnan(nhr) or math.isinf(nhr):
        nhr = float(10.0 ** (-hnr / 10.0))

    features = {
        "fo_hz": fo_hz,
        "jitter_local": jitter_local,
        "jitter_abs": jitter_abs,
        "jitter_rap": jitter_rap,
        "jitter_ppq5": jitter_ppq5,
        "shimmer_local": shimmer_local,
        "shimmer_db": shimmer_db,
        "shimmer_apq3": shimmer_apq3,
        "shimmer_apq5": shimmer_apq5,
        "shimmer_apq11": shimmer_apq11,
        "nhr": float(nhr),
        "hnr": hnr,
    }
    return {k: features[k] for k in FEATURE_NAMES}


def extract_librosa_visuals(
    y: np.ndarray,
    sr: int = 16000,
    n_mels: int = 64,
    n_mfcc: int = 13,
    f0_min: float = 75.0,
    f0_max: float = 600.0,
) -> LibrosaVisuals:
    """Compute Mel-spectrogram, MFCCs, RMS energy, and Praat F0 pitch contour for visual plots."""
    hop_length = 256
    n_fft = 1024

    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, fmax=sr // 2
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    mel_times = librosa.frames_to_time(np.arange(mel_spec_db.shape[1]), sr=sr, hop_length=hop_length)
    mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0.0, fmax=sr / 2.0)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    mfcc_times = librosa.frames_to_time(np.arange(mfcc.shape[1]), sr=sr, hop_length=hop_length)

    rms_contour = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms_contour)), sr=sr, hop_length=hop_length)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    centroid_mean = float(np.mean(centroid)) if centroid.size else 0.0

    sound = parselmouth.Sound(np.asarray(y, dtype=np.float64), sampling_frequency=float(sr))
    pitch = call(sound, "To Pitch", 0.01, f0_min, f0_max)
    f0_contour = pitch.selected_array["frequency"].astype(np.float64)
    f0_contour = np.where(f0_contour > 0, f0_contour, np.nan)
    f0_times = pitch.xs()
    valid_f0 = f0_contour[~np.isnan(f0_contour)]
    f0_std_hz = float(np.std(valid_f0)) if valid_f0.size > 1 else 0.0

    return LibrosaVisuals(
        mel_spec_db=mel_spec_db,
        mel_times=mel_times,
        mel_freqs=mel_freqs,
        mfcc=mfcc,
        mfcc_times=mfcc_times,
        f0_contour=f0_contour,
        f0_times=f0_times,
        f0_std_hz=f0_std_hz,
        rms_contour=rms_contour,
        rms_times=rms_times,
        spectral_centroid_mean_hz=centroid_mean,
    )


MODEL_BASE_FEATURES: List[str] = [f for f in FEATURE_NAMES if f != "fo_hz"]

ENGINEERED_FEATURE_PARENTS: Dict[str, Tuple[str, ...]] = {
    "jitter_ppq5_to_local": ("jitter_ppq5", "jitter_local"),
    "shimmer_apq11_to_local": ("shimmer_apq11", "shimmer_local"),
    "shimmer_apq11_to_apq3": ("shimmer_apq11", "shimmer_apq3"),
    "shimmer_apq5_to_apq3": ("shimmer_apq5", "shimmer_apq3"),
    "jitter_to_shimmer": ("jitter_local", "shimmer_local"),
    "hnr_per_shimmer_db": ("hnr", "shimmer_db"),
    "log_jitter_abs": ("jitter_abs",),
    "log_nhr": ("nhr",),
    "avqi_proxy": ("shimmer_db", "shimmer_apq11", "hnr"),
    "perturbation_index": ("jitter_local", "shimmer_local", "hnr"),
}

MODEL_ENGINEERED_FEATURES: List[str] = MODEL_BASE_FEATURES + list(
    ENGINEERED_FEATURE_PARENTS.keys()
)


def build_model_feature_frame(
    source: Union[pd.DataFrame, Mapping[str, float]],
) -> pd.DataFrame:
    """Compute sex-invariant 11 Praat features plus 10 scale-invariant & AVQI biomarkers.

    Shared between training (``src/train_pipeline.py``) and live inference
    (``src/explainer.py``) so feature ordering and transformations are identical.
    """
    if isinstance(source, pd.DataFrame):
        df = source[MODEL_BASE_FEATURES].astype(float).copy()
    else:
        df = pd.DataFrame(
            [{k: float(source[k]) for k in MODEL_BASE_FEATURES}],
            columns=MODEL_BASE_FEATURES,
        )

    eps = 1e-7
    df["jitter_ppq5_to_local"] = df["jitter_ppq5"] / (df["jitter_local"] + eps)
    df["shimmer_apq11_to_local"] = df["shimmer_apq11"] / (df["shimmer_local"] + eps)
    df["shimmer_apq11_to_apq3"] = df["shimmer_apq11"] / (df["shimmer_apq3"] + eps)
    df["shimmer_apq5_to_apq3"] = df["shimmer_apq5"] / (df["shimmer_apq3"] + eps)
    df["jitter_to_shimmer"] = df["jitter_local"] / (df["shimmer_local"] + eps)
    df["hnr_per_shimmer_db"] = df["hnr"] / (df["shimmer_db"] + 0.05)
    df["log_jitter_abs"] = np.log1p(np.maximum(df["jitter_abs"], 0.0) * 1e5)
    df["log_nhr"] = np.log1p(np.maximum(df["nhr"], 0.0) * 100.0)
    df["avqi_proxy"] = 2.0 * df["shimmer_db"] + 10.0 * df["shimmer_apq11"] - 0.12 * df["hnr"]
    df["perturbation_index"] = (
        np.log1p(np.maximum(df["jitter_local"], 0.0) * 1000.0)
        + np.log1p(np.maximum(df["shimmer_local"], 0.0) * 100.0)
        - 0.1 * df["hnr"]
    )
    return df[MODEL_ENGINEERED_FEATURES]
