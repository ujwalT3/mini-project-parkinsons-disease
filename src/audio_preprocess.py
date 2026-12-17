"""Audio loading and biomedical preprocessing pipeline.

Performs mono conversion, 16 kHz resampling, DC removal, 20 dB silence
trimming, median impulse filtering, and recording quality diagnostics.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Union

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, istft, medfilt, sosfiltfilt, stft

TARGET_SR: int = 16000
TRIM_TOP_DB: float = 20.0
MEDIAN_KERNEL_SIZE: int = 3
BANDPASS_LOW_HZ: float = 75.0
BANDPASS_HIGH_HZ: float = 4500.0
MIN_VALID_DURATION_S: float = 0.5
RECOMMENDED_DURATION_S: float = 1.5
RECOMMENDED_SNR_DB: float = 22.0

AudioInput = Union[str, Path, bytes, io.BytesIO, Tuple[np.ndarray, int]]


@dataclass
class PreprocessedAudio:
    """Container for raw and preprocessed mono 16 kHz audio plus quality metrics."""

    y: np.ndarray
    y_raw: np.ndarray
    sr: int
    raw_duration_s: float
    trimmed_duration_s: float
    rms_db: float
    snr_estimate_db: float
    clipping_ratio: float
    quality_ok: bool
    quality_warnings: List[str] = field(default_factory=list)


def _load_audio_mono_16k(audio_input: AudioInput, target_sr: int = TARGET_SR) -> Tuple[np.ndarray, int]:
    """Load an audio path, raw bytes buffer, or numpy array as float32 mono at target_sr."""
    if isinstance(audio_input, tuple) and len(audio_input) == 2:
        data, orig_sr = audio_input
        y = np.asarray(data, dtype=np.float32)
        if y.ndim > 1:
            y = np.mean(y, axis=-1 if y.shape[-1] <= 8 else 0)
        if orig_sr != target_sr:
            y = librosa.resample(y, orig_sr=int(orig_sr), target_sr=target_sr)
        return y.astype(np.float32), target_sr

    if isinstance(audio_input, (bytes, bytearray)):
        buf = io.BytesIO(audio_input)
        return _load_from_stream_or_path(buf, target_sr)

    if isinstance(audio_input, io.BytesIO):
        audio_input.seek(0)
        return _load_from_stream_or_path(audio_input, target_sr)

    path = Path(audio_input)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    return _load_from_stream_or_path(path, target_sr)


def _decode_with_pyav(source: Union[Path, io.BytesIO], target_sr: int) -> Tuple[np.ndarray, int]:
    """Decode arbitrary audio containers (MP3 w/ ID3, M4A/AAC, WebM/Opus, etc.) via PyAV."""
    import av

    if isinstance(source, io.BytesIO):
        source.seek(0)

    chunks: List[np.ndarray] = []
    with av.open(str(source) if isinstance(source, Path) else source) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("No audio stream found in uploaded file.")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
        for frame in container.decode(audio_streams[0]):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        raise ValueError("Decoded audio stream is empty.")
    return np.concatenate(chunks).astype(np.float32), target_sr


def _load_from_stream_or_path(source: Union[Path, io.BytesIO], target_sr: int) -> Tuple[np.ndarray, int]:
    """Read audio via soundfile with PyAV and librosa fallbacks, returning mono at target_sr."""
    try:
        y, orig_sr = sf.read(source, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if orig_sr != target_sr:
            y = librosa.resample(y, orig_sr=int(orig_sr), target_sr=target_sr)
        return np.asarray(y, dtype=np.float32), target_sr
    except Exception:
        pass

    try:
        return _decode_with_pyav(source, target_sr)
    except Exception:
        if isinstance(source, io.BytesIO):
            source.seek(0)
        y, _ = librosa.load(source, sr=target_sr, mono=True)
        return np.asarray(y, dtype=np.float32), target_sr


def _estimate_snr_db(y: np.ndarray, frame_length: int = 512, hop_length: int = 256) -> float:
    """Estimate speech-to-noise ratio in dB from frame-level RMS percentiles."""
    if len(y) < frame_length:
        return 0.0
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    if len(rms) == 0:
        return 0.0
    signal_level = float(np.percentile(rms, 90))
    noise_floor = float(max(np.percentile(rms, 10), 1e-7))
    return float(20.0 * np.log10(max(signal_level, 1e-7) / noise_floor))


def _apply_vocal_bandpass(
    y: np.ndarray,
    sr: int,
    low_hz: float = BANDPASS_LOW_HZ,
    high_hz: float = BANDPASS_HIGH_HZ,
) -> np.ndarray:
    """Apply zero-phase 4th-order Butterworth vocal bandpass to remove <75 Hz rumble and >4.5 kHz hiss."""
    nyquist = 0.5 * sr
    hi = min(high_hz, nyquist - 100.0)
    if len(y) < 64 or low_hz >= hi:
        return y
    sos = butter(4, [low_hz, hi], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def _attenuate_stationary_noise(y: np.ndarray, sr: int, snr_db: float = 22.0) -> np.ndarray:
    """Noise-adaptive spectral Wiener filter suppressing stationary room noise and MP3 musical artifacts."""
    if len(y) < 1024:
        return y
    _, _, Z = stft(y, fs=sr, nperseg=512, noverlap=384)
    mag = np.abs(Z)
    frame_energy = np.sum(mag ** 2, axis=0)
    if frame_energy.size < 5:
        return y
    thresh = np.percentile(frame_energy, 12)
    noise_frames = mag[:, frame_energy <= thresh]
    if noise_frames.shape[1] < 1:
        return y
    noise_psd = np.mean(noise_frames ** 2, axis=1, keepdims=True)
    alpha = 1.3 + float(np.clip((25.0 - snr_db) / 5.0, 0.0, 1.8))
    sig_psd = np.maximum(mag ** 2 - alpha * noise_psd, 0.0)
    gain = np.maximum(sig_psd / (sig_psd + alpha * noise_psd + 1e-12), 0.05)
    if gain.shape[1] >= 3:
        gain[:, 1:-1] = 0.25 * gain[:, :-2] + 0.50 * gain[:, 1:-1] + 0.25 * gain[:, 2:]
    _, y_clean = istft(Z * gain, fs=sr, nperseg=512, noverlap=384)
    return y_clean[: len(y)].astype(np.float32)


def _level_slow_breath_envelope(y: np.ndarray, sr: int) -> np.ndarray:
    """Normalize ultra-slow (<0.5 Hz) exhalation volume fade-outs while preserving 4-8 Hz vocal tremor."""
    if len(y) < int(1.0 * sr):
        return y
    sq_env = gaussian_filter1d(y.astype(np.float64) ** 2, sigma=0.35 * sr, mode="nearest")
    rms_env = np.sqrt(np.maximum(sq_env, 1e-10))
    med_env = float(np.median(rms_env))
    return (y * np.clip(med_env / rms_env, 0.5, 2.0)).astype(np.float32)


def preprocess_audio(
    audio_input: AudioInput,
    target_sr: int = TARGET_SR,
    top_db: float = TRIM_TOP_DB,
    median_kernel: int = MEDIAN_KERNEL_SIZE,
) -> PreprocessedAudio:
    """Preprocess voice audio for clinical Praat acoustic extraction.

    Steps:
        1. Load & convert to mono, resample to 16 kHz.
        2. Measure clipping ratio, SNR estimate, & remove DC offset.
        3. Apply 75-4500 Hz zero-phase vocal bandpass + stationary noise attenuation.
        4. Trim leading/trailing silence at ``top_db=20`` dB and crop unstable attack/decay edges.
        5. Apply 1D median filter (kernel=3) to suppress microphone click impulses.
        6. Peak-normalize and compute recording quality diagnostics.
    """
    y_raw, sr = _load_audio_mono_16k(audio_input, target_sr=target_sr)
    if y_raw.size == 0:
        raise ValueError("Audio input is empty.")

    raw_duration_s = float(len(y_raw) / sr)
    clipping_ratio = float(np.mean(np.abs(y_raw) >= 0.99))
    snr_db = _estimate_snr_db(y_raw)

    # Remove DC offset
    y_work = (y_raw - float(np.mean(y_raw))).astype(np.float32)
    peak = float(np.max(np.abs(y_work)))
    if peak < 1e-6:
        raise ValueError("Audio signal contains only silence (near-zero amplitude).")

    # Suppress sub-vocal room rumble (<75 Hz), high hiss (>4.5 kHz), and stationary noise floor
    y_work = _apply_vocal_bandpass(y_work, sr=sr)
    y_work = _attenuate_stationary_noise(y_work, sr=sr, snr_db=snr_db)

    # Pre-normalize before dB-referenced silence trimming
    work_peak = float(np.max(np.abs(y_work)))
    if work_peak < 1e-6:
        raise ValueError("Audio signal contains only silence (near-zero amplitude).")
    y_norm = y_work / work_peak
    y_trimmed, _ = librosa.effects.trim(y_norm, top_db=top_db)

    # When recording is > 2.2s, trim initial pitch-glide attack (15%) & final breath fade-out (10%)
    if len(y_trimmed) > int(2.2 * sr):
        pad_start = int(0.15 * len(y_trimmed))
        pad_end = int(0.10 * len(y_trimmed))
        if (len(y_trimmed) - pad_start - pad_end) >= int(1.5 * sr):
            y_trimmed = y_trimmed[pad_start:-pad_end]

    trimmed_duration_s = float(len(y_trimmed) / sr)
    if trimmed_duration_s < MIN_VALID_DURATION_S:
        raise ValueError(
            f"Voiced audio after 20 dB silence trimming is too short ({trimmed_duration_s:.2f}s). "
            f"Please record at least {RECOMMENDED_DURATION_S:.1f}s of sustained '/a/' phonation."
        )

    y_trimmed = _level_slow_breath_envelope(y_trimmed, sr=sr)

    # Apply conditional transient impulse despiker so glottal peaks remain unflattened
    if median_kernel >= 3 and median_kernel % 2 == 1:
        y_med = medfilt(y_trimmed, kernel_size=median_kernel).astype(np.float32)
        trimmed_rms = float(np.sqrt(np.mean(np.square(y_trimmed)))) + 1e-8
        y_clean = np.where(
            np.abs(y_trimmed - y_med) > 2.5 * trimmed_rms, y_med, y_trimmed
        ).astype(np.float32)
    else:
        y_clean = y_trimmed.astype(np.float32)

    clean_peak = float(np.max(np.abs(y_clean)))
    if clean_peak > 1e-8:
        y_clean = (y_clean / clean_peak * 0.95).astype(np.float32)

    rms = float(np.sqrt(np.mean(np.square(y_clean))))
    rms_db = float(20.0 * np.log10(max(rms, 1e-8)))

    warnings: List[str] = []
    if trimmed_duration_s < RECOMMENDED_DURATION_S:
        warnings.append(
            f"Short phonation ({trimmed_duration_s:.2f}s). Recommend >= {RECOMMENDED_DURATION_S:.1f}s for stable APQ11/PPQ5."
        )
    if clipping_ratio > 0.01:
        warnings.append(
            f"Microphone clipping detected ({clipping_ratio * 100:.1f}% saturated samples). Move slightly farther from mic."
        )
    if snr_db < RECOMMENDED_SNR_DB:
        warnings.append(
            f"Background noise or lossy compression detected (Est. SNR {snr_db:.1f} dB < {RECOMMENDED_SNR_DB:.0f} dB). "
            "Room noise and MP3 compression can inflate Shimmer and lower HNR; prefer a quiet room or uncompressed WAV/live mic."
        )

    return PreprocessedAudio(
        y=y_clean,
        y_raw=y_raw.astype(np.float32),
        sr=sr,
        raw_duration_s=raw_duration_s,
        trimmed_duration_s=trimmed_duration_s,
        rms_db=rms_db,
        snr_estimate_db=snr_db,
        clipping_ratio=clipping_ratio,
        quality_ok=len(warnings) == 0,
        quality_warnings=warnings,
    )
