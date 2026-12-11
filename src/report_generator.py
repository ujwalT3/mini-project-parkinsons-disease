"""Structured clinical voice screening PDF report generator using fpdf2."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import matplotlib
import numpy as np
from fpdf import FPDF

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.explainer import ExplanationResult, render_waterfall_png
from src.feature_extractor import FEATURE_METADATA, FEATURE_NAMES, LibrosaVisuals


def _ascii_safe(text: object) -> str:
    """Sanitize strings to latin-1 safe ASCII for core PDF Helvetica fonts."""
    s = str(text or "")
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u00b5": "u",
        "\u03bc": "u",
        "\u2192": "->",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u00b1": "+/-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def _render_acoustic_panel_png(
    y: np.ndarray, sr: int, visuals: LibrosaVisuals
) -> bytes:
    """Render waveform + Mel-spectrogram + F0 contour figure as PNG bytes."""
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.2), dpi=160)

    # Top: Waveform
    t = np.arange(len(y)) / float(sr)
    axes[0].plot(t, y, color="#2563eb", linewidth=0.6)
    axes[0].set_title("Preprocessed Sustained Phonation Waveform (16 kHz Mono)", fontsize=9.5, fontweight="bold")
    axes[0].set_xlabel("Time (s)", fontsize=8)
    axes[0].set_ylabel("Amplitude", fontsize=8)
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].grid(alpha=0.25)

    # Bottom: Mel-spectrogram + F0 overlay
    img = axes[1].imshow(
        visuals.mel_spec_db,
        aspect="auto",
        origin="lower",
        extent=[0, float(t[-1]) if len(t) else 1.0, 0, sr / 2.0],
        cmap="magma",
    )
    axes[1].set_ylim(0, 4000)
    axes[1].set_title("Mel-Spectrogram (0-4 kHz) & Fundamental Frequency (F0) Contour", fontsize=9.5, fontweight="bold")
    axes[1].set_xlabel("Time (s)", fontsize=8)
    axes[1].set_ylabel("Frequency (Hz)", fontsize=8)
    valid = ~np.isnan(visuals.f0_contour)
    if np.any(valid):
        axes[1].plot(
            visuals.f0_times[valid],
            visuals.f0_contour[valid],
            color="#22d3ee",
            linewidth=1.5,
            label="F0 Pitch (Hz)",
        )
        axes[1].legend(loc="upper right", fontsize=7.5)
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB", pad=0.02)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


class _ClinicalPDF(FPDF):
    """Custom FPDF template with institutional header and page footer."""

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            5,
            _ascii_safe(
                "B.M.S. College of Engineering (CSE) | UN SDG 3 Early Neurological Screening | "
                f"Page {self.page_no()}/{{nb}}"
            ),
            align="C",
        )


def generate_clinical_pdf(
    explanation: ExplanationResult,
    patient_info: Dict[str, Any],
    model_name: str,
    y_clean: Optional[np.ndarray] = None,
    sr: int = 16000,
    visuals: Optional[LibrosaVisuals] = None,
    quality_metrics: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Generate a structured multi-page Clinical Voice Screening PDF report as bytes."""
    pdf = _ClinicalPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Institutional Banner
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(10, 10, 190, 26, style="F")
    pdf.set_xy(14, 13)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 7, _ascii_safe("Parkinson's Screening Through Voice Analysis"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(203, 213, 225)
    pdf.cell(
        0,
        5,
        _ascii_safe("Dept. of Computer Science & Engineering, B.M.S. College of Engineering, Bangalore"),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_x(14)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(
        0,
        5,
        _ascii_safe("UN SDG 3: Good Health & Well-Being | Non-Invasive Acoustic Biomarker Screening Report"),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    pdf.set_y(40)
    pdf.set_text_color(15, 23, 42)

    # Report & Patient Metadata Box
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pid = _ascii_safe(patient_info.get("patient_id") or "N/A")
    pname = _ascii_safe(patient_info.get("patient_name") or "Anonymous Subject")
    age = _ascii_safe(patient_info.get("age") if patient_info.get("age") is not None else "N/A")
    sex = _ascii_safe(patient_info.get("sex") or "Unspecified")
    source = _ascii_safe(patient_info.get("audio_source") or "Voice Recording")
    notes = _ascii_safe(patient_info.get("notes") or "None")

    pdf.set_font("Helvetica", "B", 10.5)
    pdf.cell(0, 6, "1. Patient & Recording Metadata", new_x="LMARGIN", new_y="NEXT")
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(95, 6, f"Patient ID: {pid}   |   Name: {pname}", border=1, fill=True)
    pdf.cell(95, 6, f"Report Timestamp: {now_str}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.cell(95, 6, f"Age: {age}   |   Sex: {sex}", border=1, fill=True)
    pdf.cell(95, 6, f"Audio Source: {source}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    if quality_metrics:
        dur = quality_metrics.get("trimmed_duration_s")
        snr = quality_metrics.get("snr_estimate_db")
        rms = quality_metrics.get("rms_db")
        dur_str = f"{float(dur):.2f}s" if dur is not None else "N/A"
        snr_str = f"{float(snr):.1f} dB" if snr is not None else "N/A (archived)"
        rms_str = f"{float(rms):.1f} dB" if rms is not None else "N/A"
        pdf.cell(
            190,
            6,
            _ascii_safe(
                f"Signal Quality: Voiced Duration={dur_str} | Est. SNR={snr_str} | RMS={rms_str} | Model={model_name}"
            ),
            border=1,
            fill=True,
            new_x="LMARGIN",
            new_y="NEXT",
        )
    if notes and notes != "None":
        pdf.multi_cell(190, 5.5, f"Clinical Notes: {notes}", border=1, fill=True)

    pdf.ln(4)

    # Risk Summary Box
    prob_pct = explanation.probability * 100.0
    if explanation.probability < 0.40:
        banner_rgb = (220, 252, 231)
        accent_rgb = (21, 128, 61)
    elif explanation.probability < 0.70:
        banner_rgb = (254, 243, 199)
        accent_rgb = (180, 83, 9)
    else:
        banner_rgb = (254, 226, 226)
        accent_rgb = (185, 28, 28)

    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, "2. Screening Risk Assessment", new_x="LMARGIN", new_y="NEXT")
    pdf.set_fill_color(*banner_rgb)
    pdf.set_draw_color(*accent_rgb)
    pdf.set_text_color(*accent_rgb)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        190,
        9,
        _ascii_safe(f"  Risk Classification: {explanation.risk_tier}   |   Estimated PD Probability: {prob_pct:.1f}%"),
        border=1,
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_text_color(51, 65, 85)
    pdf.set_font("Helvetica", "", 8.8)
    pdf.multi_cell(190, 5, _ascii_safe(explanation.summary_text), border="LRB", fill=True)

    pdf.ln(4)

    # 12 Biomarkers Table
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.cell(0, 6, "3. Acoustic Biomarker Profile (12 Praat-Parselmouth Features)", new_x="LMARGIN", new_y="NEXT")

    col_w = [58, 38, 42, 28, 24]
    headers = ["Acoustic Biomarker", "Measured Value", "Healthy Reference", "Status", "SHAP Impact"]
    pdf.set_fill_color(30, 41, 59)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 8.2)
    for w, h in zip(col_w, headers):
        pdf.cell(w, 6.5, h, border=1, fill=True, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", 8.0)
    driver_by_feat = {d["feature"]: d for d in explanation.drivers}
    for idx, feat in enumerate(FEATURE_NAMES):
        d = driver_by_feat[feat]
        low, high = d["healthy_range"]
        unit = d["unit"]
        if feat == "jitter_abs":
            ref_str = f"{low*1e6:.0f} - {high*1e6:.0f} us"
        elif feat in {"fo_hz", "hnr"}:
            ref_str = f"{low:.1f} - {high:.1f} {unit}"
        else:
            ref_str = f"{low:.4f} - {high:.4f}"

        fill_row = idx % 2 == 0
        pdf.set_fill_color(248, 250, 252) if fill_row else pdf.set_fill_color(255, 255, 255)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(col_w[0], 5.6, _ascii_safe(d["short_name"]), border=1, fill=fill_row)
        pdf.cell(col_w[1], 5.6, _ascii_safe(d["formatted_value"]), border=1, fill=fill_row, align="R")
        pdf.cell(col_w[2], 5.6, _ascii_safe(ref_str), border=1, fill=fill_row, align="C")

        status = d["status"]
        if status in {"Elevated", "Reduced"}:
            pdf.set_text_color(185, 28, 28)
        elif "Borderline" in status:
            pdf.set_text_color(180, 83, 9)
        else:
            pdf.set_text_color(21, 128, 61)
        pdf.cell(col_w[3], 5.6, _ascii_safe(status), border=1, fill=fill_row, align="C")

        shap_v = d["shap_impact"]
        pdf.set_text_color(185, 28, 28) if shap_v >= 0 else pdf.set_text_color(21, 128, 61)
        pdf.cell(col_w[4], 5.6, f"{shap_v:+.4f}", border=1, fill=fill_row, align="R")
        pdf.ln()

    pdf.ln(3)

    # Top Plain-English Drivers
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.cell(0, 6, "4. Top Explainable AI (SHAP) Clinical Drivers", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(51, 65, 85)
    for i, d in enumerate(explanation.drivers[:5], start=1):
        pdf.multi_cell(190, 4.8, _ascii_safe(f"{i}. {d['explanation_text']}"))

    # Page 2: Visual Diagnostics (SHAP Waterfall + Waveform/Spectrogram)
    pdf.add_page()
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "5. Explainable AI & Time-Frequency Voice Visualizations", new_x="LMARGIN", new_y="NEXT")

    shap_png = render_waterfall_png(explanation)
    pdf.image(io.BytesIO(shap_png), x=10, w=190)
    pdf.ln(3)

    if y_clean is not None and visuals is not None:
        acoustic_png = _render_acoustic_panel_png(y_clean, sr, visuals)
        pdf.image(io.BytesIO(acoustic_png), x=10, w=190)
        pdf.ln(3)

    # Medical Disclaimer & Team Attribution
    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(148, 163, 184)
    pdf.set_font("Helvetica", "B", 8.8)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(190, 6, "Clinical Disclaimer & Academic Attribution", border="LTR", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.0)
    pdf.set_text_color(51, 65, 85)
    pdf.multi_cell(
        190,
        4.5,
        _ascii_safe(
            "DISCLAIMER: This automated acoustic analysis is a non-invasive decision-support and early screening tool "
            "aligned with UN SDG 3. It does NOT constitute a definitive clinical diagnosis of Parkinson's disease. "
            "Abnormal vocal perturbation may also stem from laryngitis, fatigue, dehydration, or microphone artifacts. "
            "Consult a qualified neurologist or movement-disorder specialist for clinical evaluation (MDS-UPDRS).\n"
            "Project Team (B.M.S. College of Engineering, Dept. of CSE): Natali Pawar (1WN24CS169), "
            "Om Chaurasia (1WN24CS188), Nayansikha Jain (1WN24CS172), Ujwal Kotennavar (1BM25CS534). "
            "Project Guide: Prof. Namitha S J (Assistant Professor)."
        ),
        border="LRB",
        fill=True,
    )

    out = pdf.output()
    return bytes(out) if isinstance(out, (bytes, bytearray)) else str(out).encode("latin-1")
