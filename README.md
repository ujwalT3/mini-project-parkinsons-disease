# Parkinson's Screening Through Voice Analysis
*(Identifying Voice Patterns Associated with Parkinson's Disease)*

- **Institution:** Department of Computer Science & Engineering, B.M.S. College of Engineering, Bangalore
- **Project Guide:** Prof. Namitha S J (Assistant Professor)
- **Team Members:**
  - Natali Pawar (`1WN24CS169`)
  - Om Chaurasia (`1WN24CS188`)
  - Nayansikha Jain (`1WN24CS172`)
  - Ujwal Kotennavar (`1BM25CS534`)
- **SDG Alignment:** UN SDG 3 – Good Health and Well-Being (Non-invasive early neurological screening)

---

## Overview

This end-to-end biomedical machine learning and Streamlit application screens sustained vowel (`/a/`) voice recordings for acoustic biomarkers associated with Parkinson's disease (hypokinetic dysphonia, vocal fold micro-instability, and breathiness).

### Key Technical Capabilities
1. **Biomedical Audio Preprocessing (`src/audio_preprocess.py`)**:
   - Mono conversion & 16 kHz resampling (`librosa` / `soundfile`)
   - DC offset removal & `top_db=20` dB silence trimming
   - 1D median impulse filtering (`kernel_size=3`) & SNR/clipping quality checks
2. **Praat-Parselmouth & Librosa Feature Extraction (`src/feature_extractor.py`)**:
   - Canonical 12-feature clinical contract: `fo_hz`, `jitter_local`, `jitter_abs`, `jitter_rap`, `jitter_ppq5`, `shimmer_local`, `shimmer_db`, `shimmer_apq3`, `shimmer_apq5`, `shimmer_apq11`, `nhr`, `hnr`
   - Time-frequency diagnostics: 64-band Mel-spectrogram, 13-band MFCCs, and Praat $F_0$ pitch contour
3. **Multi-Dataset Harmonization (`src/dataset_harmonizer.py`)**:
   - Ingests and unit-aligns **Oxford (UCI 174)**, **Sakar (UCI 470)**, **Istanbul (UCI 301)** (`% -> ratio` alignment), **Telemonitoring (UCI 189)**, plus optional local `.wav` cohorts (`uams_wav/`, `mdvr_kcl_wav/`) into `data/processed/master_dataset.csv`
   - Generates 4 physiologically grounded synthetic sustained-`/a/` `.wav` test files in `data/sample_demo_audio/`
4. **Leakage-Free ML Pipeline (`src/train_pipeline.py`)**:
   - 5-fold `StratifiedGroupKFold` grouped strictly by `subject_id` (zero speaker leakage across folds)
   - `RobustScaler` + `SMOTE` nested strictly inside each CV fold
   - Benchmarks 6 models (Logistic Regression, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM) and exports `best_model.pkl`, `scaler.pkl`, `feature_config.json`, and `metrics_summary.json`
5. **Explainable AI (`src/explainer.py`)**:
   - `shap.TreeExplainer` attributions, interactive Plotly waterfall chart, high-DPI Matplotlib waterfall PNG, and plain-English clinical driver cards
6. **Clinical PDF Reporting & SQLite Persistence (`src/report_generator.py`, `src/database.py`)**:
   - Structured multi-page PDF reports via `fpdf2` with embedded waveform, Mel-spectrogram, and SHAP waterfall charts
   - SQLite patient screening registry with longitudinal tracking across visits

---

## Setup & Execution

```bash
cd parkinsons-voice-screening
pip install -r requirements.txt

# 1. Harmonize datasets & generate synthetic demo .wav files
python -m src.dataset_harmonizer

# 2. Train, benchmark, and export model artifacts
python -m src.train_pipeline

# 3. Run automated verification suite
pytest -v

# 4. Launch the 4-tab Streamlit application
streamlit run app.py
```

---

## Clinical Disclaimer

This software is an academic and research decision-support tool intended for non-invasive early voice screening under UN SDG 3. It is **not** a standalone medical diagnostic device. Definitive diagnosis requires evaluation by a qualified neurologist.
