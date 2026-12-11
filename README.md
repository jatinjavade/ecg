# Cardiac PDF Verifier (Sprint 1 + Sprint 2)

Regulatory-ready **Resting 12-Lead ECG & CTMT PDF Triage, Digitization, Signal Verification, and Clinical Reconciliation** pipeline.

## Features Implemented (Sprint 1 + Sprint 2)
- **DPDP Act 2023 & CDSCO/IRDAI/ISO 42001 Alignment:**
  - Explicit verified consent gate (`ConsentRecord`), PII masking (`pii_masker.py`), local-only inference (no external non-India LLM calls), immutable `AlgorithmManifest`, HITL `AuditEvent` logging, and ABDM-compatible **HL7 FHIR R4 Bundle** builder.
- **Ingestion & Page Triage (`app/ingestion/`):**
  - Safe PDF loader (`PyMuPDF`), 4-way orientation detection (`0°/90°/180°/270°`) + Hough fine deskew, 2-in-1 folded thermal strip splitter, and multi-page triage (`RESTING_ECG`, `CTMT_SUMMARY`, `CTMT_STAGE`, `CTMT_TREND`, `NON_CARDIAC`).
- **Calibration & Report Extraction (`app/extraction/`):**
  - Parses `25/50 mm/s`, `10 mm/mV` / `Sn 1.00 Cm/mV`, split limb/chest gain, hardware filter bandwidth warnings (`HPF >= 0.5 Hz`), zoom multipliers (`2X/3X/4X`), printed metrics, and CTMT stage metadata.
- **Waveform Digitization & Verification (`app/digitization/` + `app/analysis/`):**
  - Color-space blue/purple TPA stamp & handwriting suppression, grid FFT spacing + `1 mV` calibration pulse fallback (supports gridless pages), `I/II/III` (`|/||/|||`) OCR label normalization, Viterbi/DP waveform tracing + `500 Hz` resampling, **Einthoven's Law (`II = I + III`)** quality check, `NeuroKit2` delineation + intervals/QTc/axis/ST/LVH calculation, and Report-vs-Calculated Diff Engine + Verification Overlay PNGs.

## Running Tests & Sample Audits
```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe -m scripts.run_sample_audit "path\to\ecg_or_ctmt.pdf"
```

## API Server
```powershell
.\.venv\Scripts\uvicorn.exe app.api:app --host 127.0.0.1 --port 8000
```

## React UI (`frontend/`)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` (Vite proxies `/api` and `/artifacts` to `http://127.0.0.1:8000`).
