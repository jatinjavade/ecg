# Cardiac PDF Verifier — Task-Wise Project Tracker

> **Last Updated:** 2026-12-09 | **Active Phase:** Sprint 1 + Sprint 2 + Sprint 2.5 (Triage, Parser & Splitter Verified)

---

## Live Status Overview

| Task ID | Sprint | Task Name | Status | Key Modules Created | Verified Results |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **T-01** | Setup | Python Venv & Dependency Lock | **DONE** | `pyproject.toml`, `requirements.txt`, `.venv` | Python 3.12.10 venv with PyMuPDF, OpenCV, RapidOCR, Tesseract, NeuroKit2, FastAPI, Pytest |
| **T-02** | Compliance | Regulatory & FHIR R4 Schemas | **DONE** | `app/config.py`, `app/schemas/compliance.py`, `app/extraction/pii_masker.py`, `app/api.py` | DPDP consent gate (`otp_verified`), PAN/Aadhaar/phone/GPS/IP masking, `AlgorithmManifest`, HITL override audit endpoint, FHIR R4 Bundle builder (`3/3` API tests pass) |
| **T-03** | Sprint 1 | PDF Loader, Orientation & Deskew | **DONE** | `app/ingestion/pdf_loader.py`, `app/ingestion/orientation.py`, `app/ingestion/ocr_engine.py` | Detects `0/90/180/270°` sideways thermal scans (`12.pdf`, `11108`, `2138`, `4818` p4) + Hough skew correction |
| **T-04** | Sprint 1 | Multi-Page Triage & Folded Strip Splitter | **DONE** | `app/ingestion/page_triage.py`, `app/ingestion/strip_splitter.py` | Routes `RESTING_ECG`, `CTMT_SUMMARY`, `CTMT_STAGE`, `CTMT_TREND`, `NON_CARDIAC`; splits 2-in-1 colored thermal sheets (`12083`) without splitting single sheets (`12.pdf`, `11698.pdf`) or CTMT (`1877`) |
| **T-05** | Sprint 2 | Calibration & Report Value Parser | **DONE** | `app/extraction/calibration_parser.py`, `app/extraction/resting_report_parser.py`, `app/extraction/ctmt_stage_parser.py` | Parses `25/50 mm/s`, `10 mm/mV` / `Sn 1.00 Cm/mV`, split gain, `HPF >= 0.5 Hz` warning, zoom `2X/3X/4X`; extracts tight MAC2000 tables (`12.pdf` 9/9 metrics) & zoomed `QT/QTc` under stamps (`12083`) |
| **T-06** | Sprint 2 | Stamp Suppression, Grid Calibration & Digitizer | **DONE** | `app/digitization/preprocessor.py`, `grid_calibrator.py`, `lead_locator.py`, `trace_extractor.py`, `overlay_renderer.py` | Removes blue/purple TPA stamps, trims edge border specks, synchronizes Col-1 pulse trimming, detects `V1_RHYTHM`, Viterbi tracing @ `500 Hz` (`quality_score = 0.864` on `12.pdf`, `>= 0.85` Einthoven on synthetic) |
| **T-07** | Sprint 2 | Resting ECG Calculator & Diff Engine | **DONE** | `app/analysis/signal_cleaner.py`, `resting_calculator.py`, `diff_engine.py`, `app/pipeline.py` | Computes HR, PR, QRS, QT/QTc (Bazett/Fridericia), Axis, Sokolow-Lyon, ST deviation; outputs `MATCH / MINOR_VARIANCE / DISCREPANCY / REPORT_NOT_AVAILABLE` (`15/15` pytest pass) |
| **T-08** | Sprint 2.5 | Triage, Splitter & Report Parser Hardening | **DONE** | `page_triage.py`, `strip_splitter.py`, `resting_report_parser.py`, `lead_locator.py`, `trace_extractor.py` | Fixed `12.pdf` (9/9 metrics + `V1_RHYTHM` + 1 panel), `11698.pdf` (5/5 header/table metrics + 1 panel), `12083` (2-strip split + `70/86/366/393`), `1877` p2 (`Supine`), `4818` p1/p3 (`NON_CARDIAC`) |
| **T-09** | Sprint 3 | CTMT Median-Beat ST, 4×3 Layout & 3-ch Stitching | **NEXT** | Planned: `app/analysis/ctmt_calculator.py` + `lead_locator.py` | 1) Handle 3-column (`4x3`/`3x3+1`) formats (`11698.pdf` Allengers & `12083` `I-V3` + `V4-V6` split strips) so `Einthoven r` & `HR` stabilize; 2) Suppress `4818` p4 blank header split; 3) Digitize CTMT stage median beats (`1X/2X/3X/4X`), `J+60/80ms` ST slope, `Supine → Standing`, `%MPTHR`, `HRR1`, Duke Score |
| **T-10** | Sprint 3.5 | Pre-Trained DL Integration | **PENDING** | Planned: `nnU-Net` (`ECG-Digitiser`) + `ECGFounder` | Fine-tune/plug in `ECG-Digitiser` weights for heavy black-stamp/handwriting pages (`Raj Chawla`) + `ECGFounder` (`PTB-XL`) probabilities |
| **T-11** | Sprint 4 | Golden Validation & Review UI | **PENDING** | Planned: Next.js overlay UI + benchmark script | Cardiologist ground-truth validation stratified by Age / Gender / Vendor / Region (per Compliance Section 3) |

---

## Task-by-Task Small-Batch Verification Bench (`scripts/verify_task.py`)

Run one stage at a time on 3–5 sample PDFs before finalizing:

```powershell
# Step 1 (Gate 1): Check Orientation, Deskew, Folded Strip Splitting & Page Triage
.\.venv\Scripts\python.exe -m scripts.verify_task --task triage --max-pages 5 "path\to\file1.pdf" "path\to\file2.pdf"

# Step 2 (Gate 2): Check Calibration, Printed ECG Metrics & CTMT Stage Metadata Extraction
.\.venv\Scripts\python.exe -m scripts.verify_task --task extract --max-pages 5 "path\to\file1.pdf"

# Step 3 (Gate 3): Check Stamp Suppression, Grid Calibration, Lead Boxes, Traces & Einthoven Score (+ Visual Overlays)
.\.venv\Scripts\python.exe -m scripts.verify_task --task digitize "path\to\ecg.pdf" --out-dir artifacts\verify_batch

# Step 4 (Gate 4): Check Signal Calculations, Clinical Rules & Report-vs-Calculated Diff Engine
.\.venv\Scripts\python.exe -m scripts.verify_task --task calculate "path\to\ecg.pdf"
```

### Batch 1 (`--task triage`) Observed Results (5 Files / 13 Pages)
- `Graphic1.pdf`: `270°` rotated -> `RESTING_ECG` (`0.92`, `avf, v2, avr, v3`)
- `DocScanner 16-Oct-2026 09-55 AM-1.pdf`: `270°` rotated, `-0.72°` deskew -> `RESTING_ECG` (`0.80`)
- `11698.pdf`: `p1 panel 0` -> `RESTING_ECG`, but falsely split empty `panel 1 UNKNOWN` (fix in `T-08`)
- `1877_7963_17B_202527-03-2026-17-11-49.pdf` (CTMT p1–p5): `p1 CTMT_SUMMARY`, `p3 Standing (270°)`, `p4 Exercise Stage 1 (270°)`, `p5 Exercise Stage 2 (270°)`; `p2 (Supine Pretest)` mislabeled `RESTING_ECG` instead of `CTMT_STAGE` (fix in `T-08`)
- `4818_4287_987_202531-03-2026-13-30-42.pdf` (Raw p1–p5): `p2 & p5 NON_CARDIAC`, `p4 RESTING_ECG (270°)`; `p1` checklist got `UNKNOWN` and `p3` text summary table got `RESTING_ECG` (fix in `T-08`)

### Batch 2 (`--task triage` + `--task calculate`, Post-T-08 Verification)
* **`1877_7963_17B_202527-03-2026-17-11-49.pdf` (`CTMT`, p1–p5):** `5/5` pages at `1` panel each (`p1 CTMT_SUMMARY Summary`, `p2 CTMT_STAGE Supine CARDICOM`, `p3 CTMT_STAGE Standing 270°`, `p4 CTMT_STAGE Exercise Stage 1 270°`, `p5 CTMT_STAGE Exercise Stage 2 CARDICOM 270°`).
* **`4818_4287_987_202531-03-2026-13-30-42.pdf` (`raw reports`, p1–p5):** `p1 NON_CARDIAC (0.95)`, `p2 NON_CARDIAC (0.95)`, `p3 NON_CARDIAC (0.82, no_waveform_bands)` — typed `"Rest ECG Report"` cleanly excluded; `p5 NON_CARDIAC (0.82)`; `p4` detected `RESTING_ECG (270°)` on `panel 1` (with an extra `UNKNOWN` split on `panel 0`).
* **`12.pdf` (`GE_MAC2000`, `--task calculate`):** `1` panel, `270°` rotated (`+0.51°` skew), `13/13` leads including `V1_RHYTHM`, `9/9` printed values (`HR 68, RR 882, PR 106, QRS 82, QT 382, QTc 406, Axes 52/93/51`) + diagnostic text extracted; `QRS 82 vs 79 ms (MATCH)`, `Axis 93.0° vs 99.9° (MATCH)`, `HR 68.0 vs 72.9 bpm`, `quality_score = 0.864`, `einthoven_corr = 0.358`.
* **`11698.pdf` (`Allengers`, `--task calculate`):** `1` panel (`100%` unsplit), `5/5` report metrics (`HR 46, PR 126, QRS 84, QT 432, QTc 408`) extracted; `QRS 84 vs 77 ms (MATCH)`, `einthoven_corr = -0.48` (needs T-09 3-column layout detector).
* **`12083_196_9252_202608-08-2026-10-49-02.pdf` (`--task calculate`):** Cleanly split into `2` thermal strips (`panel 0` top strip + `panel 1` bottom strip); `panel 1` recovered `HR 70.0, QRS 86.0, QT 366.0, QTc 393.0` (`pr_ms` and `axes` missed on `panel 1` due to stamp/line OCR variance).

---

## Observed Test & Sample Audit Results (Post-Final Edit)

### Automated Test Suite (`pytest -v`)
* **Result:** **`15 passed in 11.62s`** (0 failures, 0 skipped)
  * `tests/test_api_compliance.py` (`3/3`): Health/Manifest, DPDP unverified consent rejection (`403`), non-PDF rejection (`400`), ISO 42001 HITL override audit.
  * `tests/test_calibration_and_diff.py` (`7/7`): `Cm/mV` calibration, split gain + zoom, `|/||/|||` lead label normalization, MAC2000 + tight no-space table parsing, split-column dot-leaders (`bpmi/ims` + cross-newline isolation), Discrepancy/Missing diff detection.
  * `tests/test_digitizer_synthetic.py` (`1/1`): Pink grid (`8 px/mm`) + blue TPA stamp over Lead II → recovered `px/mm`, `HR ~ 75 bpm`, `Einthoven r >= 0.85`.
  * `tests/test_triage_and_compliance.py` (`4/4`): PII masking, `NON_CARDIAC` (incl. LIC checklist + text-only `"Rest ECG Report"`) vs `CTMT_STAGE` (`Supine`/`Standing`) vs `RESTING_ECG`, unverified consent block, single-sheet vs folded 2-strip splitter.
