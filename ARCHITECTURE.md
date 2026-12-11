# Cardiac PDF Verifier — Complete System Architecture

> **System Scope:** Regulatory-ready **Resting 12-Lead ECG & CTMT (Computerized Treadmill Test) PDF Triage, Waveform Digitization, Signal Calculation, Cross-Check Reconciliation, and Advisory Decision Support Platform**.
>
> **Regulatory Positioning:** Advisory, human-reviewed clinical and insurance underwriting decision support only (`CDSCO SaMD` low-risk advisory tier, `IRDAI Cybersecurity Framework 2025–26`, `DPDP Act 2023`, `ABDM/ABHA FHIR R4`, and `ISO/IEC 42001`).

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    UI["Clinician and Underwriter Review UI (Next.js + Canvas Overlay)"]
    GW["API Gateway and DPDP Consent Gate (FastAPI + TLS 1.3 + RBAC)"]
    Q["Async Job Queue (Redis + Celery Workers)"]
    ING["Stage 1: Ingestion, 4-Way Orientation, Strip Split and Page Triage"]
    PII["PII Minimization Boundary (Drops MER, KYC, PAN, Lab Pages)"]
    EXT["Stage 2: Calibration, OCR and Stage Metadata Extraction"]
    DIG["Stage 3: Dual-Path Waveform Digitization Engine (500 Hz)"]
    REST["Stage 4A: Resting 12-Lead ECG Analyzer + ECGFounder"]
    CTMT["Stage 4B: CTMT Longitudinal Stage and ST-Slope Analyzer"]
    DIFF["Stage 5: Cross-Check Diff Engine and Confidence Gate"]
    DB["PostgreSQL (Metadata, Diffs, FHIR R4 Bundle, Immutable Audit Log)"]
    OBJ["Encrypted Object Store in India VPC (MinIO / S3 AES-256)"]

    UI -->|"PDF + Consent Token"| GW
    GW -->|"Encrypted Raw PDF"| OBJ
    GW -->|"Enqueue Case Job"| Q
    Q --> ING
    ING -->|"Non-Cardiac Pages Masked/Skipped"| PII
    ING -->|"Cardiac Pages Only"| EXT
    EXT --> DIG
    DIG -->|"Resting 12-Lead Matrix"| REST
    DIG -->|"Stage-Sorted Matrices"| CTMT
    REST --> DIFF
    CTMT --> DIFF
    EXT -->|"Printed Report Values"| DIFF
    DIFF -->|"Verdict + Overlays + FHIR R4"| DB
    DIFF -->|"Overlay PNGs + Parquet Signals"| OBJ
    DB -->|"Advisory Case + Diffs"| UI
    UI -->|"Confirm or Override Audit Event"| GW
    GW -->|"Append-Only Audit Record"| DB
```

---

## 2. Core Design Principles (Derived from Real Samples & Compliance)

Auditing the real sample folders (`ONLY ECG page`, `CTMT`, `Mix only report pages`, and `raw reports`) plus the compliance framework established five non-negotiable architectural requirements:

1. **India Data Residency & Zero External AI Leakage (`DPDP Act 2023`):**
   * All storage, OCR (`RapidOCR` / `Tesseract`), VLM parsing (`Qwen2.5-VL` self-hosted), and cardiac DL inference (`ECG-Digitiser`, `ECGFounder`) execute strictly inside the India VPC or on-premise servers. Raw patient PDFs never leave the residency boundary.
   * Uploads are blocked unless accompanied by a verified `consent_id` and explicit purpose scope.
2. **Packet Triage & PII Boundary Before ML (`raw reports` 9–34 pages):**
   * Incoming PDFs frequently bundle LIC Medical Examiner Reports (`LIC03-001`), PAN/Aadhaar photos, Video-MER GPS/IP screenshots, and blood/urine lab panels alongside cardiac strips.
   * **Page Triage** isolates non-cardiac PII pages immediately so downstream waveform models only see cardiac pages.
3. **Raster-First Digitization with Vector Fast Path (`112/112` scanned ECGs):**
   * Every single file inspected in `ONLY ECG page` (`112/112`) is an embedded raster scan or mobile photo (not a vector EHR export). Therefore, **Raster Digitization** is the primary engine, with `PyMuPDF` vector extraction acting as an optional fast path for digital-native EHR PDFs.
4. **Resting ECG vs. CTMT Are Two Separate Clinical Engines:**
   * **Resting ECG** evaluates rhythm, intervals (`PR`, `QRS`, `QT/QTc`), electrical axis, hypertrophy, and acute morphology on a single snapshot.
   * **CTMT** evaluates **stage-by-stage dynamic changes** (`Supine -> Standing -> Exercise Stages -> Peak -> Recovery`) relative to upright `Standing` baseline, using median-averaged beats, zoom-factor correction (`1X/2X/3X/4X`), `J+60/80ms` ST level and slope (`mV/s` vs `uV/s`), `%MPTHR`, `HRR1`, BP drop, and Duke Treadmill Score.
5. **Advisory Verdict + Mandatory Human-in-the-Loop (`CDSCO` & `ISO/IEC 42001`):**
   * The final system verdict is always derived from the **calculated signal metrics**, cross-checked against printed/handwritten report values (when available), gated by digitization quality (Einthoven's Law + SNR), and signed off (`CONFIRM` or `OVERRIDE`) by a licensed clinician or underwriter with immutable audit logging.

---

## 3. End-to-End Processing Sequence

```mermaid
sequenceDiagram
    actor User as Clinic / Underwriter
    participant API as FastAPI Gateway
    participant Triage as Triage & Orientation Worker
    participant Dig as Digitization & Signal Engine
    participant Diff as Diff & Confidence Gate
    participant Store as India VPC Storage & Audit DB

    User->>API: Upload PDF + ConsentRecord (OTP verified)
    API->>API: Validate PDF signature, byte/page limits, Consent
    API->>Store: Encrypt raw PDF (AES-256) & log ingestion event
    API->>Triage: Dispatch page extraction (300 DPI + vector check)
    Triage->>Triage: Fix 0/90/180/270 deg rotation + Hough fine deskew
    Triage->>Triage: Split 2-in-1 folded ECG strips & classify pages
    Note over Triage: Drop MER, PAN, KYC, Pathology pages (NON_CARDIAC)
    Triage->>Dig: Send RESTING_ECG & chronological CTMT_STAGE pages
    Dig->>Dig: Parse calibration (mm/s, mm/mV, zoom, HPF) & report metrics
    Dig->>Dig: Suppress blue/purple stamps + colored grids, calibrate px/mm
    Dig->>Dig: Locate 12 leads, trace @ 500 Hz, check Einthoven II = I + III
    Dig->>Dig: Calculate Resting metrics OR CTMT stage ST/slope deltas
    Dig->>Diff: Pass Extracted Report Values + Calculated Signal Metrics
    Diff->>Diff: Evaluate MATCH / VARIANCE / DISCREPANCY / MISSING
    Diff->>Store: Persist FHIR R4 Bundle, Overlay PNGs & AuditEvent
    Store-->>User: Return Advisory Verdict + Diff Table + Visual Overlay
    User->>API: Submit Review Decision (CONFIRM or OVERRIDE + reason)
    API->>Store: Append immutable HITL AuditEvent (ISO 42001)
```

---

## 4. Detailed Module-by-Module Architecture

### Layer 1: API Gateway, Security & Consent Boundary
* **Input Validation:** Verify `%PDF-` magic header, cap max file size (`50 MB`) and max pages (`80`), strip embedded JavaScript/annotations, and scan uploaded streams before rendering.
* **DPDP Act 2023 Consent Gate:** Require `ConsentRecord(consent_id, otp_verified=True, purpose, data_localisation_region="India")`. Reject unverified uploads with HTTP `403`.
* **PII Redaction (`app/extraction/pii_masker.py`):** Regex + NER scrubbing of PAN (`[A-Z]{5}\d{4}[A-Z]`), Aadhaar, 10-digit Indian mobile numbers, GPS lat/long coordinates, and IP addresses from logs and non-PHI telemetry.
* **Algorithm Manifest (`app/config.py`):** Every output records exact immutable software/model versions (`pipeline_version`, `triage_engine_version`, `ocr_engine_version`, `digitizer_version`, `delineator_version`, `rule_engine_version`) to satisfy the **CDSCO Algorithm Change Protocol**.

---

### Layer 2: Ingestion, Orientation & Page Triage (`app/ingestion/`)
1. **PDF Loader (`pdf_loader.py`):**
   * Opens via `PyMuPDF` (`pymupdf`). Inspects `page.get_drawings()` vs `page.get_images()`.
   * Routes pages with `>= 150` vector paths and `0` full-page scan bitmaps to **Vector Path Extraction**; renders raster/scanned pages at `300 DPI` (capping oversized raw scan PDFs like `2472x3464` pts cleanly).
2. **4-Way Orientation & Fine Deskew (`orientation.py`):**
   * Evaluates OCR text bounding-box aspect ratio (`horizontal` vs `vertical` text lines) + top-half header alignment (`Rate`, `HR`, `Patient`, `Stage`, `Summary`) + bottom scanner watermark penalty + `Tesseract OSD` `0° vs 180°` check.
   * Fixes `90°/180°/270°` sideways thermal scans (`12.pdf`, `11108`, `Graphic1`, `DocScanner`, `Schiller Spandan`, `CardiCom`).
   * Estimates fine tilt (`±10°`) via `HoughLinesP` and warps to horizontal `0°`.
3. **Folded Multi-Panel Strip Splitter (`strip_splitter.py`):**
   * Detects when two folded thermal paper strips were scanned onto one sheet (e.g., `Adobe Scan 01 Apr 2026.pdf`, `Mix only report pages/3.pdf`) by finding a wide clean empty separator gap near the middle where **both** halves contain `>= 3` horizontal waveform bands.
4. **Page Triage & CTMT Chronological Router (`page_triage.py`):**
   * Classifies every oriented panel into:
     * `NON_CARDIAC` (LIC MER forms, Video-MER KYC, PAN/ID, Urine/Blood pathology, typed `"Rest ECG Report"` summary tables without waveforms)
     * `RESTING_ECG` (standard 12-lead resting ECG or pre-test resting ECG in a CTMT packet)
     * `CTMT_SUMMARY` (protocol table, METs, peak HR/BP, final impression)
     * `CTMT_STAGE` (assigned canonical stage + chronological sort index: `Supine=10`, `Standing=20`, `Hyperventilation=30`, `Exercise Stage k=40+k`, `Peak=70`, `Recovery k=80+k`)
     * `CTMT_TREND` (HR/ST trend graphs)

---

### Layer 3: Calibration, Report Text & Table Extraction (`app/extraction/`)
1. **Local OCR & VLM Layer (`ocr_engine.py`):**
   * Primary: **RapidOCR (`PP-OCRv4` ONNX)** + **Tesseract 5.5** locally on CPU/GPU.
   * Upgrade Path (Sprint 3): Self-hosted **Qwen2.5-VL-7B** inside India VPC for handwritten cardiologist notes (`"TMT Negative for Inducible Ischemia"`, `"ECG - RBBB"`, `"LAFB"`) and irregular CTMT ST summary tables.
2. **Calibration Parser (`calibration_parser.py`):**
   * Extracts **Sweep Speed** (`25 mm/s`, `Sw 25 mm/s`, `50 mm/s`), **Gain** (`10 mm/mV`, `Sn 1.00 Cm/mV` = `10 mm/mV`, `Amp: 10 mm`, `5/20 mm/mV`), **Split Gain** (`Limb: 10 mm/mV, Chest: 5.0 mm/mV`), and **CTMT Zoom Factor** (`2X`, `3X`, `4X` on median complexes).
   * Parses hardware **Filter Bandwidth** (`HF 0.6 Hz - LF 35 Hz`, `0.56-40 Hz`) and attaches an `st_filter_warning` whenever `HPF >= 0.5 Hz` because aggressive hardware high-pass filtering attenuates true ST-segment shifts.
3. **Resting ECG & CTMT Parsers (`resting_report_parser.py`, `ctmt_stage_parser.py`):**
   * Extracts printed `HR`, `RR/PP`, `PR`, `QRS`, `QT`, `QTc`, `P/QRS/T Axis`, machine statements, and handwritten remarks.
   * For CTMT stages, extracts `HR`, `% MPTHR`, `BP`, `METs`, `Speed/Grade`, vendor `Post-J` convention (`60 ms`, `80 ms`, `J+120 ms`), and ST slope unit (`mV/s` vs `uV/s` on Clarity). Flags `impression_available=False` when summary conclusions are blank or `—NA—`.

---

### Layer 4: Dual-Mode Waveform Digitization Engine (`app/digitization/`)

```mermaid
flowchart LR
    IN["Oriented ECG or CTMT Panel"] --> VEC{"Vector-Native PDF?"}
    VEC -->|"Yes (Rare EHR Export)"| VPATH["PyMuPDF Path Parser: Filter Grid vs Trace Strokes"]
    VEC -->|"No (100% of Scanned Samples)"| HSV["HSV/LAB Color Separation: Mask Blue/Purple Stamps + Red/Pink/Yellow Grids"]
    HSV --> CAL["Dual Scale Calibration: Grid 2D Autocorrelation + 1 mV Square Pulse"]
    CAL --> LOC["Lead Locator: 3x4+1 / 6x2 / Median Grid + |, ||, ||| Normalization"]
    LOC --> SEG["Trace Extraction: Viterbi DP Path + Future nnU-Net Mask (ECG-Digitiser)"]
    VPATH --> RESAMP["Resample All 12 Leads to Uniform 500 Hz in mV"]
    SEG --> RESAMP
    RESAMP --> EINT["Einthoven Quality Gate: Check Correlation(II, I + III) and RMSE"]
    EINT --> OVER["Render Visual Verification Overlay PNG (Scan + Trace + Lead Boxes)"]
```

Key design mechanisms built specifically for your scans:
* **Stamp & Handwriting Suppression (`preprocessor.py`):** Masks blue/purple HSV hues (`H in [92, 155]` or `B - R > 22`) to remove `ANMOL MEDICARE` / hospital rubber stamps and blue pen writing without erasing black waveform ink; suppresses warm red/pink/yellow grids via `max(R, G, B)` background subtraction.
* **Grid + Gridless Calibration (`grid_calibrator.py`):** Uses 1D normalized autocorrelation on grid profiles to measure `px_per_mm_x` and `px_per_mm_y` when grids exist, and falls back seamlessly to **rectangular `1 mV` calibration pulse height** + PDF physical width on gridless CTMT printouts (`BPL Dynatrac`, `Schiller Spandan`).
* **Lead Label Disambiguation (`lead_locator.py`):** Normalizes `|`, `||`, `|||` (`1`, `l`, `11`, `111`) to `I`, `II`, `III`; masks multi-word header/table OCR boxes so header text does not distort waveform row-band peak detection; locates `3x4+1` (supporting both `II` and `V1` rhythm strips), `6x2`, and CTMT `Median + Raw` layouts.
* **Viterbi Trace Extraction & Einthoven Sanity Check (`trace_extractor.py`):** Follows contiguous QRS strokes while bridging small stamp gaps, trims `1 mV` square calibration pulses, resamples to `500 Hz`, and computes `corr(II, I + III)` and `RMSE` to detect trace jumps, sequential 3-channel acquisition, or lead swaps.
* **DL Upgrade Path (Sprint 3.5):** Replace/ensemble morphological trace mask with **`ECG-Digitiser` (`nnU-Net`)** fine-tuned on Indian thermal scans + synthetic `ecg-image-kit` distortions (stamps, folds, black-ink handwriting like `Raj Chawla`).

---

### Layer 5A: Resting 12-Lead ECG Analysis (`app/analysis/`)
1. **Diagnostic Signal Cleaner (`signal_cleaner.py`):** Zero-phase `0.05 Hz` 2nd-order Butterworth high-pass (preserves ST segment morphology) + `50 Hz` India mains notch + `40 Hz` low-pass.
2. **Wave Delineation & Measurements (`resting_calculator.py`):**
   * `NeuroKit2` DWT delineation (`P_on`, `QRS_on`, `R_peak`, `QRS_off / J`, `T_off`) with safe peak fallback.
   * Calculates **HR & RR CV** (irregularity screen for AFib/ectopy from longest rhythm strip), **PR**, **QRS**, **QT**, **QTc (both Bazett & Fridericia)**, **Hexaxial QRS Axis** (`atan2(2/sqrt(3) * net_aVF, net_I)`), **Sokolow-Lyon LVH**, and per-lead **ST deviation**.
3. **Hybrid AI + Rules (Sprint 3.5 Upgrade):** Combine deterministic AHA/ACC clinical rules with **`ECGFounder`** (`PKUDigitalHealth/ECGFounder`, pre-trained on 10M+ ECGs, benchmarked on `PTB-XL`) multi-label probabilities so every AI prediction is backed by verifiable measurements.

---

### Layer 5B: CTMT Longitudinal Stress ECG Engine *(Planned Sprint 3)*
Why CTMT uses a dedicated engine rather than resting ECG rules:
1. **Chronological Stage Assembly:** Re-orders all `CTMT_STAGE` pages regardless of PDF scan order (`Pre-Resting -> Supine -> Standing -> Hyperventilation -> Stage 1..N -> Peak -> Recovery 1..N`).
2. **Median Beat & Zoom Correction:** Extracts vendor median complexes directly (dividing amplitude by detected `1X / 2X / 3X / 4X` zoom multiplier) or constructs signal-averaged median beats from noisy exercise strips by R-peak alignment and outlier beat rejection.
3. **ST Measurement Relative to `PQ/PR` Baseline:** Anchors isoelectric baseline at `PQ/PR` junction (`10–30 ms` pre-QRS, avoiding `TP` fusion at fast HR), finds `J`-point, and computes:
   * **ST Level (`mm`)** at both `J + 60/80 ms` (AHA standard: `80 ms` if `HR <= 120`, `60 ms` if `HR > 120`) and vendor's printed Post-J offset (for exact table cross-checking).
   * **ST Slope (`mV/s`)** across `[J, J + PostJ]`: `Downsloping (< -0.5 mV/s)`, `Horizontal (-0.5 to +0.5 mV/s)`, `Upsloping (> +0.5 mV/s)`. (Normalizes Clarity's `uV/s` by dividing by `1000`.)
4. **Postural Baseline & Interpretability Gate:**
   * Logs `Supine -> Standing` postural T/ST shifts separately; computes exercise/recovery `Delta ST = ST_stage - ST_Standing` so benign standing changes are not miscalled as ischemia.
   * Flags baseline **LBBB, WPW, paced rhythm, or >= 1.0 mm resting ST depression** as `UNINTERPRETABLE_FOR_ST_ISCHEMIA`.
5. **Stress & Hemodynamic Scoring:**
   * Detects **Positive Ischemia** (`>= 1.0 mm` new horizontal/downsloping ST depression or non-Q-wave ST elevation in `>= 2` contiguous leads during exercise **or recovery-only**), **Equivocal**, or **Submaximal/Inconclusive** (negative ST with `Peak HR < 85% MPTHR`).
   * Computes `% MPTHR`, **Heart Rate Recovery at 1 min (`HR_peak - HR_rec1 < 12 bpm` abnormal)**, **ST/HR Index**, **Exertional Hypotension (`SBP drop >= 10 mmHg`)**, and **Duke Treadmill Score** (`Exercise_Min - 5 * Max_ST_mm - 4 * Angina_Index`).

---

### Layer 6: Cross-Check Diff Engine & Confidence Gate (`app/analysis/diff_engine.py`)

Every extracted metric and diagnosis is reconciled against calculated values using strict clinical tolerances:

| Metric / Field | Tolerance | Threshold Alert | Possible States |
| :--- | :--- | :--- | :--- |
| Heart Rate | `±4.0 bpm` | — | `MATCH` / `MINOR_VARIANCE` / `DISCREPANCY` / `REPORT_NOT_AVAILABLE` / `CALCULATION_UNAVAILABLE` |
| PR Interval | `±15.0 ms` | `200 ms` | Crossed AV-block cutoff flagged |
| QRS Duration | `±15.0 ms` | `120 ms` | Crossed BBB cutoff flagged |
| QT / QTc (Bazett) | `±25.0 ms` | `470 ms` | Crossed prolonged QTc cutoff flagged |
| QRS Axis | `±20.0°` | `-30° / +90°` | Quadrant agreement checked |
| CTMT Stage ST (Sprint 3) | `±0.3 mm` | `-1.0 mm` | Crossed ischemic cutoff or slope mismatch flagged |

* **Final Verdict Policy:** Always computed from digitized waveforms + verified hemodynamics.
* **Mandatory Manual Review Gate (`requires_manual_review = True`):** Triggered automatically if any `DISCREPANCY` occurs, any significant abnormality is found, `digitization_quality_score < 0.65`, `einthoven_corr < 0.70`, or printed impression is missing/unreadable.

---

## 5. Data Model & Audit Schema

```mermaid
erDiagram
    CONSENT_RECORD ||--o{ CASE_SUBMISSION : authorizes
    CASE_SUBMISSION ||--|{ PAGE_TRIAGE : contains
    CASE_SUBMISSION ||--o{ RESTING_ECG_RESULT : produces
    CASE_SUBMISSION ||--o| CTMT_REPORT_RESULT : produces
    CASE_SUBMISSION ||--|{ AUDIT_EVENT : logs
    CASE_SUBMISSION ||--|| FHIR_R4_BUNDLE : exports
    CTMT_REPORT_RESULT ||--|{ CTMT_STAGE_RESULT : aggregates
    RESTING_ECG_RESULT ||--|{ METRIC_DIFF : reconciles
    CTMT_REPORT_RESULT ||--|{ METRIC_DIFF : reconciles

    CONSENT_RECORD {
        string consent_id PK
        boolean otp_verified
        string data_localisation_region
        datetime granted_at_utc
    }
    CASE_SUBMISSION {
        string case_id PK
        string pipeline_version
        string encrypted_pdf_uri
        string review_status
    }
    AUDIT_EVENT {
        string event_id PK
        string case_id FK
        string review_status
        boolean human_override
        string human_reviewer_id
        string override_reason
        datetime timestamp_utc
    }
```

---

## 6. Validation & Algorithm Change Protocol (Proving Accuracy & Safety)

To satisfy Section 3 of your Compliance Readiness package:
1. **Cardiologist Ground Truth Benchmark:** Evaluate against physician-annotated ECGs (`~300–500` cases across your vendor mix + `LUDB` / `PTB-XL`) and CTMT studies (`~100–150` cases + `LTSTDB` / `EDB`), **never** relying solely on machine-printed self-consistency.
2. **Stratified Accuracy Reporting:** Break out Sensitivity, Specificity, PPV, NPV, False-Negative Rate, and MAE (`ms`, `mm`, `bpm`) across **Age bands (`<35`, `35–50`, `50–65`, `65+`)**, **Gender (`M/F`)**, **Vendor (`GE`, `Schiller`, `Allengers`, `RMS`, `Clarity`, `BPL`, `CardiCom`)**, and **Geography / Scan Type**.
3. **Algorithm Change Protocol (ACP):** Any update to OCR, digitizer weights, or clinical thresholds runs an automated golden-dataset regression CI check and logs an updated `AlgorithmManifest` before release.

---

## 7. Current Codebase vs. Target Architecture Inventory

| Component | Status | Exact Workspace File(s) |
| :--- | :--- | :--- |
| Config, Tolerances & ACP Manifest | **Built** | [config.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/config.py) |
| Compliance, Audit & FHIR R4 Schemas | **Built** | [compliance.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/schemas/compliance.py), [ecg.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/schemas/ecg.py), [ctmt.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/schemas/ctmt.py) |
| FastAPI Gateway & HITL Endpoint | **Built** | [api.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/api.py), [pipeline.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/pipeline.py) |
| Ingestion, 4-Way Orientation & Triage | **Built** | [pdf_loader.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/ingestion/pdf_loader.py), [orientation.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/ingestion/orientation.py), [ocr_engine.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/ingestion/ocr_engine.py), [strip_splitter.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/ingestion/strip_splitter.py), [page_triage.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/ingestion/page_triage.py) |
| PII Masker, Calibration & Report Parsers | **Built** | [pii_masker.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/extraction/pii_masker.py), [calibration_parser.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/extraction/calibration_parser.py), [resting_report_parser.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/extraction/resting_report_parser.py), [ctmt_stage_parser.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/extraction/ctmt_stage_parser.py) |
| Digitizer, Grid/Pulse Calibrator & Overlays | **Built** | [preprocessor.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/digitization/preprocessor.py), [grid_calibrator.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/digitization/grid_calibrator.py), [lead_locator.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/digitization/lead_locator.py), [trace_extractor.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/digitization/trace_extractor.py), [overlay_renderer.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/digitization/overlay_renderer.py) |
| Resting Signal Cleaner, Calculator & Diff | **Built** | [signal_cleaner.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/analysis/signal_cleaner.py), [resting_calculator.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/analysis/resting_calculator.py), [diff_engine.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/app/analysis/diff_engine.py) |
| Verification CLI & Test Suite (`12/12`) | **Built** | [verify_task.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/scripts/verify_task.py), [run_sample_audit.py](file:///c:/Users/Javade%20Jatin/Documents/New%20folder%20(3)/scripts/run_sample_audit.py), `tests/` |
| CTMT Stage ST-Slope & Stress Engine | **Planned (Sprint 3)** | `app/analysis/ctmt_calculator.py`, median-beat zoom handler, stage ST diff |
| Pre-Trained DL (`ECG-Digitiser` + `ECGFounder`) + Self-Hosted VLM | **Planned (Sprint 3.5)** | `app/digitization/nnunet_adapter.py`, `app/analysis/ecg_founder_adapter.py` |
| Persistent DB, Celery Queue & Next.js Review UI | **Planned (Sprint 4)** | PostgreSQL + MinIO + Celery + Next.js interactive overlay UI + stratified validation harness |
