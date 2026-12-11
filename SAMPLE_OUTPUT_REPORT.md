# Sample PDF Output Report (`12083_196_9252_202608-08-2026-10-49-02.pdf`)

> **Generated:** 2026-12-09 | **Command Run:**
> ```powershell
> .\.venv\Scripts\python.exe -m scripts.verify_task --task calculate `
>   "C:\Users\Javade Jatin\Documents\samples\ONLY ECG page\12083_196_9252_202608-08-2026-10-49-02.pdf"
> ```

---

## 1. Raw JSON Output

```json
[
  {
    "file": "12083_196_9252_202608-08-2026-10-49-02.pdf",
    "task": "calculate",
    "pages_checked": 1,
    "items": [
      {
        "page": 1,
        "panel": 0,
        "panels_on_page": 1,
        "rotation_deg": 0,
        "skew_deg": 0.0,
        "category": "RESTING_ECG",
        "confidence": 0.92,
        "vendor": null,
        "ctmt_stage": null,
        "ctmt_order": null,
        "evidence": [
          "avf",
          "avl",
          "v4",
          "v3",
          "mm/s",
          "mm/mv",
          "qtc",
          "qrs"
        ],
        "calibration_text": {
          "paper_speed_mm_s": 25.0,
          "limb_gain_mm_mv": 10.0,
          "chest_gain_mm_mv": 10.0,
          "gain_source": "printed_text",
          "speed_source": "printed_text",
          "px_per_mm_x": null,
          "px_per_mm_y": null,
          "high_pass_hz": 0.05,
          "low_pass_hz": 25.0,
          "st_filter_warning": null,
          "layout_type": "unknown",
          "zoom_factor": 1.0
        },
        "extracted_report": {
          "heart_rate_bpm": null,
          "rr_ms": null,
          "pr_ms": null,
          "qrs_ms": null,
          "qt_ms": null,
          "qtc_ms": null,
          "p_axis_deg": null,
          "qrs_axis_deg": null,
          "t_axis_deg": null,
          "printed_statements": [],
          "handwritten_impression": null,
          "raw_ocr_lines_count": 55
        },
        "digitization": {
          "layout": "3x4+1",
          "px_per_mm_x": 11.8,
          "px_per_mm_y": 11.0,
          "gain_source": "printed_text",
          "einthoven_corr": 0.151,
          "einthoven_rmse_mv": 1.5955,
          "quality_score": 0.823,
          "leads_extracted": [
            "I",
            "aVR",
            "V1",
            "V4",
            "II",
            "aVL",
            "V2",
            "V5",
            "III",
            "aVF",
            "V3",
            "V6",
            "II_RHYTHM"
          ],
          "overlay_png": "C:\\Users\\Javade Jatin\\.gemini\\antigravity\\brain\\c0242d6c-5b68-4380-8749-237992a728cc\\scratch\\single_pdf_test\\12083_196_9252_20260_p1_panel0.png"
        },
        "calculated": {
          "hr": 93.6,
          "pr_ms": 140.0,
          "qrs_ms": 70.0,
          "qt_ms": 269.0,
          "qtc_bazett_ms": 336.0,
          "qtc_fridericia_ms": 312.0,
          "axis_deg": -111.7,
          "sokolow_lyon_mv": 3.3,
          "findings": [
            "Irregular RR intervals (CV=0.463); evaluate for AFib/ectopy",
            "Left Axis Deviation (-111.7\u00b0)",
            "ST elevation >= 1.0 mm in leads aVL, V6",
            "ST depression <= -1.0 mm in leads aVF, V3"
          ]
        },
        "comparisons": [
          {
            "metric_name": "Heart Rate",
            "unit": "bpm",
            "report_value": null,
            "calculated_value": 93.6,
            "delta": null,
            "status": "REPORT_NOT_AVAILABLE",
            "note": "Not printed in report; using waveform-calculated value."
          },
          {
            "metric_name": "PR Interval",
            "unit": "ms",
            "report_value": null,
            "calculated_value": 140.0,
            "delta": null,
            "status": "REPORT_NOT_AVAILABLE",
            "note": "Not printed in report; using waveform-calculated value."
          },
          {
            "metric_name": "QRS Duration",
            "unit": "ms",
            "report_value": null,
            "calculated_value": 70.0,
            "delta": null,
            "status": "REPORT_NOT_AVAILABLE",
            "note": "Not printed in report; using waveform-calculated value."
          },
          {
            "metric_name": "QT Interval",
            "unit": "ms",
            "report_value": null,
            "calculated_value": 269.0,
            "delta": null,
            "status": "REPORT_NOT_AVAILABLE",
            "note": "Not printed in report; using waveform-calculated value."
          },
          {
            "metric_name": "QTc (Bazett)",
            "unit": "ms",
            "report_value": null,
            "calculated_value": 336.0,
            "delta": null,
            "status": "REPORT_NOT_AVAILABLE",
            "note": "Not printed in report; using waveform-calculated value."
          },
          {
            "metric_name": "QRS Axis",
            "unit": "deg",
            "report_value": null,
            "calculated_value": -111.7,
            "delta": null,
            "status": "REPORT_NOT_AVAILABLE",
            "note": "Not printed in report; using waveform-calculated value."
          }
        ],
        "final_verdict": "ABNORMAL_OR_BORDERLINE_CALCULATED (IRREGULAR_RHYTHM_SUSPECT_AF_OR_ECTOPY) \u2014 Irregular RR intervals (CV=0.463); evaluate for AFib/ectopy; Left Axis Deviation (-111.7\u00b0); ST elevation >= 1.0 mm in leads aVL, V6; ST depression <= -1.0 mm in leads aVF, V3",
        "requires_manual_review": true,
        "advisory_flags": [
          "Einthoven's Law correlation low (r=0.151); possible sequential 3-ch recording, stamp occlusion, or trace jump.",
          "No printed diagnostic text extracted from report; verdict derived solely from waveform."
        ]
      }
    ]
  }
]
```

---

## 2. Printed PDF Reality vs. Extraction — Before vs. After T-08 Fixes

### A. `12083_196_9252_202608-08-2026-10-49-02.pdf` (2-Strip Folded Scan)

| Parameter | Printed on PDF | Before T-08 | After T-08 (`panel 1`, Strip 2) | Calculated (`panel 0` / `panel 1`) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Strip Splitting** | 2 pasted strips (`I-V3+II`, `V4-V6+table`) | `1` panel (merged both) | **`2` panels** (clean split at white margin) | — | HSV paper saturation trough cleanly separates strips |
| **Heart Rate** | `70 bpm` | `null` | **`70.0 bpm`** | `77.7` / `99.7 bpm` | Fixed `bpmi70` & horizontal-only regex |
| **PR Interval** | `120 ms` | `null` | `null` (dot-leader variance on crop) | `122.0` / `200.0 ms` | Isolated row unit test passes (`P-R ims. 12O`) |
| **QRS Duration** | `86 ms` | `null` | **`86.0 ms`** | `76.0` / `66.0 ms` | Matched `Q-R-S. ms86` |
| **QT / QTc** | `366/393 ms` | `null` | **`366.0 / 393.0 ms`** | `370/421` / `268/345 ms` | Recovered via 2x crop OCR + `ims` token handling |
| **Einthoven / Quality** | — | `r=0.151`, `q=0.823` | `r=0.18` (p0) / `0.345` (p1), `q=0.833` / `0.866` | — | Next (T-09): stitch 3-ch `I-V3` (`panel 0`) + `V4-V6` (`panel 1`) |

### B. `12.pdf` (GE MAC2000, `270°` Rotated Scan)

| Metric | Printed on PDF | Before T-08 | After T-08 | Calculated & Status |
| :--- | :--- | :--- | :--- | :--- |
| **Panels / Layout** | 1 sheet (`3x4+1`, `V1` rhythm) | `1` panel (`II_RHYTHM` default) | **`1` panel (`3x4+1`, `V1_RHYTHM`)** | `quality_score = 0.864`, `einthoven_corr = 0.358` |
| **Report Extraction** | `HR 68, RR 882, PR 106, QRS 82, QT/QTc 382/406, Axes 52/93/51` | Only `Axis 93°` (table rows merged) | **9/9 numeric metrics + 3 diagnoses** | `QRS 82 vs 79 ms (MATCH)`, `Axis 93.0° vs 99.9° (MATCH)`, `HR 68.0 vs 72.9 bpm` |

### C. `11698.pdf` (Allengers, `HPF 0.6 Hz`)

| Metric | Printed on PDF | Before T-08 | After T-08 | Calculated & Status |
| :--- | :--- | :--- | :--- | :--- |
| **Panels / Split** | 1 single sheet | False 2-panel split (`UNKNOWN` p1) | **`1` panel** | False split eliminated |
| **Report Extraction** | `HR 46, PR 126, QRS 84, QT 432, QTc 408` | Missed several intervals (`126s`, `S4ms`, `40Ens`) | **5/5 metrics (`46, 126, 84, 432, 408`)** | `QRS 84 vs 77 ms (MATCH)`, `einthoven=-0.48` (needs T-09 3-col layout detector) |

---

## 3. Remaining Gaps Tracked into T-09
1. **3-Column ECG Layout Detector (`lead_locator.py`):** Support `3-col × 4-row` (`I/II/III`, `aVR/aVL/aVF`, `V1/V2/V3`, `II_RHYTHM` on `11698.pdf`) and split 3-ch folded sheets (`I–V3` + `V4–V6` on `12083`) instead of assuming 4 columns (`3x4+1`).
2. **Header Margin Split Guard (`raw reports\4818` p4):** Avoid splitting a wide blank top scan margin above a resting ECG strip into an empty `panel 0 UNKNOWN`.
