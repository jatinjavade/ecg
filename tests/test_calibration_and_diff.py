"""Tests for calibration parsing, lead label disambiguation, and diff engine."""

from __future__ import annotations

from app.analysis.diff_engine import reconcile_resting_ecg
from app.digitization.lead_locator import normalize_lead_token
from app.extraction.calibration_parser import parse_calibration_text
from app.extraction.resting_report_parser import parse_resting_report_metrics
from app.ingestion.ocr_engine import OCRLine
from app.schemas.ecg import CalculatedECGMetrics, ComparisonStatus, ReportExtractedMetrics


def test_parse_allengers_calibration_cm_per_mv():
    txt = "Heart Rate : 46 bpm / HF 0.6 Hz - LF 35 Hz / Notch 50 Hz / Sn 1.00 Cm/mV / Sw 25 mm/s"
    cal = parse_calibration_text(txt)
    assert cal.paper_speed_mm_s == 25.0
    assert cal.limb_gain_mm_mv == 10.0
    assert cal.chest_gain_mm_mv == 10.0
    assert cal.high_pass_hz == 0.6
    assert cal.st_filter_warning is not None


def test_parse_split_gain_and_zoom():
    txt = "Speed: 50 mm/sec Limb: 10 mm/mV Chest: 5.0 mm/mV 2X"
    cal = parse_calibration_text(txt)
    assert cal.paper_speed_mm_s == 50.0
    assert cal.limb_gain_mm_mv == 10.0
    assert cal.chest_gain_mm_mv == 5.0
    assert cal.zoom_factor == 2.0


def test_lead_token_disambiguation():
    assert normalize_lead_token("I") == "I"
    assert normalize_lead_token("II") == "II"
    assert normalize_lead_token("III") == "III"
    assert normalize_lead_token("1") is None
    assert normalize_lead_token("|") is None
    assert normalize_lead_token("||") is None
    assert normalize_lead_token("avr") == "aVR"
    assert normalize_lead_token("*AVL") == "aVL"
    assert normalize_lead_token("aVi") == "aVL"
    assert normalize_lead_token("*V1") == "V1"
    assert normalize_lead_token("Normal Sinus Rhythm") is None


def test_resting_report_parser_mac2000_format():
    lines = [
        OCRLine("68 bpm", 0.98, (10, 10, 60, 30)),
        OCRLine("QRS : 82 ms", 0.95, (10, 40, 120, 60)),
        OCRLine("QT / QTcBaz : 382 / 406 ms", 0.95, (10, 70, 220, 90)),
        OCRLine("PR : 106 ms", 0.95, (10, 100, 120, 120)),
        OCRLine("P / QRS / T : 52 / 93 / 51 degrees", 0.92, (10, 130, 260, 150)),
        OCRLine("Sinus rhythm with short PR", 0.95, (10, 160, 260, 180)),
    ]
    rep = parse_resting_report_metrics(lines)
    assert rep.heart_rate_bpm == 68.0
    assert rep.pr_ms == 106.0
    assert rep.qrs_ms == 82.0
    assert rep.qt_ms == 382.0
    assert rep.qtc_ms == 406.0
    assert rep.qrs_axis_deg == 93.0
    assert any("SHORT PR" in s for s in rep.printed_statements)


def test_resting_report_parser_tight_rows_no_space_units():
    lines = [
        OCRLine("68bpm", 0.98, (800, 20, 900, 45)),
        OCRLine("QRS", 0.97, (160, 120, 195, 138)),
        OCRLine("82ms", 0.98, (270, 119, 305, 138)),
        OCRLine("SinusrhythmwithshortPR", 0.99, (347, 113, 486, 129)),
        OCRLine("QT/QTcBaz", 0.99, (121, 135, 191, 154)),
        OCRLine("382/406ms", 0.99, (236, 134, 306, 154)),
        OCRLine("PR", 0.99, (173, 153, 191, 171)),
        OCRLine("106ms", 0.99, (265, 152, 306, 171)),
        OCRLine("BorderlineECG", 0.99, (347, 148, 430, 165)),
        OCRLine("P/QRS/T", 0.98, (130, 202, 192, 221)),
        OCRLine("52/93/51degrees", 0.98, (226, 202, 332, 222)),
    ]
    rep = parse_resting_report_metrics(lines)
    assert rep.heart_rate_bpm == 68.0
    assert rep.qrs_ms == 82.0
    assert rep.qt_ms == 382.0
    assert rep.qtc_ms == 406.0
    assert rep.pr_ms == 106.0
    assert rep.qrs_axis_deg == 93.0
    assert any("BORDERLINE ECG" in s for s in rep.printed_statements)


def test_resting_report_parser_split_columns_and_dot_leaders():
    lines = [
        OCRLine("HR.", 0.9, (500, 100, 540, 118)),
        OCRLine("bpmi70", 0.9, (680, 100, 750, 118)),
        OCRLine("P-R", 0.9, (500, 130, 540, 148)),
        OCRLine("ims. 12O", 0.9, (680, 130, 750, 148)),
        OCRLine("Q-R-S", 0.9, (500, 160, 560, 178)),
        OCRLine("ms 86", 0.9, (680, 160, 740, 178)),
        OCRLine("QT/QTci", 0.9, (500, 190, 570, 208)),
        OCRLine("QT/QTC", 0.87, (500, 191, 570, 208)),
        OCRLine("ims", 0.95, (680, 190, 700, 208)),
        OCRLine("365/393", 0.91, (702, 190, 780, 208)),
        OCRLine("PIQRS/TAXES.", 0.9, (500, 220, 610, 238)),
        OCRLine("52/37/52", 0.9, (680, 220, 780, 238)),
    ]
    rep = parse_resting_report_metrics(lines)
    assert rep.heart_rate_bpm == 70.0
    assert rep.pr_ms == 120.0
    assert rep.qrs_ms == 86.0
    assert rep.qt_ms == 365.0
    assert rep.qtc_ms == 393.0
    assert rep.p_axis_deg == 52.0
    assert rep.qrs_axis_deg == 37.0
    assert rep.t_axis_deg == 52.0

    # Ensure unvalued label on one row never steals number from next row across newline
    isolated = [
        OCRLine("HR", 0.95, (100, 50, 130, 68)),
        OCRLine("P-R", 0.95, (100, 120, 140, 138)),
        OCRLine("ms 120", 0.95, (240, 120, 310, 138)),
    ]
    rep2 = parse_resting_report_metrics(isolated)
    assert rep2.heart_rate_bpm is None
    assert rep2.pr_ms == 120.0


def test_diff_engine_detects_discrepancy_and_missing():
    rep = ReportExtractedMetrics(heart_rate_bpm=72.0, qrs_ms=90.0)
    calc = CalculatedECGMetrics(
        heart_rate_bpm=72.0,
        pr_ms=160.0,
        qrs_ms=136.0,
        rhythm_classification="NORMAL_RATE_REGULAR",
        findings=["Wide QRS (136.0 ms) — evaluate RBBB/LBBB/IVCD"],
        digitization_quality_score=0.9,
    )
    comps, verdict, flags, needs_review = reconcile_resting_ecg(rep, calc)
    qrs_comp = next(c for c in comps if c.metric_name == "QRS Duration")
    pr_comp = next(c for c in comps if c.metric_name == "PR Interval")
    assert qrs_comp.status == ComparisonStatus.DISCREPANCY
    assert pr_comp.status == ComparisonStatus.REPORT_NOT_AVAILABLE
    assert needs_review is True
    assert "ABNORMAL_OR_BORDERLINE_CALCULATED" in verdict
    assert any("QRS Duration" in f for f in flags)


def test_median_beat_delineation_accuracy():
    import numpy as np
    from app.analysis.resting_calculator import _build_median_beat, _delineate_median_beat

    fs = 500
    t = np.arange(0, 3.0, 1.0 / fs)
    sig = np.zeros_like(t)
    r_peaks = []
    # Construct 3 clean synthetic beats at 0.6s, 1.4s, 2.2s with known P-on=-140ms, QRS=80ms (-40..+40ms), T-end=+340ms -> PR=100ms, QRS=80ms, QT=380ms
    for center_s in (0.6, 1.4, 2.2):
        r_peaks.append(int(round(center_s * fs)))
        dt = t - center_s
        # P wave: center -0.105s, width +-0.035s (-0.140..-0.070)
        sig += 0.14 * np.exp(-0.5 * ((dt + 0.105) / 0.015) ** 2)
        # QRS complex: R peak +-0.04s (-0.040..+0.040)
        sig += 1.10 * np.exp(-0.5 * (dt / 0.012) ** 2)
        sig -= 0.25 * np.exp(-0.5 * ((dt - 0.025) / 0.009) ** 2)
        # T wave: center +0.23s, width (~0.045 sigma -> tangent end ~0.32-0.36s)
        sig += 0.30 * np.exp(-0.5 * ((dt - 0.23) / 0.042) ** 2)

    mb = _build_median_beat(sig, np.asarray(r_peaks, dtype=int), fs_hz=fs)
    assert mb is not None
    pr_ms, qrs_ms, qt_ms = _delineate_median_beat(mb[0], mb[1], fs_hz=fs)
    assert pr_ms is not None and 80.0 <= pr_ms <= 130.0
    assert qrs_ms is not None and 65.0 <= qrs_ms <= 105.0
    assert qt_ms is not None and 330.0 <= qt_ms <= 410.0
