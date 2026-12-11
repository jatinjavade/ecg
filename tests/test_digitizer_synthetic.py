"""Synthetic end-to-end digitization test with pink grid + blue TPA stamp occlusion."""

from __future__ import annotations

import cv2
import neurokit2 as nk
import numpy as np

from app.analysis.resting_calculator import calculate_resting_ecg_metrics
from app.digitization.grid_calibrator import calibrate_ecg_page
from app.digitization.lead_locator import locate_lead_regions
from app.digitization.preprocessor import preprocess_ecg_image
from app.digitization.trace_extractor import digitize_lead_regions
from app.ingestion.ocr_engine import OCRLine
from app.schemas.ecg import CalibrationInfo


def _draw_synthetic_3x4_ecg(hr_bpm: int = 75, px_per_mm: int = 8) -> np.ndarray:
    """Create a realistic 25 mm/s, 10 mm/mV pink-grid 12-lead image with blue stamp."""
    # 10s = 250 mm width + margins; 160 mm height
    w = int(280 * px_per_mm)
    h = int(175 * px_per_mm)
    img = np.full((h, w, 3), 255, dtype=np.uint8)

    # Draw pink 1mm and 5mm grid
    for x in range(0, w, px_per_mm):
        is_major = (x // px_per_mm) % 5 == 0
        color = (180, 180, 245) if is_major else (225, 225, 252)
        cv2.line(img, (x, int(20 * px_per_mm)), (x, h - 10), color, 1)
    for y in range(int(20 * px_per_mm), h - 10, px_per_mm):
        is_major = ((y - int(20 * px_per_mm)) // px_per_mm) % 5 == 0
        color = (180, 180, 245) if is_major else (225, 225, 252)
        cv2.line(img, (10, y), (w - 10, y), color, 1)

    # Generate 10s synthetic beat at 500 Hz
    fs = 500
    sig_base = nk.ecg_simulate(duration=10, sampling_rate=fs, heart_rate=hr_bpm, noise=0.0)
    # Build synchronous 12-lead signals obeying Einthoven II = I + III
    lead_i = 0.65 * sig_base
    lead_iii = 0.55 * sig_base
    lead_ii = lead_i + lead_iii
    lead_avr = -0.5 * (lead_i + lead_ii)
    lead_avl = lead_i - 0.5 * lead_ii
    lead_avf = lead_ii - 0.5 * lead_i
    leads_data = {
        "I": lead_i,
        "II": lead_ii,
        "III": lead_iii,
        "aVR": lead_avr,
        "aVL": lead_avl,
        "aVF": lead_avf,
        "V1": -0.7 * sig_base,
        "V2": 0.9 * sig_base,
        "V3": 1.1 * sig_base,
        "V4": 1.2 * sig_base,
        "V5": 1.0 * sig_base,
        "V6": 0.8 * sig_base,
    }

    grid_layout = [
        ["I", "aVR", "V1", "V4"],
        ["II", "aVL", "V2", "V5"],
        ["III", "aVF", "V3", "V6"],
    ]

    x_start = int(15 * px_per_mm)
    col_w_px = int(62.5 * px_per_mm)  # 2.5 seconds at 25 mm/s
    row_ys = [int(48 * px_per_mm), int(84 * px_per_mm), int(120 * px_per_mm)]

    for r_idx, row in enumerate(grid_layout):
        y0 = row_ys[r_idx]
        for c_idx, name in enumerate(row):
            cx0 = x_start + c_idx * col_w_px
            chunk = leads_data[name][c_idx * 1250 : (c_idx + 1) * 1250]
            xs = np.linspace(cx0, cx0 + col_w_px - 1, len(chunk)).astype(np.int32)
            ys = np.round(y0 - chunk * (10.0 * px_per_mm)).astype(np.int32)
            pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, (25, 25, 25), thickness=2, lineType=cv2.LINE_AA)

    # Rhythm strip II at bottom
    y_rhy = int(154 * px_per_mm)
    xs_r = np.linspace(x_start, x_start + 4 * col_w_px - 1, len(lead_ii)).astype(np.int32)
    ys_r = np.round(y_rhy - lead_ii * (10.0 * px_per_mm)).astype(np.int32)
    pts_r = np.column_stack([xs_r, ys_r]).reshape(-1, 1, 2)
    cv2.polylines(img, [pts_r], False, (25, 25, 25), thickness=2, lineType=cv2.LINE_AA)

    # Overlay a blue circular TPA stamp right over Lead II
    cv2.circle(img, (x_start + col_w_px // 2, row_ys[1]), int(14 * px_per_mm), (190, 60, 40), 3)
    cv2.putText(
        img,
        "TPA STAMP",
        (x_start + col_w_px // 3, row_ys[1] + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (190, 60, 40),
        2,
    )
    return img


def test_synthetic_ecg_digitization_and_einthoven():
    img = _draw_synthetic_3x4_ecg(hr_bpm=75, px_per_mm=8)
    pre = preprocess_ecg_image(img)
    calib = CalibrationInfo(paper_speed_mm_s=25.0, limb_gain_mm_mv=10.0, chest_gain_mm_mv=10.0)
    calib = calibrate_ecg_page(calib, pre.trace_mask, pre.grid_channel)

    assert calib.px_per_mm_x is not None
    assert 6.5 <= calib.px_per_mm_x <= 9.5  # Ground truth = 8.0 px/mm

    # Provide synthetic OCR label anchors at grid corners
    px = 8
    x_start = 15 * px
    cw = int(62.5 * px)
    row_ys = [48 * px, 84 * px, 120 * px, 154 * px]
    ocr_anchors = [
        OCRLine("I", 0.99, (x_start, row_ys[0] - 20, x_start + 15, row_ys[0])),
        OCRLine("II", 0.99, (x_start, row_ys[1] - 20, x_start + 15, row_ys[1])),
        OCRLine("III", 0.99, (x_start, row_ys[2] - 20, x_start + 15, row_ys[2])),
        OCRLine("aVR", 0.99, (x_start + cw, row_ys[0] - 20, x_start + cw + 30, row_ys[0])),
        OCRLine("V1", 0.99, (x_start + 2 * cw, row_ys[0] - 20, x_start + 2 * cw + 25, row_ys[0])),
        OCRLine("V4", 0.99, (x_start + 3 * cw, row_ys[0] - 20, x_start + 3 * cw + 25, row_ys[0])),
        OCRLine("II", 0.99, (x_start, row_ys[3] - 20, x_start + 15, row_ys[3])),
    ]

    regions, layout = locate_lead_regions(pre.trace_mask, ocr_anchors)
    assert layout == "3x4+1"
    dig = digitize_lead_regions(pre.trace_mask, pre.stamp_mask, regions, calib, ocr_anchors)

    assert dig.einthoven_corr is not None
    assert dig.einthoven_corr >= 0.85  # Survives blue stamp over Lead II!

    calc = calculate_resting_ecg_metrics(dig, calib)
    assert calc.heart_rate_bpm is not None
    assert 70.0 <= calc.heart_rate_bpm <= 80.0


def test_digitizer_rejects_blank_and_table_regions_and_detects_4x3():
    from app.digitization.lead_locator import LeadRegion

    # 1. Reject sparse blank box (edge ticks only) and dense text-table box
    mask = np.zeros((300, 600), dtype=np.uint8)
    mask[10:40, 20:25] = 255  # tiny margin tick -> valid_frac < 0.35
    mask[120:260, 20:500] = 255  # text block that gets masked by OCR lines

    table_ocr = [
        OCRLine("Vent Rate 46 bpm", 0.95, (25, 130, 220, 150)),
        OCRLine("PR Interval 126 ms", 0.95, (25, 160, 220, 180)),
        OCRLine("QRS Duration 84 ms", 0.95, (25, 190, 220, 210)),
        OCRLine("QT/QTc 432/408 ms", 0.95, (25, 220, 220, 240)),
    ]
    regions = [
        LeadRegion("I", (10, 5, 580, 90), is_rhythm_strip=False),
        LeadRegion("II_RHYTHM", (10, 110, 580, 280), is_rhythm_strip=True),
    ]
    calib = CalibrationInfo(paper_speed_mm_s=25.0, px_per_mm_x=10.0, px_per_mm_y=10.0)
    dig = digitize_lead_regions(mask, np.zeros_like(mask), regions, calib, table_ocr)
    assert "I" not in dig.signals_mv
    assert "II_RHYTHM" not in dig.signals_mv

    # 2. Detect 4x3+1 layout on 5 uniform waveform bands (11698-style 3 columns x 4 rows + rhythm)
    img5 = np.zeros((1000, 1400), dtype=np.uint8)
    for ry in (200, 320, 440, 560, 680):
        pts = np.array([[x, ry + int(18 * np.sin(x * 0.1))] for x in range(150, 1200, 3)], np.int32)
        cv2.polylines(img5, [pts], False, 255, 2)
    regs5, layout5 = locate_lead_regions(img5, [])
    assert layout5 == "4x3+1"
    names5 = [r.lead_name for r in regs5]
    assert names5 == ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6", "unknown rhythm channel"]
    assert regs5[-1].is_rhythm_strip and regs5[-1].candidate_lead == "II"
    assert all(r.inferred and r.confidence < 0.6 for r in regs5)


def test_adaptive_label_layouts_neighbor_inference_and_other():
    from app.analysis.diff_engine import reconcile_resting_ecg
    from app.digitization.lead_locator import format_detected_layout
    from app.schemas.ecg import (
        CalculatedECGMetrics,
        DetectedLeadLabel,
        LeadQualityMetrics,
        ReportExtractedMetrics,
    )

    # 1. Adaptive 6x2 layout discovered solely from OCR label positions (with missing cell V4 inferred)
    img_6x2 = np.zeros((1300, 1200), dtype=np.uint8)
    ys6 = [200, 360, 520, 680, 840, 1000]
    xs6 = [120, 650]
    for ry in ys6:
        for cx in xs6:
            pts = np.array([[x, ry + int(22 * np.sin(x * 0.12))] for x in range(cx, cx + 440, 3)], np.int32)
            cv2.polylines(img_6x2, [pts], False, 255, 2)
    ocr_6x2 = [
        OCRLine("I", 0.96, (125, ys6[0] - 25, 145, ys6[0] - 5)),
        OCRLine("II", 0.96, (125, ys6[1] - 25, 145, ys6[1] - 5)),
        OCRLine("III", 0.96, (125, ys6[2] - 25, 155, ys6[2] - 5)),
        OCRLine("aVR", 0.96, (125, ys6[3] - 25, 165, ys6[3] - 5)),
        OCRLine("aVL", 0.96, (125, ys6[4] - 25, 165, ys6[4] - 5)),
        OCRLine("aVF", 0.96, (125, ys6[5] - 25, 165, ys6[5] - 5)),
        OCRLine("V1", 0.95, (655, ys6[0] - 25, 685, ys6[0] - 5)),
        OCRLine("V2", 0.95, (655, ys6[1] - 25, 685, ys6[1] - 5)),
        OCRLine("V3", 0.95, (655, ys6[2] - 25, 685, ys6[2] - 5)),
        # V4 intentionally omitted to verify neighbor inference + lower confidence
        OCRLine("V5", 0.95, (655, ys6[4] - 25, 685, ys6[4] - 5)),
        OCRLine("V6", 0.95, (655, ys6[5] - 25, 685, ys6[5] - 5)),
    ]
    det_labels: list[DetectedLeadLabel] = []
    regs6, lay6 = locate_lead_regions(img_6x2, ocr_6x2, detected_labels_out=det_labels)
    assert format_detected_layout(lay6) == "6x2"
    assert len(det_labels) == 11
    v4_reg = next(r for r in regs6 if r.lead_name == "V4")
    v1_reg = next(r for r in regs6 if r.lead_name == "V1")
    assert v4_reg.inferred is True
    assert v1_reg.inferred is False
    assert v4_reg.confidence < v1_reg.confidence

    # 2. Custom non-standard 2x3 "other" arrangement keeps exact OCR labels without hardcoded template
    img_other = np.zeros((900, 1200), dtype=np.uint8)
    for ry in (220, 460, 700):
        for cx in (120, 650):
            pts = np.array([[x, ry + int(20 * np.sin(x * 0.1))] for x in range(cx, cx + 420, 3)], np.int32)
            cv2.polylines(img_other, [pts], False, 255, 2)
    ocr_other = [
        OCRLine("V1", 0.94, (130, 195, 165, 215)),
        OCRLine("I", 0.94, (660, 195, 680, 215)),
        OCRLine("V2", 0.94, (130, 435, 165, 455)),
        OCRLine("II", 0.94, (660, 435, 685, 455)),
        OCRLine("V3", 0.94, (130, 675, 165, 695)),
        # (2, 1) intentionally omitted -> inferred from Col 1 stride (+1 after II -> III)
    ]
    regs_other, lay_other = locate_lead_regions(img_other, ocr_other)
    assert format_detected_layout(lay_other) == "other"
    names_other = {r.lead_name: r for r in regs_other}
    assert set(names_other.keys()) == {"V1", "I", "V2", "II", "V3", "III"}
    assert names_other["III"].inferred is True
    assert names_other["V1"].inferred is False

    # 3. fewer than 12 leads OR HR mismatch must set needs_review=True
    rep_ok = ReportExtractedMetrics(heart_rate_bpm=72.0)
    calc_few = CalculatedECGMetrics(
        heart_rate_bpm=72.0,
        digitization_quality_score=0.92,
        lead_qualities=[
            LeadQualityMetrics(lead_name=n, valid_fraction=0.95, snr_estimate=10.0, confidence=0.9)
            for n in ["I", "II", "III", "aVR", "aVL", "aVF"]
        ],
    )
    _, _, flags_few, nr_few = reconcile_resting_ecg(rep_ok, calc_few)
    assert nr_few is True
    assert any("Fewer than 12" in f for f in flags_few)

    calc_12_hr_bad = CalculatedECGMetrics(
        heart_rate_bpm=95.0,
        digitization_quality_score=0.92,
        lead_qualities=[
            LeadQualityMetrics(lead_name=n, valid_fraction=0.95, snr_estimate=10.0, confidence=0.9)
            for n in ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        ],
    )
    _, _, flags_hr, nr_hr = reconcile_resting_ecg(rep_ok, calc_12_hr_bad)
    assert nr_hr is True
    assert any("Heart Rate" in f for f in flags_hr)


def test_grid_free_preserves_faint_trace_with_shadow_gradient():
    """At least 95% of true faint-ink ECG trace pixels must survive across heavy shadow gradients."""
    px_per_mm = 8
    w = 240 * px_per_mm
    h = 140 * px_per_mm
    paper = np.full((h, w, 3), 255.0, dtype=np.float32)

    # Pink 1 mm & 5 mm grid + periodic dark grey dotted 5 mm thermal lines
    for x in range(px_per_mm * 5, w - 10, px_per_mm):
        is_major = (x // px_per_mm) % 5 == 0
        col = np.array([185.0, 185.0, 244.0]) if is_major else np.array([225.0, 225.0, 250.0])
        cv2.line(paper, (x, 60), (x, h - 40), col.tolist(), 1)
        if is_major:
            for y in range(60, h - 40, 8):
                paper[y : y + 2, x] = np.array([165.0, 165.0, 165.0])
    for y in range(60, h - 40, px_per_mm):
        is_major = ((y - 60) // px_per_mm) % 5 == 0
        col = np.array([185.0, 185.0, 244.0]) if is_major else np.array([225.0, 225.0, 250.0])
        cv2.line(paper, (20, y), (w - 20, y), col.tolist(), 1)
        if is_major:
            for x in range(40, w - 20, 8):
                paper[y, x : x + 2] = np.array([165.0, 165.0, 165.0])

    # Render synthetic 3 rows + rhythm ground-truth waveform mask
    gt_mask = np.zeros((h, w), dtype=np.uint8)
    fs = 500
    sig = nk.ecg_simulate(duration=10, sampling_rate=fs, heart_rate=72, noise=0.0, random_state=42)
    row_ys = [int(28 * px_per_mm), int(58 * px_per_mm), int(88 * px_per_mm), int(118 * px_per_mm)]
    for ry in row_ys:
        xs = np.linspace(120, w - 120, len(sig)).astype(np.int32)
        ys = np.round(ry - sig * (10.0 * px_per_mm)).astype(np.int32)
        pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
        cv2.polylines(gt_mask, [pts], False, 255, thickness=2, lineType=cv2.LINE_8)

    # Apply faint ink (only ~28% darkening against local paper) + diagonal right-side shadow (1.0 -> 0.38)
    paper[gt_mask > 0] *= 0.68
    gx = np.linspace(1.0, 0.38, w, dtype=np.float32)[None, :, None]
    gy = np.linspace(0.98, 0.80, h, dtype=np.float32)[:, None, None]
    shadowed_bgr = np.clip(paper * gx * gy, 0.0, 255.0).astype(np.uint8)

    pre = preprocess_ecg_image(shadowed_bgr)
    assert set(pre.stage_masks.keys()) >= {
        "illumination",
        "threshold",
        "grid_removal",
        "stamp_text_mask",
        "component_filter",
    }
    assert pre.ocr_label_image is not None and pre.ocr_label_image.ndim == 3

    # At least 95% of true trace pixels must survive in grid-free image
    retention = float((pre.trace_mask[gt_mask > 0] > 0).mean())
    assert retention >= 0.95, f"Trace retention under shadow+faint ink too low: {retention:.3f}"

    # Non-trace grid area must stay mostly clean (< 5% surviving grid artifacts)
    bg_region = np.zeros((h, w), dtype=bool)
    bg_region[70 : h - 50, 40 : w - 40] = True
    near_trace = cv2.dilate(gt_mask, np.ones((7, 7), np.uint8)) > 0
    empty_grid = bg_region & (~near_trace)
    bg_noise_frac = float((pre.trace_mask[empty_grid] > 0).mean())
    assert bg_noise_frac < 0.05, f"Excessive grid clutter left in grid-free mask: {bg_noise_frac:.4f}"


def test_panel_merger_median_beats_and_unknown_rhythm_channel():
    from app.analysis.panel_merger import PanelMergeInput, merge_resting_ecg_panels
    from app.digitization.lead_locator import LeadRegion
    from app.schemas.ecg import CalibrationInfo, ReportExtractedMetrics

    # Panel 0: leads I..V3 + unlabeled rhythm strip ("unknown rhythm channel")
    # Panel 1: leads V4..V6 + 4x3 median beats block -> merged should have 12/12 standard leads + median_beats separated
    h, w = 800, 1200
    mask0 = np.zeros((h, w), dtype=np.uint8)
    mask1 = np.zeros((h, w), dtype=np.uint8)
    for m in (mask0, mask1):
        for y in (160, 320, 480, 640):
            pts = []
            for x in range(40, w - 40, 2):
                dy = 0
                phase = (x - 40) % 140
                if 20 <= phase <= 26:
                    dy = -int(round(32 * (1.0 - abs(phase - 23) / 3.5)))
                elif 27 <= phase <= 31:
                    dy = int(round(10 * (1.0 - abs(phase - 29) / 2.5)))
                pts.append((x, y + dy))
            cv2.polylines(m, [np.array(pts, dtype=np.int32)], False, 255, 2)

    calib = CalibrationInfo(paper_speed_mm_s=25.0, limb_gain_mm_mv=10.0, chest_gain_mm_mv=10.0, px_per_mm_x=8.0, px_per_mm_y=8.0)

    regs0 = []
    for c_idx, col_leads in enumerate([("I", "II", "III"), ("aVR", "aVL", "aVF"), ("V1", "V2", "V3")]):
        for r_idx, lname in enumerate(col_leads):
            regs0.append(
                LeadRegion(
                    lead_name=lname,
                    bbox=(40 + c_idx * 370, 100 + r_idx * 160, 390 + c_idx * 370, 240 + r_idx * 160),
                    source="ocr",
                    confidence=0.92,
                )
            )
    regs0.append(
        LeadRegion(
            lead_name="unknown rhythm channel",
            bbox=(40, 580, w - 40, 720),
            is_rhythm_strip=True,
            candidate_lead="II",
            source="inferred",
            confidence=0.52,
            inferred=True,
        )
    )

    regs1 = [
        LeadRegion("V4", (40, 100, 560, 240), is_chest_lead=True, source="ocr", confidence=0.95),
        LeadRegion("V5", (40, 260, 560, 400), is_chest_lead=True, source="ocr", confidence=0.94),
        LeadRegion("V6", (40, 420, 560, 560), is_chest_lead=True, source="ocr", confidence=0.93),
        LeadRegion("I", (600, 100, 780, 220), is_median_beat=True, source="layout_fitted", confidence=0.74, inferred=True),
        LeadRegion("II", (780, 100, 960, 220), is_median_beat=True, source="layout_fitted", confidence=0.74, inferred=True),
        LeadRegion("aVR", (600, 260, 780, 380), is_median_beat=True, source="ocr", confidence=0.90),
    ]

    dig0 = digitize_lead_regions(mask0, np.zeros_like(mask0), regs0, calib, [])
    dig1 = digitize_lead_regions(mask1, np.zeros_like(mask1), regs1, calib, [])

    assert len(dig1.median_lead_qualities) == 3
    assert set(dig1.signals_mv.keys()) == {"V4", "V5", "V6"}

    merged = merge_resting_ecg_panels(
        [
            PanelMergeInput(1, 0, "3x3+1", "sequential", calib, ReportExtractedMetrics(), dig0),
            PanelMergeInput(1, 1, "multi:2-block", "2-block", calib, ReportExtractedMetrics(heart_rate_bpm=72.0), dig1),
        ]
    )
    assert merged is not None
    assert merged.standard_leads_count == 12
    assert len(merged.median_beats) == 3
    assert len(merged.unknown_rhythm_channels) == 1
    assert merged.unknown_rhythm_channels[0]["candidate_lead"] == "II"
    assert merged.merged_extracted.heart_rate_bpm == 72.0


def test_step7_validation_time_groups_ocr_error_and_failure_policy():
    from app.analysis.diff_engine import reconcile_resting_ecg
    from app.digitization.lead_locator import LeadRegion
    from app.digitization.trace_extractor import compute_time_groups
    from app.extraction.resting_report_parser import parse_resting_report_metrics
    from app.ingestion.ocr_engine import OCRLine
    from app.schemas.ecg import CalibrationInfo, CalculatedECGMetrics, LeadQualityMetrics

    # 1. Time-groups: 4x3+1 row-sequential (I, II, III in different columns -> einthoven_applicable=False)
    regs_4x3 = []
    for c_idx, col in enumerate([("I", "aVR", "V1", "V4"), ("II", "aVL", "V2", "V5"), ("III", "aVF", "V3", "V6")]):
        for r_idx, lname in enumerate(col):
            regs_4x3.append(LeadRegion(lname, (50 + c_idx * 300, 50 + r_idx * 100, 320 + c_idx * 300, 140 + r_idx * 100)))
    tg_4x3, ein_4x3 = compute_time_groups(regs_4x3, "4x3+1")
    assert len(tg_4x3) == 3
    assert ein_4x3 is False

    # 2. Failure policy on low-coverage / vertical wall lead (> 15 mm or < 85% coverage)
    h, w = 400, 600
    broken_mask = np.zeros((h, w), dtype=np.uint8)
    # Continuous waveform only on left half, un-traced dense ink block in right half below -> cov < 85%
    cv2.line(broken_mask, (40, 200), (260, 200), 255, 2)
    cv2.line(broken_mask, (100, 160), (104, 200), 255, 2)
    cv2.line(broken_mask, (180, 160), (184, 200), 255, 2)
    cv2.rectangle(broken_mask, (340, 220), (500, 250), 255, -1)
    calib = CalibrationInfo(paper_speed_mm_s=25.0, limb_gain_mm_mv=10.0, chest_gain_mm_mv=10.0, px_per_mm_x=8.0, px_per_mm_y=8.0)
    dig_bad = digitize_lead_regions(broken_mask, np.zeros_like(broken_mask), [LeadRegion("I", (20, 120, 540, 300), source="ocr")], calib, [])
    assert len(dig_bad.lead_qualities) == 1
    assert dig_bad.lead_qualities[0].status == "failed"
    assert dig_bad.lead_qualities[0].review_reasons

    # 3. Printed OCR digit confidence + "possible OCR error" when printed & calculated disagree (PR 126 printed read as 176)
    rep = parse_resting_report_metrics(
        [
            OCRLine("PR Interval : 176 ms", 0.71, (20, 20, 240, 45)),
            OCRLine("Heart Rate : 60 bpm", 0.96, (20, 50, 220, 75)),
        ]
    )
    assert rep.pr_ms == 176.0
    assert rep.metric_ocr_confidence.get("pr_ms") == 0.71
    calc = CalculatedECGMetrics(
        heart_rate_bpm=60.0,
        pr_ms=126.0,
        digitization_quality_score=0.92,
        lead_qualities=[LeadQualityMetrics(lead_name="I", valid_fraction=0.95, snr_estimate=20.0, status="ok")],
    )
    comps, _, flags, needs_rev = reconcile_resting_ecg(rep, calc)
    pr_comp = next(c for c in comps if c.metric_name == "PR Interval")
    assert pr_comp.possible_ocr_error is True
    assert pr_comp.report_ocr_confidence == 0.71
    assert any("possible OCR error" in f and "176" in f and "126" in f for f in flags)
    assert needs_rev is True
