"""Detects and splits multi-panel folded ECG strips scanned onto a single PDF page.

Requires BOTH resulting panels to contain >= 3 wide horizontal waveform bands so
single-page ECGs with rhythm strips (e.g. 11698.pdf) or CTMT pages never split,
while folded 2-strip ECGs (e.g. Adobe Scan, 12083) split even if faint background
text peeks through the center gap.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.signal import find_peaks


def count_wide_waveform_bands(dark_mask: np.ndarray) -> int:
    """Count distinct horizontal waveform bands spanning >= 2 of 3 horizontal thirds."""
    if dark_mask.size == 0 or dark_mask.shape[0] < 60 or dark_mask.shape[1] < 120:
        return 0
    h, w = dark_mask.shape
    sub = dark_mask[int(h * 0.04) : int(h * 0.96), int(w * 0.06) : int(w * 0.94)]
    if sub.size == 0:
        return 0

    sh, sw = sub.shape
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, sw // 22), 1))
    sub_wave = cv2.subtract(sub, cv2.morphologyEx(sub, cv2.MORPH_OPEN, horiz_k))

    t1, t2 = sw // 3, (2 * sw) // 3
    row_density = (sub_wave > 0).mean(axis=1)
    k = max(5, sh // 90)
    smooth = np.convolve(row_density, np.ones(k) / k, mode="same")
    peaks, _ = find_peaks(
        smooth,
        height=max(0.012, float(smooth.max()) * 0.22),
        distance=max(22, sh // 11),
    )

    wide_count = 0
    half_band = max(8, sh // 28)
    min_active_cols = max(4, sw // 120)
    for p in peaks:
        y1, y2 = max(0, int(p) - half_band), min(sh, int(p) + half_band)
        band = sub_wave[y1:y2, :]
        # Verify waveform ink exists across >= 2 thirds AND has real vertical deflection (>= 3px)
        thirds_active = 0
        for seg in (band[:, :t1], band[:, t1:t2], band[:, t2:]):
            if (seg > 0).mean() > 0.008 and int(((seg > 0).sum(axis=0) >= 3).sum()) >= min_active_cols:
                thirds_active += 1
        if thirds_active >= 2:
            wide_count += 1
    return wide_count


def _suppress_text_and_rules(mask: np.ndarray, ocr_lines: list | None = None) -> np.ndarray:
    """Erase straight table borders and detected printed OCR text boxes before counting waveform bands."""
    h, w = mask.shape[:2]
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(45, w // 22), 1))
    vert_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(45, h // 22)))
    out = cv2.subtract(mask, cv2.morphologyEx(mask, cv2.MORPH_OPEN, horiz_k))
    out = cv2.subtract(out, cv2.morphologyEx(out, cv2.MORPH_OPEN, vert_k))
    if ocr_lines:
        for ln in ocr_lines:
            x1, y1, x2, y2 = ln.bbox
            if (y2 - y1) > h * 0.10:
                continue
            if len(ln.text.strip()) >= 2:
                out[max(0, y1 - 3) : min(h, y2 + 3), max(0, x1 - 3) : min(w, x2 + 3)] = 0
    return out


def count_panel_waveform_bands(image_bgr: np.ndarray, ocr_lines: list | None = None) -> int:
    """Convenience helper to count wide horizontal ECG waveform rows inside a BGR panel."""
    b_c, g_c, r_c = cv2.split(image_bgr)
    max_rgb = np.maximum(np.maximum(r_c.astype(np.float32), g_c.astype(np.float32)), b_c.astype(np.float32))
    bg_est = cv2.morphologyEx(max_rgb, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    wave_dark = ((((bg_est - max_rgb) >= 24.0) & (max_rgb < 210.0)).astype(np.uint8)) * 255
    wave_dark = _suppress_text_and_rules(wave_dark, ocr_lines=ocr_lines)
    return count_wide_waveform_bands(wave_dark)


def _find_clean_split(
    profile: np.ndarray,
    total_len: int,
    max_trough: float = 0.025,
    min_peak: float = 0.045,
) -> int | None:
    """Find a wide low-density separator trough near the middle with substantial content on both sides."""
    start, end = int(total_len * 0.30), int(total_len * 0.70)
    kernel = max(7, total_len // 180)
    smooth = np.convolve(profile, np.ones(kernel) / kernel, mode="same")
    mid_slice = smooth[start:end]
    if mid_slice.size == 0:
        return None

    min_rel = int(np.argmin(mid_slice))
    min_val = float(mid_slice[min_rel])
    split_idx = start + min_rel
    gap_len = int((mid_slice < max_trough).sum())

    left_half = smooth[:split_idx]
    right_half = smooth[split_idx:]
    if left_half.size < 20 or right_half.size < 20:
        return None

    left_peak = float(np.percentile(left_half, 92))
    right_peak = float(np.percentile(right_half, 92))
    if (
        min_val < max_trough
        and gap_len >= max(20, int(total_len * 0.018))
        and left_peak >= min_peak
        and right_peak >= min_peak
    ):
        return split_idx
    return None


def split_folded_strips(image_bgr: np.ndarray) -> list[np.ndarray]:
    """Return 1 image if single strip/page, or [panel_1, panel_2] if two folded strips are detected."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # Dark trace ink (excludes faint background grids & stamps)
    dark_mask = ((gray < 165) & (hsv[:, :, 1] < 75)).astype(np.uint8)
    content = ((gray < 232) | (hsv[:, :, 1] > 24)).astype(np.float32)

    pad_y, pad_x = int(h * 0.04), int(w * 0.04)
    inner_dark = dark_mask[pad_y : h - pad_y, pad_x : w - pad_x]
    inner_cont = content[pad_y : h - pad_y, pad_x : w - pad_x]
    if inner_dark.size == 0:
        return [image_bgr]

    # 1. Check thermal-paper gap (high-saturation colored paper separated by white table margin)
    hsv_page = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    inner_sat = (hsv_page[pad_y : h - pad_y, pad_x : w - pad_x, 1] > 18).astype(np.float32)
    sat_row_split = _find_clean_split(
        inner_sat.mean(axis=1), inner_sat.shape[0], max_trough=0.12, min_peak=0.22
    )

    b_c, g_c, r_c = cv2.split(image_bgr)
    max_rgb = np.maximum(np.maximum(r_c.astype(np.float32), g_c.astype(np.float32)), b_c.astype(np.float32))
    bg_est = cv2.morphologyEx(max_rgb, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    wave_dark = ((((bg_est - max_rgb) >= 24.0) & (max_rgb < 210.0)).astype(np.uint8)) * 255

    # Only check grid/content-preserving gaps for non-colored splits so continuous grid sheets
    # (12.pdf, 11698.pdf) are never sliced across inter-row space or simultaneous TP segments.
    row_split = _find_clean_split(inner_cont.mean(axis=1), inner_cont.shape[0], max_trough=0.014)
    col_split = _find_clean_split(inner_cont.mean(axis=0), inner_cont.shape[1], max_trough=0.014)

    if sat_row_split is None and row_split is None and col_split is None:
        return [image_bgr]

    # Lazily run OCR once when a split candidate exists so headers, CTMT tables & LIC forms never fake waveform bands
    from app.ingestion.ocr_engine import run_ocr_lines

    ocr_lines = run_ocr_lines(image_bgr, max_dim=1400)
    joined_low = " ".join(ln.text.lower() for ln in ocr_lines)
    non_folded_markers = (
        "treadmill",
        "bruce",
        "linked median",
        "postj",
        "post j",
        "supine",
        "standing",
        "exercise stage",
        "recovery",
        "lic of india",
        "medical examiner",
        "proposal no",
        "reports enclosed",
        "rest ecg report",
        "urine routine",
    )
    if any(k in joined_low for k in non_folded_markers):
        return [image_bgr]

    wave_clean = _suppress_text_and_rules(wave_dark, ocr_lines=ocr_lines)

    if sat_row_split is not None:
        abs_y = pad_y + sat_row_split
        top_bands = count_wide_waveform_bands(wave_clean[:abs_y, :])
        bot_bands = count_wide_waveform_bands(wave_clean[abs_y:, :])
        if top_bands >= 2 and bot_bands >= 2 and (top_bands + bot_bands) >= 5:
            return [image_bgr[:abs_y, :], image_bgr[abs_y:, :]]

    if row_split is not None:
        abs_y = pad_y + row_split
        top_bands = count_wide_waveform_bands(wave_clean[:abs_y, :])
        bot_bands = count_wide_waveform_bands(wave_clean[abs_y:, :])
        # Require >= 3 waveform bands per strip AND >= 6 total (never split a 4-row 3x4+1 sheet)
        if top_bands >= 3 and bot_bands >= 3 and (top_bands + bot_bands) >= 6:
            return [image_bgr[:abs_y, :], image_bgr[abs_y:, :]]

    if col_split is not None:
        abs_x = pad_x + col_split
        left_bands = count_wide_waveform_bands(wave_clean[:, :abs_x])
        right_bands = count_wide_waveform_bands(wave_clean[:, abs_x:])
        if left_bands >= 3 and right_bands >= 3 and (left_bands + right_bands) >= 6:
            return [image_bgr[:, :abs_x], image_bgr[:, abs_x:]]

    return [image_bgr]
