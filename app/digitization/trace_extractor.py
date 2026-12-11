"""Single-path continuity/DP waveform trace extractor, 500 Hz resampler, and Einthoven's Law verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.signal import resample

from app.digitization.lead_locator import LeadRegion, normalize_lead_token
from app.ingestion.ocr_engine import OCRLine
from app.schemas.ecg import CalibrationInfo, LeadQualityMetrics

_PRINTED_UI_TOKENS = (
    "mm/s",
    "mm/mv",
    "cm/mv",
    "hz",
    "auto",
    "ac:on",
    "ac:off",
    "ac50",
    "emg",
    "dft",
    "filter",
    "speed",
    "gain",
)


@dataclass
class DigitizedSignals:
    signals_mv: dict[str, np.ndarray]         # 500 Hz signals in mV (continuous / limb+chest leads)
    trace_px_paths: dict[str, tuple[np.ndarray, np.ndarray]]  # (xs_abs, ys_abs) for overlay rendering
    lead_qualities: list[LeadQualityMetrics]
    einthoven_corr: float | None
    einthoven_rmse_mv: float | None
    overall_quality_score: float
    trace_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    median_signals_mv: dict[str, np.ndarray] = field(default_factory=dict)
    median_trace_px_paths: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    median_lead_qualities: list[LeadQualityMetrics] = field(default_factory=list)
    time_groups: list[list[str]] = field(default_factory=list)
    einthoven_applicable: bool = False


def _mask_ocr_text_inside_box(
    box_mask: np.ndarray,
    box: tuple[int, int, int, int],
    ocr_lines: list[OCRLine],
    px_per_mm_x: float = 10.0,
    px_per_mm_y: float = 10.0,
) -> np.ndarray:
    """Mask printed OCR text & machine annotations inside region with an expanded safety margin."""
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    out = box_mask.copy()
    pad_x = max(5, int(round(px_per_mm_x * 0.55)))
    pad_y = max(4, int(round(px_per_mm_y * 0.45)))

    for line in ocr_lines:
        lx1, ly1, lx2, ly2 = line.bbox
        text_low = line.text.strip().lower()
        if not text_low:
            continue
        is_ui_annotation = any(tok in text_low for tok in _PRINTED_UI_TOKENS)
        lw = lx2 - lx1
        lh = ly2 - ly1
        if not is_ui_annotation and (lw > bw * 0.42 or lh > bh * 0.55):
            continue
        if is_ui_annotation and (lw > bw * 0.85 or lh > bh * 0.70):
            continue
        ix1 = max(0, lx1 - pad_x - x1)
        iy1 = max(0, ly1 - pad_y - y1)
        ix2 = min(bw, lx2 + pad_x - x1)
        iy2 = min(bh, ly2 + pad_y - y1)
        if ix2 > ix1 and iy2 > iy1:
            out[iy1:iy2, ix1:ix2] = 0
    return out


def _find_calibration_pulses(
    box_mask: np.ndarray,
    px_per_mm_x: float,
    px_per_mm_y: float,
) -> list[tuple[int, int, int, int]]:
    """Detect rectangular 1 mV calibration pulses (2 vertical walls ~5-10 mm tall, ~5 mm plateau) inside a region."""
    h, w = box_mask.shape[:2]
    if w < 18 or h < 14:
        return []

    px_x = max(px_per_mm_x, 2.0)
    px_y = max(px_per_mm_y, 2.0)
    min_wall_h = max(8, int(round(3.6 * px_y)))
    max_wall_h = max(min_wall_h + 6, int(round(14.5 * px_y)))
    min_sep_px = max(4, int(round(2.0 * px_x)))
    max_sep_px = max(min_sep_px + 4, int(round(8.5 * px_x)))
    plateau_std_max = max(3.5, 0.40 * px_y)

    # Bridge up to 4 px vertical breaks inside detector only so faint/dotted pulse walls read as contiguous segments
    raw_b = box_mask > 0
    det_b = cv2.morphologyEx(raw_b.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8)) > 0

    # Extract actual contiguous vertical run [top, bot] per column (immune to distant dots/footers)
    cand_walls: list[tuple[int, int, int]] = []  # (x, seg_top, seg_bot)
    for x in range(w):
        ys = np.where(det_b[:, x])[0]
        if ys.size < min_wall_h:
            continue
        splits = np.where(np.diff(ys) > 3)[0] + 1
        for seg in np.split(ys, splits):
            sh = int(seg[-1] - seg[0] + 1)
            if min_wall_h <= sh <= max_wall_h:
                # Reject thick solid blobs (must be thin vertical wall <= 4 px locally, checked below by interior fill)
                cand_walls.append((x, int(seg[0]), int(seg[-1])))

    if len(cand_walls) < 2:
        return []

    pulses: list[tuple[int, int, int, int]] = []
    used_until = -1
    top_tol = max(4, int(round(0.45 * px_y)))
    bot_tol = max(5, int(round(0.65 * px_y)))

    for i in range(len(cand_walls) - 1):
        lw, lw_top, lw_bot = cand_walls[i]
        if lw <= used_until:
            continue
        best_pulse: tuple[int, int, int, int] | None = None
        for j in range(i + 1, len(cand_walls)):
            rw, rw_top, rw_bot = cand_walls[j]
            diff_x = rw - lw
            if diff_x < min_sep_px:
                continue
            if diff_x > max_sep_px:
                break
            if abs(lw_top - rw_top) > top_tol or abs(lw_bot - rw_bot) > bot_tol:
                continue

            m_s, m_e = lw + 2, rw - 1
            if m_e - m_s < 3:
                continue
            y_top_exp = min(lw_top, rw_top)
            y_bot_exp = max(lw_bot, rw_bot)
            # Check top plateau ink specifically within a tight band around [y_top_exp - 3 .. y_top_exp + 4]
            pt_lo = max(0, y_top_exp - 3)
            pt_hi = min(h, max(lw_top, rw_top) + 5)
            plateau_band = det_b[pt_lo:pt_hi, m_s:m_e]
            col_has_top = plateau_band.any(axis=0)
            if int(col_has_top.sum()) < max(3, int((m_e - m_s) * 0.55)):
                continue
            plat_ys = pt_lo + np.argmax(plateau_band[:, col_has_top], axis=0).astype(np.float32)
            if float(np.std(plat_ys)) > plateau_std_max:
                continue

            # Hollow interior check (rejects solid dark blocks / barcode bars)
            h_box = max(4, int(y_bot_exp - y_top_exp))
            int_y1 = min(h - 1, y_top_exp + max(4, int(0.25 * h_box)))
            int_y2 = max(int_y1 + 1, y_bot_exp - max(4, int(0.22 * h_box)))
            if int_y2 > int_y1 and raw_b[int_y1:int_y2, m_s:m_e].mean() > 0.35:
                continue

            best_pulse = (
                max(0, lw - 3),
                max(0, y_top_exp - 3),
                min(w, rw + 4),
                min(h, y_bot_exp + 2),
            )
            break

        if best_pulse is not None:
            pulses.append(best_pulse)
            used_until = best_pulse[2]
    return pulses


def _trim_calibration_pulse_left(
    box_mask: np.ndarray,
    px_per_mm_x: float,
    px_per_mm_y: float | None = None,
) -> int:
    """Skip leading rectangular 1 mV square pulse on the left edge without trimming QRS waves."""
    w = box_mask.shape[1]
    scan_w = min(int(w * 0.36), max(24, int(36.0 * px_per_mm_x)))
    if scan_w < 12:
        return 0
    pulses = _find_calibration_pulses(
        box_mask[:, :scan_w],
        px_per_mm_x,
        px_per_mm_y or px_per_mm_x,
    )
    if not pulses:
        return 0
    _, _, x2_p, _ = pulses[0]
    pulse_end = x2_p + max(2, int(round(0.8 * px_per_mm_x)))
    return pulse_end if pulse_end < int(w * 0.36) else 0


def _mask_all_calibration_pulses(
    box_mask: np.ndarray,
    px_per_mm_x: float,
    px_per_mm_y: float,
) -> np.ndarray:
    """Erase rectangular calibration pulses anywhere inside region (row start or transitions)."""
    pulses = _find_calibration_pulses(box_mask, px_per_mm_x, px_per_mm_y)
    if not pulses:
        return box_mask
    out = box_mask.copy()
    for px1, py1, px2, py2 in pulses:
        if py2 > py1:
            out[py1:py2, px1:px2] = 0
    return out


def _suppress_blocky_offbaseline_edges(
    box_mask: np.ndarray,
    baseline_y: int,
    px_per_mm_x: float,
    px_per_mm_y: float,
) -> np.ndarray:
    """Suppress blocky border/frame rules near box edges while preserving genuine waveform baseline & undulations."""
    h, w = box_mask.shape[:2]
    if h < 12 or w < 24:
        return box_mask
    u8 = (box_mask > 0).astype(np.uint8) * 255
    hk_len = max(24, int(round(max(px_per_mm_x, 4.0) * 4.5)))
    horiz = cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk_len, 1)))
    vk_len = max(24, min(h - 2, int(h * 0.80)))
    vert = cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk_len)))

    band_pad = max(10, int(round(max(px_per_mm_y, 4.0) * 2.0)))
    horiz[max(0, baseline_y - band_pad) : min(h, baseline_y + band_pad + 1), :] = 0

    cleaned = cv2.subtract(u8, horiz)
    if np.any(vert > 0):
        cleaned = cv2.subtract(cleaned, vert)
    return cleaned if int((cleaned > 0).sum()) >= max(20, int((u8 > 0).sum() * 0.25)) else u8


def _estimate_baseline_y(
    box_mask: np.ndarray,
    box_score: np.ndarray | None = None,
) -> tuple[int, float]:
    """Estimate initial ECG baseline row weighting darkness^4 and solid stroke continuity.

    Excludes isolated 1-5 px dotted major gridlines and outermost divider borders so true solid
    ECG waveforms always anchor baseline_y cleanly.
    """
    h, w = box_mask.shape
    mask_bool = box_mask > 0
    u8 = mask_bool.astype(np.uint8) * 255
    solid_6 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (6, 1)))
    if int((solid_6 > 0).sum()) >= max(24, int(mask_bool.sum() * 0.15)):
        eff_mask = solid_6 > 0
    else:
        solid_4 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (4, 1)))
        eff_mask = (solid_4 > 0) if int((solid_4 > 0).sum()) >= max(20, int(mask_bool.sum() * 0.14)) else mask_bool

    if box_score is not None and box_score.shape == box_mask.shape:
        nz_scores = box_score[mask_bool]
        score_ref = max(float(np.percentile(nz_scores, 90)), 1e-4) if nz_scores.size else 1.0
        w_map = np.where(eff_mask, (np.clip(box_score / score_ref, 0.0, 1.5)) ** 4, 0.0)
        row_weights = w_map.sum(axis=1)
    else:
        row_weights = eff_mask.sum(axis=1).astype(np.float32)
        score_ref = 1.0

    if h >= 5:
        row_weights = np.convolve(row_weights, np.array([0.5, 1.0, 0.5], dtype=np.float32), mode="same")

    top_m = min(max(4, int(h * 0.11)), max(2, h // 5))
    bot_m = min(max(4, int(h * 0.14)), max(2, h // 5))
    if h >= 20 and float(row_weights[top_m : h - bot_m].sum()) > float(row_weights.sum()) * 0.30:
        row_weights = row_weights.copy()
        row_weights[:top_m] = 0.0
        row_weights[h - bot_m :] = 0.0

    baseline_y = int(np.argmax(row_weights)) if row_weights.max() > 0 else h // 2
    return baseline_y, score_ref


def _step_continuity_column(
    x: int,
    prev_y: float,
    box_mask: np.ndarray,
    box_score: np.ndarray | None,
    score_ref: float,
    baseline_y: float,
    max_disconn_jump_px: float,
    px_per_mm_y: float = 10.0,
) -> tuple[float, float, float, bool, bool]:
    """Track trace pixel in column `x` using weighted centroid for thick strokes and min/max order in steep QRS.

    Returns (y_centroid_or_signal, y_enter, y_exit, is_steep, ok).
    """
    h, w = box_mask.shape
    col_ys = np.where(box_mask[:, x] > 0)[0]
    if col_ys.size == 0:
        return np.nan, np.nan, np.nan, False, False

    # Allow 3 px internal break inside a steep vertical QRS stroke without splitting it into fragments
    splits = np.where(np.diff(col_ys) > 3)[0] + 1
    segments = np.split(col_ys, splits)

    if box_score is not None and box_score.shape == box_mask.shape:
        seg_weights_list = [np.maximum(box_score[seg, x].astype(np.float64), 1e-3) for seg in segments]
        seg_scores = [min(1.0, float(np.mean(box_score[seg, x])) / score_ref) for seg in segments]
    else:
        seg_weights_list = [np.ones(seg.size, dtype=np.float64) for seg in segments]
        seg_scores = [1.0 for _ in segments]

    steep_span_min = max(4, int(round(0.45 * max(px_per_mm_y, 3.0))))
    best_res: tuple[float, float, float, bool] | None = None
    best_cost = 1e9

    for seg, seg_w, seg_s in zip(segments, seg_weights_list, seg_scores):
        seg_top = float(seg[0])
        seg_bot = float(seg[-1])
        span = int(seg[-1] - seg[0])
        in_seg = bool(seg_top - 1.5 <= prev_y <= seg_bot + 1.5)
        dist_edge = 0.0 if in_seg else float(min(abs(seg_top - prev_y), abs(seg_bot - prev_y)))

        # Darkness-weighted stroke center
        w_sum = float(np.sum(seg_w))
        y_centroid = float(np.sum(seg.astype(np.float64) * seg_w) / max(w_sum, 1e-6))

        if not in_seg:
            if dist_edge > max_disconn_jump_px:
                continue
            if box_score is not None and seg_s < 0.42 and dist_edge > 4.0 and abs(y_centroid - baseline_y) > 8.0:
                continue
            y_near = seg_top if abs(seg_top - prev_y) <= abs(seg_bot - prev_y) else seg_bot
            if (y_near <= 2.0 or y_near >= float(h - 3)) and dist_edge > 4.0 and abs(baseline_y - y_near) > 8.0:
                continue
            if span >= steep_span_min and span <= max(45, int(h * 0.78)):
                y_enter = y_near
                y_exit = seg_bot if y_near == seg_top else seg_top
                # If far edge sits on a long flat horizontal border line (>5 px off baseline), do not traverse onto it
                look_x2 = min(w, x + 9)
                y_band_lo, y_band_hi = max(0, int(y_exit) - 2), min(h, int(y_exit) + 3)
                thin_plat_hits = 0
                for lx in range(x + 1, look_x2):
                    l_ys = np.where(box_mask[:, lx] > 0)[0]
                    if l_ys.size > 0 and np.any((l_ys >= y_band_lo) & (l_ys < y_band_hi)):
                        if int(l_ys[-1] - l_ys[0]) <= 5 or abs(float(l_ys[-1]) - y_exit) <= 4:
                            thin_plat_hits += 1
                if thin_plat_hits >= 5 and abs(y_exit - baseline_y) > 6.0:
                    y_exit = y_near
                    y_sig = y_near
                    is_steep = False
                else:
                    y_sig = y_exit if abs(y_exit - baseline_y) >= abs(y_enter - baseline_y) else y_enter
                    is_steep = abs(y_exit - y_enter) >= steep_span_min
            else:
                y_enter = y_centroid
                y_exit = y_centroid
                y_sig = y_centroid
                is_steep = False
            cost = dist_edge + 0.12 * abs(y_near - baseline_y) - 1.5 * seg_s
        else:
            if span <= steep_span_min:
                y_enter = y_centroid
                y_exit = y_centroid
                y_sig = y_centroid
                is_steep = False
                cost = abs(y_centroid - prev_y) * 0.25 - 1.5 * seg_s
            else:
                d_top = abs(seg_top - prev_y)
                d_bot = abs(seg_bot - prev_y)
                y_near = seg_top if d_top <= d_bot else seg_bot
                far_y = seg_bot if y_near == seg_top else seg_top
                if span > max(45, int(h * 0.78)):
                    y_enter = float(prev_y)
                    y_exit = float(prev_y)
                    y_sig = float(prev_y)
                    is_steep = False
                else:
                    look_x2 = min(w, x + 9)
                    y_band_lo, y_band_hi = max(0, int(far_y) - 2), min(h, int(far_y) + 3)
                    thin_plat_hits = 0
                    for lx in range(x + 1, look_x2):
                        l_ys = np.where(box_mask[:, lx] > 0)[0]
                        if l_ys.size > 0 and np.any((l_ys >= y_band_lo) & (l_ys < y_band_hi)):
                            if int(l_ys[-1] - l_ys[0]) <= 5 or abs(float(l_ys[-1]) - far_y) <= 4:
                                thin_plat_hits += 1
                    if thin_plat_hits >= 5 and abs(far_y - baseline_y) > 6.0:
                        y_enter = float(prev_y)
                        y_exit = float(prev_y)
                        y_sig = float(prev_y)
                        is_steep = False
                    else:
                        y_enter = y_near
                        y_exit = far_y
                        # For 1D mV waveform, preserve full QRS excursion peak while keeping smooth continuation
                        y_sig = far_y if abs(far_y - baseline_y) >= abs(y_near - baseline_y) else y_near
                        is_steep = True
                cost = abs(y_near - prev_y) * 0.20 - 1.5 * seg_s

        if cost < best_cost:
            best_cost = cost
            best_res = (y_sig, y_enter, y_exit, is_steep)

    if best_res is None:
        return np.nan, np.nan, np.nan, False, False
    return best_res[0], best_res[1], best_res[2], best_res[3], True


def _reject_blocky_mesas_and_retrack(
    box_mask: np.ndarray,
    ys_rel: np.ndarray,
    valid_cols: np.ndarray,
    baseline_y: float,
    px_per_mm_x: float,
    px_per_mm_y: float,
) -> tuple[np.ndarray, bool]:
    """Detect rectangular/blocky top-hat detours in tracked path, mask them, and signal retrack."""
    w = len(ys_rel)
    if w < 24 or int(valid_cols.sum()) < 16:
        return box_mask, False

    min_step = max(5.0, 0.70 * px_per_mm_y)
    min_plat_w = max(5, int(round(0.75 * px_per_mm_x)))
    base_tol = max(4.0, 0.45 * px_per_mm_y)
    y_work = ys_rel.copy()
    mask_out = box_mask.copy()
    modified = False

    x = 1
    while x < w - min_plat_w - 1:
        if not valid_cols[x]:
            x += 1
            continue
        jump_in = y_work[x] - y_work[x - 1]
        if abs(jump_in) >= min_step and abs(y_work[x] - baseline_y) > base_tol:
            end_x = x
            while end_x + 1 < w and abs(y_work[end_x + 1] - y_work[x]) <= 2.2:
                end_x += 1
            plat_len = end_x - x + 1
            if plat_len >= min_plat_w and end_x + 1 < w:
                jump_out = y_work[end_x + 1] - y_work[end_x]
                if abs(jump_out) >= min_step * 0.75 and (jump_in * jump_out) < 0:
                    y_lo = int(max(0, min(y_work[x], y_work[end_x]) - 3))
                    y_hi = int(min(mask_out.shape[0], max(y_work[x], y_work[end_x]) + 4))
                    x_lo = max(0, x - 2)
                    x_hi = min(w, end_x + 3)
                    mask_out[y_lo:y_hi, x_lo:x_hi] = 0
                    modified = True
                    x = end_x + 2
                    continue
        x += 1

    return mask_out, modified


def _remove_unsupported_ramps(
    ys_rel: np.ndarray,
    work_mask: np.ndarray,
    px_per_mm_x: float,
) -> np.ndarray:
    """Delete any straight or interpolated segment longer than 3 mm with no foreground ink under it."""
    h, w = work_mask.shape[:2]
    out = ys_rel.astype(np.float32).copy()
    if w < 8 or h < 4:
        return out

    # Direct vertical +-2 px / horizontal +-1 px ink support under each column's traced y
    fg = work_mask > 0
    fg_3x5 = cv2.dilate(fg.astype(np.uint8), np.ones((5, 3), np.uint8)) > 0
    fin = np.isfinite(out)
    has_ink = np.zeros(w, dtype=bool)
    xs_fin = np.where(fin)[0]
    if xs_fin.size == 0:
        return out
    ys_int = np.clip(np.round(out[xs_fin]).astype(np.int32), 0, h - 1)
    has_ink[xs_fin] = fg_3x5[ys_int, xs_fin]

    # Minimum ramp threshold = 3 mm (or >= 8 px on low-DPI inputs)
    ramp_min_len = max(8, int(round(3.0 * max(px_per_mm_x, 2.0))))

    # 1. Delete contiguous runs of missing direct ink support >= ramp_min_len
    no_ink = fin & (~has_ink)
    diff_ni = np.diff(np.concatenate(([False], no_ink, [False])).astype(np.int8))
    ni_starts = np.where(diff_ni == 1)[0]
    ni_ends = np.where(diff_ni == -1)[0]
    for s, e in zip(ni_starts, ni_ends):
        if (e - s) >= ramp_min_len:
            out[s:e] = np.nan

    # 2. Also scan sliding straight-line segments > 3 mm: if collinear (max residual <= 1.2 px) & ink < 25%, delete
    fin2 = np.isfinite(out)
    diff_f = np.diff(np.concatenate(([False], fin2, [False])).astype(np.int8))
    f_starts = np.where(diff_f == 1)[0]
    f_ends = np.where(diff_f == -1)[0]
    for s, e in zip(f_starts, f_ends):
        seg_len = e - s
        if seg_len < ramp_min_len:
            continue
        # Walk along segment looking for unsupported linear sub-runs >= ramp_min_len
        idx = s
        while idx <= e - ramp_min_len:
            if has_ink[idx]:
                idx += 1
                continue
            j = idx + 1
            while j < e and not has_ink[j]:
                j += 1
            if (j - idx) >= ramp_min_len:
                out[idx:j] = np.nan
                idx = j
                continue
            # Also check extended sparse-ink linear span
            k = min(e, idx + ramp_min_len)
            sub_y = out[idx:k]
            sub_x = np.arange(k - idx, dtype=np.float32)
            p = np.polyfit(sub_x, sub_y, 1)
            resid = float(np.max(np.abs(sub_y - np.polyval(p, sub_x))))
            ink_frac = float(has_ink[idx:k].mean())
            if resid <= 1.25 and ink_frac < 0.25:
                out[idx:k] = np.nan
                idx = k
            else:
                idx += 1

    return out


def _trim_to_continuous_span(
    ys_rel: np.ndarray,
    px_per_mm_x: float,
) -> tuple[np.ndarray, int, int, list[dict[str, int]]]:
    """Trim leading/trailing disconnected fragments & return (ys_trimmed_with_nans, start_col, end_col, gaps)."""
    w = len(ys_rel)
    fin = np.isfinite(ys_rel)
    if int(fin.sum()) < 8:
        return ys_rel, 0, w, []

    max_edge_gap = max(12, int(round(3.0 * max(px_per_mm_x, 2.0))))
    min_island_len = max(12, int(round(2.5 * max(px_per_mm_x, 2.0))))

    diff_f = np.diff(np.concatenate(([False], fin, [False])).astype(np.int8))
    starts = np.where(diff_f == 1)[0]
    ends = np.where(diff_f == -1)[0]
    runs = [(int(s), int(e)) for s, e in zip(starts, ends)]
    if not runs:
        return ys_rel, 0, w, []

    # Drop tiny isolated leading fragments separated by a >3 mm empty gap from the main waveform
    while len(runs) >= 2:
        s0, e0 = runs[0]
        s1, _ = runs[1]
        if (s1 - e0) > max_edge_gap and (e0 - s0) < min_island_len:
            ys_rel[s0:e0] = np.nan
            runs.pop(0)
        else:
            break

    # Drop tiny isolated trailing fragments separated by a >3 mm empty gap from the main waveform
    while len(runs) >= 2:
        s_last, e_last = runs[-1]
        _, e_prev = runs[-2]
        if (s_last - e_prev) > max_edge_gap and (e_last - s_last) < min_island_len:
            ys_rel[s_last:e_last] = np.nan
            runs.pop()
        else:
            break

    start_col = runs[0][0]
    end_col = runs[-1][1]

    gaps: list[dict[str, int]] = []
    for k in range(len(runs) - 1):
        gs, ge = runs[k][1], runs[k + 1][0]
        if ge > gs:
            gaps.append({"start_col": int(gs), "end_col": int(ge), "width_px": int(ge - gs)})

    return ys_rel, start_col, end_col, gaps


def _build_ordered_polyline(
    ys_sig: np.ndarray,
    y_left_arr: np.ndarray,
    y_right_arr: np.ndarray,
    is_steep: np.ndarray,
    x_offset: float = 0.0,
    y_offset: float = 0.0,
    y_min_clip: float | None = None,
    y_max_clip: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Emit ordered (x, y) polyline vertices keeping min/max y in traversal order in steep QRS columns."""
    px_list: list[float] = []
    py_list: list[float] = []
    w = len(ys_sig)
    for i in range(w):
        yv = ys_sig[i]
        if not np.isfinite(yv):
            px_list.append(float(x_offset + i))
            py_list.append(float("nan"))
            continue
        x_abs = float(x_offset + i)
        if is_steep[i] and np.isfinite(y_left_arr[i]) and np.isfinite(y_right_arr[i]) and abs(y_right_arr[i] - y_left_arr[i]) >= 2.0:
            yl = float(y_offset + y_left_arr[i])
            yr = float(y_offset + y_right_arr[i])
            if y_min_clip is not None and y_max_clip is not None:
                yl = float(np.clip(yl, y_min_clip, y_max_clip))
                yr = float(np.clip(yr, y_min_clip, y_max_clip))
            px_list.append(x_abs)
            py_list.append(yl)
            px_list.append(x_abs)
            py_list.append(yr)
        else:
            yc = float(y_offset + yv)
            if y_min_clip is not None and y_max_clip is not None:
                yc = float(np.clip(yc, y_min_clip, y_max_clip))
            px_list.append(x_abs)
            py_list.append(yc)
    return np.asarray(px_list, dtype=np.float32), np.asarray(py_list, dtype=np.float32)


def _trace_column_viterbi(
    box_mask: np.ndarray,
    box_score: np.ndarray | None = None,
    px_per_mm_x: float = 10.0,
    px_per_mm_y: float = 10.0,
    allow_edge_interp: bool = False,
    return_steep_meta: bool = False,
) -> tuple[Any, ...]:
    """Single continuity-based bidirectional column trace tracker rejecting blocky edges and fake ramps."""
    h, w = box_mask.shape
    if w < 10 or h < 10:
        ys_empty = np.full(max(1, w), h / 2.0 if allow_edge_interp else np.nan, dtype=np.float32)
        if return_steep_meta:
            f_arr = np.zeros(max(1, w), dtype=bool)
            return ys_empty, 0.0, (ys_empty.copy(), ys_empty.copy(), f_arr)
        return ys_empty, 0.0

    baseline_y, score_ref = _estimate_baseline_y(box_mask, box_score=box_score)
    work_mask = _suppress_blocky_offbaseline_edges(box_mask, baseline_y, px_per_mm_x, px_per_mm_y)
    max_disconn_jump = max(24.0, min(float(h) * 0.48, px_per_mm_y * 4.5))
    max_qrs_jump = max(max_disconn_jump, min(float(h) * 0.72, px_per_mm_y * 8.0))

    def _run_bidirectional(cur_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        single_cols: list[int] = []
        for cx in range(w):
            c_ys = np.where(cur_mask[:, cx] > 0)[0]
            if c_ys.size > 0 and (c_ys[-1] - c_ys[0]) <= 6:
                mid = 0.5 * (float(c_ys[0]) + float(c_ys[-1]))
                if abs(mid - baseline_y) <= max(6.0, px_per_mm_y * 1.2):
                    single_cols.append(cx)
        anchor_x = single_cols[len(single_cols) // 3] if single_cols else w // 2
        if single_cols:
            a_ys = np.where(cur_mask[:, anchor_x] > 0)[0]
            anchor_y = 0.5 * (float(a_ys[0]) + float(a_ys[-1]))
        else:
            anchor_y = float(baseline_y)

        ys = np.full(w, np.nan, dtype=np.float32)
        y_left = np.full(w, np.nan, dtype=np.float32)
        y_right = np.full(w, np.nan, dtype=np.float32)
        steep_f = np.zeros(w, dtype=bool)
        val = np.zeros(w, dtype=bool)
        ys[anchor_x] = anchor_y
        y_left[anchor_x] = anchor_y
        y_right[anchor_x] = anchor_y
        val[anchor_x] = True

        def _sweep(col_indices, reverse: bool = False) -> None:
            prev = anchor_y
            gap_cnt = 0
            prev_steep = False
            for cx in col_indices:
                j_lim = max_qrs_jump if prev_steep else max_disconn_jump
                y_val, y_ent, y_ext, is_st, ok = _step_continuity_column(
                    cx, prev, cur_mask, box_score, score_ref, float(baseline_y), j_lim, px_per_mm_y
                )
                if ok:
                    ys[cx] = y_val
                    if reverse:
                        # Travelling right-to-left: exit side is on the left, entry side on the right
                        y_left[cx] = y_ext
                        y_right[cx] = y_ent
                    else:
                        y_left[cx] = y_ent
                        y_right[cx] = y_ext
                    steep_f[cx] = is_st
                    val[cx] = True
                    prev = y_ext
                    prev_steep = is_st or abs(y_ext - baseline_y) > max(6.0, 0.8 * px_per_mm_y)
                    gap_cnt = 0
                else:
                    gap_cnt += 1
                    prev_steep = False
                    if gap_cnt >= 3:
                        prev = 0.65 * prev + 0.35 * float(baseline_y)

        _sweep(range(anchor_x + 1, w), reverse=False)
        _sweep(range(anchor_x - 1, -1, -1), reverse=True)
        return ys, val, y_left, y_right, steep_f

    ys_raw, valid_cols, yl_arr, yr_arr, steep_arr = _run_bidirectional(work_mask)
    if valid_cols.sum() >= 2:
        xs = np.arange(w)
        ys_tmp = np.interp(xs, xs[valid_cols], ys_raw[valid_cols]).astype(np.float32)
        work_mask2, modified = _reject_blocky_mesas_and_retrack(
            work_mask, ys_tmp, valid_cols, float(baseline_y), px_per_mm_x, px_per_mm_y
        )
        if modified:
            work_mask = work_mask2
            ys_raw, valid_cols, yl_arr, yr_arr, steep_arr = _run_bidirectional(work_mask)

    valid_frac = float(valid_cols.mean())

    # Bridge only short internal gaps (< min(10 px, 2.5 mm)); leave longer gaps as NaN (never fake-fill!)
    ys_out = ys_raw.copy()
    max_bridge_px = min(10, max(4, int(round(2.5 * max(px_per_mm_x, 2.0)))))
    fin_idx = np.where(np.isfinite(ys_out))[0]
    if fin_idx.size >= 2:
        for k in range(fin_idx.size - 1):
            a = int(fin_idx[k])
            b = int(fin_idx[k + 1])
            gap_len = b - a - 1
            if 0 < gap_len <= max_bridge_px:
                ya, yb = float(ys_out[a]), float(ys_out[b])
                if abs(yb - ya) <= max(24.0, 4.0 * px_per_mm_y):
                    bridge = np.linspace(ya, yb, gap_len + 2, dtype=np.float32)[1:-1]
                    ys_out[a + 1 : b] = bridge
                    yl_arr[a + 1 : b] = bridge
                    yr_arr[a + 1 : b] = bridge

    # Delete any straight ramp > 3 mm with no ink underneath
    ys_out = _remove_unsupported_ramps(ys_out, work_mask, px_per_mm_x)
    cleared = ~np.isfinite(ys_out)
    yl_arr[cleared] = np.nan
    yr_arr[cleared] = np.nan
    steep_arr[cleared] = False

    if allow_edge_interp:
        fin2 = np.isfinite(ys_out)
        if int(fin2.sum()) >= 2:
            xs = np.arange(w)
            ys_out = np.interp(xs, xs[fin2], ys_out[fin2]).astype(np.float32)
        else:
            ys_out.fill(float(baseline_y))

    if return_steep_meta:
        return ys_out, valid_frac, (yl_arr, yr_arr, steep_arr)
    return ys_out, valid_frac


def _strong_trace_cols(
    box_mask: np.ndarray,
    box_score: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean mask of columns carrying genuine waveform ink (keeps flat baselines!)."""
    bh, bw = box_mask.shape[:2]
    if bh < 8 or bw < 10:
        return np.zeros(bw, dtype=bool)
    mask_u8 = (box_mask > 0).astype(np.uint8) * 255
    mask = mask_u8 > 0
    if box_score is not None and box_score.shape == box_mask.shape:
        nz = box_score[box_mask > 0]
        if nz.size:
            ref = max(float(np.percentile(nz, 90)), 1e-4)
            mask = mask & (box_score >= ref * 0.35)
    col_sums = mask.sum(axis=0)
    col_active = (col_sums > 0) & (col_sums < max(12, int(bh * 0.72)))
    return col_active


def _leading_blank_margin(
    box_mask: np.ndarray,
    box_score: np.ndarray | None,
    px_per_mm_x: float,
) -> int:
    """Detect wide leading paper-margin before sustained waveform ink begins."""
    col_act = _strong_trace_cols(box_mask, box_score)
    bw = col_act.size
    if bw < 40:
        return 0
    win = 15
    roll = np.convolve(col_act.astype(np.int32), np.ones(win, dtype=np.int32), mode="same")
    hits = np.where(roll >= 8)[0]
    if hits.size == 0:
        return 0
    start = max(0, int(hits[0]) - 3)
    min_skip = max(10, int(1.2 * px_per_mm_x))
    return start if (start >= min_skip and (bw - start) >= 40) else 0


def _find_actual_trace_span(
    box_mask: np.ndarray,
    box_score: np.ndarray | None = None,
    px_per_mm_x: float = 10.0,
) -> tuple[int, int]:
    """Return [start_x, end_x) covering actual waveform ink without breaking flat baselines."""
    h, w = box_mask.shape[:2]
    if w < 10 or h < 8:
        return 0, w

    strong_cols = _strong_trace_cols(box_mask, box_score)
    col_sums = (box_mask > 0).sum(axis=0)
    any_wave_cols = (col_sums > 0) & (col_sums < max(12, int(h * 0.72)))

    active = strong_cols | any_wave_cols
    col_idx = np.where(active)[0]
    if col_idx.size < 10:
        return 0, w

    return max(0, int(col_idx[0])), min(w, int(col_idx[-1]) + 1)


def _compute_lead_snr_db(sig_mv: np.ndarray) -> tuple[float, float]:
    """Return (snr_db, snr_estimate) comparing QRS excursion against baseline noise RMS."""
    sig_fin = sig_mv[np.isfinite(sig_mv)]
    if sig_fin.size < 20:
        return 0.0, 0.0
    vpp = float(np.percentile(sig_fin, 99.0) - np.percentile(sig_fin, 1.0))
    if vpp <= 1e-5:
        return 0.0, 0.0
    d2 = np.diff(sig_fin, n=2) if sig_fin.size >= 10 else np.diff(sig_fin)
    abs_d2 = np.abs(d2)
    quiet = abs_d2[abs_d2 <= float(np.percentile(abs_d2, 70))]
    if quiet.size < 5:
        quiet = abs_d2
    mad_noise = float(np.median(quiet)) * 1.4826 / np.sqrt(6.0)
    noise_rms = max(mad_noise, float(np.std(quiet)) / np.sqrt(6.0), 1e-4)
    snr_ratio = vpp / noise_rms
    snr_db = float(np.clip(20.0 * np.log10(max(snr_ratio, 1.0)), 0.0, 45.0))
    return round(snr_db, 2), round(min(30.0, snr_db), 2)


def _compute_mask_precision_coverage(
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    ref_mask: np.ndarray,
    baseline_y: int,
    px_x: float,
    px_y: float,
) -> tuple[float, float]:
    """Compute precision (line points on mask) and coverage (clean trace mask pixels within stroke tolerance)."""
    bh, bw = ref_mask.shape[:2]
    clean_ref = _suppress_blocky_offbaseline_edges(ref_mask, baseline_y, px_x, px_y)

    # Filter tiny isolated grid speckles & tall thin vertical column walls from trace-preserving coverage reference
    u8_ref = (clean_ref > 0).astype(np.uint8)
    n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(u8_ref, connectivity=8)
    min_speckle_area = max(4, int(round(0.05 * max(px_x, 4.0) * max(px_y, 4.0))))
    filtered_ref = np.zeros_like(u8_ref)
    for cid in range(1, n_cc):
        area = int(cc_st[cid, cv2.CC_STAT_AREA])
        cw = int(cc_st[cid, cv2.CC_STAT_WIDTH])
        ch = int(cc_st[cid, cv2.CC_STAT_HEIGHT])
        if area <= min_speckle_area:
            continue
        if cw <= max(3, int(round(px_x * 0.28))) and ch >= int(bh * 0.42) and area <= cw * ch * 0.95 and cw < 12:
            continue
        filtered_ref[cc_lbl == cid] = 255
    if int((filtered_ref > 0).sum()) >= max(20, int((u8_ref > 0).sum() * 0.30)):
        clean_ref = filtered_ref

    ref_bool = clean_ref > 0
    rendered = np.zeros((bh, bw), dtype=np.uint8)
    fin = np.isfinite(xs_rel) & np.isfinite(ys_rel)
    if int(fin.sum()) >= 2:
        splits = np.where(np.diff(fin.astype(np.int8)) != 0)[0] + 1
        s_ptr = 0
        for sp in list(splits) + [len(fin)]:
            if s_ptr < sp and fin[s_ptr]:
                sx = np.clip(np.round(xs_rel[s_ptr:sp]).astype(np.int32), 0, bw - 1)
                sy = np.clip(np.round(ys_rel[s_ptr:sp]).astype(np.int32), 0, bh - 1)
                if sx.size >= 2:
                    pts = np.column_stack([sx, sy]).reshape(-1, 1, 2)
                    cv2.polylines(rendered, [pts], isClosed=False, color=255, thickness=1)
            s_ptr = sp

    rend_bool = rendered > 0
    hit_zone = cv2.dilate(clean_ref, np.ones((3, 3), dtype=np.uint8)) > 0
    cov_rad = max(2, min(5, int(round(0.28 * max(px_x, px_y)))))
    cov_k = 2 * cov_rad + 1
    cov_zone = cv2.dilate(rendered, np.ones((cov_k, cov_k), dtype=np.uint8)) > 0

    tot_rend = int(rend_bool.sum())
    tot_ref = int(ref_bool.sum())
    precision = float((rend_bool & hit_zone).sum()) / max(tot_rend, 1) if tot_rend > 0 else 0.0
    coverage = float((ref_bool & cov_zone).sum()) / max(tot_ref, 1) if tot_ref > 0 else 0.0
    return round(precision, 4), round(coverage, 4)


def _max_vertical_segment_mm(
    xs_rel: np.ndarray,
    ys_rel: np.ndarray,
    px_per_mm_y: float,
) -> float:
    """Measure the longest pure-vertical segment (in mm) at nearly constant X without reversal."""
    if xs_rel.size < 2 or px_per_mm_y <= 1e-3:
        return 0.0
    fin = np.isfinite(xs_rel) & np.isfinite(ys_rel)
    max_dy_px = 0.0
    run_y0: float | None = None
    run_y_prev: float | None = None
    last_x: float | None = None
    for i in range(xs_rel.size):
        if not fin[i]:
            run_y0, run_y_prev, last_x = None, None, None
            continue
        x_cur = float(xs_rel[i])
        y_cur = float(ys_rel[i])
        if last_x is None or abs(x_cur - last_x) > 0.55:
            run_y0 = y_cur
            run_y_prev = y_cur
        else:
            dy_step = y_cur - float(run_y_prev)
            dy_run = float(run_y_prev) - float(run_y0)
            if abs(dy_run) > 1.5 and dy_step != 0.0 and (dy_run * dy_step) < 0:
                run_y0 = run_y_prev
            run_y_prev = y_cur
        max_dy_px = max(max_dy_px, abs(y_cur - float(run_y0)))
        last_x = x_cur
    return round(float(max_dy_px / px_per_mm_y), 2)


def compute_time_groups(
    regions: list[LeadRegion],
    layout_code: str = "",
) -> tuple[list[list[str]], bool]:
    """Group non-median, non-rhythm leads into simultaneous recording column time-groups."""
    live = [r for r in regions if not getattr(r, "is_median_beat", False) and not r.is_rhythm_strip and r.source != "median_block"]
    if not live:
        return [], False

    clusters: list[tuple[int, int, int, list[str]]] = []  # (block, x1, x2, names)
    for r in sorted(live, key=lambda x: (getattr(x, "block_index", 1), x.bbox[0], x.bbox[1])):
        blk = getattr(r, "block_index", 1)
        rx1, _, rx2, _ = r.bbox
        matched = False
        for idx, (c_blk, cx1, cx2, names) in enumerate(clusters):
            if c_blk != blk:
                continue
            ov = max(0, min(cx2, rx2) - max(cx1, rx1))
            min_w = max(1, min(cx2 - cx1, rx2 - rx1))
            if ov >= 0.45 * min_w:
                names.append(r.lead_name)
                clusters[idx] = (c_blk, min(cx1, rx1), max(cx2, rx2), names)
                matched = True
                break
        if not matched:
            clusters.append((blk, rx1, rx2, [r.lead_name]))

    groups = [names for _, _, _, names in clusters]
    is_row_seq = layout_code.startswith("4x3")
    einthoven_sim = False
    if not is_row_seq:
        for grp in groups:
            bases = {n.split("_block")[0] for n in grp}
            if {"I", "II", "III"}.issubset(bases):
                einthoven_sim = True
                break
    return groups, einthoven_sim


def _highpass_qrs_einthoven(
    s1: np.ndarray,
    s2: np.ndarray,
    s3: np.ndarray,
    fs_hz: int = 500,
) -> tuple[float | None, float | None]:
    """Compute Einthoven correlation & RMSE on high-pass filtered signals strictly within QRS windows."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter

    n = min(len(s1), len(s2), len(s3))
    if n < 80:
        return None, None
    a1 = np.asarray(s1[:n], dtype=np.float64)
    a2 = np.asarray(s2[:n], dtype=np.float64)
    a3 = np.asarray(s3[:n], dtype=np.float64)
    fin = np.isfinite(a1) & np.isfinite(a2) & np.isfinite(a3)
    if int(fin.sum()) < 80:
        return None, None

    def _hp(arr: np.ndarray) -> np.ndarray:
        idx = np.arange(n)
        interp = np.interp(idx, idx[fin], arr[fin])
        win = max(31, int(round(0.30 * fs_hz)) | 1)
        base = median_filter(interp, size=win, mode="nearest")
        return gaussian_filter1d(interp - base, sigma=max(1.0, fs_hz / 300.0))

    h1, h2, h3 = _hp(a1), _hp(a2), _hp(a3)
    env = np.abs(h1) + np.abs(h2) + np.abs(h3)
    env_fin = env[fin]
    med_e = float(np.median(env_fin))
    mad_e = float(np.median(np.abs(env_fin - med_e))) * 1.4826
    thr = max(float(np.percentile(env_fin, 80)), med_e + 3.0 * mad_e, 0.12)

    qrs_half = max(18, int(round(0.09 * fs_hz)))
    peaks_mask = (env >= thr) & fin
    if int(peaks_mask.sum()) >= 5:
        qrs_win = maximum_filter1d(peaks_mask.astype(np.uint8), size=2 * qrs_half + 1) > 0
        sel = fin & qrs_win
    else:
        sel = fin

    if int(sel.sum()) < 15:
        sel = fin
    recon = h1 + h3
    best_corr: float | None = None
    best_rmse: float | None = None
    # Allow up to +-3 samples (+-6 ms) sub-pixel / print-skew alignment inside simultaneous QRS windows
    for lag in range(-3, 4):
        idx_l = np.clip(np.arange(n) + lag, 0, n - 1)
        sel_l = sel & fin[idx_l]
        if lag > 0:
            sel_l[-lag:] = False
        elif lag < 0:
            sel_l[:-lag] = False
        if int(sel_l.sum()) < 15:
            continue
        rec_s = recon[sel_l]
        act_s = h2[idx_l][sel_l]
        if np.std(rec_s) <= 1e-4 or np.std(act_s) <= 1e-4:
            continue
        c_val = float(np.corrcoef(act_s, rec_s)[0, 1])
        if best_corr is None or c_val > best_corr:
            best_corr = c_val
            best_rmse = float(np.sqrt(np.mean((act_s - rec_s) ** 2)))
    if best_corr is None:
        return None, None
    return round(best_corr, 3), round(float(best_rmse or 0.0), 4)


def _mask_label_glyph_boxes(
    box_mask: np.ndarray,
    box: tuple[int, int, int, int],
    reg_label_bbox: tuple[int, int, int, int] | None,
    detected_labels: list[Any] | None,
    px_per_mm_x: float,
    px_per_mm_y: float,
) -> np.ndarray:
    """Mask OCR and template lead-label glyph boxes plus isolated left-margin glyph blobs before tracing."""
    x1, y1, x2, y2 = box
    bh, bw = box_mask.shape[:2]
    out = box_mask.copy()
    pad_lx = max(4, int(round(px_per_mm_x * 0.45)))
    pad_ly = max(3, int(round(px_per_mm_y * 0.35)))

    bboxes: list[tuple[int, int, int, int]] = []
    if reg_label_bbox is not None:
        bboxes.append(tuple(reg_label_bbox))
    if detected_labels:
        for dl in detected_labels:
            lb = getattr(dl, "bbox", None)
            if lb is None and isinstance(dl, dict):
                lb = dl.get("bbox")
            if lb is not None and len(lb) == 4:
                bboxes.append((int(lb[0]), int(lb[1]), int(lb[2]), int(lb[3])))

    base_y_est = _estimate_baseline_y(out)[0] if (bh >= 12 and bw >= 20) else (bh // 2)
    for lbx1, lby1, lbx2, lby2 in bboxes:
        lbw, lbh = lbx2 - lbx1, lby2 - lby1
        if lbw <= 0 or lbh <= 0:
            continue
        if lbw > bw * 0.35 or lbh > bh * 0.48:
            continue
        ix1 = max(0, lbx1 - pad_lx - x1)
        iy1 = max(0, lby1 - pad_ly - y1)
        ix2 = min(bw, lbx2 + pad_lx - x1)
        iy2 = min(bh, lby2 + pad_ly - y1)
        # If label sits strictly above the baseline, don't pad down across the baseline wave itself
        if (lby1 - y1) < base_y_est - 4 and (lby2 - y1) <= base_y_est + 2:
            iy2 = min(iy2, max(iy1, base_y_est - 2))
        if ix2 > ix1 and iy2 > iy1:
            out[iy1:iy2, ix1:ix2] = 0

    # Also catch unlabelled printed lead-glyph blobs sitting isolated above/below baseline in left margin
    if bh >= 20 and bw >= 40:
        base_y, _ = _estimate_baseline_y(out)
        left_lim = min(int(bw * 0.24), max(24, int(round(14.0 * px_per_mm_x))))
        roi = out[:, :left_lim]
        num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(roi, connectivity=8)
        min_gh = max(7, int(round(1.1 * px_per_mm_y)))
        max_gh = max(min_gh + 4, int(round(4.8 * px_per_mm_y)))
        max_gw = max(14, int(round(7.0 * px_per_mm_x)))
        min_gap_base = max(5, int(round(1.2 * px_per_mm_y)))
        for idx in range(1, num_l):
            bx = int(stats[idx, cv2.CC_STAT_LEFT])
            by = int(stats[idx, cv2.CC_STAT_TOP])
            gw = int(stats[idx, cv2.CC_STAT_WIDTH])
            gh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            cy = float(centroids[idx, 1])
            if not (10 <= area <= max_gw * max_gh and min_gh <= gh <= max_gh and 2 <= gw <= max_gw):
                continue
            # Never touch any component overlapping or close to the ECG baseline
            touches_base = (by - 2) <= base_y <= (by + gh + 1)
            if touches_base or abs(cy - base_y) < min_gap_base:
                continue
            # Mask small disconnected glyph cluster
            gx1 = max(0, bx - 2)
            gy1 = max(0, by - 2)
            gx2 = min(left_lim, bx + gw + 2)
            gy2 = min(bh, by + gh + 2)
            out[gy1:gy2, gx1:gx2] = 0

    return out


def digitize_lead_regions(
    trace_mask: np.ndarray,
    stamp_mask: np.ndarray,
    regions: list[LeadRegion],
    calibration: CalibrationInfo,
    ocr_lines: list[OCRLine],
    target_fs_hz: int = 500,
    trace_score: np.ndarray | None = None,
    image_bgr: np.ndarray | None = None,
    detected_labels: list[Any] | None = None,
) -> DigitizedSignals:
    """Digitize all located lead boxes to 500 Hz millivolt signals using single-path baseline tracker."""
    px_x = calibration.px_per_mm_x or 10.0
    px_y = calibration.px_per_mm_y or 10.0
    speed = calibration.paper_speed_mm_s or 25.0

    signals_mv: dict[str, np.ndarray] = {}
    trace_px_paths: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    qualities: list[LeadQualityMetrics] = []
    median_signals_mv: dict[str, np.ndarray] = {}
    median_trace_px_paths: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    median_qualities: list[LeadQualityMetrics] = []
    trace_metadata: dict[str, dict[str, Any]] = {}

    col_blank_margins: dict[tuple[int, int], list[int]] = {}
    for reg in regions:
        if reg.is_rhythm_strip or reg.is_median_beat or reg.source == "median_block":
            continue
        x1, y1, x2, y2 = reg.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(trace_mask.shape[1], x2), min(trace_mask.shape[0], y2)
        if x2 - x1 < 20 or y2 - y1 < 15:
            continue
        cleaned_tmp = _mask_ocr_text_inside_box(
            trace_mask[y1:y2, x1:x2], (x1, y1, x2, y2), ocr_lines, px_x, px_y
        )
        sc_tmp = trace_score[y1:y2, x1:x2] if trace_score is not None and trace_score.shape[:2] == trace_mask.shape[:2] else None
        col_key = (getattr(reg, "block_index", 1), x1 // 40)
        col_blank_margins.setdefault(col_key, []).append(_leading_blank_margin(cleaned_tmp, sc_tmp, px_x))
    shared_blank_trim = {k: min(v) for k, v in col_blank_margins.items() if v}

    col_trims: dict[tuple[int, int], list[int]] = {}
    for reg in regions:
        if reg.is_rhythm_strip or reg.is_median_beat or reg.source == "median_block":
            continue
        x1, y1, x2, y2 = reg.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(trace_mask.shape[1], x2), min(trace_mask.shape[0], y2)
        if x2 - x1 < 20 or y2 - y1 < 15:
            continue
        cleaned_tmp = _mask_ocr_text_inside_box(
            trace_mask[y1:y2, x1:x2], (x1, y1, x2, y2), ocr_lines, px_x, px_y
        )
        col_key = (getattr(reg, "block_index", 1), x1 // 40)
        bt = shared_blank_trim.get(col_key, 0)
        if bt > 0 and (cleaned_tmp.shape[1] - bt) > 30:
            cleaned_tmp = cleaned_tmp[:, bt:]
        lt = _trim_calibration_pulse_left(cleaned_tmp, px_x, px_y)
        if lt > 0 and (cleaned_tmp.shape[1] - lt) > 20:
            col_trims.setdefault(col_key, []).append(bt + lt)

    shared_col_trim = {k: int(np.median(v)) for k, v in col_trims.items() if v}

    for reg in regions:
        x1, y1, x2, y2 = reg.bbox
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(trace_mask.shape[1], x2)
        y2 = min(trace_mask.shape[0], y2)
        if x2 - x1 < 20 or y2 - y1 < 15:
            continue

        box = trace_mask[y1:y2, x1:x2]
        raw_ink = int((box > 0).sum())
        non_lead_ocr = [
            ln
            for ln in ocr_lines
            if ln.center_x >= x1 and ln.center_x <= x2 and ln.center_y >= y1 and ln.center_y <= y2
            and len(ln.text.strip()) >= 3
            and normalize_lead_token(ln.text) is None
            and not any(tok in ln.text.lower() for tok in ("mm/s", "mm/mv", "cm/mv", "hz"))
            and (ln.bbox[3] - ln.bbox[1]) <= (y2 - y1) * 0.50
        ]
        cleaned_box = _mask_ocr_text_inside_box(box, (x1, y1, x2, y2), ocr_lines, px_x, px_y)
        cleaned_box = _mask_label_glyph_boxes(
            cleaned_box,
            (x1, y1, x2, y2),
            reg.label_bbox,
            detected_labels,
            px_x,
            px_y,
        )

        rem_ink = int((cleaned_box > 0).sum())
        erased_frac = 1.0 - (rem_ink / max(raw_ink, 1))
        box_sc = (
            trace_score[y1:y2, x1:x2]
            if trace_score is not None and trace_score.shape[:2] == trace_mask.shape[:2]
            else None
        )
        col_key = (getattr(reg, "block_index", 1), x1 // 40)
        x1_eff = x1
        if not reg.is_rhythm_strip and col_key in shared_col_trim:
            left_trim = shared_col_trim[col_key]
        else:
            bt = (
                _leading_blank_margin(cleaned_box, box_sc, px_x)
                if (reg.is_rhythm_strip or col_key not in shared_blank_trim)
                else shared_blank_trim.get(col_key, 0)
            )
            if bt > 0 and (cleaned_box.shape[1] - bt) > 30:
                cleaned_box = cleaned_box[:, bt:]
                if box_sc is not None:
                    box_sc = box_sc[:, bt:]
                x1_eff_pre = x1 + bt
            else:
                x1_eff_pre = x1
            lt_self = _trim_calibration_pulse_left(cleaned_box, px_x, px_y)
            if lt_self > 0 and (cleaned_box.shape[1] - lt_self) > 20:
                cleaned_box = cleaned_box[:, lt_self:]
                if box_sc is not None:
                    box_sc = box_sc[:, lt_self:]
                x1_eff = x1_eff_pre + lt_self
            else:
                x1_eff = x1_eff_pre
            left_trim = 0
        if left_trim > 0 and (cleaned_box.shape[1] - left_trim) > 20:
            cleaned_box = cleaned_box[:, left_trim:]
            if box_sc is not None:
                box_sc = box_sc[:, left_trim:]
            x1_eff = x1 + left_trim

        cleaned_box = _mask_all_calibration_pulses(cleaned_box, px_x, px_y)

        span_start, span_end = _find_actual_trace_span(cleaned_box, box_score=box_sc, px_per_mm_x=px_x)
        if span_end - span_start >= 20:
            if span_start > 0 and span_start <= int(cleaned_box.shape[1] * 0.45):
                cleaned_box = cleaned_box[:, span_start:span_end]
                if box_sc is not None:
                    box_sc = box_sc[:, span_start:span_end]
                x1_eff += span_start
                x2 = x1_eff + cleaned_box.shape[1]
            else:
                cleaned_box = cleaned_box[:, :span_end]
                if box_sc is not None:
                    box_sc = box_sc[:, :span_end]
                x2 = x1_eff + span_end

        base_y_est, _ = _estimate_baseline_y(cleaned_box, box_score=box_sc)
        ys_rel, valid_frac, (yl_arr, yr_arr, steep_arr) = _trace_column_viterbi(
            cleaned_box,
            box_score=box_sc,
            px_per_mm_x=px_x,
            px_per_mm_y=px_y,
            allow_edge_interp=False,
            return_steep_meta=True,
        )
        ys_rel, trim_s, trim_e, lead_gaps_rel = _trim_to_continuous_span(ys_rel, px_x)
        if trim_e - trim_s >= 20 and (trim_s > 0 or trim_e < len(ys_rel)):
            cleaned_box = cleaned_box[:, trim_s:trim_e]
            if box_sc is not None:
                box_sc = box_sc[:, trim_s:trim_e]
            ys_rel = ys_rel[trim_s:trim_e]
            yl_arr = yl_arr[trim_s:trim_e]
            yr_arr = yr_arr[trim_s:trim_e]
            steep_arr = steep_arr[trim_s:trim_e]
            x1_eff += trim_s
            x2 = x1_eff + len(ys_rel)
            lead_gaps_rel = [
                {
                    "start_col": g["start_col"] - trim_s,
                    "end_col": g["end_col"] - trim_s,
                    "start_x": int(x1_eff + g["start_col"] - trim_s),
                    "end_x": int(x1_eff + g["end_col"] - trim_s),
                    "width_px": g["width_px"],
                }
                for g in lead_gaps_rel
            ]
        else:
            lead_gaps_rel = [
                {
                    "start_col": g["start_col"],
                    "end_col": g["end_col"],
                    "start_x": int(x1_eff + g["start_col"]),
                    "end_x": int(x1_eff + g["end_col"]),
                    "width_px": g["width_px"],
                }
                for g in lead_gaps_rel
            ]

        fin_mask_rel = np.isfinite(ys_rel)
        if int(fin_mask_rel.sum()) < 20:
            continue
        ys_fin_vals = ys_rel[fin_mask_rel]
        amp_range_px = float(np.percentile(ys_fin_vals, 95) - np.percentile(ys_fin_vals, 5))
        vpp_px = float(np.percentile(ys_fin_vals, 99.5) - np.percentile(ys_fin_vals, 0.5))
        valid_frac = float(fin_mask_rel.mean())

        if valid_frac < 0.35:
            continue
        if vpp_px < 4.0 and amp_range_px < 2.0:
            continue
        if len(non_lead_ocr) >= 4 and (valid_frac < 0.62 or erased_frac > 0.22):
            continue
        stamp_frac = float((stamp_mask[y1:y2, x1_eff:x2] > 0).mean())

        baseline_px = float(np.nanmedian(ys_rel))
        gain = (calibration.chest_gain_mm_mv if reg.is_chest_lead else calibration.limb_gain_mm_mv) * max(calibration.zoom_factor, 1.0)
        mv_per_px = 1.0 / max(px_y * gain, 1e-6)
        raw_mv_sparse = (baseline_px - ys_rel) * mv_per_px

        width_px = cleaned_box.shape[1]
        # Interpolate across any internal NaN gaps strictly for FFT resampling, then restore large gap NaNs
        raw_mv_interp = np.interp(
            np.arange(width_px, dtype=np.float32),
            np.where(fin_mask_rel)[0],
            raw_mv_sparse[fin_mask_rel],
        ).astype(np.float32)

        duration_s = width_px / max(px_x * speed, 1e-6)
        n_samples = max(50, int(round(duration_s * target_fs_hz)))
        sig_500 = resample(raw_mv_interp, n_samples).astype(np.float32)
        if not fin_mask_rel.all():
            nan_resamp = np.interp(
                np.linspace(0, max(1, width_px - 1), n_samples),
                np.arange(width_px, dtype=np.float32),
                fin_mask_rel.astype(np.float32),
            ) < 0.5
            sig_500[nan_resamp] = np.nan

        is_med = bool(getattr(reg, "is_median_beat", False) or reg.source == "median_block")
        poly_xs_abs, poly_ys_abs = _build_ordered_polyline(
            ys_rel,
            yl_arr,
            yr_arr,
            steep_arr,
            x_offset=float(x1_eff),
            y_offset=float(y1),
            y_min_clip=float(y1),
            y_max_clip=float(y2 - 1),
        )
        if is_med:
            median_signals_mv[reg.lead_name] = sig_500
            median_trace_px_paths[reg.lead_name] = (poly_xs_abs, poly_ys_abs)
        else:
            signals_mv[reg.lead_name] = sig_500
            trace_px_paths[reg.lead_name] = (poly_xs_abs, poly_ys_abs)

        poly_xs_rel, poly_ys_rel = _build_ordered_polyline(ys_rel, yl_arr, yr_arr, steep_arr)
        prec, cov = _compute_mask_precision_coverage(
            poly_xs_rel, poly_ys_rel, cleaned_box, base_y_est, px_x, px_y
        )
        max_vert_mm = _max_vertical_segment_mm(poly_xs_rel, poly_ys_rel, px_y)
        lead_fail_reasons: list[str] = []
        if not is_med:
            if cov < 0.85:
                lead_fail_reasons.append(f"Coverage below 85% ({cov * 100:.1f}%)")
            if max_vert_mm > 15.0:
                lead_fail_reasons.append(f"Vertical trace segment > 15 mm ({max_vert_mm:.1f} mm)")
        lead_status = "failed" if lead_fail_reasons else "ok"

        snr_db, snr_est = _compute_lead_snr_db(sig_500)
        sig_q = min(1.0, valid_frac) * (1.0 - min(0.4, stamp_frac))
        det_src = (
            reg.source
            if reg.source in ("ocr", "ocr_retry", "template_match", "layout_fitted")
            else ("ocr" if not reg.inferred else "inferred")
        )
        label_factor = (
            0.74
            if det_src == "layout_fitted"
            else (0.60 if reg.inferred else min(1.0, max(0.75, float(reg.confidence))))
        )
        lead_conf = round(float(np.clip(label_factor * (0.45 + 0.55 * sig_q), 0.10, 0.99)), 3)
        meta_entry = {
            "start_x_abs": int(x1_eff),
            "end_x_abs": int(x1_eff + width_px),
            "precision": prec,
            "coverage": cov,
            "max_vertical_seg_mm": max_vert_mm,
            "status": lead_status,
            "gap_count": len(lead_gaps_rel),
            "gaps": lead_gaps_rel,
            "winning_method": "single_dp",
            "is_median_beat": is_med,
            "candidate_lead": getattr(reg, "candidate_lead", None),
        }
        if not is_med:
            trace_metadata[reg.lead_name] = meta_entry
        q_item = LeadQualityMetrics(
            lead_name=reg.lead_name,
            valid_fraction=round(valid_frac, 3),
            snr_estimate=snr_est,
            snr_db=snr_db,
            stamp_occluded_fraction=round(stamp_frac, 3),
            signal_length_samples=n_samples,
            region_bbox=reg.bbox,
            label_bbox=reg.label_bbox,
            inferred=reg.inferred,
            detection_source=det_src,
            confidence=lead_conf,
            block_index=getattr(reg, "block_index", 1),
            start_col=int(x1_eff - x1),
            end_col=int((x1_eff - x1) + width_px),
            start_x_abs=int(x1_eff),
            end_x_abs=int(x1_eff + width_px),
            precision=prec,
            coverage=cov,
            gap_count=len(lead_gaps_rel),
            gaps=lead_gaps_rel,
            winning_method="single_dp",
            segment_methods=[],
            is_rhythm_strip=bool(reg.is_rhythm_strip),
            is_median_beat=is_med,
            candidate_lead=getattr(reg, "candidate_lead", None),
            max_vertical_seg_mm=max_vert_mm,
            status=lead_status,
            needs_review=bool(lead_fail_reasons),
            review_reasons=lead_fail_reasons,
        )
        if is_med:
            median_qualities.append(q_item)
        else:
            qualities.append(q_item)

    # Time-groups per layout & Einthoven's Law Check (only inside simultaneous {I, II, III} group, high-pass QRS windows only)
    layout_code_cal = getattr(calibration, "layout_type", "") or ""
    time_groups, einthoven_applicable = compute_time_groups(regions, layout_code=layout_code_cal)
    e_corr, e_rmse = None, None
    if einthoven_applicable:
        sim_triples: list[tuple[str, str, str]] = []
        for grp in time_groups:
            by_base = {n.split("_block")[0]: n for n in grp}
            if {"I", "II", "III"}.issubset(by_base.keys()):
                sim_triples.append((by_base["I"], by_base["II"], by_base["III"]))
        for k1, k2, k3 in sim_triples:
            if k1 in signals_mv and k2 in signals_mv and k3 in signals_mv:
                m1, m2, m3 = trace_metadata.get(k1, {}), trace_metadata.get(k2, {}), trace_metadata.get(k3, {})
                sx1, ex1 = int(m1.get("start_x_abs", 0)), int(m1.get("end_x_abs", 0))
                sx2, ex2 = int(m2.get("start_x_abs", 0)), int(m2.get("end_x_abs", 0))
                sx3, ex3 = int(m3.get("start_x_abs", 0)), int(m3.get("end_x_abs", 0))
                ov_s = max(sx1, sx2, sx3)
                ov_e = min(ex1, ex2, ex3)

                def _slice_overlap(sig: np.ndarray, sx: int, ex: int) -> np.ndarray:
                    if ex <= sx or ov_e <= ov_s or sig.size < 20:
                        return sig
                    f = np.isfinite(sig)
                    if int(f.sum()) < 20:
                        return np.empty(0, dtype=np.float32)
                    idx = np.arange(sig.size)
                    s_clean = sig if f.all() else np.interp(idx, idx[f], sig[f]).astype(np.float32)
                    t_orig = np.linspace(float(sx), float(ex), s_clean.size)
                    n_ov = max(50, int(round((ov_e - ov_s) / max(float(ex - sx), 1.0) * s_clean.size)))
                    t_ov = np.linspace(float(ov_s), float(ov_e), n_ov)
                    out_ov = np.interp(t_ov, t_orig, s_clean).astype(np.float32)
                    if not f.all():
                        nan_ov = np.interp(t_ov, t_orig, f.astype(np.float32)) < 0.5
                        out_ov[nan_ov] = np.nan
                    return out_ov

                if ov_e - ov_s >= 40:
                    s1 = _slice_overlap(signals_mv[k1], sx1, ex1)
                    s2 = _slice_overlap(signals_mv[k2], sx2, ex2)
                    s3 = _slice_overlap(signals_mv[k3], sx3, ex3)
                else:
                    s1, s2, s3 = signals_mv[k1], signals_mv[k2], signals_mv[k3]

                e_corr, e_rmse = _highpass_qrs_einthoven(s1, s2, s3, fs_hz=target_fs_hz)
                if e_corr is not None:
                    break

    mean_valid = float(np.mean([q.valid_fraction for q in qualities])) if qualities else 0.0
    lead_cov = min(
        1.0,
        len(
            [
                q
                for q in qualities
                if not q.is_rhythm_strip
                and not q.is_median_beat
                and not q.lead_name.endswith("_RHYTHM")
                and not q.lead_name.endswith("_MEDIAN")
                and "unknown rhythm channel" not in q.lead_name.lower()
            ]
        )
        / 12.0,
    )
    einthoven_bonus = max(0.0, e_corr) if e_corr is not None else 0.65
    overall_q = round(0.45 * mean_valid + 0.35 * lead_cov + 0.20 * einthoven_bonus, 3)

    return DigitizedSignals(
        signals_mv=signals_mv,
        trace_px_paths=trace_px_paths,
        lead_qualities=qualities,
        einthoven_corr=e_corr,
        einthoven_rmse_mv=e_rmse,
        overall_quality_score=overall_q,
        trace_metadata=trace_metadata,
        median_signals_mv=median_signals_mv,
        median_trace_px_paths=median_trace_px_paths,
        median_lead_qualities=median_qualities,
        time_groups=time_groups,
        einthoven_applicable=einthoven_applicable,
    )
