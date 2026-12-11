"""12-lead adaptive block splitter, multi-stage label recovery, valley row locator, and layout detector."""

from __future__ import annotations

from dataclasses import dataclass
import re

import cv2
import numpy as np
from scipy.signal import find_peaks

from app.digitization.label_recovery import recover_labels_by_template_matching
from app.ingestion.ocr_engine import OCRLine, run_retry_ocr_on_crops, run_tiled_ocr_lines
from app.schemas.ecg import DetectedLeadLabel

CANONICAL_LEADS_3X4 = [
    ["I", "aVR", "V1", "V4"],
    ["II", "aVL", "V2", "V5"],
    ["III", "aVF", "V3", "V6"],
]

CANONICAL_LEADS_3X4_CABRERA = [
    ["aVL", "II", "V1", "V4"],
    ["I", "aVF", "V2", "V5"],
    ["-aVR", "III", "V3", "V6"],
]

CANONICAL_LEADS_3X3 = [
    ["I", "aVR", "V1"],
    ["II", "aVL", "V2"],
    ["III", "aVF", "V3"],
]

CANONICAL_LEADS_4X3 = [
    ["I", "II", "III"],
    ["aVR", "aVL", "aVF"],
    ["V1", "V2", "V3"],
    ["V4", "V5", "V6"],
]

CANONICAL_LEADS_4X3_CABRERA = [
    ["aVL", "I", "-aVR"],
    ["II", "aVF", "III"],
    ["V1", "V2", "V3"],
    ["V4", "V5", "V6"],
]

CANONICAL_LEADS_6X2 = [
    ["I", "V1"],
    ["II", "V2"],
    ["III", "V3"],
    ["aVR", "V4"],
    ["aVL", "V5"],
    ["aVF", "V6"],
]

CANONICAL_LEADS_6X2_CABRERA = [
    ["aVL", "V1"],
    ["I", "V2"],
    ["-aVR", "V3"],
    ["II", "V4"],
    ["aVF", "V5"],
    ["III", "V6"],
]

ALL_12_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
ALL_12_LEADS_CABRERA = ("aVL", "I", "-aVR", "II", "aVF", "III", "V1", "V2", "V3", "V4", "V5", "V6")

CANONICAL_LEADS_12X1 = [[lead] for lead in ALL_12_LEADS]
CANONICAL_LEADS_12X1_CABRERA = [[lead] for lead in ALL_12_LEADS_CABRERA]

_LEAD_INDEX = {lead: idx for idx, lead in enumerate(ALL_12_LEADS)}

_LAYOUT_DISPLAY_NAMES = {
    "3x4": "3x4",
    "3x4+1": "3x4 + rhythm strip",
    "3x4+2": "3x4 + 2 rhythm",
    "3x4+3": "3x4 + 3 rhythm",
    "3x4_cabrera": "3x4 (Cabrera)",
    "3x4_cabrera+1": "3x4 + rhythm strip (Cabrera)",
    "3x4_cabrera+3": "3x4 + 3 rhythm (Cabrera)",
    "4x3": "4x3",
    "4x3+1": "4x3 + rhythm strip",
    "4x3_cabrera": "4x3 (Cabrera)",
    "4x3_cabrera+1": "4x3 + rhythm strip (Cabrera)",
    "6x2": "6x2",
    "6x2+1": "6x2 + rhythm strip",
    "6x2_cabrera": "6x2 (Cabrera)",
    "6x2_cabrera+1": "6x2 + rhythm strip (Cabrera)",
    "12x1": "12x1",
    "12x1_cabrera": "12x1 (Cabrera)",
    "3x3": "sequential",
    "3x3+1": "sequential",
    "3x1+1": "sequential",
    "sequential": "sequential",
    "other": "other",
}

_COMPOUND_LEAD_PREFIX_RE = re.compile(
    r"^(?:\*?\s*)?([\-–−]?\s*aVR|aVL|aVF|aVi|aVe|V[1-6]|III|II|I)(?:\s+(?:\d+(?:\.\d+)?\s*mm/m?[vVsS]|AUTO|rhythm|lead)|\s*[:\-]\s*(?:\d+\s*mm|rhythm)|\s*$)"
)

_TOKEN_MAP = {
    "i": "I",
    "ii": "II",
    "iii": "III",
    "avr": "aVR",
    "-avr": "-aVR",
    "avl": "aVL",
    "avi": "aVL",
    "avf": "aVF",
    "ave": "aVF",
    "avp": "aVF",
    "v1": "V1",
    "v2": "V2",
    "v3": "V3",
    "v4": "V4",
    "v5": "V5",
    "v6": "V6",
}


def format_detected_layout(layout_code: str) -> str:
    """Map internal layout code to user-facing adaptive layout descriptor."""
    if layout_code.startswith("multi:"):
        return layout_code.removeprefix("multi:")
    return _LAYOUT_DISPLAY_NAMES.get(layout_code, "other")


@dataclass
class LeadRegion:
    lead_name: str
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    is_rhythm_strip: bool = False
    is_chest_lead: bool = False
    is_median_beat: bool = False
    candidate_lead: str | None = None
    source: str = "layout_prior"
    confidence: float = 0.5
    inferred: bool = False
    label_bbox: tuple[int, int, int, int] | None = None
    label_ocr_confidence: float | None = None
    block_index: int = 1


def normalize_lead_token(text: str) -> str | None:
    """Normalize noisy OCR lead labels like 'aVr', '*V1', '-aVR', 'aVi' into canonical lead.

    Strictly rejects digits ('1', '11') and bar characters ('|', '||') to avoid table/line noise.
    """
    raw = text.strip().replace("–", "-").replace("−", "-")
    if not raw:
        return None
    has_neg_avr = bool(re.match(r"^\s*-\s*avr\b", raw, flags=re.IGNORECASE))
    cleaned = raw.lstrip("*•·.:;'\"-").rstrip(":;.,*'\"").strip()
    if not cleaned or len(cleaned) > 7:
        return None
    low = cleaned.lower().replace(" ", "")
    if has_neg_avr and low == "avr":
        return "-aVR"
    if low in _TOKEN_MAP:
        return _TOKEN_MAP[low]
    m = re.match(r"^(avr|avl|avi|avf|ave|avp|v[1-6]|iii|ii)$", low)
    if m:
        return _TOKEN_MAP[m.group(1)]
    return None


def extract_lead_token(text: str) -> str | None:
    """Normalize isolated or calibration-prefixed ECG lead labels (e.g. 'II 10mm/mV' -> 'II')."""
    tok = normalize_lead_token(text)
    if tok is not None:
        return tok
    m = _COMPOUND_LEAD_PREFIX_RE.match(text.strip())
    if m:
        return normalize_lead_token(m.group(1))
    return None


def _suppress_non_lead_text(trace_mask: np.ndarray, ocr_lines: list[OCRLine]) -> np.ndarray:
    """Erase header/table/footer text lines before finding waveform row & column bands."""
    h, w = trace_mask.shape[:2]
    clean = trace_mask.copy()
    for line in ocr_lines:
        if extract_lead_token(line.text) is not None:
            continue
        x1, y1, x2, y2 = line.bbox
        if (y2 - y1) > h * 0.10:
            continue
        if len(line.text.strip()) >= 2:
            pad = 4
            clean[max(0, y1 - pad) : min(h, y2 + pad), max(0, x1 - pad) : min(w, x2 + pad)] = 0
    return clean


def _right_table_x_cutoff(
    ocr_lines: list[OCRLine] | None,
    h: int,
    w: int,
    inner_x1: int,
    y_lo: int,
    y_hi: int,
) -> int | None:
    """Detect X start of right-side demographic/measurement tables so they do not dilute ECG projection peaks."""
    if ocr_lines is None:
        return None
    right_nl = [
        ln
        for ln in ocr_lines
        if ln.bbox[0] >= int(w * 0.55)
        and ln.bbox[2] <= w
        and y_lo <= ln.center_y <= y_hi
        and len(ln.text.strip()) >= 3
        and normalize_lead_token(ln.text) is None
    ]
    if len(right_nl) < 6:
        return None
    tbl_x0 = int(np.percentile(sorted(ln.bbox[0] for ln in right_nl), 10))
    t_ys = sorted(ln.center_y for ln in right_nl if ln.bbox[0] >= tbl_x0 - 10)
    tiers = 1
    prev_y = t_ys[0]
    for yy in t_ys[1:]:
        if yy - prev_y > 18:
            tiers += 1
            prev_y = yy
    has_lead_right = any(
        extract_lead_token(ln.text) is not None and ln.center_x >= tbl_x0 and y_lo <= ln.center_y <= y_hi
        for ln in ocr_lines
    )
    if not has_lead_right and tiers >= 3 and len(t_ys) >= 6 and tbl_x0 > inner_x1 + int(w * 0.25):
        return tbl_x0
    return None


def _find_waveform_zone(
    clean_mask: np.ndarray,
    ocr_lines: list[OCRLine] | None = None,
) -> tuple[int, int, int, int]:
    """Locate active waveform grid zone, excluding border noise and non-waveform report tables."""
    h, w = clean_mask.shape[:2]
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(45, w // 22), 1))
    wave_only = cv2.subtract(clean_mask, cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, horiz_k))

    inner_x1, inner_x2 = int(w * 0.03), int(w * 0.97)
    wave_x2 = inner_x2
    tbl_x0 = _right_table_x_cutoff(ocr_lines, h, w, inner_x1, int(h * 0.10), int(h * 0.88))
    if tbl_x0 is not None:
        wave_x2 = min(wave_x2, max(inner_x1 + 120, tbl_x0 - 8))

    row_sum = (wave_only[:, inner_x1:wave_x2] > 0).mean(axis=1)
    k = max(5, h // 120)
    smooth = np.convolve(row_sum, np.ones(k) / k, mode="same")
    peaks, _ = find_peaks(smooth, height=max(0.010, float(smooth.max()) * 0.28), distance=max(25, h // 13))

    top_bound = int(h * 0.14) if h >= w * 0.55 else int(h * 0.10)
    cand_peaks = [int(p) for p in peaks if top_bound <= p <= int(h * 0.94)]

    valid_peaks: list[int] = []
    half_band = max(14, h // 26)
    sw = max(30, wave_x2 - inner_x1)
    t1, t2 = sw // 3, (2 * sw) // 3
    for p in cand_peaks:
        ya, yb = max(0, p - half_band), min(h, p + half_band)
        band = wave_only[ya:yb, inner_x1:wave_x2]
        thirds_active = sum(
            1 for seg in (band[:, :t1], band[:, t1:t2], band[:, t2:]) if (seg > 0).mean() > 0.008
        )
        if thirds_active < 1:
            continue
        if ocr_lines is not None:
            nl_in_band = sum(
                1
                for ln in ocr_lines
                if ya <= ln.center_y <= yb
                and len(ln.text.strip()) >= 3
                and normalize_lead_token(ln.text) is None
            )
            if nl_in_band >= 5 and thirds_active <= 2:
                continue
            if nl_in_band >= 6:
                continue
        valid_peaks.append(p)

    if len(valid_peaks) >= 4 and ocr_lines is not None:
        p0 = valid_peaks[0]
        header_overlap = any(
            abs(ln.center_y - p0) <= half_band and any(t in ln.text.lower() for t in ("mm/mv", "mm/s", "auto", "id:"))
            for ln in ocr_lines
        )
        rest_med = float(np.median([smooth[p] for p in valid_peaks[1:]]))
        if header_overlap and float(smooth[p0]) < rest_med * 0.65:
            valid_peaks.pop(0)

    if len(valid_peaks) >= 4:
        first_diffs = np.diff(valid_peaks[:4])
        med_step = float(np.median(first_diffs)) if first_diffs.size else h * 0.14
        while len(valid_peaks) >= 4:
            last_p = valid_peaks[-1]
            ya, yb = max(0, last_p - half_band), min(h, last_p + half_band)
            band = wave_only[ya:yb, inner_x1:wave_x2]
            seg_dens = [(seg > 0).mean() for seg in (band[:, :t1], band[:, t1:t2], band[:, t2:])]
            thirds_last = sum(1 for d in seg_dens if d > 0.008)
            if ((last_p - valid_peaks[-2]) > med_step * 1.45 and thirds_last < 3) or (
                max(seg_dens) > max(1e-4, min(seg_dens)) * 4.5 and sum(1 for d in seg_dens if d > 0.01) < 2
            ):
                valid_peaks.pop()
            else:
                break

    if len(valid_peaks) >= 3:
        diffs = np.diff(valid_peaks)
        step = int(np.median(diffs)) if diffs.size > 0 else int(h * 0.16)
        y_min = max(int(h * 0.04) if h < w * 0.55 else int(h * 0.10), valid_peaks[0] - step // 2)
        y_max = min(int(h * 0.96), valid_peaks[-1] + step // 2)
    else:
        min_r = int(h * 0.06) if h < w * 0.55 else int(h * 0.12)
        active_rows = np.where((row_sum > 0.003) & (np.arange(h) > min_r) & (np.arange(h) < int(h * 0.95)))[0]
        if active_rows.size < 20:
            return inner_x1, int(h * 0.22), inner_x2, int(h * 0.88)
        y_min = max(min_r, int(active_rows[0]) - 15)
        y_max = min(int(h * 0.95), int(active_rows[-1]) + 15)

    if ocr_lines is not None:
        lead_bots = [
            ln.bbox[3]
            for ln in ocr_lines
            if top_bound <= ln.center_y <= int(h * 0.88) and extract_lead_token(ln.text) is not None
        ]
        if lead_bots:
            y_max = max(y_max, min(int(h * 0.95), max(lead_bots) + int(h * 0.08)))

    if ocr_lines is not None and y_max > y_min + 60:
        bot_table_lines = [
            ln
            for ln in ocr_lines
            if ln.center_y > y_min + 0.55 * (y_max - y_min)
            and ln.center_y <= y_max + 25
            and len(ln.text.strip()) >= 4
            and normalize_lead_token(ln.text) is None
            and ln.bbox[0] < w * 0.42
            and not any(tok in ln.text.lower() for tok in ("mm/mv", "mm/s", "hz"))
        ]
        if len(bot_table_lines) >= 4:
            bot_sorted = sorted(bot_table_lines, key=lambda ln: ln.center_y)
            tiers: list[list[OCRLine]] = []
            min_tier_gap = max(8, h // 150)
            for ln in bot_sorted:
                if not tiers or (ln.center_y - tiers[-1][0].center_y) > min_tier_gap:
                    tiers.append([ln])
                else:
                    tiers[-1].append(ln)
            if len(tiers) >= 4:
                first_tbl_y = min(ln.bbox[1] for ln in tiers[0])
                has_lead_below = any(
                    normalize_lead_token(ln.text) is not None and ln.center_y >= first_tbl_y
                    for ln in ocr_lines
                )
                if not has_lead_below and first_tbl_y > y_min + int(h * 0.35):
                    y_max = min(y_max, max(y_min + 60, first_tbl_y - max(3, int(h * 0.002))))

    col_sum = (wave_only[y_min:y_max, inner_x1:inner_x2] > 0).mean(axis=0)
    col_sum = np.where(col_sum > 0.42, 0.0, col_sum)
    ck = max(5, (inner_x2 - inner_x1) // 160)
    col_smooth = np.convolve(col_sum, np.ones(ck) / ck, mode="same")
    active_cols = np.where(col_smooth > 0.010)[0]
    if active_cols.size >= 40:
        left_idx = int(active_cols[0])
        right_idx = int(active_cols[-1])
        col_w = inner_x2 - inner_x1
        min_gap = max(24, col_w // 65)
        left_limit = min(len(col_smooth) - 1, int(col_w * 0.09))
        troughs_l = np.where(col_smooth[:left_limit] <= 0.0055)[0]
        if troughs_l.size > 0:
            after_trough = active_cols[active_cols > int(troughs_l[-1])]
            if after_trough.size >= 40 and (int(after_trough[0]) - left_idx) >= min_gap:
                gap_span = col_smooth[left_idx : int(after_trough[0])]
                if (
                    int((gap_span <= 0.0055).sum()) >= min_gap
                    and float(col_sum[left_idx : int(troughs_l[-1])].max(initial=0.0)) < 0.12
                ):
                    left_idx = int(after_trough[0])
        right_limit = max(0, len(col_smooth) - int(col_w * 0.10))
        troughs_r = np.where(col_smooth[right_limit:] <= 0.0055)[0]
        if troughs_r.size > 0:
            first_tr = right_limit + int(troughs_r[0])
            before_trough = active_cols[active_cols < first_tr]
            if before_trough.size >= 40:
                gap_span = col_smooth[int(before_trough[-1]) : right_idx + 1]
                if int((gap_span <= 0.0055).sum()) >= min_gap:
                    right_idx = int(before_trough[-1])
        x_min = max(inner_x1, inner_x1 + left_idx)
        x_max = min(inner_x2, inner_x1 + right_idx + 1)
    else:
        active_raw = np.where(col_sum > 0.004)[0]
        if active_raw.size >= 40:
            x_min = max(inner_x1, inner_x1 + int(active_raw[0]))
            x_max = min(inner_x2, inner_x1 + int(active_raw[-1]) + 1)
        else:
            x_min, x_max = inner_x1, inner_x2

    tbl_final = _right_table_x_cutoff(ocr_lines, h, w, x_min, y_min, y_max)
    if tbl_final is not None and tbl_final > x_min + int(w * 0.25):
        x_max = min(x_max, max(x_min + 100, tbl_final - 8))

    return x_min, y_min, x_max, y_max


def _valley_split_between_baselines(
    smooth_row: np.ndarray,
    y_offset: int,
    p_upper: int,
    p_lower: int,
) -> int:
    """Find horizontal projection valley between two adjacent row baselines (zero fixed-height assumptions)."""
    gap = p_lower - p_upper
    if gap <= 8:
        return (p_upper + p_lower) // 2
    rel_u = p_upper - y_offset
    rel_l = p_lower - y_offset
    va = max(rel_u + max(2, int(round(0.22 * gap))), 0)
    vb = min(rel_l - max(2, int(round(0.22 * gap))) + 1, len(smooth_row))
    if vb <= va:
        return (p_upper + p_lower) // 2
    seg = smooth_row[va:vb]
    min_v = float(np.min(seg))
    near_min = np.where(seg <= min_v + max(0.0015, min_v * 0.15))[0]
    chosen_rel = va + int(round(float(np.median(near_min)))) if near_min.size else (va + int(np.argmin(seg)))
    return int(np.clip(y_offset + chosen_rel, p_upper + 2, p_lower - 2))


def _detect_row_bands_with_baselines(
    trace_mask: np.ndarray,
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
    expected_rows: int = 3,
) -> tuple[list[tuple[int, int]], list[int]] | None:
    """Detect baseline peaks and non-overlapping valley-clamped vertical row bands."""
    sub = trace_mask[y_min:y_max, x_min:x_max]
    if sub.size == 0 or sub.shape[0] < 20 or sub.shape[1] < 20:
        return None
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, sub.shape[1] // 22), 1))
    sub_wave = cv2.subtract(sub, cv2.morphologyEx(sub, cv2.MORPH_OPEN, horiz_k))
    row_density = (sub_wave > 0).mean(axis=1)
    k = max(5, sub.shape[0] // 80)
    smooth = np.convolve(row_density, np.ones(k) / k, mode="same")
    min_dist = max(25, sub.shape[0] // (expected_rows + 2))
    peaks, _ = find_peaks(smooth, height=max(0.01, float(smooth.max()) * 0.22), distance=min_dist)
    if len(peaks) < expected_rows:
        return None
    peaks_sorted = sorted([int(p) + y_min for p in peaks])
    if len(peaks_sorted) > expected_rows:
        rest_med = float(np.median([smooth[p - y_min] for p in peaks_sorted[1:]]))
        if float(smooth[peaks_sorted[0] - y_min]) < rest_med * 0.48:
            peaks_sorted.pop(0)
    if len(peaks_sorted) > expected_rows and len(peaks_sorted) >= 3:
        first_step = float(np.median(np.diff(peaks_sorted[:-1])))
        if (peaks_sorted[-1] - peaks_sorted[-2]) > first_step * 1.42:
            peaks_sorted.pop()
    if len(peaks_sorted) > expected_rows:
        top_k = sorted(peaks_sorted, key=lambda p: float(smooth[p - y_min]), reverse=True)[:expected_rows]
        peaks_sorted = sorted(top_k)
    peaks_sorted = peaks_sorted[:expected_rows]

    # Compute exact valley splits strictly between adjacent row baselines -> zero overlap!
    splits = [
        _valley_split_between_baselines(smooth, y_min, peaks_sorted[i], peaks_sorted[i + 1])
        for i in range(len(peaks_sorted) - 1)
    ]
    med_step = int(np.median(np.diff(peaks_sorted))) if len(peaks_sorted) >= 2 else (y_max - y_min) // expected_rows
    bounds: list[tuple[int, int]] = []
    for idx, p in enumerate(peaks_sorted):
        top = max(y_min, p - med_step // 2) if idx == 0 else splits[idx - 1]
        bot = min(y_max, p + med_step // 2) if idx == len(peaks_sorted) - 1 else splits[idx]
        bounds.append((int(top), int(max(top + 8, bot))))

    # Enforce strict non-overlapping invariant across neighboring row bounds
    for idx in range(len(bounds) - 1):
        if bounds[idx][1] > bounds[idx + 1][0]:
            mid = (bounds[idx][1] + bounds[idx + 1][0]) // 2
            bounds[idx] = (bounds[idx][0], mid)
            bounds[idx + 1] = (mid, bounds[idx + 1][1])

    return bounds, peaks_sorted


def _detect_row_bands_from_ink(
    trace_mask: np.ndarray,
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
    expected_rows: int = 3,
) -> list[tuple[int, int]] | None:
    """Detect exact non-overlapping waveform row bands using horizontal projection valleys."""
    res = _detect_row_bands_with_baselines(trace_mask, x_min, y_min, x_max, y_max, expected_rows=expected_rows)
    return res[0] if res is not None else None


def _cluster_positions(vals: list[float], tol: float) -> list[float]:
    """Cluster sorted 1D coordinates and return cluster centroids."""
    if not vals:
        return []
    clusters: list[list[float]] = []
    for v in sorted(vals):
        if not clusters or abs(v - float(np.mean(clusters[-1]))) > tol:
            clusters.append([v])
        else:
            clusters[-1].append(v)
    return [float(np.mean(c)) for c in clusters]


def _collect_labels_from_lines(
    lines: list[OCRLine],
    zone: tuple[int, int, int, int],
    h: int,
    w: int,
    source: str,
) -> list[DetectedLeadLabel]:
    x_min, y_min, x_max, y_max = zone
    top_cut = max(h * (0.04 if h < w * 0.55 else 0.06), float(y_min) - h * 0.06)
    min_lbl_h = max(8, int(h * 0.005))
    out: list[DetectedLeadLabel] = []
    for line in lines:
        if line.center_y < top_cut or line.center_y > min(h * 0.96, y_max + h * 0.04):
            continue
        if line.center_x < x_min - w * 0.03 or line.center_x > x_max + w * 0.03:
            continue
        if line.width > w * 0.26 or line.height > h * 0.10 or line.height < min_lbl_h:
            continue
        if source == "ocr_retry":
            if line.confidence < 0.62:
                continue
            # Reject single/punctuation-speck false positives on noisy upscaled crops (e.g. 'i:', 'V2' low conf)
            if len(line.text.strip()) <= 2 and any(ch in line.text for ch in ":;.,-") and line.confidence < 0.85:
                continue
        tok = extract_lead_token(line.text)
        if tok is not None:
            if source == "ocr_retry" and tok == "I" and line.confidence < 0.78:
                continue
            out.append(
                DetectedLeadLabel(
                    lead_name=tok,
                    bbox=line.bbox,
                    ocr_confidence=round(float(line.confidence), 3),
                    raw_text=line.text,
                    source=source,
                )
            )
    return out


def _dedupe_labels(candidates: list[DetectedLeadLabel], h: int, w: int) -> list[DetectedLeadLabel]:
    dx_tol = max(22.0, w * 0.035)
    dy_tol = max(16.0, h * 0.035)
    # Prefer true OCR over retry over template match on identical spots
    prio = {"ocr": 0, "ocr_retry": 1, "template_match": 2}
    kept: list[DetectedLeadLabel] = []
    for cand in sorted(candidates, key=lambda c: (prio.get(c.source, 3), -c.ocr_confidence)):
        cx = 0.5 * (cand.bbox[0] + cand.bbox[2])
        cy = 0.5 * (cand.bbox[1] + cand.bbox[3])
        if any(
            prev.lead_name == cand.lead_name
            and abs(cx - 0.5 * (prev.bbox[0] + prev.bbox[2])) < dx_tol
            and abs(cy - 0.5 * (prev.bbox[1] + prev.bbox[3])) < dy_tol
            for prev in kept
        ):
            continue
        # Also prevent two different tokens occupying the exact same bounding box
        if any(
            abs(cx - 0.5 * (prev.bbox[0] + prev.bbox[2])) < dx_tol * 0.5
            and abs(cy - 0.5 * (prev.bbox[1] + prev.bbox[3])) < dy_tol * 0.5
            for prev in kept
        ):
            continue
        kept.append(cand)
    kept.sort(key=lambda c: (c.bbox[1], c.bbox[0]))
    return kept


def _build_recovery_search_windows(
    clean_mask: np.ndarray,
    zone: tuple[int, int, int, int],
    existing: list[DetectedLeadLabel],
) -> list[tuple[int, int, int, int]]:
    """Build candidate left-margin and cell-start windows for OCR retry & template matching."""
    x_min, y_min, x_max, y_max = zone
    zw = max(1, x_max - x_min)
    zh = max(1, y_max - y_min)
    h, w = clean_mask.shape[:2]

    col_xs = _cluster_positions([0.5 * (lb.bbox[0] + lb.bbox[2]) for lb in existing], max(32.0, w * 0.055))
    row_ys = _cluster_positions([0.5 * (lb.bbox[1] + lb.bbox[3]) for lb in existing], max(18.0, h * 0.042))

    # Estimate candidate rows from ink if OCR missed rows
    if len(row_ys) < 3:
        for exp_r in (6, 4, 3):
            res = _detect_row_bands_with_baselines(clean_mask, x_min, y_min, x_max, y_max, expected_rows=exp_r)
            if res is not None:
                row_bands = res[0]
                break
        else:
            n_r = 3 if zh < w * 0.55 else 4
            row_bands = [
                (y_min + i * (zh // n_r), y_min + (i + 1) * (zh // n_r) if i + 1 < n_r else y_max)
                for i in range(n_r)
            ]
    else:
        r_step = float(np.median(np.diff(row_ys)))
        row_bands = [
            (max(y_min, int(ry - r_step * 0.55)), min(y_max, int(ry + r_step * 0.55)))
            for ry in row_ys
        ]

    # Estimate candidate columns (standard 1/2/3/4 column starts + left margin)
    col_starts: list[int]
    if len(col_xs) >= 2:
        step_x = float(np.median([d for d in np.diff(col_xs) if d >= w * 0.06] or [zw * 0.25]))
        col_starts = [max(0, int(col_xs[0] - max(24, w * 0.02)))]
        while col_starts[-1] + step_x < x_max - 40 and len(col_starts) < 4:
            col_starts.append(int(col_starts[-1] + step_x))
    else:
        # Try detected vertical divider/column lines or 3-col (4x3+1) vs 4-col (3x4+1) starts
        if len(row_bands) >= 4:
            cw3 = zw // 3
            cw4 = zw // 4
            col_starts = sorted({max(0, x_min - 12), x_min + cw3 - 12, x_min + 2 * cw3 - 12, x_min + cw4 - 12, x_min + 2 * cw4 - 12, x_min + 3 * cw4 - 12})
        else:
            n_c = 4 if zw > zh * 1.15 else 2
            cw = zw // n_c
            col_starts = [max(0, x_min + i * cw - 12) for i in range(n_c)]

    win_w = max(70, int(min(zw * 0.28, (zw / max(1, len(col_starts))) * 0.44)))
    windows: list[tuple[int, int, int, int]] = []
    for ry1, ry2 in row_bands:
        for c_i, cx in enumerate(col_starts):
            wx1 = max(0, cx - int(w * 0.015))
            # For col 0 left margin, cover past blank lead-in + calibration pulse so labels printed after pulse are caught
            cw_eff = max(win_w, int(zw * 0.24)) if c_i == 0 and len(col_starts) >= 3 else win_w
            wx2 = min(w, wx1 + cw_eff)
            windows.append((wx1, max(0, ry1 - 6), wx2, min(h, ry2 + 4)))
    return windows


def detect_lead_labels(
    trace_mask: np.ndarray,
    ocr_lines: list[OCRLine],
    zone: tuple[int, int, int, int] | None = None,
    image_bgr: np.ndarray | None = None,
    enable_recovery: bool = True,
    enable_tiling: bool = True,
) -> list[DetectedLeadLabel]:
    """Detect all printed ECG lead labels via OCR, tiled OCR, 3x upscaled margin OCR & template matching."""
    h, w = trace_mask.shape[:2]
    resolved_zone = zone if zone is not None else (0, 0, w, h)
    candidates = _collect_labels_from_lines(ocr_lines, resolved_zone, h, w, source="ocr")
    kept = _dedupe_labels(candidates, h, w)

    # Pass 2: native-res tiled OCR if < 8 of 12 canonical leads found
    if enable_recovery and enable_tiling and image_bgr is not None and len({c.lead_name for c in kept}) < 8:
        rx1, ry1, rx2, ry2 = resolved_zone
        roi = (
            max(0, rx1 - int(w * 0.03)),
            max(0, int(max(h * 0.04, ry1 - h * 0.06))),
            min(w, rx2 + int(w * 0.03)),
            min(h, ry2 + int(h * 0.04)),
        )
        tiled_lines = run_tiled_ocr_lines(image_bgr, roi=roi)
        candidates.extend(_collect_labels_from_lines(tiled_lines, resolved_zone, h, w, source="ocr"))
        kept = _dedupe_labels(candidates, h, w)

    # Pass 3: 3x upscaled + adaptive-threshold + multi-rotation (-4..+4 deg) row-margin OCR on ORIGINAL image
    if enable_recovery and image_bgr is not None and len({c.lead_name for c in kept}) < 10:
        windows = _build_recovery_search_windows(trace_mask, resolved_zone, kept)
        retry_rois = [
            win
            for win in windows[:20]
            if not any(
                win[0] - 8 <= 0.5 * (lb.bbox[0] + lb.bbox[2]) <= win[2] + 8
                and win[1] - 6 <= 0.5 * (lb.bbox[1] + lb.bbox[3]) <= win[3] + 6
                for lb in kept
            )
        ]
        if retry_rois:
            retry_lines = run_retry_ocr_on_crops(image_bgr, retry_rois[:18], scale=3.0, angles=(0.0, -3.5, 3.5))
            candidates.extend(_collect_labels_from_lines(retry_lines, resolved_zone, h, w, source="ocr_retry"))
            kept = _dedupe_labels(candidates, h, w)

    # Pass 4: multi-font visual template matching on remaining missing cell starts when still < 10 leads
    if enable_recovery and image_bgr is not None and len({c.lead_name for c in kept}) < 10:
        windows = _build_recovery_search_windows(trace_mask, resolved_zone, kept)
        tm_hits = recover_labels_by_template_matching(image_bgr, trace_mask, windows, kept)
        # Filter out spurious middle/right-column 'I' template hits when 'I' does not belong in right half
        tm_hits = [
            lb
            for lb in tm_hits
            if not (lb.lead_name == "I" and 0.5 * (lb.bbox[0] + lb.bbox[2]) > resolved_zone[0] + max(1, resolved_zone[2] - resolved_zone[0]) * 0.35)
        ]
        candidates.extend(tm_hits)
        kept = _dedupe_labels(candidates, h, w)

    return kept


def _separate_rhythm_labels(
    labels: list[DetectedLeadLabel],
    clean_mask: np.ndarray,
    h: int,
    w: int,
    x_min: int,
    x_max: int,
) -> tuple[list[DetectedLeadLabel], list[DetectedLeadLabel]]:
    """Separate 1–3 bottom continuous rhythm-strip labels from main grid labels."""
    if len(labels) < 3:
        return labels, []
    zw = max(1, x_max - x_min)
    row_tol = max(18.0, h * 0.042)
    ys = sorted(0.5 * (lb.bbox[1] + lb.bbox[3]) for lb in labels)
    row_centers = _cluster_positions(ys, row_tol)
    if len(row_centers) < 3:
        return labels, []

    row_buckets: list[list[DetectedLeadLabel]] = [[] for _ in row_centers]
    for lb in labels:
        cy = 0.5 * (lb.bbox[1] + lb.bbox[3])
        r_idx = min(range(len(row_centers)), key=lambda i: abs(row_centers[i] - cy))
        row_buckets[r_idx].append(lb)

    # Walk bottom-up up to 3 rows for full-width stacked rhythm strips (supports +1 and +3 rhythm!)
    rhythm_rows: list[list[DetectedLeadLabel]] = []
    remaining_rows = list(row_buckets)
    remaining_centers = list(row_centers)

    for _ in range(3):
        if len(remaining_rows) <= 3:
            break
        last_row = remaining_rows[-1]
        upper_labels = [lb for row in remaining_rows[:-1] for lb in row]
        upper_names = {lb.lead_name for lb in upper_labels}
        avg_cols_upper = len(upper_labels) / max(1, len(remaining_rows) - 1)
        upper_diffs = np.diff(remaining_centers[:-1])
        med_step = float(np.median(upper_diffs)) if upper_diffs.size > 0 else h * 0.12
        last_gap = remaining_centers[-1] - remaining_centers[-2]

        all_left = all((0.5 * (lb.bbox[0] + lb.bbox[2]) - x_min) <= zw * 0.35 for lb in last_row)
        has_dup = any(lb.lead_name in upper_names for lb in last_row)
        # On 2nd/3rd stacked rhythm strip (+2/+3 rhythm), require explicit duplicate lead name from upper grid
        if rhythm_rows and not has_dup:
            break
        if not (len(last_row) <= 1 and all_left and (avg_cols_upper >= 1.5 or has_dup) and last_gap >= med_step * 0.60):
            break

        is_continuous = has_dup
        if not is_continuous:
            upper_cols = _cluster_positions([0.5 * (lb.bbox[0] + lb.bbox[2]) for lb in upper_labels], max(32.0, w * 0.055))
            ry1 = max(0, int(remaining_centers[-1] - med_step * 0.30))
            ry2 = min(h, int(remaining_centers[-1] + med_step * 0.45))
            is_continuous = True
            if len(upper_cols) >= 2 and ry2 > ry1 + 10:
                x_a = max(x_min, int(upper_cols[0] + (upper_cols[1] - upper_cols[0]) * 0.35))
                x_b = min(x_max, int(upper_cols[1] + 10))
                gap_slice = clean_mask[ry1:ry2, x_a:x_b]
                if gap_slice.size > 0:
                    col_empty = (gap_slice > 0).sum(axis=0) == 0
                    max_blank, cur = 0, 0
                    for emp in col_empty:
                        cur = cur + 1 if emp else 0
                        max_blank = max(max_blank, cur)
                    if max_blank >= max(20, int(w * 0.015)):
                        is_continuous = False

        if not is_continuous:
            break
        rhythm_rows.insert(0, [lb.model_copy(update={"is_rhythm_strip": True}) for lb in last_row])
        remaining_rows.pop()
        remaining_centers.pop()

    if not rhythm_rows:
        return labels, []
    grid_set = [lb for row in remaining_rows for lb in row]
    rhythm_set = [lb for row in rhythm_rows for lb in row]
    return grid_set, rhythm_set


def _expand_missing_columns(
    col_xs: list[float],
    clean_mask: np.ndarray,
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
) -> list[float]:
    """Insert missing left, interior, or right grid columns that carry active ECG ink."""
    zw = max(1, x_max - x_min)
    w = clean_mask.shape[1]
    if len(col_xs) >= 2:
        diffs = [d for d in np.diff(col_xs) if d >= w * 0.07]
        if not diffs:
            return col_xs
        col_step = float(np.median(diffs))
        out = list(col_xs)
        expanded: list[float] = [out[0]]
        for cx in out[1:]:
            gap = cx - expanded[-1]
            if gap >= col_step * 1.65:
                n_steps = max(2, int(round(gap / col_step)))
                for s in range(1, n_steps):
                    expanded.append(expanded[-1] + gap / n_steps)
            expanded.append(cx)
        out = expanded
        while len(out) < 4 and (out[0] - x_min) >= col_step * 0.68:
            lx1 = max(x_min, int(out[0] - col_step - 0.1 * col_step))
            lx2 = max(lx1 + 15, int(out[0] - 0.12 * col_step))
            if (clean_mask[y_min:y_max, lx1:lx2] > 0).mean() > 0.008:
                out.insert(0, max(float(x_min), out[0] - col_step))
            else:
                break
        while len(out) < 4 and (x_max - out[-1]) >= col_step * 1.32:
            rx1 = min(x_max - 15, int(out[-1] + col_step * 0.85))
            if (clean_mask[y_min:y_max, rx1:x_max] > 0).mean() > 0.010:
                out.append(min(float(x_max - col_step * 0.25), out[-1] + col_step))
            else:
                break
        return out
    if len(col_xs) == 1 and zw > w * 0.50:
        return col_xs
    return col_xs


def _score_canonical_grid(
    grid: list[list[DetectedLeadLabel | None]],
    cand_table: list[list[str]],
    is_cabrera: bool = False,
) -> tuple[int, int]:
    matches = 0
    contradictions = 0
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if cell is None:
                continue
            target = cand_table[r][c]
            if cell.lead_name == target or (is_cabrera and target == "-aVR" and cell.lead_name == "aVR"):
                matches += 1
            else:
                contradictions += 1
    return matches, contradictions


def _infer_lead_from_neighbors(
    grid: list[list[DetectedLeadLabel | None]],
    r: int,
    c: int,
    assigned_names: set[str],
) -> str | None:
    """Infer missing lead at (r, c) using neighbor stride in ALL_12_LEADS (never hardcodes grid)."""
    R = len(grid)
    C = len(grid[0]) if R else 0
    v_steps: list[int] = []
    h_steps: list[int] = []
    for cc in range(C):
        col_items = [
            (rr, _LEAD_INDEX[grid[rr][cc].lead_name])
            for rr in range(R)
            if grid[rr][cc] and grid[rr][cc].lead_name in _LEAD_INDEX
        ]
        for (r1, i1), (r2, i2) in zip(col_items, col_items[1:]):
            if r2 > r1 and (i2 - i1) % (r2 - r1) == 0:
                v_steps.append((i2 - i1) // (r2 - r1))
    for rr in range(R):
        row_items = [
            (cc, _LEAD_INDEX[grid[rr][cc].lead_name])
            for cc in range(C)
            if grid[rr][cc] and grid[rr][cc].lead_name in _LEAD_INDEX
        ]
        for (c1, i1), (c2, i2) in zip(row_items, row_items[1:]):
            if c2 > c1 and (i2 - i1) % (c2 - c1) == 0:
                h_steps.append((i2 - i1) // (c2 - c1))

    v_stride = int(np.median(v_steps)) if v_steps else (1 if C > 1 else None)
    h_stride = int(np.median(h_steps)) if h_steps else None

    cands: list[int] = []
    if v_stride is not None:
        for rr in range(R):
            cell = grid[rr][c]
            if cell and cell.lead_name in _LEAD_INDEX:
                idx = _LEAD_INDEX[cell.lead_name] + (r - rr) * v_stride
                if 0 <= idx < len(ALL_12_LEADS):
                    cands.append(idx)
    if h_stride is not None:
        for cc in range(C):
            cell = grid[r][cc]
            if cell and cell.lead_name in _LEAD_INDEX:
                idx = _LEAD_INDEX[cell.lead_name] + (c - cc) * h_stride
                if 0 <= idx < len(ALL_12_LEADS):
                    cands.append(idx)

    if not cands:
        return None
    unique_cands = [ALL_12_LEADS[idx] for idx in cands if ALL_12_LEADS[idx] not in assigned_names]
    if not unique_cands:
        return None
    return max(set(unique_cands), key=unique_cands.count)


def _fallback_ink_grid_regions(
    clean_mask: np.ndarray,
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
    layout_hint: str,
    block_index: int = 1,
) -> tuple[list[LeadRegion], str]:
    """Structure-based fallback ONLY when OCR + retry + template matching find < 2 readable labels."""
    regions: list[LeadRegion] = []
    zw = max(1, x_max - x_min)
    zh = max(1, y_max - y_min)

    if layout_hint == "6x2":
        cw2 = max(30, zw // 2)
        c_bounds = [(x_min, x_min + cw2), (x_min + cw2, x_max)]
        ink_6 = _detect_row_bands_from_ink(clean_mask, x_min, y_min, x_max, y_max, expected_rows=6)
        r_bounds = ink_6 or [
            (y_min + i * max(25, zh // 6), y_min + (i + 1) * max(25, zh // 6) if i < 5 else y_max)
            for i in range(6)
        ]
        for r_idx, row_leads in enumerate(CANONICAL_LEADS_6X2):
            ry1, ry2 = r_bounds[r_idx]
            for c_idx, lname in enumerate(row_leads):
                cx1, cx2 = c_bounds[c_idx]
                regions.append(
                    LeadRegion(
                        lead_name=lname,
                        bbox=(cx1, ry1, cx2, ry2),
                        is_chest_lead=lname.startswith("V"),
                        source="inferred",
                        confidence=0.45,
                        inferred=True,
                        block_index=block_index,
                    )
                )
        return regions, "6x2"

    ink_12 = _detect_row_bands_from_ink(clean_mask, x_min, y_min, x_max, y_max, expected_rows=12)
    if ink_12 is not None and zh > zw * 0.95:
        for r_idx, lname in enumerate(ALL_12_LEADS):
            ry1, ry2 = ink_12[r_idx]
            regions.append(
                LeadRegion(
                    lead_name=lname,
                    bbox=(x_min, ry1, x_max, ry2),
                    is_chest_lead=lname.startswith("V"),
                    source="inferred",
                    confidence=0.45,
                    inferred=True,
                    block_index=block_index,
                )
            )
        return regions, "12x1"

    ink_5 = _detect_row_bands_from_ink(clean_mask, x_min, y_min, x_max, y_max, expected_rows=5)
    if ink_5 is not None:
        c_ys = [0.5 * (a + b) for a, b in ink_5]
        c_diffs = np.diff(c_ys)
        if c_diffs.size == 4 and float(np.mean(c_diffs)) > 20 and (float(np.std(c_diffs)) / float(np.mean(c_diffs))) < 0.25:
            cw3 = max(30, zw // 3)
            cols3 = [(x_min + i * cw3, x_min + (i + 1) * cw3 if i < 2 else x_max) for i in range(3)]
            for r_idx, row_leads in enumerate(CANONICAL_LEADS_4X3):
                ry1, ry2 = ink_5[r_idx]
                for c_idx, lname in enumerate(row_leads):
                    cx1, cx2 = cols3[c_idx]
                    regions.append(
                        LeadRegion(
                            lead_name=lname,
                            bbox=(cx1, ry1, cx2, ry2),
                            is_chest_lead=lname.startswith("V"),
                            source="inferred",
                            confidence=0.45,
                            inferred=True,
                            block_index=block_index,
                        )
                    )
            rhy_y1, rhy_y2 = ink_5[4]
            regions.append(
                LeadRegion(
                    lead_name="unknown rhythm channel",
                    bbox=(x_min, rhy_y1, x_max, rhy_y2),
                    is_rhythm_strip=True,
                    candidate_lead="II",
                    source="inferred",
                    confidence=0.42,
                    inferred=True,
                    block_index=block_index,
                )
            )
            return regions, "4x3+1"

    ink_4 = _detect_row_bands_from_ink(clean_mask, x_min, y_min, x_max, y_max, expected_rows=4)
    ink_3 = _detect_row_bands_from_ink(clean_mask, x_min, y_min, x_max, y_max, expected_rows=3)
    has_rhythm = False
    rhythm_y_split = y_max
    if ink_4 is not None:
        has_rhythm = True
        r_bounds = ink_4[:3]
        rhythm_y_split = ink_4[3][0]
    elif ink_3 is not None:
        r_bounds = ink_3
    else:
        rh = max(30, zh // 3)
        r_bounds = [(y_min + i * rh, y_min + (i + 1) * rh if i < 2 else y_max) for i in range(3)]

    cw4 = max(30, zw // 4)
    cols4 = [(x_min + i * cw4, x_min + (i + 1) * cw4 if i < 3 else x_max) for i in range(4)]
    for r_idx, row_leads in enumerate(CANONICAL_LEADS_3X4):
        ry1, ry2 = r_bounds[r_idx]
        for c_idx, lname in enumerate(row_leads):
            cx1, cx2 = cols4[c_idx]
            regions.append(
                LeadRegion(
                    lead_name=lname,
                    bbox=(cx1, ry1, cx2, ry2),
                    is_chest_lead=lname.startswith("V"),
                    source="inferred",
                    confidence=0.45,
                    inferred=True,
                    block_index=block_index,
                )
            )
    if has_rhythm and y_max - rhythm_y_split > 25:
        regions.append(
            LeadRegion(
                lead_name="unknown rhythm channel",
                bbox=(x_min, rhythm_y_split, x_max, y_max),
                is_rhythm_strip=True,
                candidate_lead="II",
                source="inferred",
                confidence=0.42,
                inferred=True,
                block_index=block_index,
            )
        )
    return regions, ("3x4+1" if has_rhythm else "3x4")


def _split_zone_into_blocks(
    clean_mask: np.ndarray,
    all_labels: list[DetectedLeadLabel],
    zone: tuple[int, int, int, int],
    image_bgr: np.ndarray | None,
) -> list[tuple[tuple[int, int, int, int], list[DetectedLeadLabel], str | None]]:
    """Split a page/panel into independent ECG blocks before layout classification.

    Splits on:
    1. Side-by-side multi-block layout (e.g. left 3-ch strip + right 4x3 median block or repeating left/right labels)
    2. Large horizontal whitespace or grid/background color change separating vertically stacked ECG blocks
    3. Repeating non-rhythm canonical lead labels spanning vertically or horizontally separate blocks
    """
    x_min, y_min, x_max, y_max = zone
    h, w = clean_mask.shape[:2]
    zw = max(1, x_max - x_min)
    zh = max(1, y_max - y_min)

    # 1. Check side-by-side horizontal block split (e.g. left 3ch + right 4x3 median, or repeated left/right leads)
    mid_horiz = [
        lb for lb in all_labels
        if lb.lead_name in ("aVR", "aVL", "aVF", "-aVR")
        and 0.5 * (lb.bbox[0] + lb.bbox[2]) > x_min + int(zw * 0.34)
    ]
    if (
        len({lb.lead_name for lb in mid_horiz}) >= 2
        and (max(0.5 * (lb.bbox[1] + lb.bbox[3]) for lb in mid_horiz) - min(0.5 * (lb.bbox[1] + lb.bbox[3]) for lb in mid_horiz)) < h * 0.045
        and (max(0.5 * (lb.bbox[0] + lb.bbox[2]) for lb in mid_horiz) - min(0.5 * (lb.bbox[0] + lb.bbox[2]) for lb in mid_horiz)) > w * 0.07
    ):
        sorted_aug = sorted(mid_horiz, key=lambda l: l.bbox[0])
        xs_m = [0.5 * (l.bbox[0] + l.bbox[2]) for l in sorted_aug]
        if any(l.lead_name in ("aVR", "-aVR") for l in sorted_aug):
            first_med_x = min(0.5 * (l.bbox[0] + l.bbox[2]) for l in sorted_aug if l.lead_name in ("aVR", "-aVR"))
        else:
            step_m = (xs_m[-1] - xs_m[0]) / max(1, (2 if sorted_aug[0].lead_name == "aVL" and sorted_aug[-1].lead_name == "aVF" else 1))
            first_med_x = min(xs_m) - step_m
        split_x = max(x_min + 80, min(x_max - 80, int(first_med_x - w * 0.025)))
        if (clean_mask[y_min:y_max, x_min:split_x] > 0).mean() > 0.012:
            left_lbls = [lb for lb in all_labels if 0.5 * (lb.bbox[0] + lb.bbox[2]) < split_x]
            right_lbls = [lb for lb in all_labels if 0.5 * (lb.bbox[0] + lb.bbox[2]) >= split_x]
            return [
                ((x_min, y_min, split_x, y_max), left_lbls, "side_left"),
                ((split_x, y_min, x_max, y_max), right_lbls, "side_4x3"),
            ]

    # 2. Check vertical split for two horizontally stacked ECG blocks (whitespace valley OR grid/background change OR repeating Y labels)
    sub = clean_mask[y_min:y_max, x_min:x_max]
    if sub.shape[0] >= 160 and sub.shape[1] >= 120:
        row_d = (sub > 0).mean(axis=1)
        k_s = max(7, zh // 100)
        row_s = np.convolve(row_d, np.ones(k_s) / k_s, mode="same")
        lo_y, hi_y = int(zh * 0.28), int(zh * 0.72)
        if hi_y > lo_y + 20:
            mid_slice = row_s[lo_y:hi_y]
            min_idx_rel = int(np.argmin(mid_slice))
            min_val = float(mid_slice[min_idx_rel])
            # Count blank gap thickness around min_idx
            gap_rows = int((mid_slice <= max(0.004, min_val + 0.002)).sum())
            cand_split_y = y_min + lo_y + min_idx_rel

            # Check background/grid HSV shift if image_bgr provided
            hsv_shift = False
            if image_bgr is not None and image_bgr.shape[:2] == clean_mask.shape[:2]:
                hsv_sub = cv2.cvtColor(image_bgr[y_min:y_max, x_min:x_max], cv2.COLOR_BGR2HSV)
                top_sat = float(np.mean(hsv_sub[: lo_y + min_idx_rel, :, 1]))
                bot_sat = float(np.mean(hsv_sub[lo_y + min_idx_rel :, :, 1]))
                top_v = float(np.mean(hsv_sub[: lo_y + min_idx_rel, :, 2]))
                bot_v = float(np.mean(hsv_sub[lo_y + min_idx_rel :, :, 2]))
                if abs(top_sat - bot_sat) >= 12.0 or abs(top_v - bot_v) >= 24.0:
                    hsv_shift = True

            # Check if labels repeat vertically above and below cand_split_y (across >= 2 shared lead names)
            top_lbls = [lb for lb in all_labels if 0.5 * (lb.bbox[1] + lb.bbox[3]) < cand_split_y]
            bot_lbls = [lb for lb in all_labels if 0.5 * (lb.bbox[1] + lb.bbox[3]) >= cand_split_y]
            top_names = {lb.lead_name for lb in top_lbls}
            bot_names = {lb.lead_name for lb in bot_lbls}
            shared_names = top_names & bot_names

            # Exclude a single/3-row bottom rhythm strip from vertical block split: rhythm strips sit at left <= 35% of zw
            bot_cols = _cluster_positions([0.5 * (lb.bbox[0] + lb.bbox[2]) for lb in bot_lbls], max(32.0, w * 0.055))
            is_multi_col_bottom = len(bot_cols) >= 2
            top_bands = _detect_row_bands_with_baselines(clean_mask, x_min, y_min, x_max, cand_split_y, expected_rows=2)
            bot_bands = _detect_row_bands_with_baselines(clean_mask, x_min, cand_split_y, x_max, y_max, expected_rows=2)

            # Check if separator gap significantly exceeds normal inter-row grid spacing (prevents splitting uniform 6x2/4x3/3x4 grids)
            row_cands = _cluster_positions([0.5 * (lb.bbox[1] + lb.bbox[3]) for lb in all_labels], max(18.0, h * 0.042))
            extra_wide_gap = False
            if min_val < 0.004 and gap_rows >= max(24, int(zh * 0.035)):
                if len(row_cands) >= 3:
                    lbl_diffs = np.diff(row_cands)
                    med_rstep = float(np.median(lbl_diffs))
                    gap_at_split = min((abs(a - b) for a in row_cands for b in row_cands if a < cand_split_y <= b), default=0.0)
                    extra_wide_gap = gap_at_split >= med_rstep * 1.65 and float(np.min(lbl_diffs)) > 20.0
                else:
                    # Without labels (e.g. 11698 4x3+1), compare gap against overall baseline row stride
                    pks_all, _ = find_peaks(row_s, height=max(0.010, float(row_s.max()) * 0.20), distance=max(25, zh // 11))
                    if len(pks_all) >= 4:
                        pk_diffs = np.diff(sorted(pks_all))
                        med_pk_step = float(np.median(pk_diffs))
                        gap_pk = min(
                            (abs((y_min + int(a)) - (y_min + int(b))) for a in pks_all for b in pks_all if y_min + int(a) < cand_split_y <= y_min + int(b)),
                            default=0,
                        )
                        extra_wide_gap = gap_pk >= med_pk_step * 1.75
                    else:
                        extra_wide_gap = gap_rows >= max(60, int(zh * 0.14))

            if (len(shared_names) >= 2 and (is_multi_col_bottom or len(bot_lbls) >= 4)) or (
                (extra_wide_gap or hsv_shift) and top_bands is not None and bot_bands is not None and len(bot_lbls) != 1 and (len(bot_cols) != 1 or len(shared_names) >= 2)
            ):
                return [
                    ((x_min, y_min, x_max, cand_split_y), top_lbls, None),
                    ((x_min, cand_split_y, x_max, y_max), bot_lbls, None),
                ]

    return [(zone, all_labels, None)]


def _locate_single_block(
    clean_mask: np.ndarray,
    trace_mask: np.ndarray,
    ocr_lines: list[OCRLine],
    zone: tuple[int, int, int, int],
    block_labels: list[DetectedLeadLabel],
    layout_hint: str,
    image_bgr: np.ndarray | None,
    block_index: int,
    side_role: str | None = None,
) -> tuple[list[LeadRegion], str, list[DetectedLeadLabel]]:
    """Classify layout independently inside a single ECG block and return non-overlapping regions."""
    x_min, y_min, x_max, y_max = zone
    h, w = clean_mask.shape[:2]
    zw = max(1, x_max - x_min)
    zh = max(1, y_max - y_min)

    # Specialized side-by-side 3-ch left strip (e.g. V4, V5, V6 + V6_RHYTHM in 12083 panel 1)
    if side_role == "side_left":
        left_res4 = _detect_row_bands_with_baselines(clean_mask, x_min, y_min, x_max, y_max, expected_rows=4)
        left_res3 = _detect_row_bands_with_baselines(clean_mask, x_min, y_min, x_max, y_max, expected_rows=3)
        left_4 = left_res4[0] if left_res4 is not None else None
        left_3 = left_res3[0] if left_res3 is not None else None
        left_rows = left_4[:3] if left_4 is not None else (
            left_3 or [(y_min + i * max(30, zh // 4), y_min + (i + 1) * max(30, zh // 4)) for i in range(3)]
        )
        left_map = {lb.lead_name: lb for lb in block_labels}
        regs: list[LeadRegion] = []
        # Match actual labels first; fallback V4/V5/V6 if right block already starts at row 0..3 or V4 found
        for r_idx in range(3):
            ry1, ry2 = left_rows[r_idx]
            row_lbl = next(
                (lb for lb in block_labels if ry1 - 12 <= 0.5 * (lb.bbox[1] + lb.bbox[3]) <= ry2 + 12),
                left_map.get(["V4", "V5", "V6"][r_idx]),
            )
            lname = row_lbl.lead_name if row_lbl else ["V4", "V5", "V6"][r_idx]
            regs.append(
                LeadRegion(
                    lead_name=lname,
                    bbox=(x_min, ry1, x_max, ry2),
                    is_chest_lead=lname.startswith("V"),
                    source=row_lbl.source if row_lbl else "layout_fitted",
                    confidence=round(min(0.99, max(0.70, row_lbl.ocr_confidence)), 3) if row_lbl else 0.65,
                    inferred=(row_lbl is None),
                    label_bbox=row_lbl.bbox if row_lbl else None,
                    label_ocr_confidence=row_lbl.ocr_confidence if row_lbl else None,
                    block_index=block_index,
                )
            )
        if left_4 is not None and (left_4[3][1] - left_4[3][0]) >= 20:
            rhy_y1, rhy_y2 = left_4[3]
            rhy_lbl = next(
                (lb for lb in block_labels if rhy_y1 - 15 <= 0.5 * (lb.bbox[1] + lb.bbox[3]) <= rhy_y2 + 10),
                None,
            )
            cand_lead = regs[-1].lead_name if regs else "II"
            rhy_name = f"{rhy_lbl.lead_name}_RHYTHM" if rhy_lbl else "unknown rhythm channel"
            regs.append(
                LeadRegion(
                    lead_name=rhy_name,
                    bbox=(x_min, rhy_y1, x_max, rhy_y2),
                    is_rhythm_strip=True,
                    is_chest_lead=(rhy_lbl.lead_name.startswith("V") if rhy_lbl else False),
                    candidate_lead=(None if rhy_lbl else cand_lead),
                    source=rhy_lbl.source if rhy_lbl else "inferred",
                    confidence=round(min(0.99, max(0.70, rhy_lbl.ocr_confidence)), 3) if rhy_lbl else 0.52,
                    inferred=(rhy_lbl is None),
                    label_bbox=rhy_lbl.bbox if rhy_lbl else None,
                    label_ocr_confidence=rhy_lbl.ocr_confidence if rhy_lbl else None,
                    block_index=block_index,
                )
            )
            return regs, "3x1+1", block_labels
        return regs, "3x1", block_labels

    # Specialized side-by-side 4x3 median block (anchored strictly on detected OCR row coordinates)
    if side_role == "side_4x3":
        med_map = {lb.lead_name: lb for lb in block_labels}
        med_rows_by_idx: dict[int, list[DetectedLeadLabel]] = {}
        for r_idx, row_leads in enumerate(CANONICAL_LEADS_4X3):
            for lname in row_leads:
                if lname in med_map:
                    med_rows_by_idx.setdefault(r_idx, []).append(med_map[lname])
        med_4: list[tuple[int, int]] | None = None
        if len(med_rows_by_idx) >= 2:
            known_rows = sorted(med_rows_by_idx.keys())
            top_ys_known = {r: float(np.median([lb.bbox[1] for lb in med_rows_by_idx[r]])) for r in known_rows}
            steps = [
                (top_ys_known[known_rows[i + 1]] - top_ys_known[known_rows[i]]) / (known_rows[i + 1] - known_rows[i])
                for i in range(len(known_rows) - 1)
            ]
            med_step = float(np.median(steps)) if steps else float(zh / 4.0)
            if 60.0 <= med_step <= h * 0.30:
                ref_r = known_rows[0]
                ref_y = top_ys_known[ref_r] - 6.0
                top_pad_floor = max(int(h * 0.04), int(y_min - med_step * 0.35))
                med_4 = []
                for r_idx in range(4):
                    ry1 = int(round(ref_y + (r_idx - ref_r) * med_step))
                    ry2 = int(round(ref_y + (r_idx + 1 - ref_r) * med_step))
                    ry1 = max(top_pad_floor if r_idx == 0 else med_4[-1][1], ry1)
                    ry2 = min(y_max, max(ry1 + 30, ry2))
                    med_4.append((ry1, ry2))
        if med_4 is None:
            med_4 = _detect_row_bands_from_ink(clean_mask, x_min, y_min, x_max, y_max, expected_rows=4) or [
                (y_min + i * max(30, zh // 4), y_min + (i + 1) * max(30, zh // 4) if i < 3 else y_max)
                for i in range(4)
            ]
        mcw = max(20, zw // 3)
        m_cols = [(x_min + i * mcw, x_min + (i + 1) * mcw if i < 2 else x_max) for i in range(3)]
        regs = []
        for r_idx, row_leads in enumerate(CANONICAL_LEADS_4X3):
            ry1, ry2 = med_4[r_idx]
            for c_idx, lname in enumerate(row_leads):
                cx1, cx2 = m_cols[c_idx]
                lbl = med_map.get(lname)
                if lbl is not None and not (
                    ry1 - h * 0.06 <= 0.5 * (lbl.bbox[1] + lbl.bbox[3]) <= ry2 + h * 0.04
                    and cx1 - w * 0.03 <= 0.5 * (lbl.bbox[0] + lbl.bbox[2]) <= cx2 + w * 0.03
                ):
                    lbl = None
                regs.append(
                    LeadRegion(
                        lead_name=lname,
                        bbox=(cx1, ry1, cx2, ry2),
                        is_chest_lead=lname.startswith("V"),
                        is_median_beat=True,
                        source=lbl.source if lbl else "layout_fitted",
                        confidence=round(min(0.99, max(0.70, lbl.ocr_confidence)), 3) if lbl else 0.65,
                        inferred=(lbl is None),
                        label_bbox=lbl.bbox if lbl else None,
                        label_ocr_confidence=lbl.ocr_confidence if lbl else None,
                        block_index=block_index,
                    )
                )
        return regs, "4x3", block_labels

    # General block layout analysis: separate rhythm strips from main grid
    grid_labels, rhythm_labels = _separate_rhythm_labels(block_labels, clean_mask, h, w, x_min, x_max)
    if len(grid_labels) < 2:
        regs, lay = _fallback_ink_grid_regions(
            clean_mask, x_min, y_min, x_max, y_max, layout_hint, block_index=block_index
        )
        return regs, lay, block_labels

    col_tol = max(32.0, w * 0.055)
    row_tol = max(18.0, h * 0.042)
    col_xs = _cluster_positions([0.5 * (lb.bbox[0] + lb.bbox[2]) for lb in grid_labels], col_tol)
    row_ys = _cluster_positions([0.5 * (lb.bbox[1] + lb.bbox[3]) for lb in grid_labels], row_tol)
    col_xs = _expand_missing_columns(col_xs, clean_mask, x_min, y_min, x_max, y_max)

    if len(row_ys) >= 2:
        r_diffs = np.diff(row_ys)
        row_step = float(np.median(r_diffs))
        if row_step >= h * 0.045:
            exp_rows_y = [row_ys[0]]
            for ry in row_ys[1:]:
                gap = ry - exp_rows_y[-1]
                if gap >= row_step * 1.65:
                    n_steps = max(2, int(round(gap / row_step)))
                    for s in range(1, n_steps):
                        exp_rows_y.append(exp_rows_y[-1] + gap / n_steps)
                exp_rows_y.append(ry)
            row_ys = exp_rows_y

    R, C = len(row_ys), len(col_xs)

    aug_in_one_col = (
        len({
            min(range(C), key=lambda j: abs(col_xs[j] - 0.5 * (lb.bbox[0] + lb.bbox[2])))
            for lb in grid_labels
            if lb.lead_name in ("aVR", "-aVR", "aVL", "aVF")
        }) == 1
        and sum(1 for lb in grid_labels if lb.lead_name in ("aVR", "-aVR", "aVL", "aVF")) >= 2
    )
    if C in (2, 3) and R < (6 if C == 2 else 4) and not (C == 3 and R == 3 and aug_in_one_col):
        target_r = 6 if C == 2 else 4
        ink_try = _detect_row_bands_from_ink(clean_mask, x_min, y_min, x_max, y_max, expected_rows=target_r)
        if ink_try is not None:
            cand_ys = [0.5 * (a + b) for a, b in ink_try]
            if all(min(abs(cy - ry) for cy in cand_ys) < h * 0.08 for ry in row_ys):
                row_ys = cand_ys
                R = target_r

    grid: list[list[DetectedLeadLabel | None]] = [[None for _ in range(C)] for _ in range(R)]
    for lb in sorted(grid_labels, key=lambda l: l.ocr_confidence, reverse=True):
        cx = 0.5 * (lb.bbox[0] + lb.bbox[2])
        cy = 0.5 * (lb.bbox[1] + lb.bbox[3])
        r = min(range(R), key=lambda i: abs(row_ys[i] - cy))
        c = min(range(C), key=lambda j: abs(col_xs[j] - cx))
        if grid[r][c] is None:
            grid[r][c] = lb

    # Score against Standard AND Cabrera tables of matching dimensions
    candidates: list[tuple[str, list[list[str]], bool]] = []
    if (R, C) == (3, 4):
        candidates.append(("3x4", CANONICAL_LEADS_3X4, False))
        candidates.append(("3x4_cabrera", CANONICAL_LEADS_3X4_CABRERA, True))
    elif (R, C) == (4, 3):
        candidates.append(("4x3", CANONICAL_LEADS_4X3, False))
        candidates.append(("4x3_cabrera", CANONICAL_LEADS_4X3_CABRERA, True))
    elif (R, C) == (6, 2):
        candidates.append(("6x2", CANONICAL_LEADS_6X2, False))
        candidates.append(("6x2_cabrera", CANONICAL_LEADS_6X2_CABRERA, True))
    elif (R, C) == (3, 3):
        candidates.append(("3x3", CANONICAL_LEADS_3X3, False))
    elif C == 1 and R >= 8:
        candidates.append(("12x1", CANONICAL_LEADS_12X1[:R], False))
        candidates.append(("12x1_cabrera", CANONICAL_LEADS_12X1_CABRERA[:R], True))

    matched_code = "other"
    matched_table: list[list[str]] | None = None
    matched_hits = 0
    best_score = -999
    for code, tbl, is_cab in candidates:
        m, x_cnt = _score_canonical_grid(grid, tbl, is_cabrera=is_cab)
        if m >= 2 and m > x_cnt and (m - x_cnt) > best_score:
            best_score = m - x_cnt
            matched_code = code
            matched_table = tbl
            matched_hits = m

    # Determine Y row bands using horizontal projection valleys (supporting 0, 1, 2, or 3 rhythm strips)
    n_rhy_expected = len(rhythm_labels)
    rhy_bands: list[tuple[int, int]] = []
    baselines_main: list[int] | None = None

    if n_rhy_expected >= 1:
        rhy_centers_lbl = [0.5 * (lb.bbox[1] + lb.bbox[3]) for lb in rhythm_labels]
        ink_res = _detect_row_bands_with_baselines(clean_mask, x_min, y_min, x_max, y_max, expected_rows=R + n_rhy_expected)
        if ink_res is not None and abs(0.5 * (ink_res[0][R][0] + ink_res[0][R][1]) - rhy_centers_lbl[0]) < h * 0.12:
            row_bounds = ink_res[0][:R]
            baselines_main = ink_res[1][:R]
            rhy_bands = ink_res[0][R:]
        else:
            split_ry = min(y_max, int(0.5 * (row_ys[-1] + rhy_centers_lbl[0])))
            main_res = _detect_row_bands_with_baselines(clean_mask, x_min, y_min, x_max, split_ry, expected_rows=R)
            if main_res is not None:
                row_bounds, baselines_main = main_res
            else:
                row_bounds = [
                    (
                        max(0, y_min if r == 0 else int(0.5 * (row_ys[r - 1] + row_ys[r]))),
                        min(split_ry, split_ry if r == R - 1 else int(0.5 * (row_ys[r] + row_ys[r + 1]))),
                    )
                    for r in range(R)
                ]
            rhy_res = _detect_row_bands_with_baselines(clean_mask, x_min, split_ry, x_max, y_max, expected_rows=n_rhy_expected)
            if rhy_res is not None:
                rhy_bands = rhy_res[0]
            else:
                rstep = max(25, (y_max - split_ry) // n_rhy_expected)
                rhy_bands = [
                    (split_ry + i * rstep, split_ry + (i + 1) * rstep if i + 1 < n_rhy_expected else y_max)
                    for i in range(n_rhy_expected)
                ]
    else:
        ink_res_plus1 = _detect_row_bands_with_baselines(clean_mask, x_min, y_min, x_max, y_max, expected_rows=R + 1)
        row_step = float(np.median(np.diff(row_ys))) if len(row_ys) >= 2 else zh / max(1, R)
        found_extra = False
        if matched_code.split("_")[0] in ("3x4", "4x3", "3x3", "6x2") and ink_res_plus1 is not None:
            rhy_cand = ink_res_plus1[0][R]
            prev_cand = ink_res_plus1[0][R - 1]
            rhy_mid = 0.5 * (rhy_cand[0] + rhy_cand[1])
            prev_mid = 0.5 * (prev_cand[0] + prev_cand[1])
            if (rhy_cand[1] - rhy_cand[0]) >= 25 and 0.55 * row_step <= (rhy_mid - prev_mid) <= 1.80 * row_step:
                band_mask = clean_mask[rhy_cand[0] : rhy_cand[1], x_min:x_max]
                sw = max(3, band_mask.shape[1]) // 3
                thirds_active = sum(
                    1 for seg in (band_mask[:, :sw], band_mask[:, sw : 2 * sw], band_mask[:, 2 * sw :]) if (seg > 0).mean() > 0.008
                )
                if thirds_active >= 2:
                    rhy_bands = [rhy_cand]
                    found_extra = True
        main_y_end = rhy_bands[0][0] if found_extra else y_max
        main_res = _detect_row_bands_with_baselines(clean_mask, x_min, y_min, x_max, main_y_end, expected_rows=R)
        if main_res is not None and all(abs(0.5 * (main_res[0][r][0] + main_res[0][r][1]) - row_ys[r]) < max(35.0, row_step * 0.55) for r in range(R)):
            row_bounds, baselines_main = main_res
        else:
            row_bounds = []
            for r in range(R):
                ry1 = y_min if r == 0 else int(0.5 * (row_ys[r - 1] + row_ys[r]))
                ry2 = main_y_end if r == R - 1 else int(0.5 * (row_ys[r] + row_ys[r + 1]))
                row_bounds.append((max(0, ry1), min(h, max(ry1 + 20, ry2))))
            baselines_main = [int(round(ry)) for ry in row_ys]

    # Clamp row split boundaries strictly between adjacent baselines so vertical boxes NEVER overlap!
    base_ys = baselines_main if (baselines_main is not None and len(baselines_main) == R) else [int(round((a + b) * 0.5)) for a, b in row_bounds]
    clamped_rows = list(row_bounds)
    for r in range(R):
        row_lbls = [grid[r][c] for c in range(C) if grid[r][c] is not None]
        if row_lbls:
            min_ly1 = min(l.bbox[1] for l in row_lbls)
            if r == 0:
                clamped_rows[0] = (max(0, min(clamped_rows[0][0], min_ly1 - 4)), clamped_rows[0][1])
            else:
                cur_split = clamped_rows[r][0]
                if min_ly1 - 3 < cur_split:
                    safe_split = max(base_ys[r - 1] + 2, min(base_ys[r] - 2, min_ly1 - 3))
                    clamped_rows[r - 1] = (clamped_rows[r - 1][0], safe_split)
                    clamped_rows[r] = (safe_split, clamped_rows[r][1])
    for r in range(R - 1):
        if clamped_rows[r][1] > clamped_rows[r + 1][0]:
            split_y = max(base_ys[r] + 1, min(base_ys[r + 1] - 1, (clamped_rows[r][1] + clamped_rows[r + 1][0]) // 2))
            clamped_rows[r] = (clamped_rows[r][0], split_y)
            clamped_rows[r + 1] = (split_y, clamped_rows[r + 1][1])
    if rhy_bands:
        # Clamp interface between last grid row and first rhythm strip
        if clamped_rows[-1][1] > rhy_bands[0][0]:
            shared = (clamped_rows[-1][1] + rhy_bands[0][0]) // 2
            clamped_rows[-1] = (clamped_rows[-1][0], shared)
            rhy_bands[0] = (shared, rhy_bands[0][1])
        for i in range(len(rhy_bands) - 1):
            if rhy_bands[i][1] > rhy_bands[i + 1][0]:
                shared = (rhy_bands[i][1] + rhy_bands[i + 1][0]) // 2
                rhy_bands[i] = (rhy_bands[i][0], shared)
                rhy_bands[i + 1] = (shared, rhy_bands[i + 1][1])
    row_bounds = clamped_rows

    col_starts: list[int] = [x_min]
    left_pad = min(22, max(6, int(w * 0.008)))
    for c in range(1, C):
        col_lbls = [grid[r][c] for r in range(R) if grid[r][c] is not None]
        if col_lbls:
            cand_x = min(l.bbox[0] for l in col_lbls) - left_pad
        else:
            cand_x = int(col_xs[c] - left_pad)
        col_starts.append(max(col_starts[-1] + 25, min(x_max - 25, cand_x)))
    col_bounds = [(col_starts[c], col_starts[c + 1] if c + 1 < C else x_max) for c in range(C)]

    regions_out: list[LeadRegion] = []
    assigned_names: set[str] = {
        grid[r][c].lead_name for r in range(R) for c in range(C) if grid[r][c] is not None
    }
    for r in range(R):
        ry1, ry2 = row_bounds[r]
        for c in range(C):
            cx1, cx2 = col_bounds[c]
            cell_lbl = grid[r][c]
            if cell_lbl is not None:
                regions_out.append(
                    LeadRegion(
                        lead_name=cell_lbl.lead_name,
                        bbox=(cx1, ry1, cx2, ry2),
                        is_chest_lead=cell_lbl.lead_name.startswith("V"),
                        source=cell_lbl.source,
                        confidence=round(min(0.99, max(0.62, cell_lbl.ocr_confidence)), 3),
                        inferred=False,
                        label_bbox=cell_lbl.bbox,
                        label_ocr_confidence=cell_lbl.ocr_confidence,
                        block_index=block_index,
                    )
                )
            else:
                if (clean_mask[ry1:ry2, cx1:cx2] > 0).mean() < 0.003:
                    continue
                if matched_table is not None:
                    inf_name = matched_table[r][c]
                    conf = 0.68
                    fill_src = "layout_fitted"
                else:
                    inf_name = _infer_lead_from_neighbors(grid, r, c, assigned_names)
                    conf = 0.48
                    fill_src = "inferred"
                if inf_name is None:
                    continue
                assigned_names.add(inf_name)
                regions_out.append(
                    LeadRegion(
                        lead_name=inf_name,
                        bbox=(cx1, ry1, cx2, ry2),
                        is_chest_lead=inf_name.startswith("V"),
                        source=fill_src,
                        confidence=conf,
                        inferred=True,
                        block_index=block_index,
                    )
                )

    used_rhy_names: set[str] = set()
    final_rhy_count = 0
    for idx, (rhy_y1, rhy_y2) in enumerate(rhy_bands):
        if rhy_y2 - rhy_y1 <= 18:
            continue
        final_rhy_count += 1
        if idx < len(rhythm_labels):
            rl = rhythm_labels[idx]
            ry_top = max(row_bounds[-1][1] if idx == 0 else rhy_bands[idx - 1][1], min(rhy_y1, rl.bbox[1] - 4))
            rname = f"{rl.lead_name}_RHYTHM"
            if rname in used_rhy_names:
                rname = f"{rl.lead_name}_RHYTHM{idx + 1}"
            used_rhy_names.add(rname)
            regions_out.append(
                LeadRegion(
                    lead_name=rname,
                    bbox=(x_min, ry_top, x_max, rhy_y2),
                    is_rhythm_strip=True,
                    is_chest_lead=rl.lead_name.startswith("V"),
                    source=rl.source,
                    confidence=round(min(0.99, max(0.62, rl.ocr_confidence)), 3),
                    inferred=False,
                    label_bbox=rl.bbox,
                    label_ocr_confidence=rl.ocr_confidence,
                    block_index=block_index,
                )
            )
        else:
            # Focused crop OCR retry at rhythm strip start
            foc_lbl: DetectedLeadLabel | None = None
            ry_c1 = max(0, rhy_y1 - 15)
            ry_c2 = min(h, rhy_y2 + 8)
            rx_c1 = max(0, x_min - int(zw * 0.03))
            rx_c2 = min(w, x_min + int(zw * 0.22))
            if (ry_c2 - ry_c1) > 20 and (rx_c2 - rx_c1) > 35:
                from app.ingestion.ocr_engine import run_ocr_lines

                crop_bgr = (
                    image_bgr[ry_c1:ry_c2, rx_c1:rx_c2]
                    if image_bgr is not None
                    else cv2.cvtColor(cv2.bitwise_not(trace_mask[ry_c1:ry_c2, rx_c1:rx_c2]), cv2.COLOR_GRAY2BGR)
                )
                for sub_ln in run_ocr_lines(crop_bgr, max_dim=1400):
                    tok = extract_lead_token(sub_ln.text)
                    if tok is not None:
                        foc_lbl = DetectedLeadLabel(
                            lead_name=tok,
                            bbox=(rx_c1 + sub_ln.bbox[0], ry_c1 + sub_ln.bbox[1], rx_c1 + sub_ln.bbox[2], ry_c1 + sub_ln.bbox[3]),
                            ocr_confidence=round(float(sub_ln.confidence), 3),
                            raw_text=sub_ln.text,
                            is_rhythm_strip=True,
                            source="ocr",
                        )
                        break

            if foc_lbl is not None:
                block_labels = list(block_labels) + [foc_lbl]
                ry_top = max(row_bounds[-1][1] if idx == 0 else rhy_bands[idx - 1][1], min(rhy_y1, foc_lbl.bbox[1] - 4))
                rname = f"{foc_lbl.lead_name}_RHYTHM"
                used_rhy_names.add(rname)
                regions_out.append(
                    LeadRegion(
                        lead_name=rname,
                        bbox=(x_min, ry_top, x_max, rhy_y2),
                        is_rhythm_strip=True,
                        is_chest_lead=foc_lbl.lead_name.startswith("V"),
                        source="ocr",
                        confidence=round(min(0.99, max(0.70, foc_lbl.ocr_confidence)), 3),
                        inferred=False,
                        label_bbox=foc_lbl.bbox,
                        label_ocr_confidence=foc_lbl.ocr_confidence,
                        block_index=block_index,
                    )
                )
            else:
                def_name = ("II", "V1", "V5")[min(idx, 2)]
                rname = "unknown rhythm channel" if "unknown rhythm channel" not in used_rhy_names else f"unknown rhythm channel_{idx + 1}"
                used_rhy_names.add(rname)
                regions_out.append(
                    LeadRegion(
                        lead_name=rname,
                        bbox=(x_min, rhy_y1, x_max, rhy_y2),
                        is_rhythm_strip=True,
                        is_chest_lead=False,
                        candidate_lead=def_name,
                        source="inferred",
                        confidence=0.52,
                        inferred=True,
                        block_index=block_index,
                    )
                )

    if matched_code != "other":
        final_code = (
            f"{matched_code}+{final_rhy_count}"
            if (final_rhy_count > 0 and "+" not in matched_code and not matched_code.startswith("12x1"))
            else matched_code
        )
    else:
        final_code = "other"

    return regions_out, final_code, block_labels


def locate_lead_regions(
    trace_mask: np.ndarray,
    ocr_lines: list[OCRLine],
    layout_hint: str = "unknown",
    image_bgr: np.ndarray | None = None,
    detected_labels_out: list[DetectedLeadLabel] | None = None,
    detected_blocks_out: list[dict] | None = None,
) -> tuple[list[LeadRegion], str]:
    """Split page into independent ECG blocks, recover labels, infer layouts independently, and clamp boxes."""
    clean_mask = _suppress_non_lead_text(trace_mask, ocr_lines)
    x_min, y_min, x_max, y_max = _find_waveform_zone(clean_mask, ocr_lines=ocr_lines)

    all_labels = detect_lead_labels(
        trace_mask,
        ocr_lines,
        zone=(x_min, y_min, x_max, y_max),
        image_bgr=image_bgr,
    )

    blocks = _split_zone_into_blocks(clean_mask, all_labels, (x_min, y_min, x_max, y_max), image_bgr=image_bgr)

    all_regions: list[LeadRegion] = []
    block_codes: list[str] = []
    block_meta: list[dict] = []
    collected_labels: list[DetectedLeadLabel] = []

    for b_idx, (b_zone, b_lbls, side_role) in enumerate(blocks, start=1):
        # Run targeted per-block retry OCR & template matching only if block missed labels after whole-zone pass
        if len(blocks) > 1 and side_role is None and image_bgr is not None and len({c.lead_name for c in b_lbls}) < 6:
            b_lbls = detect_lead_labels(
                trace_mask,
                ocr_lines,
                zone=b_zone,
                image_bgr=image_bgr,
                enable_recovery=True,
                enable_tiling=False,
            )
            # Restrict labels back inside b_zone cleanly
            bx1, by1, bx2, by2 = b_zone
            b_lbls = [
                lb
                for lb in b_lbls
                if bx1 - 15 <= 0.5 * (lb.bbox[0] + lb.bbox[2]) <= bx2 + 15
                and by1 - 15 <= 0.5 * (lb.bbox[1] + lb.bbox[3]) <= by2 + 15
            ]

        regs, b_code, final_b_lbls = _locate_single_block(
            clean_mask=clean_mask,
            trace_mask=trace_mask,
            ocr_lines=ocr_lines,
            zone=b_zone,
            block_labels=b_lbls,
            layout_hint=layout_hint,
            image_bgr=image_bgr,
            block_index=b_idx,
            side_role=side_role,
        )
        all_regions.extend(regs)
        block_codes.append(b_code)
        collected_labels.extend(final_b_lbls)
        block_meta.append(
            {
                "block_index": b_idx,
                "bbox": list(b_zone),
                "layout_code": b_code,
                "detected_layout": format_detected_layout(b_code),
                "leads_count": len(regs),
            }
        )

    # Multi-block disambiguation: if any non-rhythm, non-median lead name repeats across blocks, suffix with _block1 / _block2
    if len(blocks) >= 2:
        name_blocks: dict[str, set[int]] = {}
        for r in all_regions:
            if not r.is_rhythm_strip and not r.is_median_beat:
                name_blocks.setdefault(r.lead_name, set()).add(r.block_index)
        dup_names = {n for n, blks in name_blocks.items() if len(blks) > 1}
        for r in all_regions:
            if not r.is_rhythm_strip and not r.is_median_beat and r.lead_name in dup_names:
                r.lead_name = f"{r.lead_name}_block{r.block_index}"

        # Also handle duplicate rhythm strip names across blocks cleanly
        seen_rhy: dict[str, int] = {}
        for r in all_regions:
            if r.is_rhythm_strip:
                seen_rhy[r.lead_name] = seen_rhy.get(r.lead_name, 0) + 1
        dup_rhy = {n for n, cnt in seen_rhy.items() if cnt > 1}
        for r in all_regions:
            if r.is_rhythm_strip and r.lead_name in dup_rhy:
                r.lead_name = f"{r.lead_name}_block{r.block_index}"

        disp_parts = [format_detected_layout(c) for c in block_codes]
        final_layout = f"multi:{len(blocks)}-block ({' + '.join(disp_parts)})"
    else:
        final_layout = block_codes[0] if block_codes else "other"

    if detected_labels_out is not None:
        detected_labels_out.extend(_dedupe_labels(collected_labels, clean_mask.shape[0], clean_mask.shape[1]))
    if detected_blocks_out is not None:
        detected_blocks_out.extend(block_meta)

    return all_regions, final_layout
