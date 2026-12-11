"""Color-space stamp/handwriting suppression and adaptive ECG trace mask extraction."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class PreprocessedECG:
    trace_mask: np.ndarray        # uint8 (0 or 255) dark waveform mask
    trace_score: np.ndarray       # float32 [0..1] dark stroke likelihood per pixel
    stamp_mask: np.ndarray        # uint8 (0 or 255) detected blue/purple stamps & handwriting
    handwriting_mask: np.ndarray  # uint8 (0 or 255) isolated non-trace handwriting/scrawl
    grid_channel: np.ndarray      # float32 image highlighting colored/faint grid lines
    ocr_label_image: np.ndarray | None = None  # illumination-normalized BGR image (label-preserving for OCR)
    stage_masks: dict[str, np.ndarray] = field(default_factory=dict)  # per-stage debug outputs


def detect_handwriting_components(
    trace_mask: np.ndarray,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Detect handwritten signatures/annotations via stroke-width variance & dense loop crossings.

    High-precision filter: strictly preserves continuous ECG traces, dashed-grid dots below traces,
    and sharp QRS spikes while flagging true cursive/handwritten ink components.
    """
    h, w = trace_mask.shape[:2]
    hw_mask = np.zeros((h, w), dtype=np.uint8)
    if h < 20 or w < 20:
        return hw_mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(trace_mask, connectivity=8)
    if num_labels <= 1:
        return hw_mask

    dist_map = cv2.distanceTransform((trace_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    min_dim_h = max(24, int(h * 0.018))
    max_comp_w = int(w * 0.14)
    max_comp_h = int(h * 0.14)

    for idx in range(1, num_labels):
        bx = int(stats[idx, cv2.CC_STAT_LEFT])
        by = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])

        # Skip small text, grid specks, isolated QRS spikes, and wide ECG waveform rows
        if area < 160 or bw < 26 or bh < min_dim_h or bw > max_comp_w or bh > max_comp_h:
            continue
        # Long horizontal ECG trace segments or tall narrow R/S spikes / calibration pulses
        if bw > bh * 2.8 and bh < max(54, int(h * 0.048)):
            continue
        if bh > bw * 2.2 and (area / float(max(1, bw * bh))) < 0.24:
            continue

        sub_mask = labels[by : by + bh, bx : bx + bw] == idx
        multi_cols = 0
        single_thin_cols = 0
        active_cols = 0
        for col in range(bw):
            ys = np.where(sub_mask[:, col])[0]
            if ys.size == 0:
                continue
            active_cols += 1
            # Count substantial distinct foreground strokes (>= 2px tall, >= 4px gap) rather than 1px grid specks
            splits = np.where(np.diff(ys) > 3)[0] + 1
            runs = np.split(ys, splits)
            heavy_runs = [r for r in runs if r.size >= 2]
            if len(heavy_runs) >= 2:
                multi_cols += 1
            elif len(runs) == 1 and (int(ys[-1]) - int(ys[0]) + 1) <= 5:
                single_thin_cols += 1

        if active_cols < 14:
            continue
        multi_frac = multi_cols / float(active_cols)
        single_thin_frac = single_thin_cols / float(active_cols)

        # True ECG waveform segments have a sustained single thin baseline leg across >= 28% of active columns
        if single_thin_frac >= 0.28 and area < 15000:
            continue

        sw_vals = 2.0 * dist_map[by : by + bh, bx : bx + bw][sub_mask]
        sw_mean = float(np.mean(sw_vals)) if sw_vals.size else 1.0
        sw_std = float(np.std(sw_vals)) if sw_vals.size else 0.0
        sw_cv = sw_std / max(sw_mean, 1e-4)
        sw_p90 = float(np.percentile(sw_vals, 90)) if sw_vals.size else 1.0

        comp_u8 = sub_mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solidity = 1.0
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            perim = float(cv2.arcLength(cnt, True))
            area_c = float(cv2.contourArea(cnt))
            solidity = perim / max(np.sqrt(max(area_c, 1.0)), 1.0)

        is_thick_loop = multi_cols >= 12 and multi_frac >= 0.50 and sw_cv >= 0.48
        is_scribble = multi_cols >= 12 and multi_frac >= 0.45 and bh >= max(30, int(h * 0.025)) and solidity >= 13.0
        is_heavy_signature = multi_cols >= 12 and sw_p90 >= max(7.0, sw_mean * 2.2) and multi_frac >= 0.45
        is_colored_pen = False
        if hsv is not None:
            comp_sat = float(np.mean(hsv[by : by + bh, bx : bx + bw, 1][sub_mask]))
            comp_hue = float(np.mean(hsv[by : by + bh, bx : bx + bw, 0][sub_mask]))
            if comp_sat >= 42.0 and 92.0 <= comp_hue <= 165.0 and multi_cols >= 6 and multi_frac >= 0.25:
                is_colored_pen = True

        if is_thick_loop or is_scribble or is_heavy_signature or is_colored_pen:
            hw_mask[by : by + bh, bx : bx + bw][sub_mask] = 255

    if np.any(hw_mask > 0):
        hw_mask = cv2.dilate(hw_mask, np.ones((3, 3), np.uint8), iterations=1)
    return hw_mask


def _estimate_large_background(channel: np.ndarray) -> np.ndarray:
    """Estimate smooth local paper illumination using downsampled large-kernel close + blur."""
    h, w = channel.shape[:2]
    ds = 4 if min(h, w) >= 320 else (2 if min(h, w) >= 120 else 1)
    if ds > 1:
        small = cv2.resize(channel, (max(8, w // ds), max(8, h // ds)), interpolation=cv2.INTER_AREA)
    else:
        small = channel.copy()

    sh, sw = small.shape[:2]
    # Close kernel > waveform & grid thickness (~4.5% of shorter dim, 11..29 px at 4x downscale = ~44..116 px full)
    k = max(9, min(31, int(min(sh, sw) * 0.045) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)

    blur_k = max(15, min(65, int(min(sh, sw) * 0.085) | 1))
    smooth_small = cv2.GaussianBlur(closed.astype(np.float32), (blur_k, blur_k), 0)
    bg = cv2.resize(smooth_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.maximum(bg, 12.0)


def _normalize_illumination(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Divide grayscale and BGR channels by large-kernel paper background estimates."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_gray = _estimate_large_background(gray)
    gray_illum = np.clip((gray / bg_gray) * 255.0, 0.0, 255.0).astype(np.float32)

    bgr_f = image_bgr.astype(np.float32)
    bgr_norm = np.empty_like(bgr_f)
    for ch in range(3):
        bg_ch = _estimate_large_background(bgr_f[:, :, ch])
        bgr_norm[:, :, ch] = np.clip((bgr_f[:, :, ch] / bg_ch) * 255.0, 0.0, 255.0)
    return gray_illum, bgr_norm


def _sauvola_adaptive_threshold(gray_illum: np.ndarray) -> np.ndarray:
    """Apply vectorized local Sauvola adaptive threshold on illumination-normalized image."""
    h, w = gray_illum.shape[:2]
    win = max(25, min(65, int(min(h, w) * 0.035) | 1))
    mu = cv2.boxFilter(gray_illum, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REPLICATE)
    sq_mu = cv2.boxFilter(gray_illum * gray_illum, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REPLICATE)
    sigma = np.sqrt(np.maximum(sq_mu - mu * mu, 0.0))

    # Sauvola threshold with k=0.12 captures faint ink (~14-18% drop) without picking flat paper grain
    t_sauvola = mu * (1.0 + 0.12 * (sigma / 128.0 - 1.0))
    # Prevent high-sigma dark stamp corners from raising threshold above paper - 14
    t_sauvola = np.minimum(t_sauvola, mu - 14.0)
    mask_bool = (gray_illum < t_sauvola) & (gray_illum < 236.0)
    return (mask_bool.astype(np.uint8) * 255)


def _find_grid_period_lag(profile: np.ndarray, min_lag: int = 16, max_lag: int = 120) -> int | None:
    """Estimate dominant 5 mm grid period in pixels via normalized autocorrelation."""
    if profile.size < max_lag * 3:
        return None
    s = profile.astype(np.float32) - float(np.mean(profile))
    std = float(np.std(s))
    if std < 1e-5:
        return None
    s /= std
    corr = np.correlate(s, s, mode="full")[len(s) - 1 :]
    corr /= max(float(corr[0]), 1e-6)
    hi = min(max_lag, len(corr))
    if hi <= min_lag + 2:
        return None
    win = corr[min_lag:hi]
    idx = int(np.argmax(win))
    if float(win[idx]) < 0.16:
        return None
    return min_lag + idx


def _detect_periodic_spanning_lines(
    mask_u8: np.ndarray,
    axis: int,
    period_hint: int | None = None,
) -> np.ndarray:
    """Return 2D boolean mask (H, W) of periodic spanning grid lines.

    Uses strip-wise detection so slight camera tilt/warp (~0.5-1.5 deg) never breaks long grid lines,
    while requiring thin periodic ridges separated by valleys so tall QRS peaks are never touched.
    """
    h, w = mask_u8.shape[:2]
    fg = mask_u8 > 0
    out_2d = np.zeros((h, w), dtype=bool)
    if not fg.any():
        return out_2d

    row_act = np.where(fg.mean(axis=1) > 0.008)[0]
    col_act = np.where(fg.mean(axis=0) > 0.008)[0]
    if row_act.size < 40 or col_act.size < 40:
        return out_2d
    gy1, gy2 = int(row_act[0]), int(row_act[-1]) + 1
    gx1, gx2 = int(col_act[0]), int(col_act[-1]) + 1

    if axis == 0:
        roi = mask_u8[gy1:gy2, :]
        rh = roi.shape[0]
        if rh < 80:
            return out_2d
        # Divide vertically into 2 overlapping chunks so ~1 deg page warp stays within +-2 px per chunk
        v_chunks = [(0, rh)] if rh < 500 else [(0, (rh * 2) // 3), (rh // 3, rh)]
        for cy1, cy2 in v_chunks:
            sub = roi[cy1:cy2, :]
            sh = sub.shape[0]
            raw_frac = (sub > 0).mean(axis=0)
            # (15, 3) closing bridges slightly slanted/dotted vertical thermal lines without inflating dots horizontally
            bridged_v = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((15, 3), np.uint8)) > 0
            bridged_tol = cv2.dilate(bridged_v.astype(np.uint8), np.ones((1, 3), np.uint8)) > 0
            n_bands = 8
            edges = np.linspace(0, sh, n_bands + 1, dtype=int)
            band_hits = np.zeros(w, dtype=np.int32)
            for b in range(n_bands):
                if edges[b + 1] > edges[b]:
                    band_hits += bridged_tol[edges[b] : edges[b + 1], :].any(axis=0).astype(np.int32)
            dense_frac = bridged_v.mean(axis=0)
            # True spanning grid lines fill >=44% continuously across inter-row whitespace (stacked R-peaks are <=34%)
            long_cand = (band_hits >= 6) & (dense_frac >= 0.44) & (raw_frac >= 0.06)
            if not long_cand.any():
                continue
            p5 = period_hint or _find_grid_period_lag((dense_frac >= 0.38).astype(np.float32), min_lag=18, max_lag=120)
            if p5 is None:
                continue
            for x in np.where(long_cand)[0]:
                # Keep only local thin grid column centers (width <= 5 px)
                w_lo, w_hi = max(0, x - 4), min(w, x + 5)
                if int((dense_frac[w_lo:w_hi] > 0.38).sum()) > 5:
                    continue
                sibs = 0
                for mul in (-2, -1, 1, 2):
                    tx = x + mul * p5
                    lo, hi = max(0, tx - 4), min(w, tx + 5)
                    if lo >= hi or not (band_hits[lo:hi] >= 5).any() or not (dense_frac[lo:hi] >= 0.38).any():
                        continue
                    mid_lo = min(x, tx) + max(4, p5 // 4)
                    mid_hi = max(x, tx) - max(4, p5 // 4)
                    if mid_hi > mid_lo and float(np.min(dense_frac[mid_lo:mid_hi])) < 0.25:
                        sibs += 1
                if sibs >= 2:
                    out_2d[gy1 + cy1 : gy1 + cy2, x] = True
        return out_2d
    else:
        roi = mask_u8[:, gx1:gx2]
        rw = roi.shape[1]
        if rw < 80:
            return out_2d
        n_tiles = 3 if rw >= 1400 else (2 if rw >= 700 else 1)
        tile_edges = np.linspace(0, rw, n_tiles + 1, dtype=int)
        for t in range(n_tiles):
            tx1 = max(0, int(tile_edges[t]) - (80 if t > 0 else 0))
            tx2 = min(rw, int(tile_edges[t + 1]) + (80 if t < n_tiles - 1 else 0))
            sub = roi[:, tx1:tx2]
            raw_frac = (sub > 0).mean(axis=1)
            # (3, 15) closing bridges slightly tilted/dotted horizontal thermal lines cleanly
            bridged_h = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((3, 15), np.uint8)) > 0
            bridged_tol = cv2.dilate(bridged_h.astype(np.uint8), np.ones((3, 1), np.uint8)) > 0
            n_bands = 8
            b_edges = np.linspace(0, sub.shape[1], n_bands + 1, dtype=int)
            band_hits = np.zeros(h, dtype=np.int32)
            for b in range(n_bands):
                if b_edges[b + 1] > b_edges[b]:
                    band_hits += bridged_tol[:, b_edges[b] : b_edges[b + 1]].any(axis=1).astype(np.int32)
            dense_frac = bridged_h.mean(axis=1)
            long_cand = (band_hits >= 6) & (dense_frac >= 0.44) & (raw_frac >= 0.06)
            if not long_cand.any():
                continue
            p5 = period_hint or _find_grid_period_lag((dense_frac >= 0.38).astype(np.float32), min_lag=18, max_lag=120)
            if p5 is None:
                continue
            for y in np.where(long_cand)[0]:
                w_lo, w_hi = max(0, y - 4), min(h, y + 5)
                if int((dense_frac[w_lo:w_hi] > 0.38).sum()) > 5:
                    continue
                sibs = 0
                for mul in (-2, -1, 1, 2):
                    ty = y + mul * p5
                    lo, hi = max(0, ty - 4), min(h, ty + 5)
                    if lo >= hi or not (band_hits[lo:hi] >= 5).any() or not (dense_frac[lo:hi] >= 0.38).any():
                        continue
                    mid_lo = min(y, ty) + max(4, p5 // 4)
                    mid_hi = max(y, ty) - max(4, p5 // 4)
                    if mid_hi > mid_lo and float(np.min(dense_frac[mid_lo:mid_hi])) < 0.25:
                        sibs += 1
                if sibs >= 2:
                    out_2d[y, gx1 + tx1 : gx1 + tx2] = True
        return out_2d


def _remove_periodic_and_color_grid(
    thresh_mask: np.ndarray,
    gray_illum: np.ndarray,
    bgr_norm: np.ndarray,
) -> np.ndarray:
    """Remove colored grid ink and periodic spanning grid lines while keeping trace & connected strokes."""
    h, w = thresh_mask.shape[:2]
    fg = thresh_mask > 0
    if not fg.any():
        return thresh_mask.copy()

    # 1. Remove pure colored paper grids (pink/red/orange/yellow/pale green)
    max_c = np.max(bgr_norm, axis=2)
    min_c = np.min(bgr_norm, axis=2)
    chroma = max_c - min_c
    pure_color_grid = (chroma >= 16.0) & (max_c >= 186.0)
    dark_core = fg & (~pure_color_grid)

    dark_u8 = dark_core.astype(np.uint8)
    kl = np.zeros((3, 5), dtype=np.uint8)
    kl[:, 3:] = 1
    kr = np.zeros((3, 5), dtype=np.uint8)
    kr[:, :2] = 1
    cross_c = (cv2.dilate(dark_u8, kl) > 0) & (cv2.dilate(dark_u8, kr) > 0)
    after_color = (dark_core | (fg & pure_color_grid & cross_c)).astype(np.uint8) * 255

    # 2. Estimate periodicity directly on `after_color` (2D tile-aware masks handle slight curvature/tilt)
    v_grid_2d = _detect_periodic_spanning_lines(after_color, axis=0)
    h_grid_2d = _detect_periodic_spanning_lines(after_color, axis=1)

    grid_removed = after_color.copy()
    fg2 = grid_removed > 0
    is_trace_crossing_v = np.zeros((h, w), dtype=bool)
    v_band_2d = np.zeros((h, w), dtype=bool)

    if v_grid_2d.any():
        v_band_2d = cv2.dilate(v_grid_2d.astype(np.uint8), np.ones((1, 3), np.uint8)) > 0
        non_v = fg2 & (~v_band_2d)
        k_left = np.zeros((11, 15), dtype=np.uint8)
        k_left[:, 8:] = 1
        k_right = np.zeros((11, 15), dtype=np.uint8)
        k_right[:, :7] = 1
        has_left = cv2.dilate(non_v.astype(np.uint8), k_left) > 0
        has_right = cv2.dilate(non_v.astype(np.uint8), k_right) > 0
        is_trace_crossing_v = has_left & has_right

        erase_v = fg2 & v_band_2d & (~is_trace_crossing_v)
        grid_removed[erase_v] = 0

    fg3 = grid_removed > 0
    if h_grid_2d.any():
        h_band_2d = cv2.dilate(h_grid_2d.astype(np.uint8), np.ones((3, 1), np.uint8)) > 0
        non_h = fg3 & (~h_band_2d)
        k_up = np.zeros((9, 5), dtype=np.uint8)
        k_up[5:, :] = 1
        k_dn = np.zeros((9, 5), dtype=np.uint8)
        k_dn[:4, :] = 1
        has_up = cv2.dilate(non_h.astype(np.uint8), k_up) > 0
        has_dn = cv2.dilate(non_h.astype(np.uint8), k_dn) > 0

        solid_h = cv2.erode(cv2.dilate(fg3.astype(np.uint8), np.ones((1, 3), np.uint8)), np.ones((1, 11), np.uint8)) > 0
        wave_near = cv2.dilate((has_up | has_dn).astype(np.uint8), np.ones((1, 61), np.uint8)) > 0
        ink_h = gray_illum[fg3 & h_band_2d]
        grid_med = float(np.median(ink_h)) if ink_h.size else 180.0

        keep_h = (has_up & has_dn) | (solid_h & (wave_near | (gray_illum < grid_med - 12.0)))
        erase_h = fg3 & h_band_2d & (~keep_h)
        grid_removed[erase_h] = 0

    # 3. Protect trace continuity near non-grid trace cores without regrowing empty grid lines
    if (v_grid_2d.any() or h_grid_2d.any()) and np.any(grid_removed > 0):
        num_l, labels_g, stats_g, _ = cv2.connectedComponentsWithStats(grid_removed, connectivity=8)
        if num_l > 1:
            valid_g = (stats_g[:, cv2.CC_STAT_AREA] >= 10) | (stats_g[:, cv2.CC_STAT_WIDTH] >= 6)
            valid_g[0] = False
            trace_seeds = valid_g[labels_g]
            near_seed = cv2.dilate(trace_seeds.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            fg_ac = after_color > 0
            restored = (grid_removed > 0) | (fg_ac & near_seed)
            if v_grid_2d.any():
                empty_v = v_band_2d & (~is_trace_crossing_v)
                restored[empty_v] = False
            grid_removed = np.where(restored, 255, 0).astype(np.uint8)

    return grid_removed


def _filter_isolated_components(mask_u8: np.ndarray) -> np.ndarray:
    """Remove tiny isolated dust specks (<4 px) while keeping any component near or connected to trace."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return mask_u8.copy()

    areas = stats[:, cv2.CC_STAT_AREA]
    major = areas >= 8
    major[0] = False
    major_mask = major[labels].astype(np.uint8)
    near_major = cv2.dilate(major_mask, np.ones((7, 7), np.uint8)) > 0

    keep = areas >= 4
    keep[0] = False
    keep_small = areas >= 2
    keep_small[0] = False
    filtered = np.where(keep[labels] | (keep_small[labels] & near_major), 255, 0).astype(np.uint8)
    return filtered


def preprocess_ecg_image(image_bgr: np.ndarray, use_cnn: bool = True) -> PreprocessedECG:
    """Separate dark ECG trace from colored/grey grids & stamps.

    Uses the ONNX Runtime 2D U-Net CNN segmenter when available (`use_cnn=True`),
    falling back to morphological/Sauvola thresholding if the ONNX model is absent.
    """
    # Stage 1: Normalize illumination first (dividing grayscale & BGR by large-kernel paper estimate)
    gray_illum, bgr_norm = _normalize_illumination(image_bgr)
    ocr_label_image = np.clip(bgr_norm, 0.0, 255.0).astype(np.uint8)
    stage_illum = np.clip(gray_illum, 0.0, 255.0).astype(np.uint8)

    # Stage 2: Stamp & handwriting mask on illumination-normalized BGR
    hsv_norm = cv2.cvtColor(ocr_label_image, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv_norm[:, :, 0], hsv_norm[:, :, 1], hsv_norm[:, :, 2]
    b_n, g_n, r_n = bgr_norm[:, :, 0], bgr_norm[:, :, 1], bgr_norm[:, :, 2]
    blue_purple = (
        ((h_ch >= 95) & (h_ch <= 165) & (s_ch >= 38) & (v_ch <= 245) & ((b_n - r_n) >= 12.0))
        | ((b_n - r_n) > 22.0)
        | (((b_n - g_n) > 18.0) & (b_n > r_n + 8.0))
    )
    stamp_raw = (blue_purple.astype(np.uint8) * 255)
    st_n, st_lbl, st_st, _ = cv2.connectedComponentsWithStats(stamp_raw, connectivity=8)
    if st_n > 1:
        st_keep = st_st[:, cv2.CC_STAT_AREA] >= 5
        st_keep[0] = False
        stamp_raw = (st_keep[st_lbl].astype(np.uint8) * 255)
    stamp_mask = cv2.dilate(stamp_raw, np.ones((3, 3), np.uint8), iterations=1)

    if use_cnn:
        from app.digitization.cnn_segmenter import is_cnn_model_available, segment_ecg_traces_onnx

        if is_cnn_model_available():
            cnn_prob, cnn_mask = segment_ecg_traces_onnx(image_bgr)
            masked_cnn = cnn_mask.copy()
            masked_cnn[stamp_mask > 0] = 0
            hw_mask = detect_handwriting_components(masked_cnn, hsv=hsv_norm)
            if np.any(hw_mask > 0):
                masked_cnn[hw_mask > 0] = 0
                stamp_mask = cv2.bitwise_or(stamp_mask, hw_mask)
            trace_mask = _filter_isolated_components(masked_cnn)
            norm_score = cnn_prob.copy()
            norm_score[stamp_mask > 0] = 0.0

            grid_channel = np.clip(255.0 - gray_illum, 0.0, 255.0)
            grid_channel[trace_mask > 0] = 0.0
            grid_channel[stamp_mask > 0] = 0.0

            return PreprocessedECG(
                trace_mask=trace_mask,
                trace_score=norm_score.astype(np.float32),
                stamp_mask=stamp_mask,
                handwriting_mask=hw_mask,
                grid_channel=grid_channel,
                ocr_label_image=ocr_label_image,
                stage_masks={
                    "illumination": stage_illum,
                    "cnn_unet_mask": cnn_mask,
                    "stamp_text_mask": stamp_mask,
                    "component_filter": trace_mask,
                },
            )

    # Fallback: Local adaptive threshold (Sauvola) + morphological grid removal
    stage_thresh = _sauvola_adaptive_threshold(gray_illum)
    stage_grid_removed = _remove_periodic_and_color_grid(stage_thresh, gray_illum, bgr_norm)

    masked_after_stamp = stage_grid_removed.copy()
    masked_after_stamp[stamp_mask > 0] = 0

    hw_mask = detect_handwriting_components(masked_after_stamp, hsv=hsv_norm)
    if np.any(hw_mask > 0):
        masked_after_stamp[hw_mask > 0] = 0
        stamp_mask = cv2.bitwise_or(stamp_mask, hw_mask)

    stage_stamp_text = stamp_mask.copy()
    trace_mask = _filter_isolated_components(masked_after_stamp)

    darkness = np.clip(255.0 - gray_illum, 0.0, 255.0)
    darkness[stamp_mask > 0] = 0.0
    nz_trace = darkness[trace_mask > 0]
    p95 = float(np.percentile(nz_trace, 95)) if nz_trace.size >= 20 else 90.0
    norm_score = np.clip(darkness / max(p95, 36.0), 0.0, 1.0).astype(np.float32)

    grid_channel = np.clip(255.0 - gray_illum, 0.0, 255.0)
    grid_channel[trace_mask > 0] = 0.0
    grid_channel[stamp_mask > 0] = 0.0

    return PreprocessedECG(
        trace_mask=trace_mask,
        trace_score=norm_score,
        stamp_mask=stamp_mask,
        handwriting_mask=hw_mask,
        grid_channel=grid_channel,
        ocr_label_image=ocr_label_image,
        stage_masks={
            "illumination": stage_illum,
            "threshold": stage_thresh,
            "grid_removal": stage_grid_removed,
            "stamp_text_mask": stage_stamp_text,
            "component_filter": trace_mask,
        },
    )
