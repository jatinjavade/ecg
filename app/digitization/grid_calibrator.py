"""Grid spacing estimation (FFT/autocorrelation) and 1 mV calibration pulse detection."""

from __future__ import annotations

import cv2
import numpy as np

from app.schemas.ecg import CalibrationInfo


def _estimate_period_1d(signal: np.ndarray, min_lag: int, max_lag: int) -> float | None:
    """Estimate periodic 1mm or 5mm grid spacing via normalized autocorrelation peaks."""
    if signal.size < max_lag * 3:
        return None
    s = signal - np.mean(signal)
    std = float(np.std(s))
    if std < 1e-5:
        return None
    s /= std
    corr = np.correlate(s, s, mode="full")[len(s) - 1 :]
    corr /= max(corr[0], 1e-6)
    window = corr[min_lag : min(max_lag, len(corr))]
    if window.size == 0:
        return None
    peak_rel = int(np.argmax(window))
    peak_val = float(window[peak_rel])
    if peak_val < 0.18:
        return None
    return float(min_lag + peak_rel)


def estimate_grid_px_per_mm(
    grid_channel: np.ndarray,
    image_shape: tuple[int, int],
    pdf_width_pts: float | None = None,
) -> tuple[float, float, str]:
    """Return (px_per_mm_x, px_per_mm_y, source) using grid autocorrelation or physical DPI."""
    h, w = image_shape[:2]
    # Focus on central waveform region
    roi = grid_channel[int(h * 0.20) : int(h * 0.88), int(w * 0.08) : int(w * 0.92)]

    # Expected 5 mm major box in typical 150-350 DPI scans is ~25 to ~95 px (1mm ~ 5 to 19 px)
    min_5mm = max(16, int(w * 0.010))
    max_5mm = min(140, int(w * 0.060))

    col_profile = roi.mean(axis=0)
    row_profile = roi.mean(axis=1)

    p5_x = _estimate_period_1d(col_profile, min_5mm, max_5mm)
    p5_y = _estimate_period_1d(row_profile, min_5mm, max_5mm)

    if p5_x is not None and p5_y is not None:
        # Check if detected lag is 1mm instead of 5mm (if small, < 18px)
        px_mm_x = p5_x / 5.0 if p5_x >= 20.0 else p5_x
        px_mm_y = p5_y / 5.0 if p5_y >= 20.0 else p5_y
        # Sanity check aspect ratio near 1:1
        if 0.80 <= (px_mm_x / max(px_mm_y, 1e-6)) <= 1.25:
            return px_mm_x, px_mm_y, "grid_autocorr"

    # Fallback: physical PDF width (25.4 mm per 72 pts) for standard sheet sizes
    if pdf_width_pts and 200.0 <= pdf_width_pts <= 1500.0:
        phys_mm_w = pdf_width_pts * (25.4 / 72.0)
        px_mm = w / phys_mm_w
        if 3.0 <= px_mm <= 35.0:
            return px_mm, px_mm, "pdf_dimensions"

    # Standard A4 fallback (~297 mm landscape / ~210 mm portrait)
    px_mm = w / (297.0 if w >= h else 210.0)
    return px_mm, px_mm, "a4_fallback"


def detect_calibration_pulses_mv(
    trace_mask: np.ndarray,
    px_per_mm_y: float,
    px_per_mm_x: float,
) -> float | None:
    """Detect rectangular 1 mV calibration pulses near row left edges and infer gain (mm/mV)."""
    h, w = trace_mask.shape[:2]
    # Look in left strip (0..14% width) across central rows
    left_roi = trace_mask[int(h * 0.15) : int(h * 0.92), : int(w * 0.14)]
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(left_roi, connectivity=8)
    if num_labels <= 1:
        return None

    heights_mm: list[float] = []
    expected_w_px_min = max(4.0, 2.5 * px_per_mm_x)
    expected_w_px_max = max(12.0, 9.5 * px_per_mm_x)

    for i in range(1, num_labels):
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        # Calibration pulse has steep box outline, width ~5mm, height ~5mm (half) or ~10mm (std)
        if expected_w_px_min <= bw <= expected_w_px_max and bh >= 3.5 * px_per_mm_y:
            # Verify rectangularity: top/left/right border pixels exist without solid fill
            fill_ratio = area / float(max(1, bw * bh))
            if 0.08 <= fill_ratio <= 0.45:
                h_mm = bh / max(px_per_mm_y, 1e-6)
                if 3.5 <= h_mm <= 24.0:
                    heights_mm.append(h_mm)

    if not heights_mm:
        return None
    med_h_mm = float(np.median(heights_mm))
    # Snap to nearest clinical gain (5, 10, 20 mm/mV) if within 20%
    for std_gain in (5.0, 10.0, 20.0):
        if abs(med_h_mm - std_gain) / std_gain <= 0.22:
            return std_gain
    return round(med_h_mm, 1)


def calibrate_ecg_page(
    calibration: CalibrationInfo,
    trace_mask: np.ndarray,
    grid_channel: np.ndarray,
    pdf_width_pts: float | None = None,
) -> CalibrationInfo:
    """Populate pixel-to-mm scales and cross-verify printed gain against 1 mV pulses."""
    px_x, px_y, src = estimate_grid_px_per_mm(grid_channel, trace_mask.shape, pdf_width_pts)
    calibration.px_per_mm_x = round(px_x, 3)
    calibration.px_per_mm_y = round(px_y, 3)

    pulse_gain = detect_calibration_pulses_mv(trace_mask, px_y, px_x)
    if pulse_gain is not None and calibration.gain_source == "default":
        calibration.limb_gain_mm_mv = pulse_gain
        calibration.chest_gain_mm_mv = pulse_gain
        calibration.gain_source = f"pulse+{src}"
    elif calibration.gain_source == "default":
        calibration.gain_source = f"default+{src}"

    return calibration
