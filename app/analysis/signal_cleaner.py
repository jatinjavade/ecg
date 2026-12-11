"""Diagnostic-bandwidth ECG signal cleaner (preserves ST segment morphology)."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt


def clean_diagnostic_ecg(
    signal_mv: np.ndarray,
    fs_hz: int = 500,
    mains_hz: float = 50.0,
    preserve_nans: bool = False,
) -> np.ndarray:
    """Clean digitized ECG at 0.05-40 Hz zero-phase safely handling NaN gap spans."""
    x = np.asarray(signal_mv, dtype=np.float64).copy()
    if x.size < 60:
        return x.astype(np.float32)

    finite_mask = np.isfinite(x)
    n_finite = int(finite_mask.sum())
    if n_finite < 24:
        return np.zeros_like(x, dtype=np.float32)

    if n_finite < x.size:
        idx = np.arange(x.size)
        x[~finite_mask] = np.interp(idx[~finite_mask], idx[finite_mask], x[finite_mask])

    # Remove DC offset
    x = x - np.median(x)

    # 1. Zero-phase 0.05 Hz high-pass (diagnostic standard for ST preservation)
    if x.size > 400:
        sos_hp = butter(2, 0.05 / (0.5 * fs_hz), btype="highpass", output="sos")
        x = sosfiltfilt(sos_hp, x)

    # 2. 50 Hz mains notch (India standard)
    if x.size > 80 and fs_hz > mains_hz * 2.5:
        b_n, a_n = iirnotch(w0=mains_hz / (0.5 * fs_hz), Q=30.0)
        x = filtfilt(b_n, a_n, x)

    # 3. Gentle 40 Hz low-pass to remove digitization quantization jitter while preserving QRS
    if x.size > 80 and fs_hz >= 120:
        sos_lp = butter(3, 40.0 / (0.5 * fs_hz), btype="lowpass", output="sos")
        x = sosfiltfilt(sos_lp, x)

    if preserve_nans and n_finite < x.size:
        x[~finite_mask] = np.nan

    return x.astype(np.float32)
