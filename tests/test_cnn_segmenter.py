"""Unit tests for the ONNX Runtime 2D U-Net ECG trace segmenter."""

from __future__ import annotations

import cv2
import numpy as np

from app.digitization.cnn_segmenter import is_cnn_model_available, segment_ecg_traces_onnx
from app.digitization.preprocessor import preprocess_ecg_image


def _make_sample_patch(h: int = 256, w: int = 256) -> np.ndarray:
    img = np.full((h, w, 3), 250, dtype=np.uint8)
    for x in range(0, w, 8):
        cv2.line(img, (x, 0), (x, h - 1), (220, 220, 250), 1)
    for y in range(0, h, 8):
        cv2.line(img, (0, y), (w - 1, y), (220, 220, 250), 1)
    xs = np.arange(0, w, dtype=np.int32)
    ys = (h // 2 - 30 * np.exp(-0.5 * ((xs - w // 2) / 3.0) ** 2)).astype(np.int32)
    pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, (20, 20, 20), thickness=2)
    return img


def test_preprocessor_fallback_when_cnn_disabled() -> None:
    img = _make_sample_patch()
    res = preprocess_ecg_image(img, use_cnn=False)
    assert res.trace_mask.shape == (256, 256)
    assert res.trace_mask.dtype == np.uint8
    assert "grid_removal" in res.stage_masks
    assert np.any(res.trace_mask > 0)


def test_onnx_cnn_segmenter_if_model_present() -> None:
    if not is_cnn_model_available():
        return
    img = _make_sample_patch(300, 320)
    prob_map, binary_mask = segment_ecg_traces_onnx(img)
    assert prob_map.shape == (300, 320)
    assert prob_map.dtype == np.float32
    assert binary_mask.shape == (300, 320)
    assert binary_mask.dtype == np.uint8
    assert np.any(binary_mask > 0)

    res = preprocess_ecg_image(img, use_cnn=True)
    assert "cnn_unet_mask" in res.stage_masks
