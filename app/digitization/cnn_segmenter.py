"""ONNX Runtime 2D U-Net CNN segmenter for ECG waveform trace extraction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_ONNX_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "ecg_trace_unet.onnx"


def is_cnn_model_available(model_path: Path | str = DEFAULT_ONNX_MODEL_PATH) -> bool:
    """Return True if the exported ONNX segmentation model exists on disk."""
    return Path(model_path).is_file()


@lru_cache(maxsize=2)
def _get_ort_session(model_path_str: str) -> ort.InferenceSession:
    """Load and cache an ONNX Runtime InferenceSession."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = [p for p in ("CPUExecutionProvider",) if p in ort.get_available_providers()]
    if not providers:
        providers = ort.get_available_providers()
    return ort.InferenceSession(model_path_str, sess_options=opts, providers=providers)


def segment_ecg_traces_onnx(
    image_bgr: np.ndarray,
    model_path: Path | str = DEFAULT_ONNX_MODEL_PATH,
    tile_size: int = 256,
    overlap: int = 32,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Run tiled ONNX U-Net CNN inference on a BGR ECG image.

    Returns:
        prob_map: float32 array (H, W) in [0.0, 1.0] representing trace probability.
        binary_mask: uint8 array (H, W) with 0 or 255.
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"ONNX trace segmentation model not found: {path}")

    session = _get_ort_session(str(path.resolve()))
    input_name = session.get_inputs()[0].name

    h, w = image_bgr.shape[:2]
    stride = max(32, tile_size - overlap)

    # Pad image to at least tile_size and cleanly cover right/bottom edges
    pad_h = max(0, tile_size - h) if h < tile_size else (stride - (h - tile_size) % stride) % stride
    pad_w = max(0, tile_size - w) if w < tile_size else (stride - (w - tile_size) % stride) % stride
    if pad_h > 0 or pad_w > 0:
        padded = cv2.copyMakeBorder(image_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        padded = image_bgr

    ph, pw = padded.shape[:2]
    prob_acc = np.zeros((ph, pw), dtype=np.float32)
    weight_acc = np.zeros((ph, pw), dtype=np.float32)

    # Smooth 2D blending window to eliminate tile boundary seams
    win_1d = np.hanning(tile_size).astype(np.float32)
    win_1d = np.clip(win_1d, 0.05, 1.0)
    win_2d = np.outer(win_1d, win_1d)

    # Batch tiles for faster ONNX Runtime execution
    coords: list[tuple[int, int]] = []
    tiles: list[np.ndarray] = []
    for y in range(0, ph - tile_size + 1, stride):
        for x in range(0, pw - tile_size + 1, stride):
            tile = padded[y : y + tile_size, x : x + tile_size]
            tiles.append(tile.transpose(2, 0, 1).astype(np.float32) / 255.0)
            coords.append((y, x))

    batch_size = 16
    for i in range(0, len(tiles), batch_size):
        batch_np = np.stack(tiles[i : i + batch_size], axis=0)
        preds = session.run(None, {input_name: batch_np})[0]  # (B, 1, H, W)
        for j, (y, x) in enumerate(coords[i : i + batch_size]):
            p = preds[j, 0]
            prob_acc[y : y + tile_size, x : x + tile_size] += p * win_2d
            weight_acc[y : y + tile_size, x : x + tile_size] += win_2d

    prob_map = (prob_acc / np.maximum(weight_acc, 1e-6))[:h, :w].astype(np.float32)
    binary_mask = np.where(prob_map >= threshold, 255, 0).astype(np.uint8)
    return prob_map, binary_mask
