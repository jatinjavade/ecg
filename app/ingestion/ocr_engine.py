"""Unified local OCR engine (RapidOCR PP-OCRv4 + Tesseract OSD/fallback).

Strictly local execution for DPDP Act 2023 compliance (zero external cloud calls).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import cv2
import numpy as np
import pytesseract

TESSERACT_DEFAULT_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if TESSERACT_DEFAULT_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_DEFAULT_PATH)


@dataclass
class OCRLine:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2

    @property
    def center_x(self) -> float:
        return 0.5 * (self.bbox[0] + self.bbox[2])

    @property
    def center_y(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])

    @property
    def width(self) -> int:
        return max(1, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(1, self.bbox[3] - self.bbox[1])


@lru_cache(maxsize=1)
def _get_rapidocr():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


@lru_cache(maxsize=1)
def _get_relaxed_rapidocr():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(det_box_thresh=0.22, det_thresh=0.18, text_score=0.20)


def _safe_rapidocr_infer(engine, image_bgr: np.ndarray, max_dim: int = 1800) -> tuple[list | None, float]:
    """Run RapidOCR safely with dimension cap and half-res OOM retry."""
    h, w = image_bgr.shape[:2]
    scale = 1.0
    proc = image_bgr
    if max_dim > 0 and max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        proc = cv2.resize(
            image_bgr,
            (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    for attempt_scale in (1.0, 0.6):
        cur = proc
        eff_scale = scale
        if attempt_scale < 1.0:
            eff_scale = scale * attempt_scale
            cur = cv2.resize(
                proc,
                (max(8, int(round(proc.shape[1] * attempt_scale))), max(8, int(round(proc.shape[0] * attempt_scale)))),
                interpolation=cv2.INTER_AREA,
            )
        try:
            result, _ = engine(cur)
            return result, eff_scale
        except Exception:
            continue
    return None, scale


def _run_rapidocr_on_crop(
    image_bgr: np.ndarray,
    engine,
    max_dim: int | None = 1800,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[OCRLine]:
    cap = 1800 if max_dim is None else max_dim
    result, scale = _safe_rapidocr_infer(engine, image_bgr, max_dim=cap)
    lines: list[OCRLine] = []
    if not result:
        return lines

    inv_scale = 1.0 / max(scale, 1e-6)
    for item in result:
        pts, text, conf = item[0], str(item[1]).strip(), float(item[2])
        if not text:
            continue
        xs = [p[0] * inv_scale + offset_x for p in pts]
        ys = [p[1] * inv_scale + offset_y for p in pts]
        lines.append(
            OCRLine(
                text=text,
                confidence=conf,
                bbox=(int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))),
            )
        )
    return lines


def run_ocr_lines(image_bgr: np.ndarray, max_dim: int = 2200) -> list[OCRLine]:
    """Run RapidOCR on a BGR image and return normalized bounding boxes in original pixel coords."""
    lines = _run_rapidocr_on_crop(image_bgr, _get_rapidocr(), max_dim=max_dim)
    lines.sort(key=lambda l: (l.bbox[1], l.bbox[0]))
    return lines


def run_tiled_ocr_lines(
    image_bgr: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
) -> list[OCRLine]:
    """Run native-resolution overlapping tile OCR over waveform zone to detect small lead labels."""
    h, w = image_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = roi if roi is not None else (0, 0, w, h)
    rx1, ry1 = max(0, rx1), max(0, ry1)
    rx2, ry2 = min(w, rx2), min(h, ry2)
    rw, rh = rx2 - rx1, ry2 - ry1
    if rw < 40 or rh < 40:
        return []

    # Tile so each crop fits cleanly inside DBNet's resolution without shrinking tiny 12-16px labels
    grid_rows = 3 if rh > rw * 0.55 else 2
    grid_cols = 4
    tile_h = rh / grid_rows
    tile_w = rw / grid_cols
    pad_x = max(12, int(rw * 0.04))
    pad_y = max(12, int(rh * 0.05))

    engine = _get_relaxed_rapidocr()
    lines: list[OCRLine] = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            tx1 = max(0, int(rx1 + c * tile_w - pad_x))
            ty1 = max(0, int(ry1 + r * tile_h - pad_y))
            tx2 = min(w, int(rx1 + (c + 1) * tile_w + pad_x))
            ty2 = min(h, int(ry1 + (r + 1) * tile_h + pad_y))
            if tx2 - tx1 < 20 or ty2 - ty1 < 20:
                continue
            crop = image_bgr[ty1:ty2, tx1:tx2]
            lines.extend(_run_rapidocr_on_crop(crop, engine, max_dim=None, offset_x=tx1, offset_y=ty1))

    lines.sort(key=lambda l: (l.bbox[1], l.bbox[0]))
    return lines


def _enhance_crop_for_ocr(crop_bgr: np.ndarray, mode: str = "gray_clean") -> np.ndarray:
    """Suppress colored gridlines and enhance faint/small text strokes for retry OCR."""
    b, g, r = cv2.split(crop_bgr)
    max_rgb = np.maximum(np.maximum(r.astype(np.float32), g.astype(np.float32)), b.astype(np.float32))
    bg = cv2.morphologyEx(max_rgb, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    dark = np.clip(bg - max_rgb, 0.0, 255.0)
    p99 = max(float(np.percentile(dark, 99.5)), 24.0) if dark.size else 255.0
    norm = np.clip(dark * (255.0 / p99), 0, 255).astype(np.uint8)
    inv = 255 - norm
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(inv)
    if mode == "adaptive":
        adap = cv2.adaptiveThreshold(
            clahe,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            9,
        )
        return cv2.cvtColor(adap, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)


def _rotate_crop_and_map_boxes(
    crop_bgr: np.ndarray,
    angle_deg: float,
    engine,
    offset_x: int,
    offset_y: int,
) -> list[OCRLine]:
    """Run OCR on rotated crop and project detected bounding boxes back into original coords."""
    h, w = crop_bgr.shape[:2]
    if abs(angle_deg) < 0.05:
        return _run_rapidocr_on_crop(crop_bgr, engine, max_dim=1600, offset_x=offset_x, offset_y=offset_y)

    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    rot_img = cv2.warpAffine(
        crop_bgr,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    inv_M = cv2.invertAffineTransform(M)
    result, det_scale = _safe_rapidocr_infer(engine, rot_img, max_dim=1600)
    lines: list[OCRLine] = []
    if not result:
        return lines

    inv_det = 1.0 / max(det_scale, 1e-6)
    for item in result:
        pts, text, conf = item[0], str(item[1]).strip(), float(item[2])
        if not text:
            continue
        pts_arr = np.array(pts, dtype=np.float32) * inv_det
        orig_pts = (inv_M[:, :2] @ pts_arr.T).T + inv_M[:, 2]
        xs = orig_pts[:, 0] + offset_x
        ys = orig_pts[:, 1] + offset_y
        lines.append(
            OCRLine(
                text=text,
                confidence=conf,
                bbox=(int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))),
            )
        )
    return lines


def run_retry_ocr_on_crops(
    image_bgr: np.ndarray,
    rois: list[tuple[int, int, int, int]],
    scale: float = 2.5,
    angles: tuple[float, ...] = (0.0, -4.0, 4.0),
) -> list[OCRLine]:
    """Retry OCR by packing ROIs into compact bounded collage sheets with 2.5x scaling, adaptive thresholding & small rotations."""
    h, w = image_bgr.shape[:2]
    engine = _get_relaxed_rapidocr()
    valid_rois: list[tuple[int, int, int, int]] = []
    for rx1, ry1, rx2, ry2 in rois:
        x1, y1 = max(0, rx1), max(0, ry1)
        x2, y2 = min(w, rx2), min(h, ry2)
        if x2 - x1 >= 18 and y2 - y1 >= 14:
            valid_rois.append((x1, y1, x2, y2))
    if not valid_rois:
        return []

    pad_px = 20
    max_sheet_h = 1100
    up_crops: list[tuple[np.ndarray, int, int, float]] = []
    for x1, y1, x2, y2 in valid_rois[:20]:
        crop = image_bgr[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        eff_scale = min(scale, 1080.0 / max(ch, cw, 1))
        uw = max(20, int(round(cw * eff_scale)))
        uh = max(20, int(round(ch * eff_scale)))
        up_c = cv2.resize(crop, (uw, uh), interpolation=cv2.INTER_CUBIC)
        up_crops.append((up_c, x1, y1, eff_scale))

    # Split crops into height-bounded composite collage chunks (<= 1280px tall) so DBNet never OOMs
    batches: list[list[tuple[np.ndarray, int, int, float]]] = []
    cur_batch: list[tuple[np.ndarray, int, int, float]] = []
    cur_h = pad_px
    for item in up_crops:
        uh = item[0].shape[0]
        if cur_batch and cur_h + uh + pad_px > max_sheet_h:
            batches.append(cur_batch)
            cur_batch = [item]
            cur_h = pad_px + uh + pad_px
        else:
            cur_batch.append(item)
            cur_h += uh + pad_px
    if cur_batch:
        batches.append(cur_batch)

    collected: list[OCRLine] = []
    for batch in batches:
        batch_w = max(w_i.shape[1] for w_i, _, _, _ in batch) + 2 * pad_px
        batch_h = pad_px + sum(w_i.shape[0] + pad_px for w_i, _, _, _ in batch)
        collage = np.full((batch_h, max(40, batch_w), 3), 255, dtype=np.uint8)
        slots: list[tuple[int, int, int, int, int, int, float]] = []
        cur_y = pad_px
        for up_c, ox1, oy1, esc in batch:
            uh, uw = up_c.shape[:2]
            collage[cur_y : cur_y + uh, pad_px : pad_px + uw] = up_c
            slots.append((cur_y, cur_y + uh, uw, uh, ox1, oy1, esc))
            cur_y += uh + pad_px

        def _map_collage_lines(raw_lines: list[OCRLine], batch_slots=slots) -> list[OCRLine]:
            mapped: list[OCRLine] = []
            for ln in raw_lines:
                cx, cy = ln.center_x, ln.center_y
                for sy1, sy2, sw, _, ox1, oy1, esc in batch_slots:
                    if sy1 <= cy <= sy2 and pad_px <= cx <= pad_px + sw:
                        mapped.append(
                            OCRLine(
                                text=ln.text,
                                confidence=ln.confidence,
                                bbox=(
                                    int(round(ox1 + (ln.bbox[0] - pad_px) / esc)),
                                    int(round(oy1 + (ln.bbox[1] - sy1) / esc)),
                                    int(round(ox1 + (ln.bbox[2] - pad_px) / esc)),
                                    int(round(oy1 + (ln.bbox[3] - sy1) / esc)),
                                ),
                            )
                        )
                        break
            return mapped

        batch_collected: list[OCRLine] = []
        for mode in ("gray_clean", "adaptive"):
            enh = _enhance_crop_for_ocr(collage, mode=mode)
            raw0 = _rotate_crop_and_map_boxes(enh, 0.0, engine, offset_x=0, offset_y=0)
            batch_collected.extend(_map_collage_lines(raw0))
            if len([ln for ln in batch_collected if len(ln.text.strip()) <= 6]) >= max(2, len(batch) // 2):
                break

        if len([ln for ln in batch_collected if len(ln.text.strip()) <= 6]) < 2 and len(angles) > 1:
            enh_gray = _enhance_crop_for_ocr(collage, mode="gray_clean")
            for ang in angles:
                if abs(ang) < 0.1:
                    continue
                raw_rot = _rotate_crop_and_map_boxes(enh_gray, ang, engine, offset_x=0, offset_y=0)
                batch_collected.extend(_map_collage_lines(raw_rot))
        collected.extend(batch_collected)

    collected.sort(key=lambda l: (l.bbox[1], l.bbox[0]))
    return collected


def detect_tesseract_osd(image_bgr: np.ndarray) -> tuple[int, float]:
    """Return clockwise rotation angle needed (0, 90, 180, 270) and OSD confidence."""
    try:
        h, w = image_bgr.shape[:2]
        scale = min(1.0, 1400.0 / max(h, w))
        small = (
            cv2.resize(image_bgr, (int(w * scale), int(h * scale)))
            if scale < 1.0
            else image_bgr
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        osd = pytesseract.image_to_osd(gray, config="--psm 0")
        rot_match = re.search(r"Rotate:\s*(\d+)", osd)
        conf_match = re.search(r"Orientation confidence:\s*([\d.]+)", osd)
        rot = int(rot_match.group(1)) if rot_match else 0
        conf = float(conf_match.group(1)) if conf_match else 0.0
        return rot, conf
    except Exception:
        return 0, 0.0
