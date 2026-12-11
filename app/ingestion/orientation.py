"""4-way orientation detection (0/90/180/270) and fine deskew for scanned ECG/CTMT pages."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.ingestion.ocr_engine import detect_tesseract_osd, run_ocr_lines

CARDIAC_KEYWORDS = (
    "bpm",
    "mm/s",
    "mm/mv",
    "cm/mv",
    "avr",
    "avl",
    "avf",
    "supine",
    "standing",
    "bruce",
    "recovery",
    "post j",
    "postj",
    "st level",
    "st slope",
    "qrs",
    "qtc",
    "sinus",
    "ecg",
    "median",
    "speed",
    "filter",
    "rate",
    "axis",
    "interval",
    "normal",
)

HEADER_TOP_KEYWORDS = (
    "rate",
    "bpm",
    "age",
    "sex",
    "gender",
    "patient",
    "name",
    "summary",
    "protocol",
    "stage",
    "hr:",
    "hospital",
    "diagnostic",
    "sinus",
)


@dataclass
class OrientedPage:
    image_bgr: np.ndarray
    rotation_applied_deg: int  # clockwise degrees rotated to fix orientation (0, 90, 180, 270)
    skew_corrected_deg: float


def rotate_cw(image_bgr: np.ndarray, cw_deg: int) -> np.ndarray:
    cw_deg = cw_deg % 360
    if cw_deg == 90:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    if cw_deg == 180:
        return cv2.rotate(image_bgr, cv2.ROTATE_180)
    if cw_deg == 270:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image_bgr


def _analyze_orientation_candidate(image_bgr: np.ndarray) -> dict:
    """Measure horizontal vs vertical text box counts, keyword hits, and top-header alignment."""
    h, w = image_bgr.shape[:2]
    lines = run_ocr_lines(image_bgr, max_dim=1150)
    if not lines:
        return {"horiz": 0, "vert": 0, "kw_hits": 0, "top_hdr": 0, "score": 0.0}

    horiz = sum(1 for l in lines if len(l.text) >= 3 and l.width >= 1.25 * l.height)
    vert = sum(1 for l in lines if len(l.text) >= 3 and l.height >= 1.25 * l.width)

    joined = " ".join(l.text.lower() for l in lines)
    kw_hits = sum(1 for kw in CARDIAC_KEYWORDS if kw in joined)

    # Check if header/patient/rate lines sit in top half (upright) vs bottom half (upside down)
    top_hdr = sum(
        1
        for l in lines
        if l.center_y < h * 0.40 and any(hk in l.text.lower() for hk in HEADER_TOP_KEYWORDS)
    )
    bot_hdr = sum(
        1
        for l in lines
        if l.center_y > h * 0.65 and any(hk in l.text.lower() for hk in HEADER_TOP_KEYWORDS)
    )

    # Penalty if scanner watermark sits at top instead of bottom
    scanner_top = sum(
        1
        for l in lines
        if l.center_y < h * 0.25 and ("oken" in l.text.lower() or "scanned with" in l.text.lower())
    )

    avg_conf = float(np.mean([l.confidence for l in lines]))
    score = (
        (horiz - 1.5 * vert) * 2.0
        + kw_hits * 5.0
        + (top_hdr - bot_hdr) * 6.0
        - scanner_top * 10.0
        + avg_conf * 3.0
    )
    return {
        "horiz": horiz,
        "vert": vert,
        "kw_hits": kw_hits,
        "top_hdr": top_hdr,
        "score": score,
    }


def _estimate_fine_skew(image_bgr: np.ndarray) -> float:
    """Estimate fine skew angle within [-10, +10] degrees using dominant line segments."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(1.0, 1200.0 / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)))

    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 720,
        threshold=120,
        minLineLength=max(80, int(gray.shape[1] * 0.15)),
        maxLineGap=20,
    )
    if lines is None:
        return 0.0

    angles: list[float] = []
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = line
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 20:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if -10.0 <= angle <= 10.0:
            angles.append(angle)

    if len(angles) < 3:
        return 0.0
    median_angle = float(np.median(angles))
    return median_angle if abs(median_angle) >= 0.35 else 0.0


def _rotate_fine(image_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        image_bgr,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def normalize_orientation(image_bgr: np.ndarray) -> OrientedPage:
    """Fix 90/180/270 rotation and fine skew robustly on thermal ECG/CTMT scans."""
    # Step 1: Test 0 deg first to determine if text axis is horizontal vs rotated 90/270
    stat0 = _analyze_orientation_candidate(image_bgr)

    if stat0["horiz"] >= max(6, 2 * stat0["vert"]):
        # Axis is already horizontal (0 or 180). Check OSD only for upside-down (180).
        osd_rot, osd_conf = detect_tesseract_osd(image_bgr)
        if osd_rot == 180 and osd_conf >= 2.5:
            stat180 = _analyze_orientation_candidate(rotate_cw(image_bgr, 180))
            best_rot = 180 if stat180["score"] > stat0["score"] else 0
        else:
            best_rot = 0
    else:
        # Text is vertical (or sparse): compare 90 vs 270 (and 0/180 just in case)
        best_rot = 0
        best_score = stat0["score"]
        for deg in (270, 90, 180):
            cand = rotate_cw(image_bgr, deg)
            st = _analyze_orientation_candidate(cand)
            if st["score"] > best_score:
                best_score = st["score"]
                best_rot = deg

        # Final 180 sanity check using Tesseract OSD on the chosen horizontal orientation
        chosen_img = rotate_cw(image_bgr, best_rot)
        osd_rot, osd_conf = detect_tesseract_osd(chosen_img)
        if osd_rot == 180 and osd_conf >= 2.0:
            flipped = (best_rot + 180) % 360
            st_cur = _analyze_orientation_candidate(chosen_img)
            st_flip = _analyze_orientation_candidate(rotate_cw(image_bgr, flipped))
            if st_flip["score"] >= st_cur["score"] - 2.0:
                best_rot = flipped

    upright = rotate_cw(image_bgr, best_rot)
    skew = _estimate_fine_skew(upright)
    if abs(skew) >= 0.35:
        upright = _rotate_fine(upright, skew)
    else:
        skew = 0.0

    return OrientedPage(
        image_bgr=upright,
        rotation_applied_deg=best_rot,
        skew_corrected_deg=round(skew, 2),
    )
