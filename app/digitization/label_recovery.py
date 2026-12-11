"""Visual label recovery (multi-font template matching + small-patch classifier) and physiology validation."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import warnings

import cv2
import numpy as np

from app.schemas.ecg import DetectedLeadLabel

TARGET_LABELS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
TEMPLATE_NORM_H = 24


def _count_vertical_bars(patch_bin: np.ndarray) -> int:
    """Count distinct vertical ink columns separated by whitespace gaps (discriminates I/II/III)."""
    col_active = patch_bin.mean(axis=0) > 0.30
    bars = 0
    in_bar = False
    for act in col_active:
        if act and not in_bar:
            bars += 1
            in_bar = True
        elif not act:
            in_bar = False
    return bars


@lru_cache(maxsize=1)
def _get_lead_template_bank() -> dict[str, list[np.ndarray]]:
    """Build normalized binary templates across multiple sans/serif fonts & stroke weights."""
    bank: dict[str, list[np.ndarray]] = {tok: [] for tok in TARGET_LABELS}

    # 1. OpenCV Herschel fonts (bold/regular variations)
    cv_fonts = (
        (cv2.FONT_HERSHEY_SIMPLEX, 0.72, 1),
        (cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2),
        (cv2.FONT_HERSHEY_PLAIN, 1.35, 1),
    )
    for tok in TARGET_LABELS:
        for font_id, scale, thick in cv_fonts:
            canvas = np.zeros((64, 140), dtype=np.uint8)
            cv2.putText(canvas, tok, (8, 46), font_id, scale, 255, thick, cv2.LINE_AA)
            ys, xs = np.where(canvas > 80)
            if ys.size < 4 or xs.size < 2:
                continue
            crop = (canvas[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] > 80).astype(np.float32)
            bank[tok].append(crop)

    # 2. Core system TrueType fonts via Pillow (crisp sans/serif printer fonts if present)
    try:
        from PIL import Image, ImageDraw, ImageFont

        font_dirs = [Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts")]
        font_names = ["arial.ttf", "cour.ttf", "times.ttf", "DejaVuSans.ttf"]
        loaded_fonts = []
        for fdir in font_dirs:
            if not fdir.exists():
                continue
            for fname in font_names:
                fpath = fdir / fname
                if fpath.exists():
                    try:
                        loaded_fonts.append(ImageFont.truetype(str(fpath), 28))
                    except Exception:
                        pass
        for tok in TARGET_LABELS:
            for pil_font in loaded_fonts:
                im = Image.new("L", (140, 64), 0)
                draw = ImageDraw.Draw(im)
                draw.text((8, 12), tok, fill=255, font=pil_font)
                arr = np.asarray(im, dtype=np.uint8)
                ys, xs = np.where(arr > 80)
                if ys.size < 4 or xs.size < 2:
                    continue
                crop = (arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] > 80).astype(np.float32)
                bank[tok].append(crop)
    except Exception:
        pass

    return bank


def _score_patch_against_templates(patch_bin: np.ndarray) -> tuple[str | None, float]:
    """Match a binary character-group crop against multi-font ECG lead templates."""
    ph, pw = patch_bin.shape[:2]
    if ph < 5 or pw < 2:
        return None, 0.0
    patch_ar = pw / float(max(ph, 1))
    bank = _get_lead_template_bank()

    # Resize probe to fixed height while keeping aspect ratio, centered in padded comparison frame
    probe_f = cv2.resize(
        patch_bin.astype(np.float32),
        (max(3, int(round(pw * (TEMPLATE_NORM_H / float(ph))))), TEMPLATE_NORM_H),
        interpolation=cv2.INTER_AREA,
    )
    pr_w = probe_f.shape[1]
    pr_bars = _count_vertical_bars((probe_f > 0.35))

    scores_by_tok: dict[str, float] = {}
    for tok, tmpls in bank.items():
        best_tok_s = -1.0
        for tmpl in tmpls:
            th, tw = tmpl.shape
            t_ar = tw / float(max(th, 1))
            if abs(patch_ar - t_ar) > max(0.75, 0.65 * max(patch_ar, t_ar)):
                continue
            target_tw = max(3, int(round(tw * (TEMPLATE_NORM_H / float(th)))))
            if abs(target_tw - pr_w) > max(6, int(0.42 * max(target_tw, pr_w))):
                continue

            # Compare directly at matched width using normalized cosine / NCC similarity
            w_cmp = max(pr_w, target_tw)
            p_res = cv2.resize(probe_f, (w_cmp, TEMPLATE_NORM_H), interpolation=cv2.INTER_AREA)
            t_res = cv2.resize(tmpl, (w_cmp, TEMPLATE_NORM_H), interpolation=cv2.INTER_AREA)

            p_norm = p_res - float(np.mean(p_res))
            t_norm = t_res - float(np.mean(t_res))
            denom = float(np.linalg.norm(p_norm) * np.linalg.norm(t_norm))
            ncc = float(np.sum(p_norm * t_norm) / denom) if denom > 1e-5 else 0.0

            inter = float(np.sum((p_res > 0.35) & (t_res > 0.35)))
            union = float(np.sum((p_res > 0.35) | (t_res > 0.35)))
            iou = inter / max(union, 1.0)
            comb = 0.65 * ncc + 0.35 * iou
            if comb > best_tok_s:
                best_tok_s = comb

        # Structural penalty for bar-count mismatch on I / II / III
        if best_tok_s > 0 and tok in ("I", "II", "III"):
            exp_bars = len(tok)
            if abs(pr_bars - exp_bars) >= 2:
                best_tok_s -= 0.18
            elif pr_bars == exp_bars and patch_ar < 1.8:
                best_tok_s += 0.05

        scores_by_tok[tok] = best_tok_s

    ranked = sorted(scores_by_tok.items(), key=lambda kv: kv[1], reverse=True)
    if not ranked or ranked[0][1] < 0.56:
        return None, 0.0
    # Strict bar-and-aspect gate on ambiguous single-stroke 'I'
    if ranked[0][0] == "I" and (ranked[0][1] < 0.72 or pr_bars != 1 or patch_ar > 0.75):
        return None, 0.0
    second_s = ranked[1][1] if len(ranked) > 1 else 0.0
    if (ranked[0][1] - second_s) < 0.03:
        return None, 0.0
    return ranked[0][0], float(ranked[0][1])


def recover_labels_by_template_matching(
    image_bgr: np.ndarray | None,
    trace_mask: np.ndarray,
    search_windows: list[tuple[int, int, int, int]],
    existing_labels: list[DetectedLeadLabel],
) -> list[DetectedLeadLabel]:
    """Method 2 fallback: match isolated glyph clusters in row/col starts against multi-font lead templates."""
    if trace_mask.size == 0 or not search_windows:
        return []
    h, w = trace_mask.shape[:2]

    # Build crisp local glyph foreground (excluding colored grids & long waveform rules)
    if image_bgr is not None and image_bgr.shape[:2] == trace_mask.shape[:2]:
        b, g, r = cv2.split(image_bgr)
        max_rgb = np.maximum(np.maximum(r.astype(np.float32), g.astype(np.float32)), b.astype(np.float32))
        bg = cv2.morphologyEx(max_rgb, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        glyph_bin = (((bg - max_rgb) >= 18.0) & (max_rgb < 215.0)).astype(np.uint8) * 255
    else:
        glyph_bin = (trace_mask > 0).astype(np.uint8) * 255

    recovered: list[DetectedLeadLabel] = []
    min_ch = max(6, int(h * 0.005))
    max_ch = max(24, int(h * 0.040))

    for wx1, wy1, wx2, wy2 in search_windows:
        x1, y1 = max(0, wx1), max(0, wy1)
        x2, y2 = min(w, wx2), min(h, wy2)
        if x2 - x1 < 20 or y2 - y1 < 14:
            continue
        if any(
            x1 - 10 <= 0.5 * (lb.bbox[0] + lb.bbox[2]) <= x2 + 10
            and y1 - 8 <= 0.5 * (lb.bbox[1] + lb.bbox[3]) <= y2 + 8
            for lb in existing_labels
        ):
            continue

        crop = glyph_bin[y1:y2, x1:x2]
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(crop, connectivity=8)
        char_boxes: list[tuple[int, int, int, int]] = []
        for idx in range(1, n_lbl):
            cx = int(stats[idx, cv2.CC_STAT_LEFT])
            cy = int(stats[idx, cv2.CC_STAT_TOP])
            cw = int(stats[idx, cv2.CC_STAT_WIDTH])
            ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if not (min_ch <= ch <= max_ch and 2 <= cw <= int((x2 - x1) * 0.55) and area >= 10):
                continue
            if ch > (y2 - y1) * 0.42 and cw > 15:
                continue
            char_boxes.append((cx, cy, cx + cw, cy + ch))

        if not char_boxes:
            continue
        char_boxes.sort(key=lambda b: (b[0], b[1]))
        groups: list[list[tuple[int, int, int, int]]] = []
        for cb in char_boxes:
            c_cy = 0.5 * (cb[1] + cb[3])
            c_h = cb[3] - cb[1]
            placed = False
            for grp in groups:
                last = grp[-1]
                l_cy = 0.5 * (last[1] + last[3])
                l_h = last[3] - last[1]
                gap_x = cb[0] - last[2]
                if abs(c_cy - l_cy) <= max(5.0, 0.55 * min(c_h, l_h)) and -2 <= gap_x <= max(6, int(0.85 * max(c_h, l_h))):
                    grp.append(cb)
                    placed = True
                    break
            if not placed:
                groups.append([cb])

        best_cand: tuple[str, float, tuple[int, int, int, int]] | None = None
        for grp in groups:
            gx1 = min(b[0] for b in grp)
            gy1 = min(b[1] for b in grp)
            gx2 = max(b[2] for b in grp)
            gy2 = max(b[3] for b in grp)
            gw, gh = gx2 - gx1, gy2 - gy1
            if not (3 <= gw <= max(90, int((x2 - x1) * 0.70)) and min_ch <= gh <= max_ch):
                continue
            patch = crop[gy1:gy2, gx1:gx2] > 0
            tok, score = _score_patch_against_templates(patch)
            if tok is not None and (best_cand is None or score > best_cand[1]):
                best_cand = (tok, score, (x1 + gx1, y1 + gy1, x1 + gx2, y1 + gy2))

        if best_cand is not None:
            tok, score, abs_bbox = best_cand
            # Lead 'I' only ever belongs in the left column/start margin (never in middle/right columns)
            if tok == "I" and abs_bbox[0] > w * 0.38:
                continue
            # Require 'I' glyph patch to have clean empty vertical gap above/below (not a clipped QRS stroke)
            if tok == "I":
                gx_mid = int(0.5 * (abs_bbox[0] + abs_bbox[2]))
                h_pad_chk = max(4, abs_bbox[3] - abs_bbox[1])
                above_ink = trace_mask[max(0, abs_bbox[1] - 4) : abs_bbox[1], max(0, gx_mid - 2) : min(w, gx_mid + 3)]
                below_ink = trace_mask[abs_bbox[3] : min(h, abs_bbox[3] + 4), max(0, gx_mid - 2) : min(w, gx_mid + 3)]
                if (above_ink.size and (above_ink > 0).mean() > 0.35) or (below_ink.size and (below_ink > 0).mean() > 0.35):
                    continue
            conf = round(float(np.clip(0.55 + (score - 0.55) * 0.85, 0.62, 0.86)), 3)
            recovered.append(
                DetectedLeadLabel(
                    lead_name=tok,
                    bbox=abs_bbox,
                    ocr_confidence=conf,
                    raw_text=f"[TM]{tok}",
                    is_rhythm_strip=False,
                    source="template_match",
                )
            )

    return recovered


def _measure_lead_morphology(sig_mv: np.ndarray, fs_hz: int = 500) -> dict[str, float]:
    """Measure net QRS polarity, upright R amplitude, and pre-QRS P-wave prominence (NaN-safe)."""
    sig_fin = np.asarray(sig_mv, dtype=np.float32)
    fin_mask = np.isfinite(sig_fin)
    if int(fin_mask.sum()) < int(fs_hz * 0.6):
        return {"pos": 0.0, "neg": 0.0, "net": 0.0, "p_prom": 0.0, "clarity": 0.0}
    if not fin_mask.all():
        idx = np.arange(sig_fin.size)
        sig_work = np.interp(idx, idx[fin_mask], sig_fin[fin_mask]).astype(np.float32)
    else:
        sig_work = sig_fin
    med = float(np.median(sig_work))
    rel = sig_work - med
    pos = float(np.percentile(rel, 99.0))
    neg = float(-np.percentile(rel, 1.0))

    # Estimate R-peaks cleanly to probe pre-QRS P-wave clarity
    p_prom = 0.0
    try:
        from scipy.signal import find_peaks

        thr = max(0.25 * max(pos, neg), 0.12)
        pks, _ = find_peaks(np.abs(rel), height=thr, distance=max(10, int(0.28 * fs_hz)))
        if pks.size >= 1:
            p_vals: list[float] = []
            for rp in pks:
                ps = max(0, int(rp - 0.22 * fs_hz))
                pe = max(ps, int(rp - 0.06 * fs_hz))
                iso_s = max(0, ps - int(0.05 * fs_hz))
                if pe - ps >= 8:
                    iso = float(np.median(rel[iso_s:ps])) if ps - iso_s >= 4 else 0.0
                    p_vals.append(float(np.percentile(rel[ps:pe], 95.0) - iso))
            if p_vals:
                p_prom = max(0.0, float(np.median(p_vals)))
    except Exception:
        pass

    return {
        "pos": round(pos, 4),
        "neg": round(neg, 4),
        "net": round(pos - neg, 4),
        "p_prom": round(p_prom, 4),
        "clarity": round(pos + 1.5 * p_prom, 4),
    }


def check_inferred_leads_physiology(
    signals_mv: dict[str, np.ndarray],
    lead_qualities: list,
    fs_hz: int = 500,
) -> tuple[list[str], bool]:
    """Verify inferred limb lead assignments physiologically (aVR mostly negative, Lead II clears P & R).

    Returns (warning_flags, suggests_cabrera_or_mismatch).
    """
    flags: list[str] = []
    mismatch = False
    morph_by_lead = {
        name: _measure_lead_morphology(sig, fs_hz=fs_hz)
        for name, sig in signals_mv.items()
    }
    q_by_name = {q.lead_name: q for q in lead_qualities}

    # 1. Check inferred / layout-fitted aVR lead: standard aVR must be predominantly negative
    for name, q in q_by_name.items():
        base = name.split("_block")[0].removesuffix("_RHYTHM").removesuffix("_MEDIAN")
        src = getattr(q, "detection_source", "inferred")
        if base != "aVR" or (not q.inferred and src not in ("layout_fitted", "layout-fitted")) or name not in morph_by_lead:
            continue
        m = morph_by_lead[name]
        if m["pos"] > max(0.15, m["neg"] * 1.45) and m["net"] > 0.10:
            mismatch = True
            q.confidence = round(max(0.15, q.confidence * 0.78), 3)
            flags.append(
                f"Physiology check on {src} {name}: predominantly positive QRS/wave "
                f"(+{m['pos']:.2f}/-{m['neg']:.2f} mV; expected negative in standard aVR — verify -aVR/Cabrera or lead shift)."
            )

    # 2. Check inferred / layout-fitted Lead II: should show clearest upright P wave + R peak among limb leads
    limb_bases = ("I", "II", "III", "aVL", "aVF")
    for name, q in q_by_name.items():
        base = name.split("_block")[0].removesuffix("_RHYTHM").removesuffix("_MEDIAN")
        src = getattr(q, "detection_source", "inferred")
        if base != "II" or (not q.inferred and src not in ("layout_fitted", "layout-fitted")) or name not in morph_by_lead:
            continue
        sfx = f"_block{q.block_index}" if "_block" in name else ""
        ii_m = morph_by_lead[name]
        peer_clarities = [
            (lb, morph_by_lead[f"{lb}{sfx}"]["clarity"])
            for lb in limb_bases
            if lb != "II" and f"{lb}{sfx}" in morph_by_lead
        ]
        if not peer_clarities and sfx == "":
            peer_clarities = [
                (lb, morph_by_lead[lb]["clarity"])
                for lb in limb_bases
                if lb != "II" and lb in morph_by_lead
            ]
        if peer_clarities:
            best_peer_name, best_peer_val = max(peer_clarities, key=lambda kv: kv[1])
            if best_peer_val > 0.35 and ii_m["clarity"] < best_peer_val * 0.38:
                mismatch = True
                q.confidence = round(max(0.15, q.confidence * 0.82), 3)
                flags.append(
                    f"Physiology check on inferred {name}: weak P+R prominence ({ii_m['clarity']:.2f} mV) "
                    f"compared with {best_peer_name} ({best_peer_val:.2f} mV)."
                )

    return flags, mismatch
