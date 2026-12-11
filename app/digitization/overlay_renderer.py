"""Visual verification overlay renderer (draws NaN-split red traces, start/end/gap markers & self-check badges)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.digitization.lead_locator import LeadRegion
from app.schemas.ecg import LeadQualityMetrics


def _draw_polyline_with_markers(
    canvas: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    color: tuple[int, int, int] = (0, 0, 235),
) -> None:
    """Render contiguous non-NaN vertices plus start/end markers."""
    if len(xs) < 2:
        return
    xs_f = np.asarray(xs, dtype=np.float32)
    ys_f = np.asarray(ys, dtype=np.float32)
    fin = np.isfinite(xs_f) & np.isfinite(ys_f)
    if int(fin.sum()) < 2:
        return
    fin_idx = np.where(fin)[0]
    sx, sy = int(round(xs_f[fin_idx[0]])), int(round(ys_f[fin_idx[0]]))
    ex, ey = int(round(xs_f[fin_idx[-1]])), int(round(ys_f[fin_idx[-1]]))
    cv2.line(canvas, (sx, max(0, sy - 10)), (sx, min(canvas.shape[0] - 1, sy + 10)), (0, 210, 0), 2)
    cv2.circle(canvas, (sx, sy), 3, (0, 220, 0), -1)
    cv2.line(canvas, (ex, max(0, ey - 10)), (ex, min(canvas.shape[0] - 1, ey + 10)), (230, 190, 0), 2)
    cv2.circle(canvas, (ex, ey), 3, (230, 190, 0), -1)

    splits = np.where(np.diff(fin.astype(np.int8)) != 0)[0] + 1
    start_ptr = 0
    for sp in list(splits) + [len(fin)]:
        if start_ptr < sp and fin[start_ptr]:
            seg_x = np.round(xs_f[start_ptr:sp]).astype(np.int32)
            seg_y = np.round(ys_f[start_ptr:sp]).astype(np.int32)
            if seg_x.size >= 2:
                pts = np.column_stack([seg_x, seg_y]).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)
        start_ptr = sp


def render_verification_overlay(
    image_bgr: np.ndarray,
    regions: list[LeadRegion],
    trace_px_paths: dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: str | Path,
    lead_qualities: list[LeadQualityMetrics] | None = None,
    detected_layout: str | None = None,
    needs_review: bool | None = None,
    median_trace_px_paths: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    median_lead_qualities: list[LeadQualityMetrics] | None = None,
) -> str:
    """Save diagnostic PNG with start/end markers, gap markers, P/C/method tags, and non-bridged traces."""
    canvas = image_bgr.copy()
    q_by_lead = {q.lead_name: q for q in lead_qualities} if lead_qualities else {}
    med_q_by_lead = {q.lead_name: q for q in median_lead_qualities} if median_lead_qualities else {}
    med_paths = median_trace_px_paths or {}

    for reg in regions:
        is_med = bool(getattr(reg, "is_median_beat", False))
        path_map = med_paths if is_med else trace_px_paths
        q_map = med_q_by_lead if is_med else q_by_lead
        if reg.lead_name not in path_map:
            continue
        x1, y1, x2, y2 = reg.bbox
        q = q_map.get(reg.lead_name)
        src_key = q.detection_source if q is not None else reg.source
        is_rev = bool(q.needs_review) if q is not None else False

        if is_med:
            box_color = (180, 90, 180)
            text_color = (140, 40, 140)
        elif src_key == "layout_fitted":
            box_color = (220, 180, 0)
            text_color = (180, 120, 0)
        elif reg.inferred:
            box_color = (0, 140, 255)
            text_color = (0, 100, 220)
        else:
            box_color = (255, 160, 0)
            text_color = (200, 80, 0)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2 if not reg.inferred else 1)

        if reg.label_bbox is not None:
            lx1, ly1, lx2, ly2 = reg.label_bbox
            cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), (0, 185, 50), 2)

        badge_map = {
            "ocr": "OCR",
            "ocr_retry": "RETRY",
            "template_match": "TM",
            "layout_fitted": "FIT",
            "inferred": "INF",
        }
        src_badge = badge_map.get(src_key, "INF" if reg.inferred else "OCR")
        if is_med:
            src_badge = f"{src_badge},MED"
        cand = getattr(reg, "candidate_lead", None) or (q.candidate_lead if q is not None else None)
        disp_name = f"{reg.lead_name} (cand:{cand})" if cand else reg.lead_name
        if q is not None and (q.precision > 0 or q.coverage > 0):
            tag = (
                f"{disp_name} [{src_badge}] "
                f"P:{int(round(q.precision * 100))}% C:{int(round(q.coverage * 100))}% [{q.winning_method}]"
            )
            if getattr(q, "status", "ok") == "failed":
                tag += " [FAIL]"
            elif is_rev:
                tag += " [REV]"
        else:
            conf = q.confidence if q is not None else reg.confidence
            tag = f"{disp_name} [{src_badge}] ({conf:.2f})"

        cv2.putText(
            canvas,
            tag,
            (x1 + 6, max(18, y1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (0, 0, 210) if is_rev else text_color,
            2,
            cv2.LINE_AA,
        )

        # Draw gap markers for >10 px NaN gaps inside region
        if q is not None and q.gaps:
            mid_y = (y1 + y2) // 2
            for gp in q.gaps:
                gx1 = int(gp.get("start_x", x1))
                gx2 = int(gp.get("end_x", x1))
                cv2.line(canvas, (gx1, mid_y - 16), (gx1, mid_y + 16), (220, 0, 220), 2)
                cv2.line(canvas, (gx2, mid_y - 16), (gx2, mid_y + 16), (220, 0, 220), 2)
                cv2.line(canvas, (gx1, mid_y - 14), (gx2, mid_y - 14), (220, 0, 220), 1)
                cv2.putText(
                    canvas,
                    "GAP",
                    (max(x1 + 2, gx1), max(y1 + 28, mid_y - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.34,
                    (200, 0, 200),
                    1,
                    cv2.LINE_AA,
                )

    # Render only contiguous non-NaN segments and draw explicit start/end markers
    for xs, ys in trace_px_paths.values():
        _draw_polyline_with_markers(canvas, xs, ys, color=(0, 0, 235))
    for xs, ys in med_paths.values():
        _draw_polyline_with_markers(canvas, xs, ys, color=(190, 0, 190))

    if detected_layout is not None or needs_review is not None:
        fit_cnt = sum(
            1
            for r in regions
            if not getattr(r, "is_median_beat", False)
            and r.lead_name in trace_px_paths
            and ((q_by_lead[r.lead_name].detection_source if r.lead_name in q_by_lead else r.source) == "layout_fitted")
        )
        inf_cnt = sum(
            1
            for r in regions
            if not getattr(r, "is_median_beat", False)
            and r.lead_name in trace_px_paths
            and ((q_by_lead[r.lead_name].detection_source if r.lead_name in q_by_lead else r.source) == "inferred")
        )
        total_cnt = len(trace_px_paths)
        med_cnt = len(med_paths)
        banner = f"layout: {detected_layout or 'unknown'} | leads: {total_cnt}"
        if med_cnt > 0:
            banner += f" (+{med_cnt} med)"
        banner += f" ({fit_cnt} fit, {inf_cnt} inf)"
        if needs_review is not None:
            banner += f" | needs_review={needs_review}"
        cv2.rectangle(canvas, (8, 4), (min(canvas.shape[1] - 8, 12 + len(banner) * 10), 30), (245, 245, 245), -1)
        cv2.putText(
            canvas,
            banner,
            (14, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (20, 20, 180) if needs_review else (20, 110, 20),
            2,
            cv2.LINE_AA,
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    return str(out)
