"""Extract printed & handwritten measurements and impressions from Resting ECG OCR lines."""

from __future__ import annotations

import re

from app.ingestion.ocr_engine import OCRLine
from app.schemas.ecg import ReportExtractedMetrics

_NOISE_LINE_SUBSTRINGS = (
    "scanned with",
    "oken scanner",
    "novapdf",
    "anmol medicare",
    "regd",
    "reg. no",
    "reg no",
    "mbbs",
    "md(",
    "cardiologist",
    "hospital",
    "diagnostic",
    "address",
    "order number",
    "technician",
    "to reorder",
    "cardioprint",
    "mac2000",
    "allengers",
)

_DIAGNOSIS_PATTERNS = (
    r"\bnormal\s+sinus\s+rhythm\b",
    r"\bsinus\s+rhythm\s+with\s+short\s+pr\b",
    r"\bsinus\s+rhythm\b",
    r"\bsinus\s+bradycardia\b",
    r"\bsinus\s+tachycardia\b",
    r"\bnormal\s+ecg\b",
    r"\botherwise\s+normal\s+ecg\b",
    r"\bborderline\s+ecg\b",
    r"\babnormal\s+ecg\b",
    r"\bwithin\s+normal\s+limit[s]?\b",
    r"\bwnl\b",
    r"\brbbb\b",
    r"\blbbb\b",
    r"\bleft\s+axis\s+deviation\b",
    r"\bright\s+axis\s+deviation\b",
    r"\brightward\s+axis\b",
    r"\bleft\s+anterior\s+fascicular\s+block\b",
    r"\bshort\s+pr\b",
    r"\blow\s+(?:qrs\s+)?voltage\b",
    r"\batrial\s+fibrillation\b",
    r"\bprolonged\s+qt\b",
    r"\bst[\s\-]+(?:elevation|depression|changes|t\s+changes)\b",
    r"\bt[\s\-]+wave\s+inversion\b",
    r"\blvh\b",
    r"\bleft\s+ventricular\s+hypertrophy\b",
)


def _in_range(val: float, low: float, high: float) -> float | None:
    return val if low <= val <= high else None


def _normalize_ocr_digits(text: str) -> str:
    """Fix common OCR letter-for-digit errors in numeric ECG values (e.g. '12O' -> '120')."""
    out = re.sub(r"\b[oOD](?=\d)", "0", text)
    out = re.sub(r"(?<=\.)[oOD](?=\d)", "0", out)
    return re.sub(r"(?<=\d)[oOD](?=\b|\d|/|ms|\.)", "0", out)


def merge_same_row_ocr_lines_with_conf(ocr_lines: list[OCRLine]) -> list[tuple[str, list[OCRLine]]]:
    """Group nearby OCR boxes on the same horizontal row, retaining member OCRLine confidence items."""
    if not ocr_lines:
        return []

    sorted_lines = sorted(ocr_lines, key=lambda l: (l.center_y, l.bbox[0]))
    max_x = max(l.bbox[2] for l in sorted_lines)
    max_gap = max(250.0, max_x * 0.28)

    rows: list[list[OCRLine]] = []
    for line in sorted_lines:
        placed = False
        for row in rows:
            anchor_y = sum(r.center_y for r in row) / len(row)
            anchor_h = sum(r.height for r in row) / len(row)
            y_tol = max(10.0, 0.52 * min(anchor_h, line.height))
            if abs(line.center_y - anchor_y) <= y_tol:
                row.append(line)
                placed = True
                break
        if not placed:
            rows.append([line])

    merged_clusters: list[tuple[str, list[OCRLine]]] = []
    for row in rows:
        row.sort(key=lambda l: l.bbox[0])
        clusters: list[list[OCRLine]] = [[row[0]]]
        for item in row[1:]:
            if (item.bbox[0] - clusters[-1][-1].bbox[2]) <= max_gap:
                clusters[-1].append(item)
            else:
                clusters.append([item])
        for cl in clusters:
            joined = " ".join(c.text for c in cl).strip()
            if joined:
                merged_clusters.append((joined, cl))
    return merged_clusters


def merge_same_row_ocr_lines(ocr_lines: list[OCRLine]) -> list[str]:
    """Group nearby OCR boxes on the same horizontal row so split table labels & values rejoin."""
    return [joined for joined, _ in merge_same_row_ocr_lines_with_conf(ocr_lines)]


def _extract_value_with_conf(
    entries: list[tuple[str, list[OCRLine] | None]],
    pat: str,
    low_bound: float,
    high_bound: float,
) -> tuple[float | None, float | None]:
    """Search pattern across annotated lines and return (value, digit_ocr_confidence)."""
    for text, cl in entries:
        m = re.search(pat, text.lower())
        if not m:
            continue
        val = _in_range(float(m.group(1)), low_bound, high_bound)
        if val is None:
            continue
        if cl is None:
            return val, 1.0
        tok = m.group(1)
        matched_confs = [float(c.confidence) for c in cl if tok in _normalize_ocr_digits(c.text)]
        if matched_confs:
            return val, round(min(matched_confs), 3)
        return val, round(min(float(c.confidence) for c in cl), 3)
    return None, None


def parse_resting_report_metrics(
    ocr_lines: list[OCRLine],
    embedded_text: str = "",
    image_bgr=None,
) -> ReportExtractedMetrics:
    """Parse printed HR, PR, QRS, QT/QTc, P/QRS/T axes, and diagnostic statements."""
    metrics = ReportExtractedMetrics(raw_ocr_lines_count=len(ocr_lines))

    def _extract_from_lines(cur_ocr: list[OCRLine]) -> None:
        merged_pairs = merge_same_row_ocr_lines_with_conf(cur_ocr)
        emb_lines = [ln.strip() for ln in embedded_text.splitlines() if ln.strip()] if embedded_text else []

        entries: list[tuple[str, list[OCRLine] | None]] = (
            [(_normalize_ocr_digits(txt), cl) for txt, cl in merged_pairs]
            + [(_normalize_ocr_digits(l.text), [l]) for l in cur_ocr]
            + [(_normalize_ocr_digits(ln), None) for ln in emb_lines]
        )
        lines_text = [t for t, _ in entries]

        if metrics.heart_rate_bpm is None:
            for pat in (
                r"(?:vent\.?[ \t]*rate|heart[ \t]*rate|rate|hr)[ \t.:=\-]*(?:bp[mn][a-z.:=\- \t]{0,3})?[ \t.:=\-]*(\d{2,3})(?!\d)",
                r"\b(\d{2,3})[ \t]*bpm\b",
            ):
                val, conf = _extract_value_with_conf(entries, pat, 25, 250)
                if val is not None:
                    metrics.heart_rate_bpm = val
                    if conf is not None:
                        metrics.metric_ocr_confidence["heart_rate_bpm"] = conf
                    break

        if metrics.rr_ms is None:
            val, conf = _extract_value_with_conf(
                entries,
                r"(?:rr[ \t]*/[ \t]*pp|r[\- \t]?r)[ \t.:=\-]*(?:[i]?ms)?[ \t.:=\-]*(\d{3,4})(?!\d)(?:[ \t]*/[ \t]*\d{3,4})?[ \t]*(?:m?s)?",
                250,
                2500,
            )
            if val is not None:
                metrics.rr_ms = val
                if conf is not None:
                    metrics.metric_ocr_confidence["rr_ms"] = conf

        if metrics.pr_ms is None:
            val, conf = _extract_value_with_conf(
                entries,
                r"\bp[\- \t]?r(?:[ \t]*int(?:erval|\.)?)?[ \t.:=\-]*(?:[i]?ms)?[ \t.:=\-]*(\d{2,3})(?!\d)",
                60,
                450,
            )
            if val is not None:
                metrics.pr_ms = val
                if conf is not None:
                    metrics.metric_ocr_confidence["pr_ms"] = conf

        if metrics.qrs_ms is None:
            val, conf = _extract_value_with_conf(
                entries,
                r"\b(?:qrsd|q[\- \t]?r[\- \t]?s(?:[ \t]*(?:dur(?:ation)?\.?|int(?:erval|\.)?))?)[ \t.:=\-]*(?:[i]?ms|ns)?[ \t.:=\-]*(\d{2,3})(?!\d)",
                40,
                260,
            )
            if val is not None:
                metrics.qrs_ms = val
                if conf is not None:
                    metrics.metric_ocr_confidence["qrs_ms"] = conf

        if metrics.qt_ms is None or metrics.qtc_ms is None:
            for text, cl in entries:
                qt_pair_m = re.search(
                    r"qt[ \t]*/[ \t]*qtc(?:baz|[a-z]{1,4})?(?:[ \t]*int\.?)?[ \t.:=\-]*(?:[i]?ms[ \t.:=\-]*){0,2}(\d{3})[ \t]*/[ \t]*(\d{3})(?!\d)",
                    text.lower(),
                )
                if qt_pair_m:
                    v_qt = _in_range(float(qt_pair_m.group(1)), 200, 750)
                    v_qtc = _in_range(float(qt_pair_m.group(2)), 250, 750)
                    if v_qt is not None and v_qtc is not None:
                        metrics.qt_ms = v_qt
                        metrics.qtc_ms = v_qtc
                        conf_v = 1.0 if cl is None else round(min(float(c.confidence) for c in cl), 3)
                        metrics.metric_ocr_confidence["qt_ms"] = conf_v
                        metrics.metric_ocr_confidence["qtc_ms"] = conf_v
                        break
            if metrics.qt_ms is None:
                v_qt, conf_qt = _extract_value_with_conf(
                    entries, r"\bqt(?:[ \t]*int\.?)?[ \t.:=\-]*(?:[i]?ms)?[ \t.:=\-]*(\d{3})(?!\d)", 200, 750
                )
                if v_qt is not None:
                    metrics.qt_ms = v_qt
                    if conf_qt is not None:
                        metrics.metric_ocr_confidence["qt_ms"] = conf_qt
            if metrics.qtc_ms is None:
                v_qtc, conf_qtc = _extract_value_with_conf(
                    entries, r"\bqtc(?:baz|[a-z]{1,4})?[ \t.:=\-]*(?:[i]?ms)?[ \t.:=\-]*(\d{3})(?!\d)", 250, 750
                )
                if v_qtc is not None:
                    metrics.qtc_ms = v_qtc
                    if conf_qtc is not None:
                        metrics.metric_ocr_confidence["qtc_ms"] = conf_qtc

        if metrics.qrs_axis_deg is None:
            for text, cl in entries:
                axis_trio = re.search(
                    r"p[ \t/i|]*qrs[ \t/i|]*t(?:[ \t]*axes|[ \t]*axis)?(?:[ \t]*\(deg\.?\))?[ \t.:=\-]*(?:deg\.?|ec\.?)?[ \t.:=\-]*([\-+]?\d{1,3})[ \t]*/[ \t]*([\-+]?\d{1,3})[ \t]*/[ \t]*([\-+]?\d{1,3})",
                    text.lower(),
                )
                if axis_trio:
                    metrics.p_axis_deg = _in_range(float(axis_trio.group(1)), -180, 360)
                    metrics.qrs_axis_deg = _in_range(float(axis_trio.group(2)), -180, 360)
                    metrics.t_axis_deg = _in_range(float(axis_trio.group(3)), -180, 360)
                    conf_ax = 1.0 if cl is None else round(min(float(c.confidence) for c in cl), 3)
                    metrics.metric_ocr_confidence["qrs_axis_deg"] = conf_ax
                    break
            if metrics.qrs_axis_deg is None:
                v_ax, conf_ax = _extract_value_with_conf(
                    entries, r"(?:qrs|r)[ \t]*axis[ \t.:=\-]*([\-+]?\d{1,3})(?!\d)", -180, 360
                )
                if v_ax is not None:
                    metrics.qrs_axis_deg = v_ax
                    if conf_ax is not None:
                        metrics.metric_ocr_confidence["qrs_axis_deg"] = conf_ax

        found_stmts: list[str] = list(metrics.printed_statements)
        seen_lower: set[str] = {s.lower() for s in found_stmts}
        extra_clinical_pats = (
            (r"sinus\s*rhythm(?:\s*with\s*short\s*pr)?", None),
            (r"rightward\s*axis", "RIGHTWARD AXIS"),
            (r"leftward\s*axis", "LEFTWARD AXIS"),
            (r"borderline\s*ecg", "BORDERLINE ECG"),
        )
        for line in lines_text:
            ll = line.lower()
            if any(noise in ll for noise in _NOISE_LINE_SUBSTRINGS):
                continue
            for pat in _DIAGNOSIS_PATTERNS:
                for match in re.finditer(pat, ll):
                    stmt = match.group(0).strip().upper()
                    if stmt not in seen_lower:
                        seen_lower.add(stmt)
                        found_stmts.append(stmt)
            for pat, canonical in extra_clinical_pats:
                for match in re.finditer(pat, ll):
                    stmt = canonical or re.sub(r"([a-z])([A-Z])", r"\1 \2", match.group(0).strip()).upper()
                    if "sinusrhythm" in stmt.lower().replace(" ", ""):
                        stmt = "SINUS RHYTHM WITH SHORT PR" if "short" in ll else "SINUS RHYTHM"
                    if stmt.lower() not in seen_lower:
                        seen_lower.add(stmt.lower())
                        found_stmts.append(stmt)

        for line in lines_text:
            ll = line.lower()
            if any(k in ll for k in ("interpretation", "ecg report", "diagnosis information", "remarks")):
                cleaned = re.sub(
                    r"^(?:interpretation|ecg\s*report|diagnosis\s*information|remarks)\s*[:\-]*",
                    "",
                    line,
                    flags=re.IGNORECASE,
                ).strip(" :-.")
                if cleaned and len(cleaned) >= 3 and not any(n in cleaned.lower() for n in _NOISE_LINE_SUBSTRINGS):
                    if cleaned.lower() not in seen_lower:
                        seen_lower.add(cleaned.lower())
                        found_stmts.append(cleaned)

        metrics.printed_statements = found_stmts

    _extract_from_lines(ocr_lines)

    # Targeted 2x upscaled crop OCR retry for missing metric values (e.g. faint 'ms 366/393' under stamps)
    if image_bgr is not None and (
        metrics.heart_rate_bpm is None
        or metrics.qt_ms is None
        or metrics.qtc_ms is None
        or metrics.pr_ms is None
        or metrics.qrs_ms is None
        or metrics.qrs_axis_deg is None
    ):
        import cv2
        from app.ingestion.ocr_engine import OCRLine as _OCRLine, run_ocr_lines

        h_img, w_img = image_bgr.shape[:2]
        retry_lines: list[OCRLine] = []
        missing_pats: list[str] = []
        if metrics.heart_rate_bpm is None:
            missing_pats.append(r"\b(?:hr|vent\.?\s*rate|heart\s*rate)\b")
        if metrics.qt_ms is None or metrics.qtc_ms is None:
            missing_pats.append(r"\bqt\b|qt\s*/\s*qtc")
        if metrics.pr_ms is None:
            missing_pats.append(r"\bp[\-\s]?r\b|printerval")
        if metrics.qrs_ms is None:
            missing_pats.append(r"\bq[\-\s]?r[\-\s]?s\b|qrsd")
        if metrics.qrs_axis_deg is None:
            missing_pats.append(r"ax[ie]s")

        trigger_re = re.compile("|".join(missing_pats))
        checked_ys: list[float] = []
        for ln in ocr_lines:
            low = ln.text.lower()
            if not trigger_re.search(low):
                continue
            cy = ln.center_y
            if any(abs(cy - py) < max(18.0, ln.height * 1.2) for py in checked_ys):
                continue
            checked_ys.append(cy)
            y1 = max(0, ln.bbox[1] - max(12, ln.height))
            y2 = min(h_img, ln.bbox[3] + max(12, ln.height))
            x1 = max(0, ln.bbox[0] - 10)
            x2 = min(w_img, ln.bbox[0] + int(w_img * 0.34))
            if (x2 - x1) < 60 or (y2 - y1) < 15:
                continue
            crop = image_bgr[y1:y2, x1:x2]
            up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            for sub_ln in run_ocr_lines(up, max_dim=1600):
                sb = sub_ln.bbox
                retry_lines.append(
                    _OCRLine(
                        text=sub_ln.text,
                        confidence=sub_ln.confidence,
                        bbox=(
                            x1 + sb[0] // 2,
                            y1 + sb[1] // 2,
                            x1 + sb[2] // 2,
                            y1 + sb[3] // 2,
                        ),
                    )
                )
        if retry_lines:
            _extract_from_lines(ocr_lines + retry_lines)

    return metrics
