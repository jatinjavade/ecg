"""CTMT stage metadata, summary table, and per-lead printed ST/Slope extractor."""

from __future__ import annotations

import re

from app.extraction.calibration_parser import parse_calibration_text
from app.ingestion.ocr_engine import OCRLine
from app.ingestion.page_triage import classify_ctmt_stage, detect_vendor_hint
from app.schemas.ctmt import CTMTStageExtracted, CTMTSummaryExtracted


def parse_ctmt_stage_page(
    page_number: int,
    ocr_lines: list[OCRLine],
    embedded_text: str = "",
) -> CTMTStageExtracted:
    """Extract stage identity, HR, BP, METs, Post-J timing, and ST slope units."""
    text_blocks = [l.text for l in ocr_lines]
    if embedded_text:
        text_blocks.append(embedded_text)
    full_text = "\n".join(text_blocks)
    lower = full_text.lower()

    stage_cat, stage_label, stage_order = classify_ctmt_stage(lower)
    vendor = detect_vendor_hint(lower)
    calib = parse_calibration_text(full_text)

    # Post-J timing convention
    post_j = 80
    pj_m = re.search(r"(\d{2,3})\s*m[s]?\s*post\s*j|post\s*j\s*[:=]?\s*(?:j\s*\+\s*)?(\d{2,3})\s*m[s]?", lower)
    if pj_m:
        val = int(pj_m.group(1) or pj_m.group(2))
        if 40 <= val <= 140:
            post_j = val

    slope_unit = "uV/s" if ("uv/s" in lower or "µv/s" in lower) else "mV/s"

    # HR & % Target HR
    hr_bpm = None
    hr_m = re.search(r"\b(?:hr|rate)\s*[:=\-]?\s*(\d{2,3})\s*(?:bpm)?\b", lower)
    if hr_m:
        v = float(hr_m.group(1))
        if 35 <= v <= 240:
            hr_bpm = v

    thr_pct = None
    thr_m = re.search(r"(?:mphr|target\s*hr)\s*[:=]?\s*(\d{2,3})\s*%", lower)
    if not thr_m:
        thr_m = re.search(r"(\d{2,3})\s*%\s*of\s*(?:thr|\d{3})", lower)
    if thr_m:
        thr_pct = float(thr_m.group(1))

    # BP
    bp_sys, bp_dia = None, None
    bp_m = re.search(r"\bb\.?p\.?\s*[:=\-]?\s*(\d{2,3})\s*/\s*(\d{2,3})", lower)
    if bp_m:
        s, d = int(bp_m.group(1)), int(bp_m.group(2))
        if 70 <= s <= 280 and 40 <= d <= 160:
            bp_sys, bp_dia = s, d

    # METS
    mets = None
    mets_m = re.search(r"\bmets\s*[:=\-]?\s*(\d{1,2}(?:\.\d+)?)", lower)
    if mets_m:
        v = float(mets_m.group(1))
        if 0.5 <= v <= 30.0:
            mets = v

    # Speed & Grade
    speed = None
    sp_m = re.search(r"speed\s*[:=\-]?\s*(\d+(?:\.\d+)?\s*(?:kmph|km/hr|km/h|mph))", lower)
    if sp_m:
        speed = sp_m.group(1)

    grade = None
    gr_m = re.search(r"(?:grade|slope)\s*[:=\-]?\s*(\d+(?:\.\d+)?)\s*%", lower)
    if gr_m:
        grade = float(gr_m.group(1))

    # Elapsed / Stage time
    et_m = re.search(r"(?:ex(?:ec)?\s*time|phase\s*time)\s*[:=\-]?\s*(\d{1,2}\s*[:m]\s*\d{1,2})", lower)
    st_m = re.search(r"stage\s*time\s*[:=\-]?\s*(\d{1,2}\s*[:m]\s*\d{1,2})", lower)

    return CTMTStageExtracted(
        page_number=page_number,
        stage_category=stage_cat,
        stage_label=stage_label,
        stage_order_index=stage_order,
        vendor_detected=vendor,
        elapsed_time=et_m.group(1) if et_m else None,
        stage_time=st_m.group(1) if st_m else None,
        speed_kmh_or_mph=speed,
        grade_pct=grade,
        mets=mets,
        hr_bpm=hr_bpm,
        target_hr_pct=thr_pct,
        bp_systolic_mmhg=bp_sys,
        bp_diastolic_mmhg=bp_dia,
        post_j_offset_ms=post_j,
        st_slope_unit=slope_unit,
        calibration=calib,
    )


def parse_ctmt_summary_page(
    page_number: int,
    ocr_lines: list[OCRLine],
    embedded_text: str = "",
) -> CTMTSummaryExtracted:
    """Extract protocol, peak HR/BP/METs, and printed/handwritten final impression."""
    text_blocks = [l.text for l in ocr_lines]
    if embedded_text:
        text_blocks.append(embedded_text)
    full_text = "\n".join(text_blocks)
    lower = full_text.lower()

    proto_m = re.search(r"protocol\s*[:=\-]?\s*([a-z\s\-]{3,25})", lower)
    protocol = proto_m.group(1).strip().title() if proto_m else None

    ex_time_m = re.search(r"(?:exercise\s*(?:duration|time)|total\s*time)\s*[:=\-]?\s*(\d{1,2}[:.]\d{2})", lower)
    max_hr_m = re.search(r"max\s*hr(?:\s*attained)?\s*[:=\-]?\s*(\d{2,3})\s*(?:bpm)?", lower)
    thr_pct_m = re.search(r"(\d{2,3})\s*%\s*of\s*(?:target|pr\.?\s*mhr|max\s*predict)", lower)
    max_bp_m = re.search(r"max\s*(?:bp|blood\s*pressure)\s*[:=\-]?\s*(\d{2,3}\s*/\s*\d{2,3})", lower)
    max_mets_m = re.search(r"max\s*(?:mets|workload\s*attained)\s*[:=\-]?\s*(\d{1,2}(?:\.\d+)?)", lower)

    # Impression extraction (checking for explicit positive/negative/equivocal/missing)
    printed_imp = None
    imp_available = False
    imp_m = re.search(
        r"(?:final\s*impression|impression[s]?|conclusion)\s*[:=\-]?\s*(.+)",
        full_text,
        flags=re.IGNORECASE,
    )
    if imp_m:
        cand = imp_m.group(1).strip()
        if cand and not re.fullmatch(r"[\-_.\s/]*(?:na|nil|none)?[\-_.\s/]*", cand, re.IGNORECASE):
            printed_imp = cand
            imp_available = True

    if not imp_available:
        phrase_m = re.search(
            r"(test\s+is\s+(?:negative|positive|equivocal|inconclusive)\s+for\s+inducible\s+isch[ae]+mia"
            r"|tmt\s+(?:negative|positive|equivocal)\s+for\s+inducible\s+isch[ae]+mia)",
            lower,
        )
        if phrase_m:
            printed_imp = phrase_m.group(1).strip()
            imp_available = True

    return CTMTSummaryExtracted(
        page_number=page_number,
        protocol=protocol,
        total_exercise_time=ex_time_m.group(1) if ex_time_m else None,
        max_hr_bpm=float(max_hr_m.group(1)) if max_hr_m else None,
        target_hr_pct=float(thr_pct_m.group(1)) if thr_pct_m else None,
        max_bp=max_bp_m.group(1).replace(" ", "") if max_bp_m else None,
        max_mets=float(max_mets_m.group(1)) if max_mets_m else None,
        printed_impression=printed_imp,
        impression_available=imp_available,
    )
