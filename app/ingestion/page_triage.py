"""Page Triage Router & CTMT Stage Classifier.

Distinguishes NON_CARDIAC (MER, KYC, pathology) from RESTING_ECG, CTMT_SUMMARY,
CTMT_STAGE, and CTMT_TREND across mixed multi-page PDF packets.
"""

from __future__ import annotations

import re

from app.schemas.ctmt import CTMTStageCategory
from app.schemas.ecg import PageCategory, PageTriageResult, category_to_page_type

NON_CARDIAC_PATTERNS = (
    "medical examiner",
    "lic03-001",
    "urine routine",
    "haematology",
    "hematology",
    "complete blood count",
    "lipid profile",
    "liver function",
    "renal function",
    "biochemistry",
    "hba1c",
    "declaration",
    "life to be assured",
    "specimen",
    "pathology",
    "fasting blood",
    "video mer",
    "pan card",
    "pancard",
    "aadhaar",
    "clinical findings",
    "auricular rate",
    "cardiovascular system",
    "rest ecg report",
    "reports enclosed",
    "medical reports",
    "pathological tests",
    "proposal no",
    "life assured",
    "lic of india",
)

_STRONG_NON_CARDIAC_FORMS = (
    "rest ecg report",
    "auricular rate",
    "reports enclosed",
    "pathological tests",
    "urine routine",
    "medical examiner",
    "lic03-001",
    "pan card",
)

CTMT_STAGE_PATTERNS: list[tuple[CTMTStageCategory, str, int, tuple[str, ...]]] = [
    (CTMTStageCategory.SUPINE, "Supine", 10, (r"\bsupine\b", r"supine\s+pretest")),
    (CTMTStageCategory.STANDING, "Standing", 20, (r"\bstanding\b", r"standing\s+pretest", r"\bpre[\s-]*ex\b", r"waiting\s+for\s+exe")),
    (CTMTStageCategory.HYPERVENTILATION, "Hyperventilation", 30, (r"hypervent", r"\bhyp\s*vent\b")),
    (CTMTStageCategory.PEAK_EXERCISE, "Peak Exercise", 70, (r"peak\s*ex", r"peak\s*exercise", r"\bpeakex\b")),
    (CTMTStageCategory.RECOVERY, "Recovery", 80, (r"\brecovery\b", r"\brecov\b", r"post\s*ex\s*\d*", r"\bpep\s*re")),
    (
        CTMTStageCategory.EXERCISE_STAGE,
        "Exercise Stage",
        40,
        (
            r"bruce\s+exercise\s*\d*",
            r"stage\s*[:\-]?\s*(?:[1-6]|i{1,3}|iv|v)\b",
            r"exercise\s*[1-6]\b",
            r"\bs[1-5]\b.*(?:mph|kmph|grade)",
        ),
    ),
]


def detect_vendor_hint(text_lower: str) -> str | None:
    if "mac2000" in text_lower or "12sl" in text_lower:
        return "GE_MAC2000"
    if "spandan" in text_lower:
        return "SCHILLER_SPANDAN"
    if "cardiovit" in text_lower or "schiller" in text_lower:
        return "SCHILLER"
    if "allengers" in text_lower or "pisces" in text_lower:
        return "ALLENGERS_PISCES"
    if "rms" in text_lower or "vega201" in text_lower or "vesta" in text_lower:
        return "RMS"
    if "clarity" in text_lower:
        return "CLARITY"
    if "dynatrac" in text_lower or "bpl" in text_lower:
        return "BPL_DYNATRAC"
    if "cardicom" in text_lower:
        return "CARDICOM"
    if "nasan" in text_lower or "st-win" in text_lower:
        return "NASAN"
    if "cardioprint" in text_lower:
        return "CARDIOPRINT"
    return None


def classify_ctmt_stage(text_lower: str) -> tuple[CTMTStageCategory, str, int]:
    """Detect canonical CTMT stage and assign chronological ordering index."""
    # Check specific numbered recovery or exercise stages cleanly
    rec_match = re.search(r"(?:recovery|post\s*ex)\s*[:\(\-]?\s*(\d+)", text_lower)
    if rec_match:
        num = int(rec_match.group(1))
        return CTMTStageCategory.RECOVERY, f"Recovery {num}", 80 + min(num, 15)

    for cat, label, base_order, patterns in CTMT_STAGE_PATTERNS:
        for pat in patterns:
            m = re.search(pat, text_lower)
            if m:
                if cat == CTMTStageCategory.EXERCISE_STAGE:
                    num_m = re.search(r"([1-6]|iv|iii|ii|i)\b", m.group(0))
                    roman = {"i": 1, "ii": 2, "iii": 3, "iv": 4}
                    stage_num = 1
                    if num_m:
                        tok = num_m.group(1)
                        stage_num = roman.get(tok, int(tok) if tok.isdigit() else 1)
                    return cat, f"Exercise Stage {stage_num}", 40 + stage_num
                return cat, label, base_order

    # Fallback: speed > 0 or grade > 0 indicates active exercise stage
    if re.search(r"(?:speed|grade)\s*[:\-]?\s*[1-9]\d*(?:\.\d+)?", text_lower):
        return CTMTStageCategory.EXERCISE_STAGE, "Exercise Stage", 45

    return CTMTStageCategory.UNKNOWN, "Unclassified CTMT Stage", 99


def triage_page(
    page_number: int,
    panel_index: int,
    ocr_text: str,
    embedded_text: str,
    rotation_applied_deg: int,
    skew_corrected_deg: float,
    is_vector_native: bool,
    wide_waveform_bands: int | None = None,
) -> PageTriageResult:
    """Classify a single oriented page/panel into Resting ECG, CTMT, or Non-Cardiac."""
    combined = f"{embedded_text}\n{ocr_text}".strip()
    lower = combined.lower()
    vendor = detect_vendor_hint(lower)

    # 1. Check NON_CARDIAC (checklists, MER, typed ECG text forms, pathology)
    non_cardiac_hits = [kw for kw in NON_CARDIAC_PATTERNS if kw in lower]
    strong_nc_hits = [kw for kw in _STRONG_NON_CARDIAC_FORMS if kw in lower]
    lead_tokens = re.findall(r"\b(?:avr|avl|avf|v[1-6])\b", lower)
    has_ecg_leads = len(set(lead_tokens)) >= 3

    if (len(non_cardiac_hits) >= 2 or len(strong_nc_hits) >= 1) and not has_ecg_leads:
        return PageTriageResult(
            page_number=page_number,
            panel_index=panel_index,
            category=PageCategory.NON_CARDIAC,
            page_type=category_to_page_type(PageCategory.NON_CARDIAC),
            confidence=0.95,
            rotation_applied_deg=rotation_applied_deg,
            skew_corrected_deg=skew_corrected_deg,
            is_vector_native=is_vector_native,
            evidence_keywords=(strong_nc_hits + non_cardiac_hits)[:5],
        )

    # 2. Check CTMT Summary vs Trend vs Stage
    ctmt_summary_kws = (
        "treadmill test summary",
        "protocol details",
        "stagewise summary",
        "sts summary report",
        "max workload attained",
        "exercise time",
        "inducible ischaemia",
        "inducible ischemia",
        "stage name",
    )
    summary_hits = [k for k in ctmt_summary_kws if k in lower]
    if ("summary" in lower and ("mets" in lower or "protocol" in lower or "stage" in lower)) or len(summary_hits) >= 2:
        if not has_ecg_leads or "stagewise summary" in lower or "protocol details" in lower or "findings" in lower:
            return PageTriageResult(
                page_number=page_number,
                panel_index=panel_index,
                category=PageCategory.CTMT_SUMMARY,
                page_type=category_to_page_type(PageCategory.CTMT_SUMMARY),
                confidence=0.92,
                rotation_applied_deg=rotation_applied_deg,
                skew_corrected_deg=skew_corrected_deg,
                is_vector_native=is_vector_native,
                ctmt_stage_name="Summary",
                ctmt_stage_order=0,
                vendor_hint=vendor,
                evidence_keywords=summary_hits or ["summary", "protocol/mets"],
            )

    if "hr trend graph" in lower or ("hr value" in lower and not has_ecg_leads):
        return PageTriageResult(
            page_number=page_number,
            panel_index=panel_index,
            category=PageCategory.CTMT_TREND,
            page_type=category_to_page_type(PageCategory.CTMT_TREND),
            confidence=0.85,
            rotation_applied_deg=rotation_applied_deg,
            skew_corrected_deg=skew_corrected_deg,
            is_vector_native=is_vector_native,
            vendor_hint=vendor,
            evidence_keywords=["trend_graph"],
        )

    ctmt_stage_signals = (
        "linked median",
        "12 lead + median",
        "post j",
        "postj",
        "st level",
        "stlevel",
        "st slope",
        "stslope",
        "stl",
        "sts",
        "mets",
        "mphr",
        "thr",
        "bruce",
        "supine",
        "standing",
        "recovery",
        "peak ex",
    )
    ctmt_hits = [k for k in ctmt_stage_signals if k in lower]
    has_stress_posture = any(k in lower for k in ("supine", "standing", "pretest", "pre-test", "hypervent"))
    has_stress_context = (
        has_ecg_leads
        or "median" in lower
        or "bruce" in lower
        or "postj" in lower
        or "post j" in lower
        or ("mm/mv" in lower and has_stress_posture)
    )
    if (len(ctmt_hits) >= 2 and has_stress_context) or (has_stress_posture and ("postj" in lower or "post j" in lower or "pretest" in lower)):
        stage_cat, stage_label, stage_order = classify_ctmt_stage(lower)
        # Note: Clarity/RMS Resting or Pre-test ECG with no exercise signals still belongs to CTMT if Post-J/Linked Median is present
        return PageTriageResult(
            page_number=page_number,
            panel_index=panel_index,
            category=PageCategory.CTMT_STAGE,
            page_type=category_to_page_type(PageCategory.CTMT_STAGE),
            confidence=0.9,
            rotation_applied_deg=rotation_applied_deg,
            skew_corrected_deg=skew_corrected_deg,
            is_vector_native=is_vector_native,
            ctmt_stage_name=stage_label,
            ctmt_stage_order=stage_order,
            vendor_hint=vendor,
            evidence_keywords=ctmt_hits[:6] or ["supine/pretest"],
        )

    # 3. Check RESTING_ECG (require waveform bands when image band count is provided so text tables don't trigger)
    if wide_waveform_bands is not None and wide_waveform_bands < 2:
        if non_cardiac_hits or "ecg" in lower:
            return PageTriageResult(
                page_number=page_number,
                panel_index=panel_index,
                category=PageCategory.NON_CARDIAC,
                page_type=category_to_page_type(PageCategory.NON_CARDIAC),
                confidence=0.82,
                rotation_applied_deg=rotation_applied_deg,
                skew_corrected_deg=skew_corrected_deg,
                is_vector_native=is_vector_native,
                evidence_keywords=(non_cardiac_hits[:3] + ["no_waveform_bands"]),
            )

    # 3. Check RESTING_ECG (handles faded/handwritten scans where some lead labels are obscured)
    resting_signals = (
        "mm/s",
        "mm/sec",
        "mm/mv",
        "cm/mv",
        "qtc",
        "qrs",
        "qrsd",
        "pr int",
        "p-qrs-t",
        "bpm",
        "sinus",
        "normal ecg",
        "borderline ecg",
        "fascicular",
        "axis deviation",
        "rightward axis",
        "rhythm lead",
        "standard placement",
        "electrocardiogram",
        "at-2",
    )
    rest_hits = [k for k in resting_signals if k in lower]
    ms_hits = len(re.findall(r"\b\d{2,3}\s*ms\b", lower))
    if (
        has_ecg_leads
        or (len(rest_hits) >= 2 and (len(lead_tokens) >= 1 or ms_hits >= 1 or "ecg" in lower))
        or len(rest_hits) >= 3
        or (ms_hits >= 3 and ("ecg" in lower or "rr" in lower or "hr" in lower))
        or (
            wide_waveform_bands is not None
            and wide_waveform_bands >= 3
            and (len(rest_hits) >= 1 or len(lead_tokens) >= 2)
        )
    ):
        return PageTriageResult(
            page_number=page_number,
            panel_index=panel_index,
            category=PageCategory.RESTING_ECG,
            page_type=category_to_page_type(PageCategory.RESTING_ECG),
            confidence=0.92 if has_ecg_leads else 0.80,
            rotation_applied_deg=rotation_applied_deg,
            skew_corrected_deg=skew_corrected_deg,
            is_vector_native=is_vector_native,
            vendor_hint=vendor,
            evidence_keywords=(list(set(lead_tokens))[:4] + rest_hits[:4]) or ["ms_metrics"],
        )

    # 4. Fallback for single-lead non-cardiac checks
    if non_cardiac_hits:
        return PageTriageResult(
            page_number=page_number,
            panel_index=panel_index,
            category=PageCategory.NON_CARDIAC,
            page_type=category_to_page_type(PageCategory.NON_CARDIAC),
            confidence=0.8,
            rotation_applied_deg=rotation_applied_deg,
            skew_corrected_deg=skew_corrected_deg,
            is_vector_native=is_vector_native,
            evidence_keywords=non_cardiac_hits[:4],
        )

    return PageTriageResult(
        page_number=page_number,
        panel_index=panel_index,
        category=PageCategory.UNKNOWN,
        page_type=category_to_page_type(PageCategory.UNKNOWN),
        confidence=0.4,
        rotation_applied_deg=rotation_applied_deg,
        skew_corrected_deg=skew_corrected_deg,
        is_vector_native=is_vector_native,
        vendor_hint=vendor,
    )
