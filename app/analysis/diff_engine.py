"""Reconciliation / Diff Engine comparing Report Extracted Values vs Calculated Signal Metrics."""

from __future__ import annotations

import re

from app.config import ClinicalTolerances, DEFAULT_CONFIG
from app.schemas.ecg import (
    CalculatedECGMetrics,
    ComparisonStatus,
    MetricComparisonItem,
    ReportExtractedMetrics,
)


def _compare_numeric(
    name: str,
    unit: str,
    rep_val: float | None,
    calc_val: float | None,
    tol: float,
    cutoff: float | None = None,
) -> MetricComparisonItem:
    if rep_val is None and calc_val is None:
        return MetricComparisonItem(
            metric_name=name,
            unit=unit,
            status=ComparisonStatus.CALCULATION_UNAVAILABLE,
        )
    if rep_val is None:
        return MetricComparisonItem(
            metric_name=name,
            unit=unit,
            report_value=None,
            calculated_value=calc_val,
            status=ComparisonStatus.REPORT_NOT_AVAILABLE,
            note="Not printed in report; using waveform-calculated value.",
        )
    if calc_val is None:
        return MetricComparisonItem(
            metric_name=name,
            unit=unit,
            report_value=rep_val,
            calculated_value=None,
            status=ComparisonStatus.CALCULATION_UNAVAILABLE,
            note="Waveform calculation unavailable due to low lead quality.",
        )

    delta = round(calc_val - rep_val, 2)
    abs_d = abs(delta)

    crossed_cutoff = False
    if cutoff is not None:
        crossed_cutoff = (rep_val < cutoff <= calc_val) or (calc_val < cutoff <= rep_val)

    if abs_d <= tol * 0.5 and not crossed_cutoff:
        status = ComparisonStatus.MATCH
    elif abs_d <= tol and not crossed_cutoff:
        status = ComparisonStatus.MINOR_VARIANCE
    else:
        status = ComparisonStatus.DISCREPANCY

    note = "Crossed clinical decision threshold!" if crossed_cutoff else None
    return MetricComparisonItem(
        metric_name=name,
        unit=unit,
        report_value=rep_val,
        calculated_value=calc_val,
        delta=delta,
        status=status,
        note=note,
    )


def _canonical_base_lead(lead_name: str) -> str:
    stripped = re.sub(r"(?:_RHYTHM\d*(?:_block\d+)?|_MEDIAN|_block\d+)$", "", lead_name)
    return "aVR" if stripped == "-aVR" else stripped


def reconcile_resting_ecg(
    report: ReportExtractedMetrics,
    calc: CalculatedECGMetrics,
    tolerances: ClinicalTolerances = DEFAULT_CONFIG.tolerances,
    extra_review_flags: list[str] | None = None,
) -> tuple[list[MetricComparisonItem], str, list[str], bool]:
    """Compare report vs calculated metrics and generate advisory calculated verdict + review flags."""
    comparisons = [
        _compare_numeric("Heart Rate", "bpm", report.heart_rate_bpm, calc.heart_rate_bpm, tolerances.hr_bpm),
        _compare_numeric("PR Interval", "ms", report.pr_ms, calc.pr_ms, tolerances.pr_ms, cutoff=200.0),
        _compare_numeric("QRS Duration", "ms", report.qrs_ms, calc.qrs_ms, tolerances.qrs_ms, cutoff=120.0),
        _compare_numeric("QT Interval", "ms", report.qt_ms, calc.qt_ms, tolerances.qt_ms),
        _compare_numeric("QTc (Bazett)", "ms", report.qtc_ms, calc.qtc_bazett_ms, tolerances.qtc_ms, cutoff=470.0),
        _compare_numeric("QRS Axis", "deg", report.qrs_axis_deg, calc.qrs_axis_deg, tolerances.axis_deg),
    ]
    _conf_key_map = {
        "Heart Rate": "heart_rate_bpm",
        "PR Interval": "pr_ms",
        "QRS Duration": "qrs_ms",
        "QT Interval": "qt_ms",
        "QTc (Bazett)": "qtc_ms",
        "QRS Axis": "qrs_axis_deg",
    }
    for comp in comparisons:
        ckey = _conf_key_map.get(comp.metric_name)
        ocr_conf = report.metric_ocr_confidence.get(ckey) if ckey else None
        comp.report_ocr_confidence = ocr_conf
        if comp.status == ComparisonStatus.DISCREPANCY and (ocr_conf is None or ocr_conf < 0.99):
            comp.possible_ocr_error = True

    discrepancies = [c for c in comparisons if c.status == ComparisonStatus.DISCREPANCY]
    advisory_flags: list[str] = []

    failed_leads = [q for q in calc.lead_qualities if q.status == "failed" and not q.is_median_beat]
    if failed_leads:
        advisory_flags.append(
            f"{len(failed_leads)} lead(s) failed quality check: "
            + "; ".join(f"{q.lead_name} ({', '.join(q.review_reasons)})" for q in failed_leads[:4])
        )

    _std_12 = {"I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"}
    fewer_than_12 = False
    if calc.lead_qualities:
        unique_std_leads = {
            _canonical_base_lead(q.lead_name)
            for q in calc.lead_qualities
            if not q.is_median_beat and not q.is_rhythm_strip
        } & _std_12
        if len(unique_std_leads) < 12:
            fewer_than_12 = True
            advisory_flags.append(
                f"Fewer than 12 standard leads digitized ({len(unique_std_leads)}/12); manual review required."
            )

    hr_mismatch = report.heart_rate_bpm is not None and (
        calc.heart_rate_bpm is None or abs(calc.heart_rate_bpm - report.heart_rate_bpm) > tolerances.hr_bpm
    )
    if hr_mismatch:
        advisory_flags.append(
            f"HR mismatch: printed HR={report.heart_rate_bpm} bpm vs calculated={calc.heart_rate_bpm} bpm."
        )

    if extra_review_flags:
        advisory_flags.extend(extra_review_flags)

    if calc.digitization_quality_score < 0.60:
        advisory_flags.append(
            f"Low waveform digitization quality ({calc.digitization_quality_score:.2f}); manual overlay check required."
        )
    if calc.einthoven_applicable and calc.einthoven_ii_vs_i_plus_iii_corr is not None and calc.einthoven_ii_vs_i_plus_iii_corr < 0.70:
        advisory_flags.append(
            f"Einthoven's Law correlation low (r={calc.einthoven_ii_vs_i_plus_iii_corr}); "
            "possible sequential 3-ch recording, stamp occlusion, or trace jump."
        )
    elif not calc.einthoven_applicable and calc.r_peak_alignment_ms is not None and calc.r_peak_alignment_ms > 55.0:
        advisory_flags.append(
            f"Column R-peak alignment offset high ({calc.r_peak_alignment_ms} ms > 55.0 ms) in row-sequential layout."
        )
    if calc.r_peak_alignment_ms is not None and calc.r_peak_alignment_ms > 75.0:
        advisory_flags.append(
            f"Cross-row column R-peak misalignment detected (median {calc.r_peak_alignment_ms} ms > 75 ms)."
        )
    lead_rev_items = [q for q in calc.lead_qualities if q.needs_review]
    if lead_rev_items:
        summary_leads = ", ".join(
            f"{q.lead_name}({'/'.join(q.review_reasons[:2]) or 'low_check'})"
            for q in lead_rev_items[:5]
        )
        advisory_flags.append(
            f"Lead extraction self-check flagged {len(lead_rev_items)} lead(s): {summary_leads}."
        )
    for d in discrepancies:
        msg = f"Discrepancy on {d.metric_name}: Report={d.report_value} vs Calculated={d.calculated_value} (delta={d.delta})"
        if msg not in advisory_flags:
            advisory_flags.append(msg)
        if d.possible_ocr_error:
            conf_str = f"{d.report_ocr_confidence:.2f}" if d.report_ocr_confidence is not None else "n/a"
            ocr_msg = f"possible OCR error on {d.metric_name}: printed read as {d.report_value}, calculated={d.calculated_value} (OCR conf={conf_str})"
            if ocr_msg not in advisory_flags:
                advisory_flags.append(ocr_msg)

    has_significant_finding = any(
        k in f.lower()
        for f in calc.findings
        for k in (
            "block",
            "wide qrs",
            "rbbb",
            "lbbb",
            "ivcd",
            "prolonged",
            "short pr",
            "deviation",
            "lvh",
            "elevation",
            "depression",
            "irregular",
            "bradycardia",
            "tachycardia",
        )
    )

    if calc.heart_rate_bpm is None:
        verdict = "INCONCLUSIVE_LOW_SIGNAL_QUALITY — Manual ECG review required"
    elif has_significant_finding:
        verdict = f"ABNORMAL_OR_BORDERLINE_CALCULATED ({calc.rhythm_classification}) — " + "; ".join(calc.findings)
    else:
        verdict = f"NORMAL_CALCULATED ({calc.rhythm_classification}) — HR {calc.heart_rate_bpm} bpm"

    if not report.printed_statements:
        advisory_flags.append("No printed diagnostic text extracted from report; verdict derived solely from waveform.")

    requires_manual_review = bool(
        discrepancies
        or fewer_than_12
        or hr_mismatch
        or lead_rev_items
        or extra_review_flags
        or has_significant_finding
        or calc.digitization_quality_score < 0.65
        or calc.heart_rate_bpm is None
    )

    return comparisons, verdict, advisory_flags, requires_manual_review
