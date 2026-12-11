"""Merge multi-panel Resting ECG reports into a unified 12-lead assessment with separate median beats."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.analysis.diff_engine import reconcile_resting_ecg
from app.analysis.resting_calculator import calculate_resting_ecg_metrics
from app.digitization.label_recovery import check_inferred_leads_physiology
from app.digitization.trace_extractor import DigitizedSignals
from app.schemas.ecg import (
    CalculatedECGMetrics,
    CalibrationInfo,
    LeadQualityMetrics,
    MetricComparisonItem,
    ReportExtractedMetrics,
)

STANDARD_12_LEADS: tuple[str, ...] = (
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)


def _is_rhythm_quality(q: LeadQualityMetrics) -> bool:
    low = q.lead_name.lower()
    return bool(q.is_rhythm_strip or q.lead_name.endswith("_RHYTHM") or "_rhythm" in low or "unknown rhythm channel" in low)


@dataclass
class PanelMergeInput:
    page_number: int
    panel_index: int
    layout: str
    detected_layout: str
    calibration: CalibrationInfo
    extracted: ReportExtractedMetrics
    dig: DigitizedSignals
    fs_hz: int = 500


@dataclass
class MergedECGReport:
    panels_merged: int
    merged_layout: str
    standard_leads_present: list[str]
    standard_leads_count: int
    merged_dig: DigitizedSignals
    merged_extracted: ReportExtractedMetrics
    merged_calculated: CalculatedECGMetrics
    comparisons: list[MetricComparisonItem]
    final_verdict: str
    advisory_flags: list[str]
    needs_review: bool
    median_beats: list[LeadQualityMetrics]
    unknown_rhythm_channels: list[dict[str, Any]]


def merge_report_extracted_metrics(reports: list[ReportExtractedMetrics]) -> ReportExtractedMetrics:
    """Combine printed header metrics & statements across panels of the same ECG report."""
    if not reports:
        return ReportExtractedMetrics()
    merged = ReportExtractedMetrics(raw_ocr_lines_count=sum(r.raw_ocr_lines_count for r in reports))
    scalar_fields = (
        "heart_rate_bpm",
        "rr_ms",
        "pr_ms",
        "qrs_ms",
        "qt_ms",
        "qtc_ms",
        "p_axis_deg",
        "qrs_axis_deg",
        "t_axis_deg",
    )
    for fld in scalar_fields:
        for rep in reports:
            val = getattr(rep, fld, None)
            if val is not None:
                setattr(merged, fld, val)
                if fld in rep.metric_ocr_confidence:
                    merged.metric_ocr_confidence[fld] = rep.metric_ocr_confidence[fld]
                break
    stmts: list[str] = []
    seen: set[str] = set()
    for rep in reports:
        for st in rep.printed_statements:
            low = st.strip().lower()
            if low and low not in seen:
                seen.add(low)
                stmts.append(st.strip())
    merged.printed_statements = stmts
    return merged


def merge_resting_ecg_panels(panel_inputs: list[PanelMergeInput]) -> MergedECGReport | None:
    """Merge leads, rhythm strips, median beats, and printed metrics across panels of one PDF."""
    if not panel_inputs:
        return None

    best_leads: dict[str, tuple[tuple[int, float, float, int], LeadQualityMetrics, np.ndarray, dict[str, Any]]] = {}
    rhythm_entries: list[tuple[tuple[int, float], LeadQualityMetrics, np.ndarray, dict[str, Any], int]] = []
    all_median_qualities: list[LeadQualityMetrics] = []
    median_signals_mv: dict[str, np.ndarray] = {}

    for item in panel_inputs:
        dig = item.dig
        for q in dig.lead_qualities:
            if q.is_median_beat or q.lead_name.endswith("_MEDIAN"):
                all_median_qualities.append(q)
                if q.lead_name in dig.signals_mv:
                    median_signals_mv[f"p{item.panel_index}_{q.lead_name}"] = dig.signals_mv[q.lead_name]
                continue

            sig = dig.signals_mv.get(q.lead_name)
            if sig is None:
                continue
            meta = dict(dig.trace_metadata.get(q.lead_name, {}))

            if _is_rhythm_quality(q):
                is_unknown = "unknown rhythm channel" in q.lead_name.lower()
                eff_len = float(q.signal_length_samples or 0) * float(q.valid_fraction or 0.0)
                r_score = (0 if is_unknown else 1, eff_len)
                rhythm_entries.append((r_score, q, sig, meta, item.panel_index))
                continue

            base = q.lead_name.split("_block")[0]
            score = (
                0 if q.inferred else (1 if q.detection_source == "layout_fitted" else 2),
                float(q.confidence or 0.0),
                float(q.valid_fraction or 0.0),
                int(q.signal_length_samples or 0),
            )
            prev = best_leads.get(base)
            if prev is None or score > prev[0]:
                q_canon = q.model_copy(update={"lead_name": base}) if base != q.lead_name else q
                best_leads[base] = (score, q_canon, sig, meta)

        # Also collect separated median beats from DigitizedSignals.median_*
        for mq in dig.median_lead_qualities:
            all_median_qualities.append(mq)
            msig = dig.median_signals_mv.get(mq.lead_name)
            if msig is not None:
                median_signals_mv[f"p{item.panel_index}_{mq.lead_name}"] = msig

    merged_signals_mv: dict[str, np.ndarray] = {}
    merged_qualities: list[LeadQualityMetrics] = []
    merged_meta: dict[str, dict[str, Any]] = {}

    # Preserve standard 12-lead order first
    ordered_keys = [l for l in STANDARD_12_LEADS if l in best_leads] + [
        k for k in best_leads if k not in STANDARD_12_LEADS
    ]
    for k in ordered_keys:
        _, q_c, sig_c, meta_c = best_leads[k]
        merged_signals_mv[k] = sig_c
        merged_qualities.append(q_c)
        merged_meta[k] = meta_c

    # Keep rhythm strips ordered best-first; drop much shorter/unlabeled strips from merged waveform HR calculation
    rhythm_entries.sort(key=lambda t: t[0], reverse=True)
    max_rhy_eff = max((t[0][1] for t in rhythm_entries), default=0.0)
    unknown_rhythm_channels: list[dict[str, Any]] = []
    for idx_r, (r_score, rq, rsig, rmeta, pidx) in enumerate(rhythm_entries):
        is_unk = "unknown rhythm channel" in rq.lead_name.lower()
        if is_unk:
            unknown_rhythm_channels.append(
                {
                    "lead_name": rq.lead_name if idx_r == 0 else f"{rq.lead_name}_p{pidx}",
                    "candidate_lead": rq.candidate_lead,
                    "panel_index": pidx,
                    "valid_fraction": rq.valid_fraction,
                    "coverage": rq.coverage,
                }
            )
        if idx_r > 0 and is_unk and max_rhy_eff > 0 and r_score[1] < 0.65 * max_rhy_eff:
            continue
        rkey = rq.lead_name
        if rkey in merged_signals_mv:
            rkey = f"{rq.lead_name}_p{pidx}"
        rq_out = rq.model_copy(update={"lead_name": rkey}) if rkey != rq.lead_name else rq
        merged_signals_mv[rkey] = rsig
        merged_qualities.append(rq_out)
        merged_meta[rkey] = rmeta

    std_present = [l for l in STANDARD_12_LEADS if l in merged_signals_mv]
    merged_layout = (
        panel_inputs[0].layout
        if len(panel_inputs) == 1
        else f"merged:{'+'.join(p.layout for p in panel_inputs)}"
    )

    e_corr = None
    e_rmse = None
    e_app = False
    merged_time_groups: list[list[str]] = []
    for p in panel_inputs:
        for tg in (p.dig.time_groups or []):
            merged_time_groups.append(tg)
        if p.dig.einthoven_applicable:
            e_app = True
            if p.dig.einthoven_corr is not None and all(k in p.dig.signals_mv for k in ("I", "II", "III")):
                e_corr = p.dig.einthoven_corr
                e_rmse = p.dig.einthoven_rmse_mv

    mean_valid = float(np.mean([q.valid_fraction for q in merged_qualities])) if merged_qualities else 0.0
    lead_cov = min(1.0, len(std_present) / 12.0)
    einthoven_bonus = max(0.0, e_corr) if e_corr is not None else 0.65
    overall_q = round(0.45 * mean_valid + 0.35 * lead_cov + 0.20 * einthoven_bonus, 3)

    merged_dig = DigitizedSignals(
        signals_mv=merged_signals_mv,
        trace_px_paths={},
        lead_qualities=merged_qualities,
        einthoven_corr=e_corr,
        einthoven_rmse_mv=e_rmse,
        overall_quality_score=overall_q,
        trace_metadata=merged_meta,
        median_signals_mv=median_signals_mv,
        median_lead_qualities=all_median_qualities,
        time_groups=merged_time_groups,
        einthoven_applicable=e_app,
    )

    merged_ext = merge_report_extracted_metrics([p.extracted for p in panel_inputs])
    calib = panel_inputs[0].calibration
    fs_hz = panel_inputs[0].fs_hz
    phys_flags, _ = check_inferred_leads_physiology(merged_signals_mv, merged_qualities, fs_hz=fs_hz)
    merged_calc = calculate_resting_ecg_metrics(merged_dig, calib, fs_hz=fs_hz)
    comparisons, verdict, flags, needs_rev = reconcile_resting_ecg(
        merged_ext,
        merged_calc,
        extra_review_flags=phys_flags,
    )

    return MergedECGReport(
        panels_merged=len(panel_inputs),
        merged_layout=merged_layout,
        standard_leads_present=std_present,
        standard_leads_count=len(std_present),
        merged_dig=merged_dig,
        merged_extracted=merged_ext,
        merged_calculated=merged_calc,
        comparisons=comparisons,
        final_verdict=verdict,
        advisory_flags=flags,
        needs_review=needs_rev,
        median_beats=all_median_qualities,
        unknown_rhythm_channels=unknown_rhythm_channels,
    )
