"""End-to-end Sprint 1 + Sprint 2 Pipeline Orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from app.analysis.diff_engine import reconcile_resting_ecg
from app.analysis.panel_merger import PanelMergeInput, merge_resting_ecg_panels
from app.analysis.resting_calculator import calculate_resting_ecg_metrics
from app.config import DEFAULT_CONFIG, SecurityConfig
from app.digitization.grid_calibrator import calibrate_ecg_page
from app.digitization.label_recovery import check_inferred_leads_physiology
from app.digitization.lead_locator import format_detected_layout, locate_lead_regions
from app.digitization.overlay_renderer import render_verification_overlay
from app.digitization.preprocessor import preprocess_ecg_image
from app.digitization.trace_extractor import digitize_lead_regions
from app.extraction.calibration_parser import parse_calibration_text
from app.extraction.ctmt_stage_parser import parse_ctmt_stage_page, parse_ctmt_summary_page
from app.extraction.resting_report_parser import parse_resting_report_metrics
from app.ingestion.ocr_engine import run_ocr_lines
from app.ingestion.orientation import normalize_orientation
from app.ingestion.pdf_loader import load_pdf_pages
from app.ingestion.page_triage import triage_page
from app.ingestion.strip_splitter import count_panel_waveform_bands, split_folded_strips
from app.schemas.compliance import (
    AuditEvent,
    ConsentRecord,
    ReviewStatus,
    build_fhir_diagnostic_bundle,
)
from app.schemas.ctmt import CTMTAnalysisPreview, CTMTStageExtracted, CTMTSummaryExtracted
from app.schemas.ecg import DetectedLeadLabel, PageCategory, PageTriageResult, RestingECGResult


class DocumentPipelineResult(BaseModel):
    case_id: str
    algorithm_manifest: dict[str, str]
    total_pdf_pages: int
    triage_results: list[PageTriageResult] = Field(default_factory=list)
    resting_ecgs: list[RestingECGResult] = Field(default_factory=list)
    merged_resting_ecg: dict[str, Any] | None = None
    ctmt_preview: CTMTAnalysisPreview | None = None
    audit_event: AuditEvent
    fhir_r4_bundle: dict[str, Any]


def process_cardiac_pdf(
    pdf_source: str | Path | bytes,
    consent: ConsentRecord,
    case_id: str | None = None,
    overlay_dir: str | Path | None = None,
    config: SecurityConfig = DEFAULT_CONFIG,
    page_indices: list[int] | None = None,
) -> DocumentPipelineResult:
    """Run triage, orientation, extraction, digitization, calculation, and reconciliation."""
    if config.require_explicit_consent and not consent.otp_verified:
        raise PermissionError("DPDP Act compliance: verified user consent is required before processing.")

    cid = case_id or str(uuid4())[:12]
    loaded_pages = load_pdf_pages(
        pdf_source,
        render_dpi=config.default_render_dpi,
        max_pages=config.max_pdf_pages,
        page_indices=page_indices,
    )

    triage_results: list[PageTriageResult] = []
    resting_ecgs: list[RestingECGResult] = []
    panel_merge_inputs: list[PanelMergeInput] = []
    ctmt_stages: list[CTMTStageExtracted] = []
    ctmt_summary: CTMTSummaryExtracted | None = None
    flagged_reasons: list[str] = []

    for page in loaded_pages:
        oriented = normalize_orientation(page.image_bgr)
        panels = split_folded_strips(oriented.image_bgr)

        for p_idx, panel_bgr in enumerate(panels):
            ocr_lines = run_ocr_lines(panel_bgr)
            ocr_text = "\n".join(l.text for l in ocr_lines)
            wide_bands = count_panel_waveform_bands(panel_bgr, ocr_lines=ocr_lines)
            triage = triage_page(
                page_number=page.page_number,
                panel_index=p_idx,
                ocr_text=ocr_text,
                embedded_text=page.embedded_text if p_idx == 0 else "",
                rotation_applied_deg=oriented.rotation_applied_deg,
                skew_corrected_deg=oriented.skew_corrected_deg,
                is_vector_native=page.is_vector_native,
                wide_waveform_bands=wide_bands,
            )
            triage_results.append(triage)

            if triage.category == PageCategory.RESTING_ECG:
                calib = parse_calibration_text(f"{page.embedded_text}\n{ocr_text}")
                report_metrics = parse_resting_report_metrics(
                    ocr_lines,
                    embedded_text=page.embedded_text if p_idx == 0 else "",
                    image_bgr=panel_bgr,
                )
                pre = preprocess_ecg_image(panel_bgr)
                oriented_pdf_w_pts = (
                    page.pdf_height_pts
                    if oriented.rotation_applied_deg in (90, 270)
                    else page.pdf_width_pts
                )
                panel_pdf_w_pts = oriented_pdf_w_pts * (
                    panel_bgr.shape[1] / max(oriented.image_bgr.shape[1], 1)
                )
                calib = calibrate_ecg_page(
                    calib,
                    pre.trace_mask,
                    pre.grid_channel,
                    pdf_width_pts=panel_pdf_w_pts,
                )
                detected_labels: list[DetectedLeadLabel] = []
                detected_blocks: list[dict[str, Any]] = []
                regions, layout_used = locate_lead_regions(
                    pre.trace_mask,
                    ocr_lines,
                    calib.layout_type,
                    image_bgr=panel_bgr,
                    detected_labels_out=detected_labels,
                    detected_blocks_out=detected_blocks,
                )
                calib.layout_type = layout_used
                detected_layout = format_detected_layout(layout_used)

                digitized = digitize_lead_regions(
                    pre.trace_mask,
                    pre.stamp_mask,
                    regions,
                    calib,
                    ocr_lines,
                    target_fs_hz=config.target_sampling_rate_hz,
                    trace_score=pre.trace_score,
                    image_bgr=panel_bgr,
                    detected_labels=detected_labels,
                )
                phys_flags, _ = check_inferred_leads_physiology(
                    digitized.signals_mv,
                    digitized.lead_qualities,
                    fs_hz=config.target_sampling_rate_hz,
                )
                calc = calculate_resting_ecg_metrics(
                    digitized,
                    calib,
                    fs_hz=config.target_sampling_rate_hz,
                )
                comparisons, verdict, flags, needs_review = reconcile_resting_ecg(
                    report_metrics,
                    calc,
                    tolerances=config.tolerances,
                    extra_review_flags=phys_flags,
                )

                overlay_path = None
                if overlay_dir is not None:
                    fname = f"{cid}_p{page.page_number}_panel{p_idx}_overlay.png"
                    overlay_path = render_verification_overlay(
                        panel_bgr,
                        regions,
                        digitized.trace_px_paths,
                        Path(overlay_dir) / fname,
                        lead_qualities=digitized.lead_qualities,
                        detected_layout=detected_layout,
                        needs_review=needs_review,
                        median_trace_px_paths=digitized.median_trace_px_paths,
                        median_lead_qualities=digitized.median_lead_qualities,
                    )

                if needs_review:
                    flagged_reasons.extend(flags)

                ocr_lead_list = [
                    q.lead_name
                    for q in digitized.lead_qualities
                    if q.detection_source in ("ocr", "ocr_retry", "template_match")
                ]
                fit_lead_list = [
                    q.lead_name for q in digitized.lead_qualities if q.detection_source == "layout_fitted"
                ]
                inf_lead_list = [
                    q.lead_name for q in digitized.lead_qualities if q.detection_source == "inferred"
                ]
                snr_map = {q.lead_name: q.snr_db for q in digitized.lead_qualities}

                resting_ecgs.append(
                    RestingECGResult(
                        page_number=page.page_number,
                        panel_index=p_idx,
                        page_type=triage.page_type,
                        detected_layout=detected_layout,
                        detected_blocks=detected_blocks,
                        detected_labels=detected_labels,
                        detected_leads_ocr=ocr_lead_list,
                        layout_fitted_leads=fit_lead_list,
                        inferred_leads=inf_lead_list,
                        per_lead_snr=snr_map,
                        r_peak_alignment_ms=calc.r_peak_alignment_ms,
                        calibration=calib,
                        extracted_report=report_metrics,
                        calculated=calc,
                        comparisons=comparisons,
                        final_calculated_verdict=verdict,
                        advisory_flags=flags,
                        median_beats=list(digitized.median_lead_qualities),
                        needs_review_reasons=list(flags),
                        requires_manual_review=needs_review,
                        needs_review=needs_review,
                        overlay_image_path=overlay_path,
                    )
                )
                panel_merge_inputs.append(
                    PanelMergeInput(
                        page_number=page.page_number,
                        panel_index=p_idx,
                        layout=layout_used,
                        detected_layout=detected_layout,
                        calibration=calib,
                        extracted=report_metrics,
                        dig=digitized,
                        fs_hz=config.target_sampling_rate_hz,
                    )
                )

            elif triage.category == PageCategory.CTMT_SUMMARY:
                ctmt_summary = parse_ctmt_summary_page(
                    page.page_number,
                    ocr_lines,
                    embedded_text=page.embedded_text,
                )

            elif triage.category == PageCategory.CTMT_STAGE:
                stage_obj = parse_ctmt_stage_page(
                    page.page_number,
                    ocr_lines,
                    embedded_text=page.embedded_text,
                )
                ctmt_stages.append(stage_obj)

    ctmt_preview = None
    if ctmt_summary is not None or ctmt_stages:
        ctmt_stages.sort(key=lambda s: (s.stage_order_index, s.page_number))
        notes = []
        if ctmt_summary and not ctmt_summary.impression_available:
            notes.append("CTMT report impression missing/blank; requires calculated ST trajectory verdict.")
            flagged_reasons.append("CTMT printed impression missing")
        ctmt_preview = CTMTAnalysisPreview(
            summary=ctmt_summary,
            stages_chronological=ctmt_stages,
            notes=notes,
        )

    merged_resting_dict: dict[str, Any] | None = None
    merged_obj = merge_resting_ecg_panels(panel_merge_inputs)
    if merged_obj is not None:
        merged_resting_dict = {
            "panels_merged": merged_obj.panels_merged,
            "merged_layout": merged_obj.merged_layout,
            "merged_lead_list": [q.lead_name for q in merged_obj.merged_dig.lead_qualities],
            "standard_leads_present": merged_obj.standard_leads_present,
            "standard_leads_count": merged_obj.standard_leads_count,
            "time_groups": merged_obj.merged_dig.time_groups,
            "einthoven_applicable": merged_obj.merged_dig.einthoven_applicable,
            "unknown_rhythm_channels": merged_obj.unknown_rhythm_channels,
            "leads": [q.model_dump() for q in merged_obj.merged_dig.lead_qualities],
            "median_beats": [q.model_dump() for q in merged_obj.median_beats],
            "extracted_report": merged_obj.merged_extracted.model_dump(),
            "calculated": merged_obj.merged_calculated.model_dump(),
            "comparisons": [c.model_dump() for c in merged_obj.comparisons],
            "final_verdict": merged_obj.final_verdict,
            "advisory_flags": merged_obj.advisory_flags,
            "needs_review": merged_obj.needs_review,
        }
        if merged_obj.panels_merged >= 2:
            flagged_reasons = [
                f for f in flagged_reasons if not f.startswith("Fewer than 12 standard leads")
            ]
            flagged_reasons = list(dict.fromkeys(list(merged_obj.advisory_flags)))

    review_status = (
        ReviewStatus.MANUAL_REVIEW_REQUIRED
        if (merged_obj.needs_review if (merged_obj is not None and merged_obj.panels_merged >= 2) else (flagged_reasons or any(r.requires_manual_review for r in resting_ecgs)))
        else ReviewStatus.AUTO_CLEARED_ADVISORY
    )

    audit = AuditEvent(
        case_id=cid,
        consent_id=consent.consent_id,
        pipeline_version=config.manifest.pipeline_version,
        review_status=review_status,
        flagged_reasons=flagged_reasons[:10],
    )

    # Build FHIR R4 observations from calculated outputs
    fhir_obs: list[dict[str, Any]] = []
    for ecg in resting_ecgs:
        if ecg.calculated.heart_rate_bpm is not None:
            fhir_obs.append({"name": "Resting Heart Rate", "value": ecg.calculated.heart_rate_bpm, "unit": "bpm"})
        if ecg.calculated.pr_ms is not None:
            fhir_obs.append({"name": "PR Interval", "value": ecg.calculated.pr_ms, "unit": "ms"})
        if ecg.calculated.qrs_ms is not None:
            fhir_obs.append({"name": "QRS Duration", "value": ecg.calculated.qrs_ms, "unit": "ms"})
        if ecg.calculated.qtc_bazett_ms is not None:
            fhir_obs.append({"name": "QTc Bazett", "value": ecg.calculated.qtc_bazett_ms, "unit": "ms"})
        if ecg.calculated.qrs_axis_deg is not None:
            fhir_obs.append({"name": "QRS Axis", "value": ecg.calculated.qrs_axis_deg, "unit": "deg"})

    conclusion = (
        resting_ecgs[0].final_calculated_verdict
        if resting_ecgs
        else f"CTMT stages parsed: {len(ctmt_stages)}"
    )
    fhir_bundle = build_fhir_diagnostic_bundle(
        case_id=cid,
        observations=fhir_obs,
        conclusion=conclusion,
        advisory_note=config.manifest.regulatory_positioning,
    )

    return DocumentPipelineResult(
        case_id=cid,
        algorithm_manifest={
            "pipeline_version": config.manifest.pipeline_version,
            "digitizer_version": config.manifest.digitizer_version,
            "delineator_version": config.manifest.delineator_version,
            "rule_engine_version": config.manifest.rule_engine_version,
            "regulatory_positioning": config.manifest.regulatory_positioning,
        },
        total_pdf_pages=len(loaded_pages),
        triage_results=triage_results,
        resting_ecgs=resting_ecgs,
        merged_resting_ecg=merged_resting_dict,
        ctmt_preview=ctmt_preview,
        audit_event=audit,
        fhir_r4_bundle=fhir_bundle,
    )
