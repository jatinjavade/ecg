r"""Task-by-task small-batch verifier so each pipeline stage can be audited before finalizing.

Usage examples:
  .\.venv\Scripts\python.exe -m scripts.verify_task --task triage file1.pdf file2.pdf
  .\.venv\Scripts\python.exe -m scripts.verify_task --task extract file1.pdf
  .\.venv\Scripts\python.exe -m scripts.verify_task --task digitize file1.pdf
  .\.venv\Scripts\python.exe -m scripts.verify_task --task calculate file1.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.analysis.diff_engine import reconcile_resting_ecg
from app.analysis.panel_merger import PanelMergeInput, merge_resting_ecg_panels
from app.analysis.resting_calculator import calculate_resting_ecg_metrics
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
from app.ingestion.page_triage import triage_page
from app.ingestion.pdf_loader import load_pdf_pages
from app.ingestion.strip_splitter import count_panel_waveform_bands, split_folded_strips
from app.schemas.ecg import DetectedLeadLabel, PageCategory


def verify_file_for_task(
    pdf_path: Path,
    task: str,
    out_dir: Path,
    max_pages: int | None = None,
) -> dict:
    page_indices = list(range(max_pages)) if max_pages else None
    pages = load_pdf_pages(pdf_path, page_indices=page_indices)
    report: dict = {"file": pdf_path.name, "task": task, "pages_checked": len(pages), "items": []}
    panel_merge_inputs: list[PanelMergeInput] = []
    stage_masks_by_panel: dict[str, dict[str, str]] = {}

    for page in pages:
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

            entry: dict = {
                "page": page.page_number,
                "panel": p_idx,
                "panels_on_page": len(panels),
                "rotation_deg": oriented.rotation_applied_deg,
                "skew_deg": oriented.skew_corrected_deg,
                "category": triage.category.value,
                "page_type": triage.page_type,
                "confidence": triage.confidence,
                "vendor": triage.vendor_hint,
                "ctmt_stage": triage.ctmt_stage_name,
                "ctmt_order": triage.ctmt_stage_order,
                "evidence": triage.evidence_keywords,
            }

            if task == "triage":
                report["items"].append(entry)
                continue

            # Task = extract / digitize / calculate
            if triage.category == PageCategory.CTMT_SUMMARY:
                s = parse_ctmt_summary_page(page.page_number, ocr_lines, page.embedded_text)
                entry["ctmt_summary"] = s.model_dump()
                report["items"].append(entry)
                continue

            if triage.category == PageCategory.CTMT_STAGE:
                st = parse_ctmt_stage_page(page.page_number, ocr_lines, page.embedded_text)
                entry["ctmt_stage_data"] = st.model_dump()
                report["items"].append(entry)
                continue

            if triage.category != PageCategory.RESTING_ECG:
                report["items"].append(entry)
                continue

            calib = parse_calibration_text(f"{page.embedded_text}\n{ocr_text}")
            rep_metrics = parse_resting_report_metrics(
                ocr_lines,
                embedded_text=page.embedded_text if p_idx == 0 else "",
                image_bgr=panel_bgr,
            )
            entry["calibration_text"] = calib.model_dump()
            entry["extracted_report"] = rep_metrics.model_dump()

            if task == "extract":
                report["items"].append(entry)
                continue

            # Task = digitize / calculate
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
            detected_blocks: list[dict] = []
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
            dig = digitize_lead_regions(
                pre.trace_mask,
                pre.stamp_mask,
                regions,
                calib,
                ocr_lines,
                trace_score=pre.trace_score,
                image_bgr=panel_bgr,
                detected_labels=detected_labels,
            )
            phys_flags, _ = check_inferred_leads_physiology(
                dig.signals_mv,
                dig.lead_qualities,
            )

            calc_tuple = (
                (calculate_resting_ecg_metrics(dig, calib),)
                if task != "digitize"
                else ()
            )
            if task != "digitize":
                calc = calc_tuple[0]
                comps, verdict, flags, needs_review = reconcile_resting_ecg(
                    rep_metrics,
                    calc,
                    extra_review_flags=phys_flags,
                )
            else:
                calc, comps, verdict, flags, needs_review = None, [], None, list(phys_flags), None

            overlay_path = out_dir / f"{pdf_path.stem[:20]}_p{page.page_number}_panel{p_idx}.png"
            gridfree_path = out_dir / f"{pdf_path.stem[:20]}_p{page.page_number}_panel{p_idx}_gridfree.png"
            import cv2 as _cv2

            _cv2.imwrite(str(gridfree_path), _cv2.bitwise_not(pre.trace_mask))
            stage_mask_paths: dict[str, str] = {}
            for st_name, st_arr in pre.stage_masks.items():
                st_path = out_dir / f"{pdf_path.stem[:20]}_p{page.page_number}_panel{p_idx}_stage_{st_name}.png"
                if st_name == "illumination":
                    _cv2.imwrite(str(st_path), st_arr)
                else:
                    _cv2.imwrite(str(st_path), _cv2.bitwise_not(st_arr))
                stage_mask_paths[st_name] = str(st_path)
            stage_masks_by_panel[f"p{page.page_number}_panel{p_idx}"] = dict(stage_mask_paths)
            render_verification_overlay(
                panel_bgr,
                regions,
                dig.trace_px_paths,
                overlay_path,
                lead_qualities=dig.lead_qualities,
                detected_layout=detected_layout,
                needs_review=needs_review,
                median_trace_px_paths=dig.median_trace_px_paths,
                median_lead_qualities=dig.median_lead_qualities,
            )
            entry["digitization"] = {
                "layout": layout_used,
                "detected_layout": detected_layout,
                "detected_blocks": detected_blocks,
                "detected_labels": [lb.model_dump() for lb in detected_labels],
                "detected_leads_ocr": [
                    q.lead_name
                    for q in dig.lead_qualities
                    if q.detection_source in ("ocr", "ocr_retry", "template_match")
                ],
                "layout_fitted_leads": [
                    q.lead_name for q in dig.lead_qualities if q.detection_source == "layout_fitted"
                ],
                "inferred_leads": [
                    q.lead_name for q in dig.lead_qualities if q.detection_source == "inferred"
                ],
                "per_lead_snr": {q.lead_name: q.snr_db for q in dig.lead_qualities},
                "px_per_mm_x": calib.px_per_mm_x,
                "px_per_mm_y": calib.px_per_mm_y,
                "gain_source": calib.gain_source,
                "einthoven_corr": dig.einthoven_corr,
                "einthoven_rmse_mv": dig.einthoven_rmse_mv,
                "einthoven_applicable": dig.einthoven_applicable,
                "time_groups": dig.time_groups,
                "r_peak_alignment_ms": calc.r_peak_alignment_ms if calc is not None else None,
                "quality_score": dig.overall_quality_score,
                "leads_extracted": [q.lead_name for q in dig.lead_qualities],
                "leads": [
                    {
                        "lead_name": q.lead_name,
                        "region_bbox": q.region_bbox,
                        "label_bbox": q.label_bbox,
                        "inferred": q.inferred,
                        "detection_source": q.detection_source,
                        "confidence": q.confidence,
                        "snr_db": q.snr_db,
                        "valid_fraction": q.valid_fraction,
                        "block_index": q.block_index,
                        "start_col": q.start_col,
                        "end_col": q.end_col,
                        "start": q.start_x_abs,
                        "end": q.end_x_abs,
                        "start_x_abs": q.start_x_abs,
                        "end_x_abs": q.end_x_abs,
                        "precision": q.precision,
                        "coverage": q.coverage,
                        "max_vertical_seg_mm": q.max_vertical_seg_mm,
                        "status": q.status,
                        "gap_count": q.gap_count,
                        "gaps": q.gaps,
                        "winning_method": q.winning_method,
                        "segment_methods": q.segment_methods,
                        "is_rhythm_strip": q.is_rhythm_strip,
                        "is_median_beat": q.is_median_beat,
                        "candidate_lead": q.candidate_lead,
                        "needs_review": q.needs_review,
                        "review_reasons": q.review_reasons,
                    }
                    for q in dig.lead_qualities
                ],
                "median_beats": [
                    {
                        "lead_name": mq.lead_name,
                        "region_bbox": mq.region_bbox,
                        "label_bbox": mq.label_bbox,
                        "inferred": mq.inferred,
                        "detection_source": mq.detection_source,
                        "confidence": mq.confidence,
                        "block_index": mq.block_index,
                        "start_x_abs": mq.start_x_abs,
                        "end_x_abs": mq.end_x_abs,
                        "precision": mq.precision,
                        "coverage": mq.coverage,
                        "gap_count": mq.gap_count,
                    }
                    for mq in dig.median_lead_qualities
                ],
                "unknown_rhythm_channels": [
                    {
                        "lead_name": q.lead_name,
                        "candidate_lead": q.candidate_lead,
                    }
                    for q in dig.lead_qualities
                    if "unknown rhythm channel" in q.lead_name.lower()
                ],
                "gridfree_png": str(gridfree_path),
                "stage_masks": stage_mask_paths,
                "overlay_png": str(overlay_path),
            }
            if task == "digitize" or calc is None:
                report["items"].append(entry)
                continue

            entry["calculated"] = {
                "hr": calc.heart_rate_bpm,
                "pr_ms": calc.pr_ms,
                "qrs_ms": calc.qrs_ms,
                "qt_ms": calc.qt_ms,
                "qtc_bazett_ms": calc.qtc_bazett_ms,
                "qtc_fridericia_ms": calc.qtc_fridericia_ms,
                "axis_deg": calc.qrs_axis_deg,
                "sokolow_lyon_mv": calc.sokolow_lyon_mv,
                "findings": calc.findings,
            }
            entry["comparisons"] = [c.model_dump() for c in comps]
            entry["final_verdict"] = verdict
            entry["needs_review"] = needs_review
            entry["requires_manual_review"] = needs_review
            entry["needs_review_reasons"] = flags
            entry["advisory_flags"] = flags
            report["items"].append(entry)
            panel_merge_inputs.append(
                PanelMergeInput(
                    page_number=page.page_number,
                    panel_index=p_idx,
                    layout=layout_used,
                    detected_layout=detected_layout,
                    calibration=calib,
                    extracted=rep_metrics,
                    dig=dig,
                )
            )

    if task == "calculate" and panel_merge_inputs:
        merged_rep = merge_resting_ecg_panels(panel_merge_inputs)
        if merged_rep is not None:
            report["merged_report"] = {
                "panels_merged": merged_rep.panels_merged,
                "merged_layout": merged_rep.merged_layout,
                "merged_lead_list": [q.lead_name for q in merged_rep.merged_dig.lead_qualities],
                "standard_leads_present": merged_rep.standard_leads_present,
                "standard_leads_count": merged_rep.standard_leads_count,
                "time_groups": merged_rep.merged_dig.time_groups,
                "einthoven_applicable": merged_rep.merged_dig.einthoven_applicable,
                "leads": [
                    {
                        "lead_name": q.lead_name,
                        "detection_source": q.detection_source,
                        "confidence": q.confidence,
                        "start": q.start_x_abs,
                        "end": q.end_x_abs,
                        "gap_count": q.gap_count,
                        "gaps": q.gaps,
                        "precision": q.precision,
                        "coverage": q.coverage,
                        "max_vertical_seg_mm": q.max_vertical_seg_mm,
                        "status": q.status,
                        "candidate_lead": q.candidate_lead,
                        "review_reasons": q.review_reasons,
                    }
                    for q in merged_rep.merged_dig.lead_qualities
                ],
                "median_beats_count": len(merged_rep.median_beats),
                "median_beats": [
                    {
                        "lead_name": mq.lead_name,
                        "detection_source": mq.detection_source,
                        "confidence": mq.confidence,
                        "start": mq.start_x_abs,
                        "end": mq.end_x_abs,
                        "gaps": mq.gaps,
                        "precision": mq.precision,
                        "coverage": mq.coverage,
                        "status": mq.status,
                    }
                    for mq in merged_rep.median_beats
                ],
                "unknown_rhythm_channels": merged_rep.unknown_rhythm_channels,
                "metric_ocr_confidence": merged_rep.merged_extracted.metric_ocr_confidence,
                "extracted_hr": merged_rep.merged_extracted.heart_rate_bpm,
                "calculated_hr": merged_rep.merged_calculated.heart_rate_bpm,
                "einthoven_corr": merged_rep.merged_dig.einthoven_corr,
                "comparisons": [c.model_dump() for c in merged_rep.comparisons],
                "final_verdict": merged_rep.final_verdict,
                "needs_review": merged_rep.needs_review,
                "needs_review_reasons": merged_rep.advisory_flags,
                "stage_masks_by_panel": stage_masks_by_panel,
            }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify individual pipeline tasks on a small PDF batch.")
    parser.add_argument(
        "--task",
        required=True,
        choices=["triage", "extract", "digitize", "calculate"],
        help="Which stage to test: triage | extract | digitize | calculate",
    )
    parser.add_argument("files", nargs="+", help="Small batch of PDF file paths")
    parser.add_argument("--max-pages", type=int, default=None, help="Limit pages per PDF for fast batch tests")
    parser.add_argument("--out-dir", default="artifacts/verify_batch", help="Folder for overlay PNGs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [verify_file_for_task(Path(f), args.task, out_dir, args.max_pages) for f in args.files]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
