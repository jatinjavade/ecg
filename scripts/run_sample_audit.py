"""PII-safe CLI audit script to verify Sprint 1 + Sprint 2 pipeline on real sample PDFs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.pipeline import process_cardiac_pdf
from app.schemas.compliance import ConsentRecord


def summarize_file(pdf_path: Path, overlay_dir: Path, max_pages: int | None = None) -> dict:
    consent = ConsentRecord(consent_id="local-dev-audit-consent", otp_verified=True)
    page_indices = list(range(max_pages)) if max_pages else None
    res = process_cardiac_pdf(
        pdf_path,
        consent=consent,
        case_id=pdf_path.stem[:20],
        overlay_dir=overlay_dir,
        page_indices=page_indices,
    )

    out = {
        "file": pdf_path.name,
        "total_pages_processed": res.total_pdf_pages,
        "triage_summary": [
            {
                "page": t.page_number,
                "panel": t.panel_index,
                "category": t.category.value,
                "rot_deg": t.rotation_applied_deg,
                "skew_deg": t.skew_corrected_deg,
                "vendor": t.vendor_hint,
                "ctmt_stage": t.ctmt_stage_name,
                "ctmt_order": t.ctmt_stage_order,
            }
            for t in res.triage_results
        ],
        "resting_ecgs": [
            {
                "page": e.page_number,
                "panel": e.panel_index,
                "layout": e.calibration.layout_type,
                "speed_mm_s": e.calibration.paper_speed_mm_s,
                "gain_mm_mv": f"{e.calibration.limb_gain_mm_mv}/{e.calibration.chest_gain_mm_mv}",
                "gain_source": e.calibration.gain_source,
                "px_per_mm": f"{e.calibration.px_per_mm_x}/{e.calibration.px_per_mm_y}",
                "st_filter_warning": e.calibration.st_filter_warning,
                "report_metrics": {
                    "hr": e.extracted_report.heart_rate_bpm,
                    "pr": e.extracted_report.pr_ms,
                    "qrs": e.extracted_report.qrs_ms,
                    "qt": e.extracted_report.qt_ms,
                    "qtc": e.extracted_report.qtc_ms,
                    "axis": e.extracted_report.qrs_axis_deg,
                    "statements": e.extracted_report.printed_statements,
                },
                "calculated_metrics": {
                    "hr": e.calculated.heart_rate_bpm,
                    "pr": e.calculated.pr_ms,
                    "qrs": e.calculated.qrs_ms,
                    "qt": e.calculated.qt_ms,
                    "qtc_baz": e.calculated.qtc_bazett_ms,
                    "qtc_frid": e.calculated.qtc_fridericia_ms,
                    "axis": e.calculated.qrs_axis_deg,
                    "einthoven_corr": e.calculated.einthoven_ii_vs_i_plus_iii_corr,
                    "quality": e.calculated.digitization_quality_score,
                    "findings": e.calculated.findings,
                },
                "comparisons": [c.model_dump() for c in e.comparisons],
                "final_verdict": e.final_calculated_verdict,
                "requires_manual_review": e.requires_manual_review,
                "overlay": e.overlay_image_path,
            }
            for e in res.resting_ecgs
        ],
        "ctmt_preview": res.ctmt_preview.model_dump() if res.ctmt_preview else None,
        "review_status": res.audit_event.review_status.value,
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PII-safe audit on sample PDFs.")
    parser.add_argument("paths", nargs="+", help="PDF files to process")
    parser.add_argument("--overlay-dir", default="artifacts/overlays", help="Overlay output folder")
    parser.add_argument("--max-pages", type=int, default=None, help="Cap pages per file")
    args = parser.parse_args()

    results = []
    for p in args.paths:
        results.append(summarize_file(Path(p), Path(args.overlay_dir), max_pages=args.max_pages))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
