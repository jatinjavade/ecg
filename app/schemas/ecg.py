"""Pydantic schemas for Ingestion, Resting ECG extraction, digitization, and reconciliation."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class PageCategory(str, Enum):
    RESTING_ECG = "RESTING_ECG"
    CTMT_SUMMARY = "CTMT_SUMMARY"
    CTMT_STAGE = "CTMT_STAGE"
    CTMT_TREND = "CTMT_TREND"
    NON_CARDIAC = "NON_CARDIAC"
    UNKNOWN = "UNKNOWN"


def category_to_page_type(category: PageCategory) -> str:
    """Map internal page category to clean 4-way user-facing classification."""
    return {
        PageCategory.RESTING_ECG: "ECG page",
        PageCategory.CTMT_STAGE: "TMT page",
        PageCategory.CTMT_SUMMARY: "TMT summary",
    }.get(category, "other")


class ComparisonStatus(str, Enum):
    MATCH = "MATCH"
    MINOR_VARIANCE = "MINOR_VARIANCE"
    DISCREPANCY = "DISCREPANCY"
    REPORT_NOT_AVAILABLE = "REPORT_NOT_AVAILABLE"
    CALCULATION_UNAVAILABLE = "CALCULATION_UNAVAILABLE"


class CalibrationInfo(BaseModel):
    paper_speed_mm_s: float = 25.0
    limb_gain_mm_mv: float = 10.0
    chest_gain_mm_mv: float = 10.0
    gain_source: str = "default"  # printed_text | pulse | grid_fft | default
    speed_source: str = "default"
    px_per_mm_x: float | None = None
    px_per_mm_y: float | None = None
    high_pass_hz: float | None = None
    low_pass_hz: float | None = None
    st_filter_warning: str | None = None
    layout_type: str = "unknown"  # 3x4+1 | 6x2 | 6x2+median | folded_2panel | unknown
    zoom_factor: float = 1.0


class PageTriageResult(BaseModel):
    page_number: int
    panel_index: int = 0  # >0 when folded 2-in-1 ECG strip is split
    category: PageCategory
    page_type: str = "other"  # "ECG page" | "TMT page" | "TMT summary" | "other"
    confidence: float
    rotation_applied_deg: int = 0
    skew_corrected_deg: float = 0.0
    is_vector_native: bool = False
    ctmt_stage_name: str | None = None
    ctmt_stage_order: int | None = None
    vendor_hint: str | None = None
    evidence_keywords: list[str] = Field(default_factory=list)


class DetectedLeadLabel(BaseModel):
    lead_name: str
    bbox: tuple[int, int, int, int]
    ocr_confidence: float
    raw_text: str = ""
    is_rhythm_strip: bool = False
    source: str = "ocr"  # ocr | ocr_retry | template_match


class ReportExtractedMetrics(BaseModel):
    heart_rate_bpm: float | None = None
    rr_ms: float | None = None
    pr_ms: float | None = None
    qrs_ms: float | None = None
    qt_ms: float | None = None
    qtc_ms: float | None = None
    p_axis_deg: float | None = None
    qrs_axis_deg: float | None = None
    t_axis_deg: float | None = None
    printed_statements: list[str] = Field(default_factory=list)
    handwritten_impression: str | None = None
    metric_ocr_confidence: dict[str, float] = Field(default_factory=dict)
    raw_ocr_lines_count: int = 0


class LeadQualityMetrics(BaseModel):
    lead_name: str
    valid_fraction: float
    snr_estimate: float
    snr_db: float = 0.0
    stamp_occluded_fraction: float = 0.0
    signal_length_samples: int = 0
    r_peaks_count: int = 0
    region_bbox: tuple[int, int, int, int] | None = None
    label_bbox: tuple[int, int, int, int] | None = None
    inferred: bool = False
    detection_source: str = "inferred"  # ocr | ocr_retry | template_match | layout_fitted | inferred
    confidence: float = 0.0
    block_index: int = 1
    start_col: int | None = None
    end_col: int | None = None
    start_x_abs: int | None = None
    end_x_abs: int | None = None
    precision: float = 0.0
    coverage: float = 0.0
    gap_count: int = 0
    gaps: list[dict[str, Any]] = Field(default_factory=list)
    winning_method: str = "A"
    segment_methods: list[dict[str, Any]] = Field(default_factory=list)
    is_rhythm_strip: bool = False
    is_median_beat: bool = False
    candidate_lead: str | None = None
    max_vertical_seg_mm: float = 0.0
    status: str = "ok"
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)


class CalculatedECGMetrics(BaseModel):
    heart_rate_bpm: float | None = None
    rr_median_ms: float | None = None
    rr_cv: float | None = None  # coefficient of variation for irregularity
    pr_ms: float | None = None
    qrs_ms: float | None = None
    qt_ms: float | None = None
    qtc_bazett_ms: float | None = None
    qtc_fridericia_ms: float | None = None
    qrs_axis_deg: float | None = None
    sokolow_lyon_mv: float | None = None
    st_deviation_mm_by_lead: dict[str, float] = Field(default_factory=dict)
    rhythm_classification: str = "UNDETERMINED"
    findings: list[str] = Field(default_factory=list)
    einthoven_ii_vs_i_plus_iii_corr: float | None = None
    einthoven_rmse_mv: float | None = None
    einthoven_applicable: bool = True
    time_groups: list[list[str]] = Field(default_factory=list)
    r_peak_alignment_ms: float | None = None
    digitization_quality_score: float = 0.0
    lead_qualities: list[LeadQualityMetrics] = Field(default_factory=list)


class MetricComparisonItem(BaseModel):
    metric_name: str
    unit: str = ""
    report_value: float | str | None = None
    calculated_value: float | str | None = None
    delta: float | str | None = None
    status: ComparisonStatus
    report_ocr_confidence: float | None = None
    possible_ocr_error: bool = False
    note: str | None = None


class RestingECGResult(BaseModel):
    page_number: int
    panel_index: int = 0
    page_type: str = "ECG page"
    detected_layout: str = "unknown"
    detected_blocks: list[dict[str, Any]] = Field(default_factory=list)
    detected_labels: list[DetectedLeadLabel] = Field(default_factory=list)
    detected_leads_ocr: list[str] = Field(default_factory=list)
    layout_fitted_leads: list[str] = Field(default_factory=list)
    inferred_leads: list[str] = Field(default_factory=list)
    per_lead_snr: dict[str, float] = Field(default_factory=dict)
    r_peak_alignment_ms: float | None = None
    calibration: CalibrationInfo
    extracted_report: ReportExtractedMetrics
    calculated: CalculatedECGMetrics
    comparisons: list[MetricComparisonItem] = Field(default_factory=list)
    final_calculated_verdict: str
    advisory_flags: list[str] = Field(default_factory=list)
    median_beats: list[LeadQualityMetrics] = Field(default_factory=list)
    needs_review_reasons: list[str] = Field(default_factory=list)
    requires_manual_review: bool = False
    needs_review: bool = False
    overlay_image_path: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
