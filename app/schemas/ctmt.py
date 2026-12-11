"""Pydantic schemas for CTMT (Computerized Treadmill Test) stage parsing & summaries."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from app.schemas.ecg import CalibrationInfo, MetricComparisonItem


class CTMTStageCategory(str, Enum):
    PRE_RESTING_ECG = "PRE_RESTING_ECG"
    SUPINE = "SUPINE"
    STANDING = "STANDING"
    HYPERVENTILATION = "HYPERVENTILATION"
    EXERCISE_STAGE = "EXERCISE_STAGE"
    PEAK_EXERCISE = "PEAK_EXERCISE"
    RECOVERY = "RECOVERY"
    SUMMARY = "SUMMARY"
    TREND_GRAPH = "TREND_GRAPH"
    UNKNOWN = "UNKNOWN"


class CTMTStageExtracted(BaseModel):
    page_number: int
    stage_category: CTMTStageCategory
    stage_label: str
    stage_order_index: int
    vendor_detected: str | None = None
    elapsed_time: str | None = None
    stage_time: str | None = None
    speed_kmh_or_mph: str | None = None
    grade_pct: float | None = None
    mets: float | None = None
    hr_bpm: float | None = None
    target_hr_pct: float | None = None
    bp_systolic_mmhg: int | None = None
    bp_diastolic_mmhg: int | None = None
    post_j_offset_ms: int = 80
    st_slope_unit: str = "mV/s"  # mV/s vs uV/s (Clarity)
    printed_st_level_mm: dict[str, float] = Field(default_factory=dict)
    printed_st_slope: dict[str, float] = Field(default_factory=dict)
    calibration: CalibrationInfo = Field(default_factory=CalibrationInfo)


class CTMTSummaryExtracted(BaseModel):
    page_number: int
    protocol: str | None = None
    total_exercise_time: str | None = None
    max_hr_bpm: float | None = None
    target_hr_bpm: float | None = None
    target_hr_pct: float | None = None
    max_bp: str | None = None
    max_mets: float | None = None
    printed_impression: str | None = None
    handwritten_impression: str | None = None
    impression_available: bool = False
    stage_table_rows: list[dict[str, str]] = Field(default_factory=list)


class CTMTAnalysisPreview(BaseModel):
    """Sprint 1-2 CTMT triage + stage extraction + chronology output (expanded in Sprint 3)."""

    summary: CTMTSummaryExtracted | None = None
    stages_chronological: list[CTMTStageExtracted] = Field(default_factory=list)
    comparisons: list[MetricComparisonItem] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
