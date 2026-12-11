export type ComparisonStatus =
  | 'MATCH'
  | 'MINOR_VARIANCE'
  | 'DISCREPANCY'
  | 'REPORT_NOT_AVAILABLE'
  | 'CALCULATION_UNAVAILABLE';

export type ReviewStatus =
  | 'AUTO_CLEARED_ADVISORY'
  | 'MANUAL_REVIEW_REQUIRED'
  | 'HUMAN_CONFIRMED'
  | 'HUMAN_OVERRIDDEN';

export interface CalibrationInfo {
  paper_speed_mm_s: number;
  limb_gain_mm_mv: number;
  chest_gain_mm_mv: number;
  gain_source: string;
  speed_source: string;
  px_per_mm_x: number | null;
  px_per_mm_y: number | null;
  high_pass_hz: number | null;
  low_pass_hz: number | null;
  st_filter_warning: string | null;
  layout_type: string;
  zoom_factor: number;
}

export interface PageTriageResult {
  page_number: number;
  panel_index: number;
  category: string;
  page_type: string;
  confidence: number;
  rotation_applied_deg: number;
  skew_corrected_deg: number;
  is_vector_native: boolean;
  ctmt_stage_name: string | null;
  ctmt_stage_order: number | null;
  vendor_hint: string | null;
  evidence_keywords: string[];
}

export interface LeadQualityMetrics {
  lead_name: string;
  valid_fraction: number;
  snr_estimate: number;
  snr_db: number;
  stamp_occluded_fraction: number;
  signal_length_samples: number;
  r_peaks_count: number;
  inferred: boolean;
  detection_source: string;
  confidence: number;
  status: string;
  needs_review: boolean;
  review_reasons: string[];
}

export interface CalculatedECGMetrics {
  heart_rate_bpm: number | null;
  rr_median_ms: number | null;
  rr_cv: number | null;
  pr_ms: number | null;
  qrs_ms: number | null;
  qt_ms: number | null;
  qtc_bazett_ms: number | null;
  qtc_fridericia_ms: number | null;
  qrs_axis_deg: number | null;
  sokolow_lyon_mv: number | null;
  st_deviation_mm_by_lead: Record<string, number>;
  rhythm_classification: string;
  findings: string[];
  einthoven_ii_vs_i_plus_iii_corr: number | null;
  einthoven_rmse_mv: number | null;
  einthoven_applicable: boolean;
  r_peak_alignment_ms: number | null;
  digitization_quality_score: number;
  lead_qualities: LeadQualityMetrics[];
}

export interface ReportExtractedMetrics {
  heart_rate_bpm: number | null;
  rr_ms: number | null;
  pr_ms: number | null;
  qrs_ms: number | null;
  qt_ms: number | null;
  qtc_ms: number | null;
  p_axis_deg: number | null;
  qrs_axis_deg: number | null;
  t_axis_deg: number | null;
  printed_statements: string[];
  handwritten_impression: string | null;
  metric_ocr_confidence: Record<string, number>;
  raw_ocr_lines_count: number;
}

export interface MetricComparisonItem {
  metric_name: string;
  unit: string;
  report_value: number | string | null;
  calculated_value: number | string | null;
  delta: number | string | null;
  status: ComparisonStatus;
  report_ocr_confidence: number | null;
  possible_ocr_error: boolean;
  note: string | null;
}

export interface RestingECGResult {
  page_number: number;
  panel_index: number;
  page_type: string;
  detected_layout: string;
  detected_leads_ocr: string[];
  layout_fitted_leads: string[];
  inferred_leads: string[];
  per_lead_snr: Record<string, number>;
  r_peak_alignment_ms: number | null;
  calibration: CalibrationInfo;
  extracted_report: ReportExtractedMetrics;
  calculated: CalculatedECGMetrics;
  comparisons: MetricComparisonItem[];
  final_calculated_verdict: string;
  advisory_flags: string[];
  needs_review_reasons: string[];
  requires_manual_review: boolean;
  needs_review: boolean;
  overlay_image_path: string | null;
}

export interface CTMTStageExtracted {
  page_number: number;
  stage_category: string;
  stage_label: string;
  stage_order_index: number;
  vendor_detected: string | null;
  elapsed_time: string | null;
  stage_time: string | null;
  speed_kmh_or_mph: string | null;
  grade_pct: number | null;
  mets: number | null;
  hr_bpm: number | null;
  target_hr_pct: number | null;
  bp_systolic_mmhg: number | null;
  bp_diastolic_mmhg: number | null;
  post_j_offset_ms: number;
  st_slope_unit: string;
  printed_st_level_mm: Record<string, number>;
  printed_st_slope: Record<string, number>;
}

export interface CTMTSummaryExtracted {
  page_number: number;
  protocol: string | null;
  total_exercise_time: string | null;
  max_hr_bpm: number | null;
  target_hr_bpm: number | null;
  target_hr_pct: number | null;
  max_bp: string | null;
  max_mets: number | null;
  printed_impression: string | null;
  handwritten_impression: string | null;
  impression_available: boolean;
}

export interface CTMTAnalysisPreview {
  summary: CTMTSummaryExtracted | null;
  stages_chronological: CTMTStageExtracted[];
  comparisons: MetricComparisonItem[];
  notes: string[];
}

export interface AuditEvent {
  event_id: string;
  timestamp_utc: string;
  case_id: string;
  consent_id: string;
  pipeline_version: string;
  review_status: ReviewStatus;
  flagged_reasons: string[];
  human_reviewer_id: string | null;
  human_override: boolean;
  human_final_verdict: string | null;
  override_reason: string | null;
}

export interface DocumentPipelineResult {
  case_id: string;
  algorithm_manifest: Record<string, string>;
  total_pdf_pages: number;
  triage_results: PageTriageResult[];
  resting_ecgs: RestingECGResult[];
  merged_resting_ecg: Record<string, unknown> | null;
  ctmt_preview: CTMTAnalysisPreview | null;
  audit_event: AuditEvent;
  fhir_r4_bundle: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  data_residency: string;
  pipeline_version: string;
}

export interface HumanOverrideRequest {
  case_id: string;
  consent_id: string;
  reviewer_id: string;
  decision: 'CONFIRM' | 'OVERRIDE';
  final_verdict: string;
  override_reason?: string;
}
