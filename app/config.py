"""Configuration, version manifest (Algorithm Change Protocol), and clinical tolerances."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AlgorithmManifest:
    """Immutable version manifest required for CDSCO SaMD ACP and ISO/IEC 42001."""

    pipeline_version: str = "0.1.0-sprint1-2"
    triage_engine_version: str = "triage-rules-v1.0"
    ocr_engine_version: str = "rapidocr-ppocrv4+tesseract5"
    digitizer_version: str = "onnx-unet-fft-viterbi-v2.0"
    delineator_version: str = "neurokit2-dwt-v1.0"
    rule_engine_version: str = "aha-acc-ecg-rules-v1.0"
    regulatory_positioning: str = (
        "Advisory human-reviewed clinical & underwriting decision support only; "
        "not an autonomous diagnostic medical device."
    )


@dataclass(frozen=True)
class ClinicalTolerances:
    """Clinical reconciliation tolerance thresholds for Report vs Calculated values."""

    hr_bpm: float = 4.0
    pr_ms: float = 15.0
    qrs_ms: float = 15.0
    qt_ms: float = 25.0
    qtc_ms: float = 25.0
    axis_deg: float = 20.0
    st_mm: float = 0.3


@dataclass(frozen=True)
class SecurityConfig:
    """DPDP Act 2023 & IRDAI Cybersecurity Framework runtime defaults."""

    require_explicit_consent: bool = True
    data_residency_region: str = "ap-south-1 (India)"
    max_pdf_pages: int = 80
    max_pdf_bytes: int = 50 * 1024 * 1024  # 50 MB
    default_render_dpi: int = 300
    target_sampling_rate_hz: int = 500
    mask_pii_in_logs: bool = True
    tolerances: ClinicalTolerances = field(default_factory=ClinicalTolerances)
    manifest: AlgorithmManifest = field(default_factory=AlgorithmManifest)


DEFAULT_CONFIG = SecurityConfig()
