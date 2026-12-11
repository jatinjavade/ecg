"""FastAPI service exposing DPDP-consented PDF verification & HITL audit logging."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import DEFAULT_CONFIG
from app.pipeline import DocumentPipelineResult, process_cardiac_pdf
from app.schemas.compliance import AuditEvent, ConsentRecord, ReviewStatus

app = FastAPI(
    title="Cardiac PDF Verifier (Advisory Decision Support)",
    version=DEFAULT_CONFIG.manifest.pipeline_version,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory audit log store for MVP (replace with PostgreSQL immutable append-only table in prod)
_AUDIT_LOG: list[AuditEvent] = []
_OVERLAY_DIR = Path("artifacts/overlays")
_OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/artifacts/overlays", StaticFiles(directory=str(_OVERLAY_DIR)), name="overlays")


class HumanOverrideRequest(BaseModel):
    case_id: str
    consent_id: str
    reviewer_id: str
    decision: Literal["CONFIRM", "OVERRIDE"]
    final_verdict: str
    override_reason: str | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "data_residency": DEFAULT_CONFIG.data_residency_region,
        "pipeline_version": DEFAULT_CONFIG.manifest.pipeline_version,
    }


@app.get("/manifest")
def manifest() -> dict[str, str]:
    m = DEFAULT_CONFIG.manifest
    return {
        "pipeline_version": m.pipeline_version,
        "triage_engine_version": m.triage_engine_version,
        "ocr_engine_version": m.ocr_engine_version,
        "digitizer_version": m.digitizer_version,
        "delineator_version": m.delineator_version,
        "rule_engine_version": m.rule_engine_version,
        "regulatory_positioning": m.regulatory_positioning,
    }


@app.post("/analyze", response_model=DocumentPipelineResult)
def analyze_pdf(
    file: UploadFile = File(...),
    consent_id: str = Form(...),
    otp_verified: bool = Form(True),
) -> DocumentPipelineResult:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")
    if not otp_verified:
        raise HTTPException(status_code=403, detail="DPDP Act 2023 requires verified consent.")

    pdf_bytes = file.file.read()
    consent = ConsentRecord(consent_id=consent_id, otp_verified=otp_verified)
    try:
        res = process_cardiac_pdf(pdf_bytes, consent=consent, overlay_dir=_OVERLAY_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _AUDIT_LOG.append(res.audit_event)
    return res


@app.post("/review/record", response_model=AuditEvent)
def record_human_review(payload: HumanOverrideRequest) -> AuditEvent:
    """ISO 42001 human-in-the-loop confirmation/override logging."""
    event = AuditEvent(
        case_id=payload.case_id,
        consent_id=payload.consent_id,
        pipeline_version=DEFAULT_CONFIG.manifest.pipeline_version,
        review_status=(
            ReviewStatus.HUMAN_OVERRIDDEN
            if payload.decision == "OVERRIDE"
            else ReviewStatus.HUMAN_CONFIRMED
        ),
        human_reviewer_id=payload.reviewer_id,
        human_override=(payload.decision == "OVERRIDE"),
        human_final_verdict=payload.final_verdict,
        override_reason=payload.override_reason,
    )
    _AUDIT_LOG.append(event)
    return event


@app.get("/audit-log", response_model=list[AuditEvent])
def get_audit_log() -> list[AuditEvent]:
    """Return recorded HITL and pipeline audit events."""
    return list(reversed(_AUDIT_LOG))


_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
