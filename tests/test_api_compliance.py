"""API compliance & HITL audit tests (direct endpoint verification, sandbox-safe)."""

from __future__ import annotations

import io

from fastapi import HTTPException, UploadFile
import pymupdf as fitz
import pytest

from app.api import HumanOverrideRequest, analyze_pdf, health, manifest, record_human_review


def test_health_and_manifest_endpoints():
    h = health()
    assert h["status"] == "ok"
    assert "India" in h["data_residency"]

    m = manifest()
    assert "advisory" in m["regulatory_positioning"].lower()


def test_analyze_rejects_unverified_consent_and_non_pdf():
    bad_upload = UploadFile(filename="bad.txt", file=io.BytesIO(b"hello"))
    with pytest.raises(HTTPException) as exc_bad:
        analyze_pdf(file=bad_upload, consent_id="c-123", otp_verified=True)
    assert exc_bad.value.status_code == 400

    doc = fitz.open()
    doc.new_page()
    pdf_bytes = doc.tobytes()
    doc.close()

    pdf_upload = UploadFile(filename="empty.pdf", file=io.BytesIO(pdf_bytes))
    with pytest.raises(HTTPException) as exc_consent:
        analyze_pdf(file=pdf_upload, consent_id="c-123", otp_verified=False)
    assert exc_consent.value.status_code == 403


def test_hitl_override_audit_endpoint():
    req = HumanOverrideRequest(
        case_id="case-99",
        consent_id="c-99",
        reviewer_id="dr-underwriter-01",
        decision="OVERRIDE",
        final_verdict="Normal Sinus Rhythm - benign early repolarization",
        override_reason="Motion artifact on V4",
    )
    event = record_human_review(req)
    assert event.human_override is True
    assert event.review_status.value == "HUMAN_OVERRIDDEN"
