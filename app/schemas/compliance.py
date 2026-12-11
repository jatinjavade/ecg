"""Compliance, DPDP consent, ISO 42001 HITL audit trail, and FHIR R4 schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class ReviewStatus(str, Enum):
    AUTO_CLEARED_ADVISORY = "AUTO_CLEARED_ADVISORY"
    MANUAL_REVIEW_REQUIRED = "MANUAL_REVIEW_REQUIRED"
    HUMAN_CONFIRMED = "HUMAN_CONFIRMED"
    HUMAN_OVERRIDDEN = "HUMAN_OVERRIDDEN"


class ConsentRecord(BaseModel):
    """DPDP Act 2023 consent artifact required before processing PHI."""

    consent_id: str = Field(..., min_length=3)
    purpose: str = "cardiac_underwriting_decision_support"
    otp_verified: bool = True
    data_localisation_region: str = "India"
    granted_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AuditEvent(BaseModel):
    """ISO/IEC 42001 & IRDAI traceable audit event."""

    event_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    case_id: str
    consent_id: str
    pipeline_version: str
    review_status: ReviewStatus
    flagged_reasons: list[str] = Field(default_factory=list)
    human_reviewer_id: str | None = None
    human_override: bool = False
    human_final_verdict: str | None = None
    override_reason: str | None = None


def build_fhir_diagnostic_bundle(
    case_id: str,
    observations: list[dict[str, Any]],
    conclusion: str,
    advisory_note: str,
) -> dict[str, Any]:
    """Build an ABDM/ABHA-compatible HL7 FHIR R4 Bundle skeleton."""
    bundle_entries: list[dict[str, Any]] = []
    obs_refs: list[dict[str, str]] = []

    for idx, obs in enumerate(observations, start=1):
        obs_id = f"obs-{case_id}-{idx}"
        obs_refs.append({"reference": f"Observation/{obs_id}"})
        bundle_entries.append(
            {
                "fullUrl": f"urn:uuid:{obs_id}",
                "resource": {
                    "resourceType": "Observation",
                    "id": obs_id,
                    "status": "preliminary",
                    "code": {"text": obs["name"]},
                    "valueQuantity": {
                        "value": obs["value"],
                        "unit": obs.get("unit", ""),
                    }
                    if isinstance(obs.get("value"), (int, float))
                    else None,
                    "valueString": str(obs["value"])
                    if not isinstance(obs.get("value"), (int, float))
                    else None,
                },
            }
        )

    # Remove None fields cleanly for FHIR R4 compliance
    for entry in bundle_entries:
        res = entry["resource"]
        entry["resource"] = {k: v for k, v in res.items() if v is not None}

    report_id = f"dr-{case_id}"
    bundle_entries.append(
        {
            "fullUrl": f"urn:uuid:{report_id}",
            "resource": {
                "resourceType": "DiagnosticReport",
                "id": report_id,
                "status": "preliminary",
                "code": {"text": "Digitized ECG / CTMT Verification Report"},
                "result": obs_refs,
                "conclusion": f"{conclusion} | {advisory_note}",
            },
        }
    )

    return {
        "resourceType": "Bundle",
        "type": "collection",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "entry": bundle_entries,
    }
