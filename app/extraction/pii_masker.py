"""DPDP Act 2023 PII minimization and redaction helpers for logs and non-PHI telemetry."""

from __future__ import annotations

import re

_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_AADHAAR_RE = re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s\-]?)?[6-9]\d{9}(?!\d)")
_GPS_RE = re.compile(r"(?:Lat|Long)\s*:\s*[\-]?\d+\.\d+", re.IGNORECASE)
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def redact_pii_text(text: str) -> str:
    """Mask sensitive identifiers (PAN, Aadhaar, Phone, GPS, IP) before logging or telemetry."""
    out = _PAN_RE.sub("[REDACTED_PAN]", text)
    out = _AADHAAR_RE.sub("[REDACTED_ID]", out)
    out = _PHONE_RE.sub("[REDACTED_PHONE]", out)
    out = _GPS_RE.sub("[REDACTED_GPS]", out)
    out = _IP_RE.sub("[REDACTED_IP]", out)
    return out
