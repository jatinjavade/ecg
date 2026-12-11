"""Tests for page triage, CTMT stage chronology, PII redaction, and DPDP consent gates."""

from __future__ import annotations

import numpy as np
import pymupdf as fitz
import pytest

from app.extraction.pii_masker import redact_pii_text
from app.ingestion.page_triage import triage_page
from app.ingestion.strip_splitter import split_folded_strips
from app.pipeline import process_cardiac_pdf
from app.schemas.compliance import ConsentRecord
from app.schemas.ecg import PageCategory


def test_pii_redaction():
    sample = "PAN: ABCDE1234F Mobile: +91 9876543210 Lat: 18.57802 IP: 58.84.61.204"
    clean = redact_pii_text(sample)
    assert "ABCDE1234F" not in clean
    assert "9876543210" not in clean
    assert "18.57802" not in clean
    assert "58.84.61.204" not in clean


def test_triage_routes_non_cardiac_vs_ctmt_vs_resting():
    res_nc = triage_page(
        1, 0, "MEDICAL EXAMINER'S REPORT Form No LIC03-001 PAN CARD Urine Routine", "", 0, 0.0, False
    )
    assert res_nc.category == PageCategory.NON_CARDIAC
    assert res_nc.page_type == "other"

    res_nc2 = triage_page(
        3, 0, "Clinical Findings Rest ECG Report Auricular Rate Ventricular Rate Conclusion WNL", "", 0, 0.0, False, wide_waveform_bands=0
    )
    assert res_nc2.category == PageCategory.NON_CARDIAC

    res_chk = triage_page(
        1, 0, "To LIC of India Proposal No Reports enclosed Medical Reports Pathological Tests", "", 0, 0.0, False, wide_waveform_bands=0
    )
    assert res_chk.category == PageCategory.NON_CARDIAC

    res_sup = triage_page(
        2, 0, "SUPINE PRETEST RATE: 94 BPM B.P 120/80 mmHg ST 10mm/mV 80ms PostJ RAW ECG", "", 0, 0.0, False
    )
    assert res_sup.category == PageCategory.CTMT_STAGE
    assert res_sup.ctmt_stage_name == "Supine"

    res_ctmt = triage_page(
        4, 0, "BRUCE PROTOCOL Stage: Standing Linked Median 80ms PostJ ST Level ST Slope aVR aVL V1 V5", "", 90, 0.0, False
    )
    assert res_ctmt.category == PageCategory.CTMT_STAGE
    assert res_ctmt.page_type == "TMT page"
    assert res_ctmt.ctmt_stage_name == "Standing"
    assert res_ctmt.ctmt_stage_order == 20

    res_sum = triage_page(
        5, 0, "TREADMILL TEST SUMMARY PROTOCOL DETAILS STAGEWISE SUMMARY MAX WORKLOAD METS", "", 0, 0.0, False
    )
    assert res_sum.category == PageCategory.CTMT_SUMMARY
    assert res_sum.page_type == "TMT summary"

    res_rest = triage_page(
        1, 0, "25 mm/s 10 mm/mV PR 152 ms QRS 88 ms QTc 410 ms I II III aVR aVL aVF V1 V2 V3 V4 V5 V6", "", 0, 0.0, False
    )
    assert res_rest.category == PageCategory.RESTING_ECG
    assert res_rest.page_type == "ECG page"


def test_dpdp_consent_gate_blocks_unverified():
    doc = fitz.open()
    doc.new_page()
    pdf_bytes = doc.tobytes()
    doc.close()

    unverified = ConsentRecord(consent_id="c-001", otp_verified=False)
    with pytest.raises(PermissionError):
        process_cardiac_pdf(pdf_bytes, consent=unverified)


def test_strip_splitter_preserves_single_sheet_and_splits_two_strips():
    import cv2

    # 1. Single 3x4+1 ECG with ruled borders + blue stamps should stay 1 panel
    single = np.full((1000, 1400, 3), 255, dtype=np.uint8)
    cv2.line(single, (80, 140), (1320, 140), (20, 20, 20), 2)
    cv2.line(single, (80, 740), (1320, 740), (20, 20, 20), 2)
    cv2.circle(single, (1200, 110), 45, (210, 70, 50), 3)   # top blue signature/stamp
    cv2.circle(single, (1220, 760), 50, (210, 70, 50), 3)   # bottom blue TPA stamp
    for ry in (220, 340, 460, 580):
        pts = np.array([[x, ry + int(22 * np.sin(x * 0.12))] for x in range(100, 1300, 3)], np.int32)
        cv2.polylines(single, [pts], False, (10, 10, 10), 2)
    assert len(split_folded_strips(single)) == 1

    # 2. Folded 2-strip pink-grid scan with white gap in middle should split into 2 panels
    folded = np.full((1000, 1400, 3), 255, dtype=np.uint8)
    folded[60:370, 60:1340] = (200, 205, 250)   # top pink thermal strip
    folded[500:860, 60:1340] = (200, 205, 250)  # bottom pink thermal strip
    for ry in (120, 220, 320, 560, 660, 760):
        pts = np.array([[x, ry + int(22 * np.sin(x * 0.12))] for x in range(100, 1300, 3)], np.int32)
        cv2.polylines(folded, [pts], False, (15, 15, 15), 2)
    assert len(split_folded_strips(folded)) == 2
