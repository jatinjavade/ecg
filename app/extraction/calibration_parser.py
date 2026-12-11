"""Parse ECG/CTMT calibration settings (speed, limb/chest gain, split gain, filter bandwidth)."""

from __future__ import annotations

import re

from app.schemas.ecg import CalibrationInfo


def parse_calibration_text(text: str) -> CalibrationInfo:
    """Parse calibration parameters across GE, Allengers, Schiller, RMS, Clarity, BPL, CardiCom."""
    info = CalibrationInfo()
    norm = " ".join(text.split())
    lower = norm.lower()

    # 1. Paper speed (mm/s, mm/sec, Sw 25 mm/s)
    speed_m = re.search(
        r"(?:chart\s*speed|sweep|median\s*sweep|speed|sw)\s*[:=]?\s*(\d{2}(?:\.\d+)?)\s*mm/s(?:ec)?",
        lower,
    )
    if not speed_m:
        speed_m = re.search(r"\b(25|50|12\.5)\s*mm/s(?:ec)?\b", lower)
    if speed_m:
        speed = float(speed_m.group(1))
        if speed in (12.5, 25.0, 50.0):
            info.paper_speed_mm_s = speed
            info.speed_source = "printed_text"

    # 2. Split Limb / Chest gain (e.g., "Limb: 10 mm/mV Chest: 5.0 mm/mV" or "10/5 mm/mV")
    limb_m = re.search(r"limb\s*[:=]?\s*(\d+(?:\.\d+)?)\s*mm/mv", lower)
    chest_m = re.search(r"chest\s*[:=]?\s*(\d+(?:\.\d+)?)\s*mm/mv", lower)
    split_m = re.search(r"\b(20|10|5)\s*/\s*(20|10|5)\s*mm/mv\b", lower)
    if limb_m or chest_m:
        if limb_m:
            info.limb_gain_mm_mv = float(limb_m.group(1))
        if chest_m:
            info.chest_gain_mm_mv = float(chest_m.group(1))
        info.gain_source = "printed_text"
    elif split_m:
        info.limb_gain_mm_mv = float(split_m.group(1))
        info.chest_gain_mm_mv = float(split_m.group(2))
        info.gain_source = "printed_text"
    else:
        # Check Cm/mV (e.g., Allengers "Sn 1.00 Cm/mV" -> 10 mm/mV)
        cm_m = re.search(r"(?:sn|gain|amp)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*cm/mv", lower)
        mm_m = re.search(
            r"(?:gain|amp|amplitude|sensitivity|st\s*@)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*mm/mv",
            lower,
        )
        amp_m = re.search(r"\bamp(?:litude)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*mm\b", lower)
        if cm_m:
            gain = float(cm_m.group(1)) * 10.0
            if 2.5 <= gain <= 40.0:
                info.limb_gain_mm_mv = gain
                info.chest_gain_mm_mv = gain
                info.gain_source = "printed_text"
        elif mm_m:
            gain = float(mm_m.group(1))
            if 2.5 <= gain <= 40.0:
                info.limb_gain_mm_mv = gain
                info.chest_gain_mm_mv = gain
                info.gain_source = "printed_text"
        elif amp_m:
            gain = float(amp_m.group(1))
            if gain in (5.0, 10.0, 20.0):
                info.limb_gain_mm_mv = gain
                info.chest_gain_mm_mv = gain
                info.gain_source = "printed_text"

    # 3. Filter bandwidth (crucial for ST reliability)
    bw_m = re.search(
        r"(?:hf\s*)?(\d+(?:\.\d+)?)\s*(?:hz)?\s*[-–~to]+\s*(?:lf\s*)?(\d+(?:\.\d+)?)\s*hz",
        lower,
    )
    if bw_m:
        hpf = float(bw_m.group(1))
        lpf = float(bw_m.group(2))
        if 0.01 <= hpf <= 2.5 and hpf < lpf <= 250.0:
            info.high_pass_hz = hpf
            info.low_pass_hz = lpf
            if hpf >= 0.5:
                info.st_filter_warning = (
                    f"High-pass filter {hpf} Hz (>= 0.5 Hz) may attenuate true ST-segment shifts."
                )

    # 4. Layout hint
    if "4x2.5" in lower or "3x4" in lower or "3 x 4" in lower or "3+1" in lower:
        info.layout_type = "3x4+1"
    elif "6x2" in lower or "6 x 2" in lower:
        info.layout_type = "6x2"

    # 5. Median zoom marker if present (Clarity 2X/3X, RMS 4X)
    zoom_m = re.search(r"\b([234])x\b", lower)
    if zoom_m:
        info.zoom_factor = float(zoom_m.group(1))

    return info
