"""Resting 12-lead ECG feature computation, NeuroKit2 delineation, and AHA/ACC rules."""

from __future__ import annotations

import math
import warnings

import neurokit2 as nk
import numpy as np

from app.analysis.signal_cleaner import clean_diagnostic_ecg
from app.digitization.trace_extractor import DigitizedSignals
from app.schemas.ecg import CalculatedECGMetrics, CalibrationInfo


def _filter_t_wave_double_counts(sig: np.ndarray, peaks: np.ndarray, fs_hz: int = 500) -> np.ndarray:
    """Drop tiny baseline noise (< 0.08 mV / sub-QRS) and T-wave oversensed humps."""
    if peaks.size < 2:
        return peaks
    rel = np.abs(sig - float(np.median(sig)))
    # Anchor minimum QRS amplitude against signal 99.2th percentile (immune to both noise peaks and single glitch)
    robust_max = min(float(np.percentile(rel, 99.4)), float(np.percentile(rel, 98.5)) * 1.45)
    p_amps = rel[peaks]
    med_amp = float(np.median(p_amps))
    ref_amp = max(med_amp, robust_max * 0.80)
    min_qrs = max(0.32 * ref_amp, 0.08)

    kept = [int(p) for p, amp in zip(peaks, p_amps) if amp >= min_qrs]
    if len(kept) < 2:
        return np.asarray([int(p) for p, amp in zip(peaks, p_amps) if amp >= 0.08], dtype=int)

    cleaned: list[int] = [kept[0]]
    min_t_sep = int(0.16 * fs_hz)
    max_t_sep = int(0.54 * fs_hz)
    rr_est_min = int(0.46 * fs_hz)
    for idx in kept[1:]:
        prev_idx = cleaned[-1]
        dt = idx - prev_idx
        if min_t_sep <= dt <= max_t_sep and rel[idx] < rel[prev_idx] * 0.56:
            continue
        if dt < min_t_sep:
            if rel[idx] > rel[prev_idx]:
                cleaned[-1] = idx
            continue
        if dt < rr_est_min and rel[idx] < ref_amp * 0.48:
            continue
        cleaned.append(idx)
    return np.asarray(cleaned, dtype=int)


def _detect_r_peaks_safe(sig: np.ndarray, fs_hz: int = 500) -> np.ndarray:
    if sig.size < int(fs_hz * 0.8):
        return np.array([], dtype=int)

    from scipy.signal import find_peaks

    rel = np.abs(sig - float(np.median(sig)))
    robust_max = min(float(np.percentile(rel, 99.4)), float(np.percentile(rel, 98.5)) * 1.45)

    # Local prominence-based QRS finder (handles bradycardia & slow baseline drift reliably)
    prom_thr = max(0.28 * robust_max, 0.10)
    prom_pks, _ = find_peaks(rel, height=prom_thr, prominence=prom_thr * 0.75, distance=int(0.32 * fs_hz))
    prom_filtered = _filter_t_wave_double_counts(sig, np.asarray(prom_pks, dtype=int), fs_hz=fs_hz)

    nk_filtered = np.array([], dtype=int)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, info = nk.ecg_peaks(sig, sampling_rate=fs_hz, method="neurokit")
            peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
            if peaks.size >= 2:
                nk_filtered = _filter_t_wave_double_counts(sig, peaks, fs_hz=fs_hz)
    except Exception:
        pass

    # Prefer NeuroKit2 when regular & complete; fall back to prominence peaks if NeuroKit2 skipped > 2.2s gaps
    if nk_filtered.size >= 2:
        max_nk_gap_s = float(np.max(np.diff(nk_filtered))) / float(fs_hz)
        if max_nk_gap_s <= 2.2 or prom_filtered.size <= nk_filtered.size:
            return nk_filtered
    if prom_filtered.size >= 2:
        return prom_filtered
    return nk_filtered


def _build_median_beat(
    sig: np.ndarray,
    r_peaks: np.ndarray,
    fs_hz: int = 500,
    raw_sig: np.ndarray | None = None,
) -> tuple[np.ndarray, int] | None:
    """Align beats around R-peaks into a baseline-zeroed median beat template."""
    if r_peaks.size < 2 or sig.size < int(fs_hz * 1.2):
        return None
    pre = int(0.28 * fs_hz)
    post = int(0.44 * fs_hz)
    win_len = pre + post
    search_rad = max(3, int(0.015 * fs_hz))
    raw_fin = np.isfinite(raw_sig) if raw_sig is not None and raw_sig.size == sig.size else None

    beats: list[np.ndarray] = []
    med_sig = float(np.median(sig))
    for rp in r_peaks:
        s_srch = max(0, int(rp) - search_rad)
        e_srch = min(sig.size, int(rp) + search_rad + 1)
        if e_srch <= s_srch:
            continue
        rp_c = s_srch + int(np.argmax(np.abs(sig[s_srch:e_srch] - med_sig)))
        if raw_fin is not None:
            q_s = max(0, rp_c - int(0.08 * fs_hz))
            q_e = min(sig.size, rp_c + int(0.08 * fs_hz))
            if not np.all(raw_fin[q_s:q_e]):
                continue
        buf = np.full(win_len, np.nan, dtype=float)
        src_s = max(0, rp_c - pre)
        src_e = min(sig.size, rp_c + post)
        dst_s = pre - (rp_c - src_s)
        dst_e = dst_s + (src_e - src_s)
        if src_e - src_s < int(0.30 * fs_hz):
            continue
        buf[dst_s:dst_e] = sig[src_s:src_e]
        if raw_fin is not None:
            seg_fin = raw_fin[src_s:src_e]
            buf[dst_s:dst_e][~seg_fin] = np.nan
        beats.append(buf)

    if len(beats) < 2:
        return None
    stack = np.vstack(beats)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(stack, axis=0)
    fin_m = np.isfinite(med)
    if int(fin_m[max(0, pre - int(0.10 * fs_hz)) : min(win_len, pre + int(0.12 * fs_hz))].sum()) < int(0.16 * fs_hz):
        return None
    idx = np.arange(win_len)
    med = np.interp(idx, idx[fin_m], med[fin_m])

    # Isoelectric baseline from immediate pre-QRS PR/TP flat segment
    base_seg = med[max(0, pre - int(0.08 * fs_hz)) : max(1, pre - int(0.03 * fs_hz))]
    if base_seg.size >= 5:
        med = med - float(np.median(base_seg))
    return med, pre


def _delineate_median_beat(
    med: np.ndarray,
    r_idx: int,
    fs_hz: int = 500,
) -> tuple[float | None, float | None, float | None]:
    """Measure (pr_ms, qrs_ms, qt_ms) on a median beat using slope thresholds & tangent T-end."""
    from scipy.ndimage import gaussian_filter1d

    med_s = gaussian_filter1d(med.astype(float), sigma=max(1.0, fs_hz / 250.0))
    grad = np.gradient(med_s)
    dv = np.abs(grad)
    ms_per_sample = 1000.0 / float(fs_hz)

    q_lo = max(0, r_idx - int(0.08 * fs_hz))
    q_hi = min(med_s.size - 1, r_idx + int(0.09 * fs_hz))
    qrs_pp = float(np.max(med_s[q_lo:q_hi + 1]) - np.min(med_s[q_lo:q_hi + 1]))
    if qrs_pp < 0.12:
        return None, None, None

    base_lo = max(0, r_idx - int(0.24 * fs_hz))
    base_hi = max(base_lo + 5, r_idx - int(0.10 * fs_hz))
    quiet_dv = float(np.median(dv[base_lo:base_hi]))
    core_lo = max(0, r_idx - int(0.045 * fs_hz))
    core_hi = min(med_s.size - 1, r_idx + int(0.045 * fs_hz))
    max_dv = float(np.max(dv[core_lo:core_hi + 1]))
    thr_qrs = max(0.14 * max_dv, quiet_dv * 4.0, 0.004)
    amp_tol = max(0.07 * qrs_pp, 0.03)
    quiet_run = max(3, int(round(0.008 * fs_hz)))

    qrs_on = max(0, r_idx - int(0.04 * fs_hz))
    for i in range(r_idx - 1, q_lo - 1, -1):
        s_w = max(0, i - quiet_run + 1)
        if np.all(dv[s_w : i + 1] < thr_qrs) and abs(med_s[i]) <= amp_tol:
            qrs_on = i
            break

    qrs_off = min(med_s.size - 1, r_idx + int(0.04 * fs_hz))
    start_r = r_idx + int(0.015 * fs_hz)
    for i in range(start_r, q_hi + 1):
        e_w = min(med_s.size, i + quiet_run)
        if np.all(dv[i:e_w] < thr_qrs):
            qrs_off = i
            break

    qrs_ms = (qrs_off - qrs_on) * ms_per_sample
    qrs_out = round(qrs_ms, 1) if 45.0 <= qrs_ms <= 220.0 else None

    # P-wave onset before qrs_on
    pr_out: float | None = None
    p_s = max(0, qrs_on - int(0.23 * fs_hz))
    p_e = max(p_s + 5, qrs_on - int(0.015 * fs_hz))
    if p_e - p_s >= int(0.06 * fs_hz):
        p_seg = med_s[p_s:p_e]
        p_base = float(np.median(p_seg[: max(4, int(0.03 * fs_hz))]))
        p_rel = p_seg - p_base
        p_pk_rel = int(np.argmax(np.abs(p_rel)))
        p_amp = float(np.abs(p_rel[p_pk_rel]))
        if p_amp >= max(0.025, 0.03 * qrs_pp):
            p_on = p_s + p_pk_rel
            for j in range(p_pk_rel, -1, -1):
                if abs(p_rel[j]) <= max(0.22 * p_amp, 0.012):
                    p_on = p_s + j
                    break
            pr_val = (qrs_on - p_on) * ms_per_sample
            if 75.0 <= pr_val <= 360.0:
                pr_out = round(pr_val, 1)

    # T-wave offset via Lepeschkin tangent method
    qt_out: float | None = None
    t_s = min(med_s.size - 5, qrs_off + int(0.045 * fs_hz))
    t_e = min(med_s.size - 2, qrs_off + int(0.38 * fs_hz))
    if t_e - t_s >= int(0.08 * fs_hz):
        t_seg = med_s[t_s:t_e]
        tp_ref = float(np.median(med_s[max(t_e - int(0.04 * fs_hz), t_s) : t_e]))
        t_rel = t_seg - tp_ref
        t_pk_rel = int(np.argmax(np.abs(t_rel)))
        t_pk_idx = t_s + t_pk_rel
        t_amp = float(t_rel[t_pk_rel])
        if abs(t_amp) >= max(0.04, 0.04 * qrs_pp):
            dn_s = t_pk_idx + 1
            dn_e = min(med_s.size - 2, t_pk_idx + int(0.16 * fs_hz))
            if dn_e > dn_s + 2:
                dn_grad = grad[dn_s:dn_e]
                # Steepest return slope back toward baseline
                if t_amp > 0:
                    st_rel = int(np.argmin(dn_grad))
                else:
                    st_rel = int(np.argmax(dn_grad))
                st_idx = dn_s + st_rel
                slope = float(grad[st_idx])
                if abs(slope) > 1e-4:
                    t_off = int(round(st_idx - (med_s[st_idx] - tp_ref) / slope))
                    t_off = max(t_pk_idx + int(0.02 * fs_hz), min(med_s.size - 1, min(qrs_off + int(0.42 * fs_hz), t_off)))
                    qt_val = (t_off - qrs_on) * ms_per_sample
                    if 230.0 <= qt_val <= 620.0:
                        qt_out = round(qt_val, 1)

    return pr_out, qrs_out, qt_out


def _delineate_intervals_from_lead(
    sig: np.ndarray,
    r_peaks: np.ndarray,
    fs_hz: int = 500,
    raw_sig: np.ndarray | None = None,
) -> tuple[float | None, float | None, float | None]:
    """Return median (pr_ms, qrs_ms, qt_ms) preferring median-beat delineation with NeuroKit2 DWT fallback."""
    mb = _build_median_beat(sig, r_peaks, fs_hz=fs_hz, raw_sig=raw_sig)
    m_pr, m_qrs, m_qt = _delineate_median_beat(mb[0], mb[1], fs_hz=fs_hz) if mb is not None else (None, None, None)
    if m_pr is not None and m_qrs is not None and m_qt is not None:
        return m_pr, m_qrs, m_qt

    if r_peaks.size < 2 or sig.size < int(fs_hz * 1.5):
        return m_pr, m_qrs, m_qt
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, waves = nk.ecg_delineate(sig, r_peaks, sampling_rate=fs_hz, method="dwt")
    except Exception:
        return None, None, None

    def _valid_arr(key: str) -> np.ndarray:
        arr = np.asarray(waves.get(key, []), dtype=float)
        return arr

    p_on = _valid_arr("ECG_P_Onsets")
    r_on = _valid_arr("ECG_R_Onsets")
    r_off = _valid_arr("ECG_R_Offsets")
    t_off = _valid_arr("ECG_T_Offsets")

    n = min(len(p_on), len(r_on), len(r_off), len(t_off), len(r_peaks))
    if n == 0:
        return None, None, None

    prs, qrss, qts = [], [], []
    ms_per_sample = 1000.0 / fs_hz
    for i in range(n):
        if not (np.isnan(p_on[i]) or np.isnan(r_on[i])):
            pr = (r_on[i] - p_on[i]) * ms_per_sample
            if 70.0 <= pr <= 380.0:
                prs.append(pr)
        if not (np.isnan(r_on[i]) or np.isnan(r_off[i])):
            qrs = (r_off[i] - r_on[i]) * ms_per_sample
            if 45.0 <= qrs <= 240.0:
                qrss.append(qrs)
        if not (np.isnan(r_on[i]) or np.isnan(t_off[i])):
            qt = (t_off[i] - r_on[i]) * ms_per_sample
            if 220.0 <= qt <= 680.0:
                qts.append(qt)

    return (
        m_pr if m_pr is not None else (round(float(np.median(prs)), 1) if prs else None),
        m_qrs if m_qrs is not None else (round(float(np.median(qrss)), 1) if qrss else None),
        m_qt if m_qt is not None else (round(float(np.median(qts)), 1) if qts else None),
    )


def _net_qrs_mv(sig: np.ndarray, r_peaks: np.ndarray, fs_hz: int = 500) -> float | None:
    """Compute median net QRS deflection (positive R minus negative Q/S) in mV."""
    if r_peaks.size == 0:
        return None
    half_w = int(0.06 * fs_hz)
    nets: list[float] = []
    for rp in r_peaks:
        s = max(0, rp - half_w)
        e = min(len(sig), rp + half_w)
        if e - s < 10:
            continue
        seg = sig[s:e]
        # Baseline from immediate pre-QRS segment
        pre_s = max(0, s - int(0.04 * fs_hz))
        base = float(np.median(sig[pre_s:s])) if s - pre_s >= 5 else 0.0
        rel = seg - base
        pos = float(np.max(rel))
        neg = float(np.min(rel))
        nets.append(pos + neg)  # pos >= 0, neg <= 0
    return float(np.median(nets)) if nets else None


def _estimate_st_deviation_mm(sig: np.ndarray, r_peaks: np.ndarray, fs_hz: int = 500) -> float | None:
    """Estimate ST segment deviation in mm (10 mm = 1 mV) at ~80 ms after R-peak."""
    if r_peaks.size == 0:
        return None
    st_devs: list[float] = []
    for rp in r_peaks:
        iso_s = rp - int(0.09 * fs_hz)
        iso_e = rp - int(0.05 * fs_hz)
        st_s = rp + int(0.065 * fs_hz)
        st_e = rp + int(0.105 * fs_hz)
        if iso_s < 0 or st_e >= len(sig):
            continue
        iso_v = float(np.median(sig[iso_s:iso_e]))
        st_v = float(np.median(sig[st_s:st_e]))
        st_devs.append((st_v - iso_v) * 10.0)
    return round(float(np.median(st_devs)), 2) if st_devs else None


def calculate_resting_ecg_metrics(
    digitized: DigitizedSignals,
    calibration: CalibrationInfo,
    fs_hz: int = 500,
) -> CalculatedECGMetrics:
    """Clean all digitized leads and compute clinical intervals, axis, LVH, and rhythm flags."""
    cleaned: dict[str, np.ndarray] = {}
    peaks_by_lead: dict[str, np.ndarray] = {}

    for lead_name, raw_sig in digitized.signals_mv.items():
        csig = clean_diagnostic_ecg(raw_sig, fs_hz=fs_hz)
        cleaned[lead_name] = csig
        peaks = _detect_r_peaks_safe(csig, fs_hz=fs_hz)
        if peaks.size > 0 and raw_sig.size > 0:
            raw_arr = np.asarray(raw_sig)
            finite_mask = np.isfinite(raw_arr)
            if not np.all(finite_mask):
                peaks = np.asarray([int(p) for p in peaks if 0 <= p < finite_mask.size and finite_mask[p]], dtype=int)
        peaks_by_lead[lead_name] = peaks

    for q in digitized.lead_qualities:
        if q.lead_name in peaks_by_lead:
            q.r_peaks_count = int(peaks_by_lead[q.lead_name].size)

    # Cross-row column R-peak alignment check (for synchronous grid columns sharing x bounds)
    px_x = max(float(calibration.px_per_mm_x or 10.0), 1e-3)
    speed = max(float(calibration.paper_speed_mm_s or 25.0), 1e-3)
    col_groups: dict[tuple[int, int], list[tuple[float, np.ndarray]]] = {}
    for q in digitized.lead_qualities:
        if q.is_rhythm_strip or q.is_median_beat or "_RHYTHM" in q.lead_name or "unknown rhythm channel" in q.lead_name.lower() or q.lead_name.endswith("_MEDIAN") or q.region_bbox is None:
            continue
        pks = peaks_by_lead.get(q.lead_name, np.array([]))
        if pks.size == 0:
            continue
        sx_abs = float(q.start_x_abs if q.start_x_abs is not None else q.region_bbox[0])
        pk_xs_mm = sx_abs / px_x + (pks.astype(float) / float(fs_hz)) * speed
        col_bucket = int(round(q.region_bbox[0] / 35.0))
        col_groups.setdefault((q.block_index, col_bucket), []).append((sx_abs, pk_xs_mm))

    align_offsets_ms: list[float] = []
    for entries in col_groups.values():
        if len(entries) < 2:
            continue
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                p1, p2 = entries[i][1], entries[j][1]
                for x1_mm in p1:
                    dt_ms = float(np.min(np.abs(p2 - x1_mm))) / speed * 1000.0
                    if dt_ms <= 250.0:
                        align_offsets_ms.append(dt_ms)
    r_peak_alignment_ms = round(float(np.median(align_offsets_ms)), 1) if align_offsets_ms else None

    # 1. Heart Rate & RR from longest strip first (*_RHYTHM* / unknown rhythm channel), else median across continuous leads
    rr_list_ms: list[float] = []
    rhythm_keys = [
        k for k in cleaned if "_RHYTHM" in k or "unknown rhythm channel" in k.lower()
    ]
    hr_sources = rhythm_keys if rhythm_keys else [k for k in cleaned if not k.endswith("_MEDIAN")]

    for k in hr_sources:
        p = peaks_by_lead.get(k, np.array([]))
        if p.size >= 2:
            diffs = np.diff(p) * (1000.0 / fs_hz)
            valid_diffs = diffs[(diffs >= 260.0) & (diffs <= 2200.0)]
            rr_list_ms.extend(valid_diffs.tolist())

    # If rhythm strip produced too few beats or extreme noise irregularity, cross-verify with high-SNR continuous leads
    rhy_cv_tmp = (
        float(np.std(rr_list_ms) / max(float(np.mean(rr_list_ms)), 1e-6))
        if len(rr_list_ms) >= 2
        else 1.0
    )
    if (len(rr_list_ms) < 3 or rhy_cv_tmp > 0.28) and rhythm_keys:
        cont_rrs: list[float] = []
        for k, p in peaks_by_lead.items():
            if k.endswith("_MEDIAN") or "_RHYTHM" in k or "unknown rhythm channel" in k.lower():
                continue
            if p.size >= 2:
                diffs = np.diff(p) * (1000.0 / fs_hz)
                valid_diffs = diffs[(diffs >= 260.0) & (diffs <= 2200.0)]
                cont_rrs.extend(valid_diffs.tolist())
        if len(cont_rrs) >= 3:
            rr_list_ms.extend(cont_rrs)

    hr_bpm = None
    rr_med_ms = None
    rr_cv = None
    if rr_list_ms:
        rr_arr = np.asarray(rr_list_ms, dtype=float)
        rr_med_ms = round(float(np.median(rr_arr)), 1)
        hr_bpm = round(60000.0 / rr_med_ms, 1)
        rr_cv = round(float(np.std(rr_arr) / max(np.mean(rr_arr), 1e-6)), 3)

    # Build canonical view across block suffixes (preferring Block 1 or non-suffixed key)
    canon_cleaned: dict[str, str] = {}
    for k in cleaned:
        base = k.split("_block")[0]
        if base not in canon_cleaned or k == base or k.endswith("_block1"):
            canon_cleaned[base] = k

    # 2. PR, QRS, QT across priority leads (preferring status=='ok' leads over failed/occluded leads)
    ok_lead_names = {
        q.lead_name
        for q in digitized.lead_qualities
        if getattr(q, "status", "ok") == "ok" and not getattr(q, "is_median_beat", False)
    }
    pr_vals, qrs_vals, qt_vals = [], [], []
    all_prio = rhythm_keys + [
        canon_cleaned[b]
        for b in ("II", "V5", "V2", "I", "V1", "V6", "aVF")
        if b in canon_cleaned
    ]
    ok_prio = [k for k in all_prio if k in ok_lead_names]
    priority_leads = ok_prio if ok_prio else all_prio
    seen_k: set[str] = set()
    for k in priority_leads:
        if k in seen_k or k not in cleaned:
            continue
        seen_k.add(k)
        raw_k = digitized.signals_mv.get(k)
        pr, qrs, qt = _delineate_intervals_from_lead(cleaned[k], peaks_by_lead[k], fs_hz=fs_hz, raw_sig=raw_k)
        if pr is not None:
            pr_vals.append(pr)
        if qrs is not None:
            qrs_vals.append(qrs)
        if qt is not None:
            qt_vals.append(qt)

    pr_ms = round(float(np.median(pr_vals)), 1) if pr_vals else None
    qrs_ms = round(float(np.median(qrs_vals)), 1) if qrs_vals else None
    qt_ms = round(float(np.median(qt_vals)), 1) if qt_vals else None

    qtc_baz, qtc_frid = None, None
    if qt_ms is not None and rr_med_ms is not None and rr_med_ms > 0:
        rr_s = rr_med_ms / 1000.0
        qtc_baz = round(qt_ms / math.sqrt(rr_s), 1)
        qtc_frid = round(qt_ms / (rr_s ** (1.0 / 3.0)), 1)

    # 3. QRS Electrical Axis from Lead I and Lead aVF
    qrs_axis = None
    if "I" in canon_cleaned and "aVF" in canon_cleaned:
        k_i, k_avf = canon_cleaned["I"], canon_cleaned["aVF"]
        net_i = _net_qrs_mv(cleaned[k_i], peaks_by_lead[k_i], fs_hz=fs_hz)
        net_avf = _net_qrs_mv(cleaned[k_avf], peaks_by_lead[k_avf], fs_hz=fs_hz)
        if net_i is not None and net_avf is not None and (abs(net_i) > 0.02 or abs(net_avf) > 0.02):
            ang = math.degrees(math.atan2((2.0 / math.sqrt(3.0)) * net_avf, net_i))
            qrs_axis = round(ang, 1)

    # 4. Sokolow-Lyon LVH index (|S_V1| + max(R_V5, R_V6))
    sokolow = None
    if "V1" in canon_cleaned and ("V5" in canon_cleaned or "V6" in canon_cleaned):
        k_v1 = canon_cleaned["V1"]
        s_v1 = 0.0
        if peaks_by_lead[k_v1].size > 0:
            s_v1 = abs(float(np.min(cleaned[k_v1])))
        r_lat = max(
            float(np.max(cleaned[canon_cleaned["V5"]])) if "V5" in canon_cleaned and peaks_by_lead[canon_cleaned["V5"]].size > 0 else 0.0,
            float(np.max(cleaned[canon_cleaned["V6"]])) if "V6" in canon_cleaned and peaks_by_lead[canon_cleaned["V6"]].size > 0 else 0.0,
        )
        if s_v1 > 0.05 and r_lat > 0.05:
            sokolow = round(s_v1 + r_lat, 2)

    # 5. Per-lead ST deviation
    st_by_lead: dict[str, float] = {}
    for lead_name, csig in cleaned.items():
        if "_RHYTHM" in lead_name or "unknown rhythm channel" in lead_name.lower() or lead_name.endswith("_MEDIAN"):
            continue
        st_mm = _estimate_st_deviation_mm(csig, peaks_by_lead[lead_name], fs_hz=fs_hz)
        if st_mm is not None:
            st_by_lead[lead_name] = st_mm

    # 6. Clinical Rule Engine Summary Findings
    findings: list[str] = []
    rhythm_cls = "UNDETERMINED"
    if hr_bpm is not None:
        if rr_cv is not None and rr_cv > 0.16:
            rhythm_cls = "IRREGULAR_RHYTHM_SUSPECT_AF_OR_ECTOPY"
            findings.append(f"Irregular RR intervals (CV={rr_cv}); evaluate for AFib/ectopy")
        elif hr_bpm < 60.0:
            rhythm_cls = "SINUS_BRADYCARDIA_RANGE"
            findings.append(f"Bradycardia (HR={hr_bpm} bpm)")
        elif hr_bpm > 100.0:
            rhythm_cls = "SINUS_TACHYCARDIA_RANGE"
            findings.append(f"Tachycardia (HR={hr_bpm} bpm)")
        else:
            rhythm_cls = "NORMAL_RATE_REGULAR"

    if pr_ms is not None:
        if pr_ms < 120.0:
            findings.append(f"Short PR interval ({pr_ms} ms)")
        elif pr_ms > 200.0:
            findings.append(f"Prolonged PR / 1st-degree AV block ({pr_ms} ms)")

    if qrs_ms is not None and qrs_ms >= 120.0:
        findings.append(f"Wide QRS ({qrs_ms} ms) — evaluate RBBB/LBBB/IVCD")

    if qtc_baz is not None and qtc_baz >= 470.0:
        findings.append(f"Prolonged QTc Bazett ({qtc_baz} ms; Fridericia {qtc_frid} ms)")

    if qrs_axis is not None:
        if qrs_axis < -30.0:
            findings.append(f"Left Axis Deviation ({qrs_axis}°)")
        elif qrs_axis > 90.0:
            findings.append(f"Right Axis Deviation ({qrs_axis}°)")

    if sokolow is not None and sokolow >= 3.5:
        findings.append(f"Sokolow-Lyon LVH voltage met ({sokolow} mV >= 3.5 mV)")

    if calibration.st_filter_warning:
        findings.append(calibration.st_filter_warning)

    elev_leads = [k for k, v in st_by_lead.items() if v >= 1.0 and k != "aVR"]
    depr_leads = [k for k, v in st_by_lead.items() if v <= -1.0 and k != "aVR"]
    if len(elev_leads) >= 2:
        findings.append(f"ST elevation >= 1.0 mm in leads {', '.join(elev_leads)}")
    if len(depr_leads) >= 2:
        findings.append(f"ST depression <= -1.0 mm in leads {', '.join(depr_leads)}")

    if not findings and hr_bpm is not None:
        findings.append("No major interval or axis abnormalities detected by automated rules")

    return CalculatedECGMetrics(
        heart_rate_bpm=hr_bpm,
        rr_median_ms=rr_med_ms,
        rr_cv=rr_cv,
        pr_ms=pr_ms,
        qrs_ms=qrs_ms,
        qt_ms=qt_ms,
        qtc_bazett_ms=qtc_baz,
        qtc_fridericia_ms=qtc_frid,
        qrs_axis_deg=qrs_axis,
        sokolow_lyon_mv=sokolow,
        st_deviation_mm_by_lead=st_by_lead,
        rhythm_classification=rhythm_cls,
        findings=findings,
        einthoven_ii_vs_i_plus_iii_corr=digitized.einthoven_corr,
        einthoven_rmse_mv=digitized.einthoven_rmse_mv,
        einthoven_applicable=digitized.einthoven_applicable,
        time_groups=digitized.time_groups,
        r_peak_alignment_ms=r_peak_alignment_ms,
        digitization_quality_score=digitized.overall_quality_score,
        lead_qualities=digitized.lead_qualities,
    )
