import { useState } from 'react';
import { Activity, AlertTriangle, CheckCircle2, Eye, ZoomIn, ZoomOut } from 'lucide-react';
import { resolveOverlayUrl } from '../api';
import type { ComparisonStatus, RestingECGResult } from '../types';

interface RestingEcgSectionProps {
  restingEcgs: RestingECGResult[];
}

function statusPillClass(status: ComparisonStatus): string {
  switch (status) {
    case 'MATCH':
      return 'pill pill-ok';
    case 'MINOR_VARIANCE':
      return 'pill pill-warn';
    case 'DISCREPANCY':
      return 'pill pill-danger';
    default:
      return 'pill pill-neutral';
  }
}

function fmtVal(v: number | string | null | undefined, digits = 1): string {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'number') {
    return Number.isInteger(v) ? String(v) : v.toFixed(digits);
  }
  return v;
}

export function RestingEcgSection({ restingEcgs }: RestingEcgSectionProps) {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [zoomed, setZoomed] = useState(false);

  if (restingEcgs.length === 0) {
    return (
      <section className="card">
        <div className="alert alert-info">
          No Resting 12-Lead ECG panels were detected in this PDF. Check the Triage or CTMT tabs.
        </div>
      </section>
    );
  }

  const active = restingEcgs[Math.min(selectedIdx, restingEcgs.length - 1)];
  const overlayUrl = resolveOverlayUrl(active.overlay_image_path);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {restingEcgs.length > 1 && (
        <div className="card" style={{ padding: '0.75rem 1rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
            <strong style={{ fontSize: '0.85rem', marginRight: '0.35rem' }}>ECG Panels:</strong>
            {restingEcgs.map((ecg, idx) => (
              <button
                key={`${ecg.page_number}-${ecg.panel_index}`}
                type="button"
                className={`tab-btn ${idx === selectedIdx ? 'active' : ''}`}
                onClick={() => setSelectedIdx(idx)}
              >
                Page {ecg.page_number}
                {ecg.panel_index > 0 ? ` · Panel ${ecg.panel_index + 1}` : ''}
              </button>
            ))}
          </div>
        </div>
      )}

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Activity size={18} />
            Calculated Clinical Verdict (Page {active.page_number})
          </h2>
          {active.requires_manual_review || active.needs_review ? (
            <span className="pill pill-warn">
              <AlertTriangle size={14} />
              Manual Review Required
            </span>
          ) : (
            <span className="pill pill-ok">
              <CheckCircle2 size={14} />
              Auto-Cleared Advisory
            </span>
          )}
        </div>

        <div
          className={`alert ${
            active.requires_manual_review ? 'alert-warn' : 'alert-info'
          }`}
          style={{ marginBottom: '1rem' }}
        >
          <div>
            <strong>Verdict:</strong> {active.final_calculated_verdict}
            <div style={{ fontSize: '0.8rem', marginTop: '0.2rem' }}>
              Rhythm: <strong>{active.calculated.rhythm_classification}</strong> | Layout:{' '}
              <code>{active.detected_layout}</code> | Calibration:{' '}
              {active.calibration.paper_speed_mm_s} mm/s, {active.calibration.limb_gain_mm_mv}/
              {active.calibration.chest_gain_mm_mv} mm/mV (source: {active.calibration.gain_source})
            </div>
          </div>
        </div>

        {(active.advisory_flags.length > 0 || active.needs_review_reasons.length > 0) && (
          <div className="alert alert-warn" style={{ marginBottom: '1rem' }}>
            <div>
              <strong>Advisory / Review Flags:</strong>
              <ul style={{ margin: '0.25rem 0 0 1.1rem', padding: 0 }}>
                {[...active.advisory_flags, ...active.needs_review_reasons].map((flag, i) => (
                  <li key={i}>{flag}</li>
                ))}
              </ul>
            </div>
          </div>
        )}

        <div className="kpi-grid">
          <div className="kpi-box">
            <div className="kpi-label">Digitization Quality</div>
            <div className="kpi-value">
              {(active.calculated.digitization_quality_score * 100).toFixed(0)}%
            </div>
            <div className="kpi-sub">
              OCR leads: {active.detected_leads_ocr.length} | Fitted:{' '}
              {active.layout_fitted_leads.length}
            </div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Einthoven II = I + III</div>
            <div className="kpi-value">
              {active.calculated.einthoven_applicable
                ? active.calculated.einthoven_ii_vs_i_plus_iii_corr !== null
                  ? `r = ${active.calculated.einthoven_ii_vs_i_plus_iii_corr.toFixed(3)}`
                  : 'N/A'
                : 'Not Applicable'}
            </div>
            <div className="kpi-sub">
              RMSE:{' '}
              {active.calculated.einthoven_rmse_mv !== null
                ? `${active.calculated.einthoven_rmse_mv.toFixed(3)} mV`
                : '—'}
            </div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Heart Rate / RR</div>
            <div className="kpi-value">
              {fmtVal(active.calculated.heart_rate_bpm)} bpm
            </div>
            <div className="kpi-sub">
              RR median: {fmtVal(active.calculated.rr_median_ms, 0)} ms
            </div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">QTc (Bazett / Frid.)</div>
            <div className="kpi-value">
              {fmtVal(active.calculated.qtc_bazett_ms, 0)} ms
            </div>
            <div className="kpi-sub">
              Fridericia: {fmtVal(active.calculated.qtc_fridericia_ms, 0)} ms
            </div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">QRS Axis / Sokolow</div>
            <div className="kpi-value">{fmtVal(active.calculated.qrs_axis_deg, 0)}&deg;</div>
            <div className="kpi-sub">
              Sokolow-Lyon: {fmtVal(active.calculated.sokolow_lyon_mv, 2)} mV
            </div>
          </div>
        </div>
      </section>

      <div className="split-2">
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Report-vs-Calculated Diff Engine</h2>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Printed Report</th>
                  <th>Calculated</th>
                  <th>Delta</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {active.comparisons.map((c) => (
                  <tr key={c.metric_name}>
                    <td>
                      <strong>{c.metric_name}</strong>
                      {c.unit ? ` (${c.unit})` : ''}
                      {c.note && (
                        <div style={{ fontSize: '0.74rem', color: '#475569' }}>{c.note}</div>
                      )}
                    </td>
                    <td>
                      {fmtVal(c.report_value)}
                      {c.possible_ocr_error && (
                        <div style={{ fontSize: '0.72rem', color: '#b45309' }}>Low OCR conf.</div>
                      )}
                    </td>
                    <td>{fmtVal(c.calculated_value)}</td>
                    <td>{fmtVal(c.delta)}</td>
                    <td>
                      <span className={statusPillClass(c.status)}>{c.status}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <h2 className="card-title">
              <Eye size={18} />
              Digitization Verification Overlay
            </h2>
            {overlayUrl && (
              <button
                type="button"
                className="btn btn-outline"
                style={{ padding: '0.3rem 0.65rem', fontSize: '0.78rem' }}
                onClick={() => setZoomed((z) => !z)}
              >
                {zoomed ? <ZoomOut size={14} /> : <ZoomIn size={14} />}
                {zoomed ? 'Fit' : 'Zoom'}
              </button>
            )}
          </div>
          {overlayUrl ? (
            <div className="overlay-frame">
              <img
                src={overlayUrl}
                alt={`ECG verification overlay page ${active.page_number}`}
                style={zoomed ? { maxWidth: 'none', width: '160%' } : undefined}
              />
            </div>
          ) : (
            <div className="alert alert-info">
              No overlay PNG was generated for this panel.
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
