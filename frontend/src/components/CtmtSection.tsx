import { HeartPulse } from 'lucide-react';
import type { CTMTAnalysisPreview } from '../types';

interface CtmtSectionProps {
  ctmt: CTMTAnalysisPreview | null;
}

export function CtmtSection({ ctmt }: CtmtSectionProps) {
  if (!ctmt) {
    return (
      <section className="card">
        <div className="alert alert-info">
          No CTMT (Computerized Treadmill Test) summary or stages were detected in this PDF.
        </div>
      </section>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {ctmt.summary && (
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">
              <HeartPulse size={18} />
              CTMT Summary (Page {ctmt.summary.page_number})
            </h2>
            {ctmt.summary.protocol && (
              <span className="pill pill-info">{ctmt.summary.protocol}</span>
            )}
          </div>

          <div className="kpi-grid" style={{ marginBottom: '0.85rem' }}>
            <div className="kpi-box">
              <div className="kpi-label">Total Exercise Time</div>
              <div className="kpi-value">{ctmt.summary.total_exercise_time ?? '—'}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Max HR / Target %</div>
              <div className="kpi-value">
                {ctmt.summary.max_hr_bpm ?? '—'} bpm
              </div>
              <div className="kpi-sub">
                Target: {ctmt.summary.target_hr_bpm ?? '—'} bpm ({ctmt.summary.target_hr_pct ?? '—'}%)
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Max BP</div>
              <div className="kpi-value">{ctmt.summary.max_bp ?? '—'}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Max METs</div>
              <div className="kpi-value">{ctmt.summary.max_mets ?? '—'}</div>
            </div>
          </div>

          {ctmt.summary.printed_impression && (
            <div className="alert alert-info">
              <div>
                <strong>Printed Impression:</strong> {ctmt.summary.printed_impression}
              </div>
            </div>
          )}
        </section>
      )}

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">
            Chronological CTMT Stages ({ctmt.stages_chronological.length})
          </h2>
        </div>
        {ctmt.stages_chronological.length === 0 ? (
          <div className="alert alert-info">No individual CTMT stage pages extracted.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Order</th>
                  <th>Page</th>
                  <th>Stage</th>
                  <th>Elapsed</th>
                  <th>Speed / Grade</th>
                  <th>METs</th>
                  <th>HR (% Target)</th>
                  <th>BP (mmHg)</th>
                  <th>Post-J / Slope</th>
                </tr>
              </thead>
              <tbody>
                {ctmt.stages_chronological.map((s) => (
                  <tr key={`${s.page_number}-${s.stage_order_index}`}>
                    <td>{s.stage_order_index}</td>
                    <td>P{s.page_number}</td>
                    <td>
                      <strong>{s.stage_label}</strong>
                      <div style={{ fontSize: '0.74rem', color: '#475569' }}>
                        {s.stage_category}
                      </div>
                    </td>
                    <td>{s.elapsed_time ?? s.stage_time ?? '—'}</td>
                    <td>
                      {s.speed_kmh_or_mph ?? '—'}
                      {s.grade_pct !== null ? ` @ ${s.grade_pct}%` : ''}
                    </td>
                    <td>{s.mets ?? '—'}</td>
                    <td>
                      {s.hr_bpm ?? '—'}
                      {s.target_hr_pct !== null ? ` (${s.target_hr_pct}%)` : ''}
                    </td>
                    <td>
                      {s.bp_systolic_mmhg !== null && s.bp_diastolic_mmhg !== null
                        ? `${s.bp_systolic_mmhg}/${s.bp_diastolic_mmhg}`
                        : '—'}
                    </td>
                    <td>
                      J+{s.post_j_offset_ms}ms ({s.st_slope_unit})
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
