import { useState } from 'react';
import { Check, ClipboardCheck, FileCode2, RefreshCw } from 'lucide-react';
import { fetchAuditLog, submitHumanReview } from '../api';
import type { AuditEvent, DocumentPipelineResult } from '../types';

interface HitlReviewSectionProps {
  result: DocumentPipelineResult;
  onAuditRecorded: (event: AuditEvent) => void;
}

export function HitlReviewSection({ result, onAuditRecorded }: HitlReviewSectionProps) {
  const defaultVerdict =
    result.resting_ecgs[0]?.final_calculated_verdict ?? 'ADVISORY_REVIEW_COMPLETE';

  const [reviewerId, setReviewerId] = useState('DR-REVIEWER-01');
  const [decision, setDecision] = useState<'CONFIRM' | 'OVERRIDE'>('CONFIRM');
  const [finalVerdict, setFinalVerdict] = useState(defaultVerdict);
  const [overrideReason, setOverrideReason] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [submitMessage, setSubmitMessage] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const [auditHistory, setAuditHistory] = useState<AuditEvent[]>([result.audit_event]);
  const [showFhir, setShowFhir] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setSubmitMessage(null);
    setSubmitError(null);
    try {
      const event = await submitHumanReview({
        case_id: result.case_id,
        consent_id: result.audit_event.consent_id,
        reviewer_id: reviewerId.trim(),
        decision,
        final_verdict: finalVerdict.trim(),
        override_reason: decision === 'OVERRIDE' ? overrideReason.trim() || undefined : undefined,
      });
      onAuditRecorded(event);
      setAuditHistory((prev) => [event, ...prev]);
      setSubmitMessage(`Audit event ${event.event_id} recorded (${event.review_status}).`);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Failed to record review.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleRefreshAudit = async () => {
    try {
      const logs = await fetchAuditLog();
      setAuditHistory(logs);
    } catch {
      // ignore transient fetch errors
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      <div className="split-2">
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">
              <ClipboardCheck size={18} />
              Human-in-the-Loop Sign-Off (ISO/IEC 42001)
            </h2>
          </div>

          <form onSubmit={handleSubmit} className="form-stack">
            <div className="field">
              <label htmlFor="reviewer-id">Clinician / Underwriter ID</label>
              <input
                id="reviewer-id"
                className="input"
                value={reviewerId}
                onChange={(e) => setReviewerId(e.target.value)}
                required
              />
            </div>

            <div className="field">
              <label htmlFor="decision">Review Decision</label>
              <select
                id="decision"
                className="select"
                value={decision}
                onChange={(e) => setDecision(e.target.value as 'CONFIRM' | 'OVERRIDE')}
              >
                <option value="CONFIRM">CONFIRM — Agree with Calculated Advisory Verdict</option>
                <option value="OVERRIDE">OVERRIDE — Replace Verdict with Clinical Reason</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="final-verdict">Final Sign-Off Verdict</label>
              <input
                id="final-verdict"
                className="input"
                value={finalVerdict}
                onChange={(e) => setFinalVerdict(e.target.value)}
                required
              />
            </div>

            {decision === 'OVERRIDE' && (
              <div className="field">
                <label htmlFor="override-reason">Override Justification (Required for Audit)</label>
                <textarea
                  id="override-reason"
                  className="textarea"
                  rows={3}
                  value={overrideReason}
                  onChange={(e) => setOverrideReason(e.target.value)}
                  placeholder="Document clinical or underwriting rationale..."
                  required
                />
              </div>
            )}

            {submitError && <div className="alert alert-danger">{submitError}</div>}
            {submitMessage && (
              <div className="alert alert-info">
                <Check size={16} />
                <span>{submitMessage}</span>
              </div>
            )}

            <button
              type="submit"
              className={`btn ${decision === 'OVERRIDE' ? 'btn-danger' : 'btn-success'}`}
              disabled={submitting}
            >
              {submitting ? 'Recording Audit Event...' : `Submit ${decision}`}
            </button>
          </form>
        </section>

        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Immutable Audit Trail</h2>
            <button
              type="button"
              className="btn btn-outline"
              style={{ padding: '0.3rem 0.65rem', fontSize: '0.78rem' }}
              onClick={handleRefreshAudit}
            >
              <RefreshCw size={13} />
              Refresh
            </button>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time (UTC)</th>
                  <th>Status</th>
                  <th>Reviewer</th>
                  <th>Verdict / Notes</th>
                </tr>
              </thead>
              <tbody>
                {auditHistory.map((ev) => (
                  <tr key={ev.event_id}>
                    <td style={{ fontSize: '0.76rem' }}>
                      {new Date(ev.timestamp_utc).toLocaleString()}
                    </td>
                    <td>
                      <span
                        className={`pill ${
                          ev.review_status === 'HUMAN_CONFIRMED'
                            ? 'pill-ok'
                            : ev.review_status === 'HUMAN_OVERRIDDEN'
                              ? 'pill-danger'
                              : 'pill-warn'
                        }`}
                      >
                        {ev.review_status}
                      </span>
                    </td>
                    <td>{ev.human_reviewer_id ?? 'System'}</td>
                    <td style={{ fontSize: '0.78rem' }}>
                      {ev.human_final_verdict ?? ev.flagged_reasons.join('; ') ?? '—'}
                      {ev.override_reason && (
                        <div style={{ color: '#b91c1c' }}>Reason: {ev.override_reason}</div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">
            <FileCode2 size={18} />
            ABDM-Compatible HL7 FHIR R4 Bundle
          </h2>
          <button
            type="button"
            className="btn btn-outline"
            style={{ padding: '0.35rem 0.75rem', fontSize: '0.8rem' }}
            onClick={() => setShowFhir((s) => !s)}
          >
            {showFhir ? 'Hide JSON' : 'Inspect FHIR R4 JSON'}
          </button>
        </div>
        {showFhir ? (
          <pre className="json-pre">{JSON.stringify(result.fhir_r4_bundle, null, 2)}</pre>
        ) : (
          <p style={{ margin: 0, fontSize: '0.84rem', color: '#475569' }}>
            Bundle generated for case <code>{result.case_id}</code> with{' '}
            {Array.isArray((result.fhir_r4_bundle as { entry?: unknown[] }).entry)
              ? (result.fhir_r4_bundle as { entry: unknown[] }).entry.length
              : 0}{' '}
            FHIR resources (Observations + DiagnosticReport).
          </p>
        )}
      </section>
    </div>
  );
}
