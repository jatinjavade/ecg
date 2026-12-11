import { useEffect, useState } from 'react';
import {
  Activity,
  AlertCircle,
  ClipboardCheck,
  HeartPulse,
  Layers,
  Shield,
} from 'lucide-react';
import { analyzeCardiacPdf, fetchHealth } from './api';
import { CtmtSection } from './components/CtmtSection';
import { HitlReviewSection } from './components/HitlReviewSection';
import { RestingEcgSection } from './components/RestingEcgSection';
import { TriageSection } from './components/TriageSection';
import { UploadConsentPanel } from './components/UploadConsentPanel';
import type { AuditEvent, DocumentPipelineResult, HealthResponse } from './types';

type ActiveTab = 'ecg' | 'triage' | 'ctmt' | 'review';

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DocumentPipelineResult | null>(null);
  const [activeTab, setActiveTab] = useState<ActiveTab>('ecg');

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setHealth(h);
        setHealthError(null);
      })
      .catch(() => {
        setHealthError('Backend API offline (start uvicorn on port 8000)');
      });
  }, []);

  const handleAnalyze = async (file: File, consentId: string, otpVerified: boolean) => {
    setLoading(true);
    setError(null);
    try {
      const res = await analyzeCardiacPdf(file, consentId, otpVerified);
      setResult(res);
      if (res.resting_ecgs.length > 0) {
        setActiveTab('ecg');
      } else if (res.ctmt_preview) {
        setActiveTab('ctmt');
      } else {
        setActiveTab('triage');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'PDF analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleAuditRecorded = (event: AuditEvent) => {
    setResult((prev) => (prev ? { ...prev, audit_event: event } : prev));
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Activity size={20} />
          </div>
          <div>
            <h1>Cardiac PDF Verifier</h1>
            <p>Advisory Resting 12-Lead ECG &amp; CTMT Signal Reconciliation</p>
          </div>
        </div>

        <div className="topbar-meta">
          {health ? (
            <>
              <span className="pill pill-dark">
                <Shield size={13} />
                Residency: {health.data_residency}
              </span>
              <span className="pill pill-ok">API Online · v{health.pipeline_version}</span>
            </>
          ) : (
            <span className="pill pill-danger">{healthError ?? 'Connecting...'}</span>
          )}
        </div>
      </header>

      <main className="main-container">
        <UploadConsentPanel loading={loading} onAnalyze={handleAnalyze} />

        {error && (
          <div className="alert alert-danger">
            <AlertCircle size={18} />
            <div>
              <strong>Processing Error:</strong> {error}
            </div>
          </div>
        )}

        {result && (
          <>
            <div className="card" style={{ padding: '0.85rem 1.15rem' }}>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: '0.75rem',
                  marginBottom: '0.65rem',
                }}
              >
                <div style={{ fontSize: '0.86rem' }}>
                  <strong>Case ID:</strong> <code>{result.case_id}</code> &middot;{' '}
                  <strong>Status:</strong>{' '}
                  <span className="pill pill-info">{result.audit_event.review_status}</span>
                </div>
                <div style={{ fontSize: '0.78rem', color: '#475569' }}>
                  {result.algorithm_manifest.regulatory_positioning ?? 'Advisory Decision Support'}
                </div>
              </div>

              <div className="tabs">
                <button
                  type="button"
                  className={`tab-btn ${activeTab === 'ecg' ? 'active' : ''}`}
                  onClick={() => setActiveTab('ecg')}
                >
                  <Activity size={15} />
                  Resting ECG ({result.resting_ecgs.length})
                </button>
                <button
                  type="button"
                  className={`tab-btn ${activeTab === 'triage' ? 'active' : ''}`}
                  onClick={() => setActiveTab('triage')}
                >
                  <Layers size={15} />
                  Page Triage ({result.triage_results.length})
                </button>
                <button
                  type="button"
                  className={`tab-btn ${activeTab === 'ctmt' ? 'active' : ''}`}
                  onClick={() => setActiveTab('ctmt')}
                >
                  <HeartPulse size={15} />
                  CTMT Stages ({result.ctmt_preview?.stages_chronological.length ?? 0})
                </button>
                <button
                  type="button"
                  className={`tab-btn ${activeTab === 'review' ? 'active' : ''}`}
                  onClick={() => setActiveTab('review')}
                >
                  <ClipboardCheck size={15} />
                  HITL Review &amp; FHIR R4
                </button>
              </div>
            </div>

            {activeTab === 'ecg' && <RestingEcgSection restingEcgs={result.resting_ecgs} />}
            {activeTab === 'triage' && (
              <TriageSection
                totalPdfPages={result.total_pdf_pages}
                triageResults={result.triage_results}
              />
            )}
            {activeTab === 'ctmt' && <CtmtSection ctmt={result.ctmt_preview} />}
            {activeTab === 'review' && (
              <HitlReviewSection result={result} onAuditRecorded={handleAuditRecorded} />
            )}
          </>
        )}
      </main>
    </div>
  );
}

export default App;
