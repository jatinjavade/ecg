import { useRef, useState } from 'react';
import { FileUp, Loader2, ShieldCheck } from 'lucide-react';

interface UploadConsentPanelProps {
  loading: boolean;
  onAnalyze: (file: File, consentId: string, otpVerified: boolean) => void;
}

export function UploadConsentPanel({ loading, onAnalyze }: UploadConsentPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [consentId, setConsentId] = useState('DPDP-CONSENT-001');
  const [otpVerified, setOtpVerified] = useState(true);
  const [dragActive, setDragActive] = useState(false);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const f = files[0];
    if (f.name.toLowerCase().endsWith('.pdf')) {
      setSelectedFile(f);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile || !consentId.trim()) return;
    onAnalyze(selectedFile, consentId.trim(), otpVerified);
  };

  return (
    <section className="card">
      <div className="card-header">
        <h2 className="card-title">
          <FileUp size={18} />
          1. Cardiac PDF Ingestion &amp; DPDP Consent Gate
        </h2>
        <span className="pill pill-info">
          <ShieldCheck size={14} />
          Local-Only Inference (India VPC)
        </span>
      </div>

      <form onSubmit={handleSubmit} className="upload-grid">
        <div
          className={`dropzone ${dragActive ? 'drag-active' : ''}`}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            handleFiles(e.dataTransfer.files);
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            hidden
            onChange={(e) => handleFiles(e.target.files)}
          />
          <FileUp size={30} color="#0f4c81" />
          {selectedFile ? (
            <>
              <strong>{selectedFile.name}</strong>
              <span style={{ fontSize: '0.8rem', color: '#475569' }}>
                {(selectedFile.size / 1024).toFixed(1)} KB — Click or drop another PDF to replace
              </span>
            </>
          ) : (
            <>
              <strong>Drop a Resting 12-Lead ECG or CTMT PDF here</strong>
              <span style={{ fontSize: '0.8rem', color: '#475569' }}>
                Supports scanned thermal strips, folded 2-in-1 panels, and multi-page CTMT packets
              </span>
            </>
          )}
        </div>

        <div className="form-stack">
          <div className="field">
            <label htmlFor="consent-id">DPDP Consent ID</label>
            <input
              id="consent-id"
              className="input"
              value={consentId}
              onChange={(e) => setConsentId(e.target.value)}
              placeholder="e.g. DPDP-CONSENT-001"
              required
              minLength={3}
            />
          </div>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={otpVerified}
              onChange={(e) => setOtpVerified(e.target.checked)}
              style={{ marginTop: '2px' }}
            />
            <span>
              <strong>OTP-Verified Explicit Consent (DPDP Act 2023)</strong>
              <br />
              Processing is blocked if consent is not verified. Non-cardiac PII pages (MER, KYC,
              PAN) are isolated during triage.
            </span>
          </label>

          <button
            type="submit"
            className="btn btn-primary"
            disabled={loading || !selectedFile || !consentId.trim()}
          >
            {loading ? (
              <>
                <Loader2 size={16} className="spin" />
                Running Triage, Digitization &amp; Diff Engine...
              </>
            ) : (
              'Analyze Cardiac PDF'
            )}
          </button>
        </div>
      </form>
    </section>
  );
}
