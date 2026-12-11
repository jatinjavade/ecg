import type {
  AuditEvent,
  DocumentPipelineResult,
  HealthResponse,
  HumanOverrideRequest,
} from './types';

const API_BASE =
  import.meta.env.VITE_API_BASE ??
  (typeof window !== 'undefined' && window.location.port === '5173' ? '/api' : '');

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status})`);
  }
  return res.json();
}

export async function fetchManifest(): Promise<Record<string, string>> {
  const res = await fetch(`${API_BASE}/manifest`);
  if (!res.ok) {
    throw new Error(`Manifest fetch failed (${res.status})`);
  }
  return res.json();
}

export async function analyzeCardiacPdf(
  file: File,
  consentId: string,
  otpVerified: boolean,
): Promise<DocumentPipelineResult> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('consent_id', consentId);
  formData.append('otp_verified', String(otpVerified));

  const res = await fetch(`${API_BASE}/analyze`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    let detail = `Analysis failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // keep default detail
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function submitHumanReview(
  payload: HumanOverrideRequest,
): Promise<AuditEvent> {
  const res = await fetch(`${API_BASE}/review/record`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail = `Review submission failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // keep default
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function fetchAuditLog(): Promise<AuditEvent[]> {
  const res = await fetch(`${API_BASE}/audit-log`);
  if (!res.ok) {
    throw new Error(`Audit log fetch failed (${res.status})`);
  }
  return res.json();
}

export function resolveOverlayUrl(overlayPath: string | null): string | null {
  if (!overlayPath) return null;
  const normalized = overlayPath.replace(/\\/g, '/');
  const idx = normalized.indexOf('artifacts/overlays/');
  if (idx >= 0) {
    return `/${normalized.slice(idx)}`;
  }
  const fileName = normalized.split('/').pop();
  return fileName ? `/artifacts/overlays/${fileName}` : null;
}
