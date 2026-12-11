import { Layers } from 'lucide-react';
import type { PageTriageResult } from '../types';

interface TriageSectionProps {
  totalPdfPages: number;
  triageResults: PageTriageResult[];
}

function badgeClass(pageType: string): string {
  if (pageType === 'ECG page') return 'pill pill-info';
  if (pageType === 'TMT page') return 'pill pill-ok';
  if (pageType === 'TMT summary') return 'pill pill-warn';
  return 'pill pill-neutral';
}

export function TriageSection({ totalPdfPages, triageResults }: TriageSectionProps) {
  return (
    <section className="card">
      <div className="card-header">
        <h2 className="card-title">
          <Layers size={18} />
          Page Triage &amp; Orientation ({totalPdfPages} PDF pages &rarr; {triageResults.length}{' '}
          panels)
        </h2>
      </div>

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Page / Panel</th>
              <th>Type</th>
              <th>Category</th>
              <th>Confidence</th>
              <th>Rotation / Skew</th>
              <th>Stage / Vendor</th>
              <th>Evidence Keywords</th>
            </tr>
          </thead>
          <tbody>
            {triageResults.map((t) => (
              <tr key={`${t.page_number}-${t.panel_index}`}>
                <td>
                  <strong>P{t.page_number}</strong>
                  {t.panel_index > 0 ? ` (Panel ${t.panel_index + 1})` : ''}
                </td>
                <td>
                  <span className={badgeClass(t.page_type)}>{t.page_type}</span>
                </td>
                <td>
                  <code>{t.category}</code>
                </td>
                <td>{(t.confidence * 100).toFixed(0)}%</td>
                <td>
                  {t.rotation_applied_deg}&deg; / {t.skew_corrected_deg.toFixed(2)}&deg;
                  {t.is_vector_native ? ' (Vector)' : ''}
                </td>
                <td>
                  {t.ctmt_stage_name ?? '—'}
                  {t.vendor_hint ? ` (${t.vendor_hint})` : ''}
                </td>
                <td>
                  {t.evidence_keywords.length > 0 ? (
                    <span style={{ fontSize: '0.78rem', color: '#475569' }}>
                      {t.evidence_keywords.slice(0, 6).join(', ')}
                    </span>
                  ) : (
                    '—'
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
