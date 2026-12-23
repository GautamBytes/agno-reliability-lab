import React, { useState } from 'react';
import { AlertTriangle, ChevronDown, ChevronUp, ShieldCheck } from 'lucide-react';
import type { IncidentResponse } from '../types';

interface Props {
  incidentData: IncidentResponse | null;
  gateSkippedIncident: boolean;
}

export const SharedIncidentBar: React.FC<Props> = ({ incidentData, gateSkippedIncident }) => {
  const [expanded, setExpanded] = useState(false);
  if (!incidentData) return null;
  const { incident, runbook_oracle } = incidentData;

  return (
    <section
      aria-label="Shared synthetic incident context"
      className="px-1 py-1 mb-2.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 min-w-0">
          <span className="inline-flex items-center gap-1 text-[11px] font-mono uppercase tracking-wide px-1.5 py-0.5 rounded bg-elevated border border-border text-ink">
            <ShieldCheck className="w-3 h-3 text-brand shrink-0" />
            Sample ticket
          </span>
          <span className="text-sm font-medium text-ink break-words">
            Webhook v3 · <span className="font-medium text-ink">“{incident.followup_message.text}”</span>
          </span>
          {gateSkippedIncident && (
            <span className="inline-flex items-center gap-1 text-[11px] font-mono px-1.5 py-0.5 rounded bg-[#2B1F0B] text-caution border border-caution/40">
              <AlertTriangle className="w-3 h-3 shrink-0" />
              Skipped by router · forced run for analysis
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="inline-flex items-center gap-1 text-xs text-muted hover:text-ink px-2 py-0.5 rounded hover:bg-elevated shrink-0"
        >
          {expanded ? 'Hide incident' : 'View incident'}
          {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
      </div>

      {expanded && (
        <div className="mt-2.5 pt-2.5 border-t border-border grid grid-cols-1 lg:grid-cols-2 gap-3 text-xs">
          <div className="space-y-1.5">
            <div className="font-mono uppercase tracking-wider text-[11px] text-muted">
              Prior Thread ({incident.channel} · {incident.service})
            </div>
            {incident.prior_thread.map((turn, idx) => (
              <div key={idx} className="bg-canvas border border-border rounded p-2">
                <span className="font-mono text-[11px] text-brand">{turn.speaker}</span>
                <p className="text-ink mt-0.5 leading-relaxed">{turn.text}</p>
              </div>
            ))}
            <div className="bg-canvas border border-brand/50 rounded p-2">
              <span className="font-mono text-[11px] text-caution">
                {incident.followup_message.speaker} (untagged follow-up)
              </span>
              <p className="text-ink font-medium mt-0.5">{incident.followup_message.text}</p>
            </div>
          </div>

          <div>
            <div className="font-mono uppercase tracking-wider text-[11px] text-muted mb-1.5">
              Expected settings from the v3 runbook
            </div>
            <pre className="bg-canvas border border-border rounded p-2.5 font-mono text-[11px] text-positive overflow-x-auto leading-relaxed">
              {JSON.stringify(runbook_oracle, null, 2)}
            </pre>
            <p className="text-muted mt-1.5 leading-relaxed">
              The same fictional ticket is used in all three experiments.
            </p>
          </div>
        </div>
      )}
    </section>
  );
};
