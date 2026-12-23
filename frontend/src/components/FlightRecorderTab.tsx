import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowRight, CheckCircle2, ChevronDown, ChevronRight, CircleDashed,
  Download, FileCode2, Play, Radio, Shield, XCircle,
} from 'lucide-react';
import { api, type Workflow } from '../api';
import type { FlightFixturePayload, PlaybackTimelineEntry, RegressionReport } from '../types';

interface Props {
  resetNonce: number;
  gateSkippedIncident: boolean;
  onWorkflowChange?: (workflow: Workflow) => void;
}

const workflows = {
  webhook: {
    label: 'Webhook', check: 'Run v3 → v2 Regression Check',
    fixture: 'webhook_v3.replay.json', test: 'test_webhook_v3_regression.py',
  },
  inventory: {
    label: 'Inventory', check: 'Run A17 → B28 Regression Check',
    fixture: 'inventory.replay.json', test: 'test_inventory_regression.py',
  },
};

type Comparison = { baseline: RegressionReport; candidate: RegressionReport };
type RunView = { payload: FlightFixturePayload; comparison: Comparison | null };
type Action = 'load' | 'check' | 'playback' | 'record';

const secondary = 'inline-flex items-center justify-center gap-1.5 rounded-md border border-border bg-elevated px-2.5 py-2 text-xs font-medium text-ink hover:border-muted disabled:opacity-50';
const panel = 'min-w-0 rounded-card border border-border bg-surface p-3 sm:p-4';
const pre = 'text-xs font-mono text-ink whitespace-pre-wrap [overflow-wrap:anywhere] max-h-56 overflow-auto';

function frameTitle(entry: PlaybackTimelineEntry) {
  if (entry.kind === 'tool_call') {
    return String(entry.details.tool_name).replace(/^get_/, '').replaceAll('_', ' ');
  }
  if (entry.status === 'error') return 'Model error';
  return Array.isArray(entry.details.response_tool_calls) && entry.details.response_tool_calls.length
    ? 'Tool selection' : 'Model answer';
}

function findStop(report: RegressionReport | undefined, timeline: PlaybackTimelineEntry[]) {
  const diff = report?.first_mismatch;
  if (!diff) return -1;
  const field = diff.field_path?.match(/^(tool|model)_calls\[(\d+)\]/);
  if (field) return timeline.findIndex(e => e.kind === field[1] + '_call' && e.details.step_index === Number(field[2]));
  return report.halted_before_final_answer && report.trace.length < timeline.length ? report.trace.length : -1;
}

function ComparisonResult({ baseline, candidate }: Comparison) {
  const mismatch = candidate.first_mismatch;
  const matchedField = mismatch?.field_path?.match(/\.arguments\.([^.]+)$/)?.[1];
  const value = (data: Record<string, unknown>) => {
    const args = data.arguments;
    if (matchedField && args && typeof args === 'object') {
      const item = (args as Record<string, unknown>)[matchedField];
      return typeof item === 'string' ? item : (JSON.stringify(item) ?? 'Missing');
    }
    return JSON.stringify(data, null, 2);
  };
  const metrics = [
    ['Model calls verified', baseline.model_calls_verified + ' / ' + baseline.expected_model_calls],
    ['Tool calls verified', baseline.tool_calls_verified + ' / ' + baseline.expected_tool_calls],
    ['Live tools executed', baseline.live_tools_executed]
  ];
  const change = mismatch?.kind === 'argument_mismatch' && matchedField
    && (matchedField === 'api_version' || matchedField === 'sku');
  const changeLabel = change
    ? `Mutated Run (${value(mismatch.expected)} → ${value(mismatch.actual)} ${matchedField === 'sku' ? 'SKU' : 'Lookup'})`
    : 'Candidate run';
  return (
    <div className="grid gap-3 lg:grid-cols-[1.8fr_1fr]">
      <section className={panel + ' space-y-3'}>
        <div className="flex flex-wrap justify-between gap-2 items-center">
          <h3 className="text-sm font-semibold">{changeLabel}</h3>
          <span className="text-xs font-semibold inline-flex items-center gap-1.5" role="status">
            {mismatch ? <XCircle size={15} className="text-destructive" /> : <CircleDashed size={15} />}
            {candidate.halted_before_final_answer ? 'Stopped at first mismatch' : mismatch ? 'Mismatch detected' : 'No change detected'}
          </span>
        </div>
        {mismatch ? (
          <>
            <div className="flex flex-wrap gap-x-2 gap-y-1 font-mono text-xs text-muted [overflow-wrap:anywhere]">
              {change && <span className="text-ink">{String(mismatch.expected.tool_name)}</span>}
              <span>{mismatch.field_path ?? mismatch.kind}</span>
            </div>
            <div className="grid grid-cols-[1fr_auto_1fr] gap-2 items-center">
              {[mismatch.expected, mismatch.actual].map((item, idx) => (
                <React.Fragment key={idx}>
                  {idx === 1 && <ArrowRight className="text-muted" size={18} aria-hidden="true" />}
                  <div className={'min-w-0 rounded-lg border px-3 py-2.5 ' + (idx === 0
                    ? 'bg-positive/5 text-positive border-positive/25' : 'bg-destructive/5 text-destructive border-destructive/30')}>
                    <div className="text-xs font-medium">{idx === 0 ? 'Recorded' : 'Attempted'}</div>
                    <pre className={change ? 'font-mono text-3xl font-semibold tracking-tight whitespace-pre-wrap [overflow-wrap:anywhere]' : pre}>{value(item)}</pre>
                  </div>
                </React.Fragment>
              ))}
            </div>
            <p className="text-sm text-muted">
              {candidate.halted_before_final_answer
                ? `No final answer. Replay stopped after ${candidate.model_calls_verified} of ${candidate.expected_model_calls} model calls and ${candidate.tool_calls_verified} of ${candidate.expected_tool_calls} tool calls verified.`
                : mismatch.message}
            </p>
          </>
        ) : <p className="text-sm text-muted">This run matched the recording. Check whether the target argument was present.</p>}
        <details className="text-xs">
          <summary className="cursor-pointer text-ink">Compare expected vs actual</summary>
          {mismatch && <pre className={pre + ' mt-3'}>{JSON.stringify(mismatch, null, 2)}</pre>}
          <div className="grid gap-3 sm:grid-cols-2 mt-3">
            <div className="min-w-0"><p className="text-muted mb-1">Recorded answer</p><pre className={pre}>{candidate.expected_final_content}</pre></div>
            <div className="min-w-0"><p className="text-muted mb-1">Observed candidate answer</p><pre className={pre}>{candidate.actual_final_content ?? 'No answer observed.'}</pre></div>
          </div>
          {candidate.recorded_override_final_content != null && (
            <div className="pt-3">
              <p className="text-muted mb-1">Candidate fixture’s scripted ending {candidate.override_final_content_matches_expected ? '(matches recording)' : '(differs from recording)'}</p>
              <pre className={pre}>{candidate.recorded_override_final_content}</pre>
            </div>
          )}
        </details>
      </section>

      <section className={panel + ' self-start'}>
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-semibold">Baseline replay</h3>
          {baseline.passed
            ? <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-positive"><CheckCircle2 size={15} />Matched</span>
            : <span className="text-destructive text-xs">Mismatch</span>}
        </div>
        <dl className="divide-y divide-border my-2">
          {metrics.map(([label, count]) => (
            <div key={label} className="flex justify-between items-center gap-3 py-1.5">
              <dt className="text-sm text-muted">{label}</dt><dd className="text-base font-semibold tabular-nums">{count}</dd>
            </div>
          ))}
        </dl>
        <p className="text-xs text-muted leading-relaxed break-words">
          {baseline.first_mismatch?.message ?? 'Agno reruns the original workflow using recorded model replies and tool results.'}
        </p>
      </section>
    </div>
  );
}

export const FlightRecorderTab: React.FC<Props> = ({ resetNonce, gateSkippedIncident, onWorkflowChange }) => (
  <Recorder key={resetNonce} gateSkippedIncident={gateSkippedIncident} onWorkflowChange={onWorkflowChange} />
);

function Recorder({ gateSkippedIncident, onWorkflowChange }: Omit<Props, 'resetNonce'>) {
  const [workflow, setWorkflow] = useState<Workflow>('webhook');
  const selectedWorkflow = workflows[workflow];
  const inventory = workflow === 'inventory';
  const [view, setView] = useState<RunView | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [loading, setLoading] = useState<Action | null>(null);
  const [error, setError] = useState<string | null>(null);
  const epoch = useRef(0);

  async function run(action: Action) {
    const token = ++epoch.current;
    setLoading(action);
    setError(null);
    setSelected(null);
    if (action === 'load' || action === 'record') setView(null);
    try {
      const payload = action === 'record' ? await api.recordLiveFlight(false, gateSkippedIncident) : await api.getFlightFixture(workflow);
      if (token !== epoch.current) return;
      if (action === 'playback') {
        const playback = await api.runPassivePlayback(workflow);
        if (token === epoch.current) setView({payload: {...payload, playback}, comparison: null});
      } else {
        const [base, mutated] = await Promise.all([api.runFlightRegression(false, false, workflow), api.runFlightRegression(true, false, workflow)]);
        if (token === epoch.current) setView({ payload, comparison: {baseline: base.report, candidate: mutated.report} });
      }
    } catch (e) {
      if (token === epoch.current) {
        setError(e instanceof Error ? e.message : String(e));
        setView(null);
      }
    } finally {
      if (token === epoch.current) setLoading(null);
    }
  }

  useEffect(() => {
    void run('load');
    return () => { epoch.current++; };
  }, [workflow]);

  const playback = view?.payload.playback;
  const timeline = playback?.timeline ?? [];
  const report = view?.comparison?.candidate;
  const stop = findStop(report, timeline);
  const inspectIndex = selected ?? (stop >= 0 ? stop : 0);
  const inspected = timeline[inspectIndex];
  const live = view?.payload.source_mode.startsWith('live');
  return (
    <div className="space-y-3">
      <section className={panel + ' flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3'}>
        <div>
          <div className="flex flex-wrap gap-2 items-center">
            <h2 className="text-base font-semibold">Agent Flight Recorder</h2>
            <div role="group" aria-label="Recording workflow" className="inline-flex rounded-md border border-border p-0.5 bg-canvas">
              {(['webhook', 'inventory'] as const).map(id => (
                <button type="button" key={id} aria-pressed={workflow === id}
                  disabled={loading === 'record'}
                  onClick={() => {
                    if (id === workflow) return;
                    epoch.current++;
                    setView(null);
                    setWorkflow(id);
                    onWorkflowChange?.(id);
                  }}
                  className={`text-xs px-2 py-1 rounded disabled:opacity-50 ${id === workflow ? 'bg-elevated text-ink font-medium' : 'text-muted hover:text-ink'}`}>
                  {workflows[id].label}
                </button>
              ))}
            </div>
          </div>
          <p className="text-xs text-muted mt-1">{inventory
            ? 'Scripted model · Local stock lookup · Single agent'
            : `${live ? 'Local MLX capture' : 'Recorded fixture'} · ${gateSkippedIncident ? 'Counterfactual run' : 'Support agent'} · Single agent`}</p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          <button type="button" onClick={() => run('check')} disabled={!!loading}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md bg-brand text-brandInk text-xs font-semibold hover:bg-brand/90 disabled:opacity-50">
            <Play size={14} />{loading === 'check' ? 'Checking…' : selectedWorkflow.check}
          </button>
          <button type="button" onClick={() => run('playback')} disabled={!!loading} className={secondary}>
            <Shield size={14} />Passive Playback
          </button>
          {!inventory && <button type="button" onClick={() => run('record')} disabled={!!loading} className={secondary}>
            <Radio size={14} className="text-caution" />{loading === 'record' ? 'Recording MLX…' : 'Record Live (MLX)'}
          </button>}
          <a href={`/api/flight-recorder/export/fixture?workflow=${workflow}`} download={selectedWorkflow.fixture} className={secondary}><Download size={14} />Fixture</a>
          <a href={`/api/flight-recorder/export/pytest?workflow=${workflow}`} download={selectedWorkflow.test} className={secondary}><FileCode2 size={14} />Pytest</a>
        </div>
      </section>
      {loading && <div role="status" className="text-sm text-muted">{loading === 'record' ? 'Recording a new run on this Mac…' : 'Reading the local recording…'}</div>}
      {error && <div role="alert" className="text-sm text-destructive break-words">{error}</div>}
      {view?.comparison && <ComparisonResult {...view.comparison} />}
      {view && !report && playback && (
        <section className={panel + ' space-y-2'}>
          <h3 className="text-sm font-semibold" role="status">Recording restored · {playback.terminal_status}</h3>
          <p className="text-sm text-muted">{playback.playback_description}</p>
          <pre className={pre}>{playback.terminal_error ?? playback.terminal_content}</pre>
        </section>
      )}
      {playback && (
        <section className={panel + ' space-y-3'}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold">{report ? 'Candidate timeline' : 'Recorded execution'} · {timeline.length} frames</h3>
            <button type="button" className="inline-flex items-center gap-1 text-xs text-muted hover:text-ink"
              onClick={() => setSelected(selected === null ? inspectIndex : null)} aria-expanded={selected !== null}>
              {selected === null ? 'Inspect raw JSON frame' : 'Hide raw JSON frame'} <ChevronDown size={15} />
            </button>
          </div>
          <div className={`grid grid-cols-1 gap-2 ${timeline.length === 3 ? 'lg:grid-cols-3' : 'lg:grid-cols-5'}`}>
            {timeline.map((entry, idx) => {
              const blocked = stop === idx;
              const skipped = stop >= 0
                ? idx > stop
                : !!report && idx >= report.trace.length;
              const title = frameTitle(entry);
              return (
                <button key={entry.id} type="button" onClick={() => setSelected(idx === selected ? null : idx)}
                  aria-expanded={selected === idx} aria-current={blocked ? 'step' : undefined}
                  className={`text-left min-w-0 rounded-lg p-2.5 border hover:border-muted ${blocked ? 'border-destructive/60 bg-destructive/5' : 'border-border bg-canvas'} ${selected === idx ? 'ring-1 ring-ink' : ''}`}>
                  <span className="flex items-center justify-between text-xs gap-1">
                    <span className="text-muted tabular-nums">{String(idx + 1).padStart(2, '0')}</span>
                    {blocked ? <XCircle size={14} className="text-destructive" /> : skipped ? <CircleDashed size={14} className="text-muted" /> :
                      <ChevronRight size={14} className="text-muted" />}
                  </span>
                  <span className={`block first-letter:uppercase text-sm font-medium mt-1 break-words ${skipped ? 'text-muted' : 'text-ink'}`}>{title}</span>
                  <span className={`block mt-1 text-xs ${blocked ? 'text-destructive' : skipped || !report ? 'text-muted' : 'text-positive'}`}>
                    {blocked ? 'First mismatch' : skipped ? 'Not reached' : report ? 'Verified' : 'Recorded'}
                  </span>
                </button>
              );
            })}
          </div>
          {selected !== null && inspected && (
            <div className="pt-3 border-t border-border space-y-2">
              <div className="text-xs text-muted">Recorded frame · {inspected.id} · schema {playback.schema_version} · {playback.redactions_applied} redactions</div>
              {selected === stop && report?.first_mismatch && <pre className={pre}>{JSON.stringify(report.first_mismatch, null, 2)}</pre>}
              <pre className={pre}>{JSON.stringify(inspected, null, 2)}</pre>
            </div>
          )}
        </section>
      )}
      <details className="rounded-lg border border-border bg-surface px-3 py-2 text-xs">
        <summary className="cursor-pointer text-muted hover:text-ink">
          Use with your own Agno agent · Python &amp; pytest
        </summary>
        <div className="grid sm:grid-cols-2 gap-3 mt-3">
          <div className="min-w-0">
            <p className="text-ink mb-2">Capture a stateless agent. This runs its model and tools.</p>
            <pre className={pre}>{`from pathlib import Path
from backend.flight_recorder import record_agent, save_fixture

_, fixture = record_agent(agent, prompt)
save_fixture(fixture, Path("run.json"))`}</pre>
          </div>
          <div className="min-w-0">
            <p className="text-ink mb-2">Reproduce the inventory example offline after setup.</p>
            <pre className={pre}>{`.venv/bin/python -m examples.inventory --out demo-proof/stock
.venv/bin/python -m pytest --disable-socket --allow-unix-socket demo-proof/stock/test_inventory.py`}</pre>
          </div>
        </div>
      </details>
    </div>
  );
}
