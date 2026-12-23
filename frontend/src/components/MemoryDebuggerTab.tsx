import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle, ChevronDown, ChevronUp, Cpu, Database, Play } from 'lucide-react';
import { api } from '../api';
import type { MemoryDebugReport, MemoryTrialResult } from '../types';

interface Props {
  resetNonce: number;
}

type ScenarioKey = 'single_cause' | 'rollback' | 'interacting_pair' | 'clean_control' | 'noisy_control';
type ModeKey = 'recorded' | 'live_mlx' | 'deterministic_double';

// Neutral scenario names — never reveal seeded culprit IDs in UI labels
const SCENARIO_OPTIONS: Array<{ key: ScenarioKey; label: string }> = [
  { key: 'single_cause', label: 'A · Webhook' },
  { key: 'interacting_pair', label: 'B · Interaction' },
  { key: 'clean_control', label: 'C · Clean' },
  { key: 'noisy_control', label: 'D · Unstable' },
  { key: 'rollback', label: 'E · Rollback' },
];

type Probe = MemoryDebugReport['search_trace'][number];
interface Control {
  control: string;
  subset_size: number;
  outcome: string;
  recommended_api_version?: string;
  injected_chars?: number;
  phase?: string;
  cached?: boolean;
}
interface Comparison {
  controls: Control[];
  confirmations?: Control[];
  model: string;
  seed: number;
}

const outcomeColor = (value: string) =>
  value === 'pass' ? 'text-positive' : value === 'fail' ? 'text-destructive' : 'text-caution';
const phaseTitle = (value: string) =>
  value.replace('loo_drop_', 'Without ').replace('ddmin_', 'Subset ').replaceAll('_', ' ');

function RecoveryEvidence({ report }: { report: MemoryDebugReport }) {
  const path = report.search_trace.filter(
    (probe) => probe.outcome === 'fail' && (probe.phase === 'control_full_1' || probe.phase.startsWith('ddmin_')),
  );
  const [step, setStep] = useState<number | null>(null);
  const selected = path[step ?? path.length - 1];
  const rotated = report.position_check;
  const neutral = report.verification?.length_matched_control;
  const reduced = report.status === 'isolated_reproducing_subset';
  return (
    <section className="rounded-card border bg-surface px-3 py-2 space-y-1.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-semibold text-sm">Rollback drill · synthetic service exception</h3>
        <span className="text-xs text-muted">3 frozen diagnostics · fresh database per trial</span>
      </div>
      <p className="text-xs text-muted">
        The prompt asks whether an exception applies. A broader question returned v3 in the pilot.
      </p>
      {path.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span>Failing subsets</span>
          {path.map((probe, index) => (
            <React.Fragment key={probe.step}>
              {index > 0 && <span aria-hidden="true" className="text-muted">→</span>}
              <button type="button" onClick={() => setStep(index)}
                aria-pressed={selected === probe}
                className={`font-mono border rounded px-2 py-1 ${selected === probe ? 'bg-brand/10 text-brand border-brand' : 'bg-canvas'}`}>
                {probe.subset_size === 1 ? probe.subset_ids[0] : probe.subset_size} · {probe.recommended_api_version ?? '?'}
              </button>
            </React.Fragment>
          ))}
          {neutral && <span className="text-muted">Neutral replacement passed {neutral.pass_count}/{neutral.repetitions}</span>}
        </div>
      )}
      {selected && (
        <p aria-live="polite" className="text-xs font-mono break-words">
          {selected.subset_ids.join(' · ')}
          {selected.subset_size === 1 && ' · ' + report.memory_catalog.find(m => m.id === selected.subset_ids[0])?.category.replaceAll('_', ' ')}
        </p>
      )}
      {rotated && (
        <details className="text-xs">
          <summary className="cursor-pointer text-brand">Same note found after rotation · {report.suspect_ids[0]} → {rotated.id}</summary>
          <div className="mt-2 bg-canvas border rounded px-3 py-2 space-y-1">
            <p>All 16 notes moved five places. The second run used new seeds with all seed flags cleared.</p>
            <p className="font-mono">{rotated.path.join(' → ')} · {rotated.id} · {rotated.fresh} fresh trials</p>
            <p>Removal passed {rotated.removal_passes}/{rotated.removals} · Restoration failed {rotated.restoration_failures}/{rotated.restorations}</p>
          </div>
        </details>
      )}
      <details className="text-xs text-muted">
        <summary className="cursor-pointer">{reduced ? 'Read the isolated note and experiment design' : 'Experiment design'}</summary>
        {reduced && report.suspect_items.map(item => <p key={item.id} className="my-2 text-ink break-words">{item.content}</p>)}
        {report.guarantees_and_caveats.map(line => <p key={line} className="mt-1">{line}</p>)}
      </details>
    </section>
  );
}

function ProbeExplorer({ report }: { report: MemoryDebugReport }) {
  const probes = report.search_trace;
  const [index, setIndex] = useState(() =>
    Math.max(
      0,
      probes.findIndex((p) => /^(loo_drop_|ddmin_)/.test(p.phase)),
    ),
  );
  const selected = probes[index];
  if (!selected) return null;

  const groups: [string, Probe[]][] = [
    ['Controls', probes.filter((p) => p.phase.startsWith('control'))],
    ['Search', probes.filter((p) => !/^(control|verify)/.test(p.phase))],
    ['Verification', probes.filter((p) => p.phase.startsWith('verify'))],
  ];
  return (
    <section className="min-w-0 rounded-card border bg-surface px-3 py-2 space-y-1.5">
      <div className="flex flex-wrap justify-between items-center gap-2">
        <h3 className="font-semibold text-sm">Probe history</h3>
        <span className="text-xs text-muted">
          {report.fresh_trials_executed} fresh · {report.cache_hits} cached
        </span>
      </div>
      {groups.map(
        ([label, steps]) =>
          steps.length > 0 && (
            <div className="flex items-center gap-2" key={label}>
              <span className="text-muted text-xs w-20 shrink-0">{label}</span>
              <div className="flex flex-1 gap-1" role="group" aria-label={label}>
                {steps.map((p) => (
                  <button
                    key={p.step}
                    type="button"
                    aria-pressed={selected === p}
                    aria-label={`Probe ${p.step + 1} ${phaseTitle(p.phase)}, ${p.outcome}, ${p.cached ? 'cached' : 'fresh'}`}
                    title={`${phaseTitle(p.phase)} · ${p.outcome} · ${p.cached ? 'cached' : 'fresh'}`}
                    onClick={() => setIndex(probes.indexOf(p))}
                    className={`min-w-0 h-6 flex-1 rounded font-mono text-[11px] border hover:brightness-150 ${outcomeColor(p.outcome)} ${p.cached ? 'border-dashed border-muted/50' : p.outcome === 'pass' ? 'bg-positive/10 border-positive/40' : p.outcome === 'fail' ? 'bg-destructive/10 border-destructive/40' : 'bg-caution/10 border-caution/40'} ${selected === p ? 'ring-1 ring-offset-1 ring-ink ring-offset-canvas' : ''}`}
                  >
                    <span className={steps.length > 12 ? 'hidden sm:inline' : ''}>
                      {p.outcome === 'pass' ? '✓' : p.outcome === 'fail' ? '×' : '?'}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          ),
      )}
      <div
        aria-live="polite"
        className="bg-canvas rounded-md border px-2 py-1 text-xs flex flex-wrap items-center justify-between gap-1"
      >
        <div className="flex items-center gap-1">
          <button
            type="button"
            aria-label="Previous probe"
            disabled={index === 0}
            onClick={() => setIndex(index - 1)}
            className="px-2 py-1 border rounded disabled:opacity-30"
          >
            ‹
          </button>
          <span className="font-mono text-muted">
            {index + 1}/{probes.length}
          </span>
          <button
            type="button"
            aria-label="Next probe"
            disabled={index === probes.length - 1}
            onClick={() => setIndex(index + 1)}
            className="px-2 py-1 border rounded disabled:opacity-30"
          >
            ›
          </button>
          <span className="capitalize">{phaseTitle(selected.phase)}</span>
          <strong className={`ml-auto uppercase ${outcomeColor(selected.outcome)}`}>
            {selected.outcome.replaceAll('_', ' ')}
          </strong>
        </div>
        <p className="text-muted">
          {selected.subset_size} items · {selected.cached ? 'Cached' : 'Fresh'} · seed {selected.seed} ·{' '}
          {selected.recommended_api_version ?? '?'}
        </p>
      </div>
      <details className="text-xs text-muted">
        <summary className="cursor-pointer">Probe details and timings</summary>
        <p className="py-2">Selected IDs · {selected.subset_ids.join(', ') || 'Empty set'}</p>
        <div className="overflow-auto max-h-60">
          <table className="w-full text-left mt-1">
            <thead>
              <tr>
                <th>Phase</th>
                <th>Size</th>
                <th>Outcome</th>
                <th>Source</th>
                <th>Original ms</th>
              </tr>
            </thead>
            <tbody>
              {probes.map((p, i) => (
                <tr className="border-t" key={p.step}>
                  <td>
                    <button className="py-1 underline" onClick={() => setIndex(i)}>
                      {phaseTitle(p.phase)}
                    </button>
                  </td>
                  <td>{p.subset_size}</td>
                  <td className={outcomeColor(p.outcome)}>{p.outcome}</td>
                  <td>{p.cached ? 'Cache' : 'Fresh'}</td>
                  <td>{Math.round(p.latency_ms)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

const controlLabels: Record<string, string> = {
  full_16: 'Full context',
  other_15_without_M09: 'Without M09',
  M09_alone: 'M09 alone',
  empty_0: 'No memories',
  length_matched_neutral_M09_in_16: 'Neutral M09',
};

function SingleSlotComparison({ data }: { data: Comparison }) {
  const full = data.controls.find((c) => c.control === 'full_16');
  const neutral = data.controls.find((c) => c.control === 'length_matched_neutral_M09_in_16');
  const matched = full && neutral && full.injected_chars === neutral.injected_chars && full.injected_chars != null;
  const flips = matched && full.outcome === 'fail' && neutral.outcome === 'pass';
  const confirmations = (data.confirmations ?? []).filter((c) => c.cached === false);
  return (
    <section className="bg-surface border rounded-card px-3 py-2 space-y-1.5">
      <div className="flex flex-wrap justify-between items-baseline gap-1">
        <h3 className="text-base font-semibold">M09 asks for v2. What happens if we change only that entry?</h3>
        <span className="text-xs text-muted">Separate MLX recording · seed {data.seed}</span>
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
        {data.controls.map((c) => (
          <div
            key={c.control}
            className={`px-3 py-1.5 rounded-md border bg-canvas ${c.control === 'full_16' ? 'border-destructive/50' : c.control.startsWith('length_matched') ? 'border-brand/60 col-span-2 sm:col-span-1' : ''}`}
          >
            <div className="text-xs font-medium">{controlLabels[c.control] ?? c.control}</div>
            <div className={`flex items-baseline gap-2 ${outcomeColor(c.outcome)}`}>
              <strong className="text-xl">{c.recommended_api_version ?? '?'}</strong>
              <span className="text-xs uppercase font-mono">{c.outcome.replaceAll('_', ' ')}</span>
            </div>
            <p className="text-xs text-muted">
              {c.subset_size} {c.subset_size === 1 ? 'item' : 'items'} · {c.injected_chars?.toLocaleString()} chars
            </p>
          </div>
        ))}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-1">
        {flips && (
          <p className="text-xs">Neutral text restored v3 at equal character length. Token counts may differ.</p>
        )}
        {confirmations.length > 0 && (
          <p className="flex flex-wrap gap-x-3 text-xs text-muted">
            Fresh trials
            {['remove', 'reintroduce'].map((phase) => {
              const checks = confirmations.filter((c) => c.phase === phase);
              const expected = phase === 'remove' ? 'pass' : 'fail';
              return (
                checks.length > 0 && (
                  <span key={phase}>
                    {phase === 'remove' ? 'Removed M09' : 'Restored M09'} ·{' '}
                    {checks.filter((c) => c.outcome === expected).length}/{checks.length} {expected}
                  </span>
                )
              );
            })}
          </p>
        )}
      </div>
    </section>
  );
}

export const MemoryDebuggerTab: React.FC<Props> = ({ resetNonce }) => {
  const [scenario, setScenario] = useState<ScenarioKey>('single_cause');
  const [mode, setMode] = useState<ModeKey>('recorded');
  const [report, setReport] = useState<MemoryDebugReport | null>(null);
  const [reportMeta, setReportMeta] = useState<{ scenario: ScenarioKey; mode: ModeKey } | null>(null);
  const [selectedSubset, setSelectedSubset] = useState<Set<string>>(new Set());
  const [customTrial, setCustomTrial] = useState<MemoryTrialResult | null>(null);
  const [showMemoriesMatrix, setShowMemoriesMatrix] = useState<boolean>(false);
  const [showInjectedContext, setShowInjectedContext] = useState<boolean>(false);
  const [loading, setLoading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [controlsUnavailable, setControlsUnavailable] = useState(false);
  useEffect(() => {
    const ac = new AbortController();
    fetch('/api/memory/controls', { signal: ac.signal })
      .then((res) => {
        if (!res.ok) throw Error();
        return res.json();
      })
      .then((data) => {
        if (!data.controls?.length) throw Error();
        setComparison(data);
      })
      .catch(() => {
        if (!ac.signal.aborted) setControlsUnavailable(true);
      });
    return () => ac.abort();
  }, []);

  // Guard against stale / out-of-order async responses
  const requestSeqRef = useRef<number>(0);
  const abortRef = useRef<AbortController | null>(null);

  const executeLoad = async (scen: ScenarioKey, m: ModeKey) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const seq = ++requestSeqRef.current;

    setError(null);
    setLoading(m === 'live_mlx' ? 'live_mlx' : 'run');
    try {
      const res = await api.runMemoryDebug(scen, m, 5, 48, controller.signal);
      if (seq !== requestSeqRef.current) return;
      setReport({ ...res.report, position_check: res.position_check ?? undefined });
      setReportMeta({ scenario: scen, mode: m });
      setCustomTrial(null);
      setSelectedSubset(new Set(res.report.memory_catalog.map((x) => x.id)));
    } catch (e) {
      if (controller.signal.aborted || seq !== requestSeqRef.current) return;
      // Preserve last valid report bound to its own scenario/mode on error
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (seq === requestSeqRef.current) {
        setLoading(null);
      }
    }
  };

  useEffect(() => {
    resetSelection();
    setScenario('single_cause');
    setMode('recorded');
    void executeLoad('single_cause', 'recorded');
    return () => {
      abortRef.current?.abort();
    };
  }, [resetNonce]);

  const resetSelection = () => {
    requestSeqRef.current++;
    abortRef.current?.abort();
    setLoading(null);
    setCustomTrial(null);
    setShowMemoriesMatrix(false);
    setShowInjectedContext(false);
    setError(null);
  };

  const handleScenarioClick = (nextScenario: ScenarioKey) => {
    resetSelection();
    setScenario(nextScenario);
    if (nextScenario === 'rollback' && mode === 'deterministic_double') {
      setMode('recorded');
      void executeLoad(nextScenario, 'recorded');
      return;
    }
    // Only auto-load fast recorded artifacts; NEVER auto-start costly live_mlx on selection!
    if (mode === 'recorded') {
      void executeLoad(nextScenario, 'recorded');
    }
  };

  const handleModeClick = (nextMode: ModeKey) => {
    resetSelection();
    setMode(nextMode);
    // Never auto-start costly inference when selecting a mode; only fast recorded view loads automatically
    if (nextMode === 'recorded') {
      void executeLoad(scenario, 'recorded');
    }
  };

  const toggleMemoryId = (id: string) => {
    setCustomTrial(null);
    setSelectedSubset((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleRunCustomTrial = async (trialBackend: 'live_mlx' | 'deterministic_double') => {
    if (scenario === 'noisy_control' || reportMeta?.scenario !== scenario) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const seq = ++requestSeqRef.current;

    setError(null);
    setLoading('trial');
    try {
      const res = await api.runMemoryTrial(scenario, Array.from(selectedSubset), trialBackend, controller.signal);
      if (seq !== requestSeqRef.current) return;
      setCustomTrial(res.trial);
    } catch (e) {
      if (controller.signal.aborted || seq !== requestSeqRef.current) return;
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (seq === requestSeqRef.current) setLoading(null);
    }
  };

  const isRealMlx = report?.execution_backend === 'real_mlx_local';
  const pendingExplicitRun = reportMeta !== null && (reportMeta.scenario !== scenario || reportMeta.mode !== mode);
  const wholePool =
    report?.status === 'no_smaller_subset' ||
    (report?.status === 'isolated_reproducing_subset' &&
      report.suspect_ids.length === report.memory_catalog.length);
  const reduced = !wholePool && report?.status === 'isolated_reproducing_subset';
  const clean = report?.status === 'clean_control_no_regression';
  const verdict = wholePool
    ? 'No smaller set isolated'
    : reduced
      ? `Failure reproduced with ${report?.suspect_ids.join(' + ')}`
      : clean
        ? 'No regression observed'
        : report?.status === 'isolated_necessary_with_context_interaction'
          ? 'Context-dependent failure'
          : 'Inconclusive result';
  const drops = report?.search_trace.filter((s) => s.phase.startsWith('loo_drop_')) ?? [];
  const passedDrops = drops.filter((s) => s.outcome === 'pass').length;
  const verificationSteps =
    report?.search_trace.filter((s) => /^verify_(removal|reintroduction)_/.test(s.phase)) ?? [];
  const beforeTrial = report?.verification?.reintroduction_trial ?? report?.full_control.trials[0];
  const afterTrial = report?.verification?.removal_trial ?? report?.empty_control.trials[0];
  const showControls = reportMeta?.mode === 'recorded' && reportMeta.scenario === 'single_cause' && isRealMlx;

  return (
    <div className="space-y-1.5">
      {/* Compact Header & Controls */}
      <div className="bg-surface border border-border rounded-card px-3 py-2 space-y-1.5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-lg font-semibold text-ink">Agent Memory Debugger</h2>
            {report && (
              <span
                className={`font-mono text-[11px] px-1.5 py-0.5 rounded border ${
                  isRealMlx
                    ? 'bg-brand/15 text-brand border-brand/50'
                    : 'bg-[#2B1F0B] text-caution border-caution/40'
                }`}
              >
                {isRealMlx ? 'MEASURED REAL MLX' : 'DETERMINISTIC TEST DOUBLE'}
              </span>
            )}
            <span className="font-mono text-[11px] px-1.5 py-0.5 rounded bg-[#0F291A] text-positive border border-positive/30">
              Isolated · read-only source
            </span>
          </div>

          <button
            type="button"
            onClick={() => void executeLoad(scenario, mode)}
            disabled={loading !== null || (scenario === 'noisy_control' && mode === 'live_mlx')}
            className="inline-flex items-center justify-center gap-1.5 px-3.5 py-1.5 rounded-md bg-brand text-brandInk text-xs font-semibold hover:bg-brand/90 disabled:opacity-50 shrink-0"
          >
            <Play className="w-3.5 h-3.5" />
            {loading === 'live_mlx'
              ? 'Running Local MLX...'
              : loading === 'run'
                ? 'Running...'
                : mode === 'live_mlx'
                  ? 'Run Live MLX Isolation'
                  : mode === 'deterministic_double'
                    ? 'Run Test Double'
                    : 'Load Recorded Result'}
          </button>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
          <div className="flex flex-wrap items-center gap-1.5">
            {SCENARIO_OPTIONS.map(({ key, label }) => (
              <button
                key={key}
                type="button"
                aria-pressed={scenario === key}
                onClick={() => handleScenarioClick(key)}
                className={`px-2 py-1 rounded border ${
                  scenario === key
                    ? 'bg-elevated border-brand text-ink'
                    : 'bg-canvas border-border text-muted hover:text-ink'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-1">
            {(
              [
                ['recorded', 'Recorded'],
                ['live_mlx', 'Live MLX (Explicit Run)'],
                ['deterministic_double', 'Test Double'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                aria-pressed={mode === k}
                disabled={k === 'deterministic_double' && scenario === 'rollback'}
                onClick={() => handleModeClick(k)}
                className={`disabled:opacity-40 disabled:cursor-not-allowed px-2 py-1 rounded border ${
                  mode === k
                    ? 'bg-elevated border-brand text-ink'
                    : 'bg-canvas border-border text-muted hover:text-ink'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        {scenario === 'noisy_control' && mode === 'live_mlx' && (
          <p className="text-xs text-caution">
            The unstable scenario uses simulated noise. Choose Recorded or Test Double.
          </p>
        )}
        {pendingExplicitRun && (
          <div className="text-[11px] font-mono text-caution bg-[#2B1F0B] border border-caution/40 rounded px-2.5 py-1.5">
            Selection changed ({scenario} · {mode}). Showing previous result ({reportMeta?.scenario} ·{' '}
            {reportMeta?.mode}) until you click Run.
          </div>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="bg-[#2B1214] border border-destructive/50 rounded-card p-3 flex items-center gap-2 text-xs text-destructive"
        >
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {report && (
        <>
          <section aria-live="polite" className="rounded-card border bg-surface px-3 py-2">
            <div className="flex flex-wrap items-center justify-between gap-1">
              <h3
                className={`text-lg font-semibold ${reduced ? 'text-positive' : clean ? 'text-ink' : 'text-caution'}`}
              >
                {verdict}
              </h3>
              <span className="text-xs text-muted">
                {report.model_id.split('/').pop()} · {report.model_revision.slice(0, 10)}
              </span>
            </div>
            <p className="mt-0.5 text-sm text-muted">
              {wholePool
                ? `The full set failed. ${passedDrops} of ${drops.length} single removals passed. The search did not identify one cause.`
                : report.summary}
            </p>
            <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs mt-1">
              <span>
                Full set · {report.full_control.fail_count}/{report.full_control.repetitions} failed
              </span>
              <span>
                Empty · {report.empty_control.pass_count}/{report.empty_control.repetitions} passed
              </span>
              {verificationSteps.length > 0 && (
                <span className="text-muted">
                  Search verification · {verificationSteps.filter((s) => !s.cached).length} fresh ·{' '}
                  {verificationSteps.filter((s) => s.cached).length} reused
                </span>
              )}
            </div>
          </section>

          {report.scenario_id === 'rollback' && <RecoveryEvidence key={report.generated_at_utc} report={report} />}
          {showControls && comparison && <SingleSlotComparison data={comparison} />}
          {showControls && controlsUnavailable && (
            <p role="status" className="text-xs text-caution">
              Separate single-slot control data unavailable.
            </p>
          )}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <section className="min-w-0 bg-surface border rounded-card px-3 py-2 space-y-1.5">
              <h3 className="text-sm font-semibold">Before vs After Structured Answer</h3>
              <div className="grid grid-cols-2 gap-2">
                {[beforeTrial, afterTrial].map((trial, i) => (
                  <div key={i} className="min-w-0 border bg-canvas rounded-md p-2.5 space-y-1">
                    <p className="text-xs text-muted">
                      {i === 0 ? 'Full context' : trial?.subset_size ? 'After removal' : 'No memories'} ·{' '}
                      {trial?.subset_size ?? '–'} items
                    </p>
                    <p className={`text-base font-semibold ${outcomeColor(trial?.outcome ?? '')}`}>
                      {String(trial?.parsed_recommendation?.recommended_api_version ?? 'No answer')} ·{' '}
                      {trial?.outcome.replaceAll('_', ' ')}
                    </p>
                    <p className="font-mono text-[11px] break-all">
                      {String(trial?.parsed_recommendation?.signature_header ?? '')}
                    </p>
                    <p className="font-mono text-[11px] break-all text-muted">
                      {String(trial?.parsed_recommendation?.signature_mode ?? '')}{' '}
                      {String(trial?.parsed_recommendation?.retry_policy ?? '')}
                    </p>
                  </div>
                ))}
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <button
                  type="button"
                  aria-expanded={showMemoriesMatrix}
                  disabled={pendingExplicitRun}
                  onClick={() => setShowMemoriesMatrix((v) => !v)}
                  className="inline-flex items-center gap-1 text-brand hover:underline disabled:opacity-50"
                >
                  <Database className="w-3.5 h-3.5" />
                  {showMemoriesMatrix ? 'Hide memory matrix' : 'Open 16-memory custom trial sandbox'}
                  {showMemoriesMatrix ? (
                    <ChevronUp className="w-3.5 h-3.5" />
                  ) : (
                    <ChevronDown className="w-3.5 h-3.5" />
                  )}
                </button>
                <button
                  type="button"
                  aria-expanded={showInjectedContext}
                  onClick={() => setShowInjectedContext((v) => !v)}
                  className="text-muted hover:text-ink"
                >
                  {showInjectedContext ? 'Hide <user_memory>' : 'Inspect actual <user_memory>'}
                </button>
              </div>
            </section>
            <ProbeExplorer report={report} key={report.generated_at_utc} />
          </div>

          {/* Collapsible Verbatim Injected Context */}
          {showInjectedContext && (
            <div className="bg-surface border border-border rounded-card px-3 py-2 space-y-1.5">
              <div className="font-mono text-[11px] text-muted">
                Verbatim &lt;user_memory&gt; context injected by Agno UserMemoryStore (Full Control Trial #1)
              </div>
              <pre className="bg-canvas border border-border rounded p-2.5 font-mono text-[11px] text-ink whitespace-pre-wrap break-words max-h-60 overflow-y-auto">
                {report.full_control.trials[0]?.injected_user_memory_block || 'No injected context captured.'}
              </pre>
            </div>
          )}

          {/* Collapsible 16-Memory Matrix + Custom Subset Trial */}
          {!pendingExplicitRun && showMemoriesMatrix && (
            <div className="bg-surface border border-border rounded-card px-3 py-2 space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-mono text-ink">
                  16 Synthetic Agno User Memories ({selectedSubset.size}/16 selected)
                </span>
                {scenario !== 'noisy_control' && (
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => void handleRunCustomTrial('deterministic_double')}
                      disabled={loading !== null || scenario === 'rollback'}
                      className="px-2.5 py-1 rounded bg-elevated border border-border text-[11px] font-mono text-ink hover:bg-border/60 disabled:opacity-50"
                    >
                      Test Subset (Double)
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleRunCustomTrial('live_mlx')}
                      disabled={loading !== null}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-brand text-brandInk text-[11px] font-mono font-semibold hover:bg-brand/90 disabled:opacity-50"
                    >
                      <Cpu className="w-3 h-3" />
                      {loading === 'trial' ? 'Running MLX...' : 'Test Subset (Live MLX)'}
                    </button>
                  </div>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
                {report.memory_catalog.map((m) => {
                  const isSuspect = reduced && report.suspect_ids.includes(m.id);
                  const checked = selectedSubset.has(m.id);
                  return (
                    <button
                      key={m.id}
                      type="button"
                      disabled={loading !== null}
                      aria-pressed={checked}
                      onClick={() => toggleMemoryId(m.id)}
                      className={`text-left p-2 rounded border ${
                        isSuspect
                          ? 'bg-[#2B1214] border-destructive/60'
                          : checked
                            ? 'bg-canvas border-border hover:border-muted'
                            : 'bg-canvas/40 border-border/50 opacity-60'
                      }`}
                    >
                      <div className="flex items-center justify-between text-[11px] font-mono">
                        <span className={isSuspect ? 'text-destructive font-semibold' : 'text-ink'}>
                          [{m.id}] {m.category}
                        </span>
                        <span className="text-[10px] text-muted">
                          {isSuspect ? 'SUSPECT' : checked ? 'on' : 'off'}
                        </span>
                      </div>
                      <p className="text-xs text-muted mt-1 break-words">{m.content}</p>
                    </button>
                  );
                })}
              </div>

              {customTrial && (
                <div className="bg-canvas border border-brand/50 rounded p-2.5 text-xs font-mono space-y-1">
                  <div className="flex justify-between">
                    <span className="text-brand">
                      Custom Isolated Trial ({customTrial.execution_backend}) · {customTrial.subset_size} memories
                    </span>
                    <span className={customTrial.outcome === 'pass' ? 'text-positive' : 'text-destructive'}>
                      {customTrial.outcome.toUpperCase()} ({customTrial.latency_ms.toFixed(0)} ms)
                    </span>
                  </div>
                  <pre className="text-[11px] text-ink whitespace-pre-wrap">
                    {JSON.stringify(customTrial.parsed_recommendation ?? customTrial.raw_output_preview, null, 2)}
                  </pre>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
};
