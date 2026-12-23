import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlertCircle, ChevronDown, ChevronUp, ClipboardCheck, Radio, SlidersHorizontal } from 'lucide-react';
import { api } from '../api';
import type { SlackBenchmarkReport, SlackLockedRecord } from '../types';

interface Props {
  resetNonce: number;
  onIncidentGateStatus?: (skipped: boolean) => void;
}

const PAGE_SIZE = 25;
const formatScore = (score: number) => Number(score.toFixed(6)).toString();
const kindLabel = {
  missed_request: 'Missed request',
  unnecessary_call: 'Unnecessary call',
  ambiguous: 'Ambiguous',
};
type ReviewPage = { offset: number; total: number; items: Array<Record<string, unknown>> };

export const SlackRoutingTab: React.FC<Props> = (props) => <RoutingView key={props.resetNonce} {...props} />;

const RoutingView: React.FC<Props> = ({ onIncidentGateStatus }) => {
  const request = useRef(0);
  const [viewMode, setViewMode] = useState<'reviewed' | 'baseline'>('reviewed');
  const [report, setReport] = useState<SlackBenchmarkReport | null>(null);
  const [scoreMode, setScoreMode] = useState<'calibrated' | 'raw_uncalibrated'>('raw_uncalibrated');
  const [threshold, setThreshold] = useState<number>(0.9);
  const [filterKind, setFilterKind] = useState<'missed_request' | 'unnecessary_call' | 'all_errors' | 'ambiguous'>(
    'missed_request',
  );
  const [selectedErrorId, setSelectedErrorId] = useState<string | null>(null);
  const [showErrorTable, setShowErrorTable] = useState<boolean>(false);
  const [showDetails, setShowDetails] = useState<boolean>(false);

  // Live scoring state
  const [liveInput, setLiveInput] = useState<string>('Thanks, but production still fails.');
  const [liveResult, setLiveResult] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Reviewer workflow
  const [showReviewer, setShowReviewer] = useState(false);
  const [page, setPage] = useState<ReviewPage>({ offset: 0, total: 0, items: [] });
  const reviewQueue = page.items;
  const [reviewBusy, setReviewBusy] = useState(false);
  const [reviewIdx, setReviewIdx] = useState(0);
  const [reviewNote, setReviewNote] = useState('');
  const [reviewSavedMsg, setReviewSavedMsg] = useState<string | null>(null);

  const loadReport = async (view: 'reviewed' | 'baseline') => {
    setError(null);
    const id = ++request.current;
    setLoading('load');
    try {
      const data = await api.getSlackReport(view);
      if (id !== request.current) return;
      setViewMode(view);
      setReport(data);
      setSelectedErrorId(null);
      const incDemo = data.paired_incident_demo.find((p) => p.case_id === 'incident_followup');
      if (incDemo && onIncidentGateStatus) {
        onIncidentGateStatus(incDemo.stock_0_90_skipped);
      }
    } catch (e) {
      if (id === request.current) setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (id === request.current) setLoading(null);
    }
  };

  useEffect(() => {
    void loadReport('reviewed');
    return () => {
      request.current++;
    };
  }, []);

  const handleViewSwitch = (view: 'reviewed' | 'baseline') => {
    if (!loading && !reviewBusy) void loadReport(view);
  };

  const handleScoreLive = async () => {
    setError(null);
    setLiveResult(null);
    setLoading('score_live');
    try {
      const res = await api.scoreSlackLive(liveInput);
      setLiveResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(null);
    }
  };

  const loadPage = async (offset: number) => {
    setError(null);
    setReviewBusy(true);
    try {
      const q = await api.getReviewQueue('locked_test', PAGE_SIZE, offset);
      setPage({ offset, items: q.items, total: q.total_matching });
      setReviewIdx(0);
      setReviewNote('');
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setReviewBusy(false);
    }
  };

  const openReviewer = () => {
    setShowReviewer(!showReviewer);
    if (!showReviewer && !page.items.length) void loadPage(0);
  };

  const submitReview = async (label: SlackLockedRecord['label']) => {
    const current = reviewQueue[reviewIdx];
    if (!current || reviewBusy || loading) return;
    setReviewSavedMsg(null);
    setReviewBusy(true);
    setError(null);
    try {
      await api.submitHumanReview(String(current.sample_id), label, reviewNote, 'local_reviewer');
      setReviewSavedMsg(`Saved reply ${page.offset + reviewIdx + 1} as ${label.replace('_', ' ')}.`);
      setReviewNote('');
      setPage((prev) => ({
        ...prev,
        items: prev.items.map((item) =>
          item.sample_id === current.sample_id ? { ...item, label, label_source: 'human_reviewed' } : item,
        ),
      }));
      if (reviewIdx + 1 < reviewQueue.length) setReviewIdx(reviewIdx + 1);
      else if (page.offset + reviewQueue.length < page.total) await loadPage(page.offset + PAGE_SIZE);
      await loadReport('reviewed');
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setReviewBusy(false);
    }
  };

  // Recompute live threshold counts, chart points, and inspectable examples strictly from active snapshot records
  const sliderData = useMemo(() => {
    if (!report) return null;
    const records = report.locked_test_records;
    const binary = records.filter((r) => r.label === 'needs_reply' || r.label === 'no_reply');
    const ambiguous = records.filter((r) => r.label === 'ambiguous');

    const evalAt = (t: number) => {
      let tp = 0;
      let fn = 0;
      let tn = 0;
      let fp = 0;
      for (const r of binary) {
        const score = scoreMode === 'calibrated' ? r.calibrated_p_no_reply : r.raw_p_no_uncalibrated;
        const skipped = r.gate_error ? false : score >= t;
        if (r.label === 'needs_reply') {
          if (skipped) fn += 1;
          else tp += 1;
        } else {
          if (skipped) tn += 1;
          else fp += 1;
        }
      }
      const nNeeds = tp + fn;
      const nNo = tn + fp;
      return {
        t,
        tp,
        fn,
        tn,
        fp,
        nNeeds,
        nNo,
        missedRate: nNeeds ? fn / nNeeds : 0,
        avoidedRate: nNo ? tn / nNo : 0,
        unnecessaryRate: nNo ? fp / nNo : 0,
      };
    };

    const current = evalAt(threshold);
    // Rank cutoffs so tied scores stay together and the near-1 tail remains inspectable.
    const scores = binary
      .filter((r) => !r.gate_error)
      .map((r) => (scoreMode === 'calibrated' ? r.calibrated_p_no_reply : r.raw_p_no_uncalibrated));
    const cutoffs = [
      ...new Set([0, ...scores, 1, scoreMode === 'calibrated' ? report.tuning_selection.tuned_threshold : 0.9]),
    ].sort((a, b) => a - b);
    const curvePoints = cutoffs.map(evalAt);
    const rank = cutoffs.findIndex((t) => t >= threshold);

    const errors: Array<SlackLockedRecord & { row_kind: keyof typeof kindLabel; score_used: number }> = [];
    for (const r of binary) {
      const score = scoreMode === 'calibrated' ? r.calibrated_p_no_reply : r.raw_p_no_uncalibrated;
      const skipped = r.gate_error ? false : score >= threshold;
      if (r.label === 'needs_reply' && skipped) {
        errors.push({ ...r, row_kind: 'missed_request', score_used: score });
      } else if (r.label === 'no_reply' && !skipped) {
        errors.push({ ...r, row_kind: 'unnecessary_call', score_used: score });
      }
    }

    const ambRows = ambiguous.map((r) => ({
      ...r,
      row_kind: 'ambiguous' as const,
      score_used: scoreMode === 'calibrated' ? r.calibrated_p_no_reply : r.raw_p_no_uncalibrated,
    }));

    const filteredRows =
      filterKind === 'ambiguous'
        ? ambRows
        : filterKind === 'all_errors'
          ? errors
          : errors.filter((x) => x.row_kind === filterKind);

    const options = showErrorTable ? filteredRows : errors;
    const featured =
      options.find((e) => e.sample_id === selectedErrorId) ??
      options.find((e) => e.text.length <= 120 && e.text.trim().endsWith('?')) ??
      options[0] ??
      null;

    return {
      current,
      curvePoints,
      rank,
      cutoffs,
      errors,
      filteredRows,
      ambiguousCount: ambiguous.length,
      featured,
    };
  }, [report, scoreMode, threshold, filterKind, selectedErrorId]);

  if (loading === 'load' && !report) {
    return (
      <div className="bg-surface border border-border rounded-card p-4 text-xs text-muted">
        Loading measured Slack routing benchmark...
      </div>
    );
  }

  const chartW = 540,
    chartH = 124,
    padL = 39,
    padR = 14,
    padT = 9,
    padB = 21;
  const xForRank = (rank: number) =>
    padL + (rank / Math.max(1, (sliderData?.cutoffs.length ?? 2) - 1)) * (chartW - padL - padR);
  const yForRate = (rate: number) => padT + (1 - rate) * (chartH - padT - padB);
  const pathFor = (field: 'missedRate' | 'avoidedRate') =>
    sliderData?.curvePoints
      .map((pt, i) => `${i ? 'H' : 'M'}${xForRank(i).toFixed(1)}${i ? ' V' : ' '}${yForRate(pt[field]).toFixed(1)}`)
      .join(' ');
  const tuned = report?.locked_test_policies.tuned_policy;
  const stock = report?.locked_test_policies.stock_0_90;
  const updateThreshold = (value: number) => {
    if (Number.isFinite(value)) {
      setThreshold(Math.min(1, Math.max(0, value)));
      setSelectedErrorId(null);
    }
  };

  return (
    <div className="space-y-3">
      {/* Compact Header + Live Score + View Toggle */}
      <div className="bg-surface border border-border rounded-card p-3.5 space-y-2.5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-semibold text-ink">Slack routing</h2>
            <span className="font-mono text-[11px] px-1.5 py-0.5 rounded bg-[#2B1F0B] text-caution border border-caution/40">
              Local Qwen 3B · proxy data
            </span>
            <span className="font-mono text-[11px] px-1.5 py-0.5 rounded bg-elevated border border-border text-muted">
              {report?.counts.total_scored ?? 0} replies · {report?.reviewed_in_locked_test ?? 0} human labels in
              test
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <div className="inline-flex rounded border border-border bg-canvas p-0.5 text-[11px] font-mono">
              <button
                type="button"
                onClick={() => handleViewSwitch('reviewed')}
                className={`px-2 py-0.5 rounded ${viewMode === 'reviewed' ? 'bg-elevated text-ink' : 'text-muted'}`}
              >
                Reviewed View
              </button>
              <button
                type="button"
                onClick={() => handleViewSwitch('baseline')}
                className={`px-2 py-0.5 rounded ${viewMode === 'baseline' ? 'bg-elevated text-ink' : 'text-muted'}`}
              >
                Locked Baseline
              </button>
            </div>
            <a
              href="/api/slack/blind-review"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center px-2.5 py-1 rounded bg-elevated border border-border text-xs text-ink hover:bg-border/60"
            >
              Blind review · 50 ↗
            </a>
            <button
              type="button"
              onClick={openReviewer}
              aria-expanded={showReviewer}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-elevated border border-border text-xs text-ink hover:bg-border/60"
            >
              <ClipboardCheck className="w-3.5 h-3.5 text-brand" />
              {showReviewer ? 'Close Reviewer' : 'Review Labels'}
            </button>
          </div>
        </div>

        <div className="flex flex-col sm:flex-row gap-2">
          <input
            type="text"
            aria-label="Test untagged follow-up reply"
            value={liveInput}
            disabled={loading === 'score_live'}
            onChange={(e) => {
              setLiveInput(e.target.value);
              setLiveResult(null);
            }}
            className="flex-1 bg-canvas border border-border rounded-md px-2.5 py-1.5 text-xs text-ink font-mono"
          />
          <button
            type="button"
            onClick={handleScoreLive}
            disabled={loading !== null || reviewBusy || !liveInput.trim()}
            className="inline-flex items-center justify-center gap-1.5 px-3.5 py-1.5 rounded-md bg-brand text-brandInk text-xs font-semibold hover:bg-brand/90 disabled:opacity-50 shrink-0"
          >
            <Radio className="w-3.5 h-3.5" />
            {loading === 'score_live' ? 'Scoring Local MLX...' : 'Score Follow-up Live (MLX)'}
          </button>
        </div>

        {liveResult &&
          (liveResult.gate_error || liveResult.bypassed_max_chars ? (
            <p role="status" className="text-xs text-caution">
              Would call the agent without a score ·{' '}
              {liveResult.gate_error ? 'gate failed' : 'message exceeds the gate length limit'}
            </p>
          ) : (
            <div className="bg-canvas border border-brand/50 rounded p-2.5 text-xs font-mono flex flex-wrap items-center justify-between gap-2">
              <span className="text-brand">LIVE MLX ({Number(liveResult.gate_latency_ms).toFixed(0)} ms):</span>
              <span className="text-ink">raw P(no)={Number(liveResult.p_no_uncalibrated).toFixed(4)}</span>
              <span className="text-muted">margin={Number(liveResult.logit_margin_yes_minus_no).toFixed(2)}</span>
              <span className={liveResult.stock_0_90_skipped ? 'text-caution' : 'text-positive'}>
                Stock 0.90: {liveResult.stock_0_90_skipped ? 'SKIP (counterfactual if forced)' : 'WAKE'}
              </span>
            </div>
          ))}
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

      {showReviewer && !reviewQueue.length && (
        <p role="status" className="text-xs text-muted">
          {reviewBusy ? 'Loading review…' : 'No replies loaded.'}
        </p>
      )}
      {showReviewer && reviewQueue[reviewIdx] && (
        <fieldset
          disabled={reviewBusy || !!loading}
          className="min-w-0 bg-surface border border-brand/50 rounded-card p-3.5 space-y-2.5 text-xs"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <strong>
              Review reply {page.offset + reviewIdx + 1} / {page.total}
            </strong>
            <span className="text-muted">
              Judge from earlier messages only ·{' '}
              {reviewQueue[reviewIdx].label_source === 'human_reviewed' ? 'Previously reviewed' : 'Awaiting review'}
            </span>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                className="text-ink disabled:text-muted disabled:opacity-50"
                disabled={!page.offset}
                onClick={() => void loadPage(page.offset - PAGE_SIZE)}
              >
                Previous page
              </button>
              <label>
                Reply{' '}
                <select
                  className="bg-canvas rounded py-1"
                  value={reviewIdx}
                  onChange={(e) => {
                    setReviewIdx(+e.target.value);
                    setReviewNote('');
                  }}
                >
                  {reviewQueue.map((item, i) => (
                    <option value={i} key={String(item.sample_id)}>
                      {page.offset + i + 1}
                    </option>
                  ))}
                </select>
              </label>
              <button
                type="button"
                className="text-ink disabled:text-muted disabled:opacity-50"
                disabled={page.offset + reviewQueue.length >= page.total}
                onClick={() => void loadPage(page.offset + PAGE_SIZE)}
              >
                Next page
              </button>
            </div>
          </div>
          <div className="bg-canvas border border-border rounded p-2 space-y-1 max-h-28 overflow-y-auto [overflow-wrap:anywhere]">
            {(reviewQueue[reviewIdx].prior_thread as Array<{ speaker: string; text: string }>).map((t, i) => (
              <div key={i}>
                <span className="font-mono text-[11px] text-muted">[{t.speaker}]: </span>
                <span className="text-ink/85">{t.text}</span>
              </div>
            ))}
          </div>
          <div className="bg-elevated border border-border rounded p-2">
            <span className="font-mono text-[11px] text-brand">
              New [{String(reviewQueue[reviewIdx].speaker)}]:{' '}
            </span>
            <span className="text-ink [overflow-wrap:anywhere]">{String(reviewQueue[reviewIdx].text)}</span>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={reviewNote}
              onChange={(e) => setReviewNote(e.target.value)}
              aria-label="Review rationale"
              placeholder="Optional short rationale…"
              className="flex-1 min-w-[160px] bg-canvas border border-border rounded px-2 py-1 text-xs text-ink"
            />
            <button
              type="button"
              onClick={() => submitReview('needs_reply')}
              className="px-2.5 py-1 rounded bg-[#0F291A] text-positive border border-positive/40 font-mono text-[11px]"
            >
              Needs Reply
            </button>
            <button
              type="button"
              onClick={() => submitReview('no_reply')}
              className="px-2.5 py-1 rounded bg-elevated text-ink border border-border font-mono text-[11px]"
            >
              No Reply
            </button>
            <button
              type="button"
              onClick={() => submitReview('ambiguous')}
              className="px-2.5 py-1 rounded bg-[#2B1F0B] text-caution border border-caution/40 font-mono text-[11px]"
            >
              Ambiguous
            </button>
          </div>
          {reviewSavedMsg && (
            <div role="status" className="text-positive">
              {reviewSavedMsg}
            </div>
          )}
        </fieldset>
      )}

      {report && sliderData && tuned && stock && (
        <>
          <section
            aria-label="Held-out policy comparison"
            className="rounded-card border border-border bg-surface px-3.5 py-3 space-y-2"
          >
            <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
              <h3 className="text-sm font-semibold text-ink">
                {tuned.n_binary === 0
                  ? 'No binary labels available'
                  : !tuned.tn_avoided_calls && !tuned.fn_missed_requests
                    ? `Tuning saved 0 calls and added ${(tuned.gate_overhead.mean_latency_ms / 1000).toFixed(2)}s per decision`
                    : `Tuned routing avoided ${tuned.tn_avoided_calls} unnecessary calls and missed ${tuned.fn_missed_requests} requests`}
              </h3>
              <span className="text-xs text-muted">
                Held out · {stock.n_binary} scored + {stock.n_ambiguous_excluded} ambiguous ·{' '}
                {report.dataset_manifest.split_thread_counts.locked_test} threads
              </span>
            </div>
            <div className="grid gap-2 md:grid-cols-3">
              {(['stock_0_90', 'tuned_policy', 'always_run'] as const).map((k) => {
                const m = report.locked_test_policies[k];
                const name =
                  k === 'stock_0_90'
                    ? 'Raw · 0.90'
                    : k === 'tuned_policy'
                      ? `Tuned · ${m.threshold.toFixed(2)}`
                      : 'Always run';
                return (
                  <div
                    key={k}
                    className="bg-canvas rounded-md border border-border py-2 px-3 text-xs text-muted tabular-nums"
                  >
                    <div className="flex flex-wrap justify-between gap-1">
                      <strong className="text-ink">{name}</strong>
                      <span>
                        {k === 'always_run'
                          ? 'No gate'
                          : `${(m.gate_overhead.mean_latency_ms / 1000).toFixed(2)}s · ${m.gate_overhead.mean_input_tokens.toFixed(0)} input tokens`}
                      </span>
                    </div>
                    <p className="my-1">
                      <strong
                        className={`text-xl tracking-tight ${m.fn_missed_requests ? 'text-destructive' : 'text-ink'}`}
                      >
                        {m.fn_missed_requests} / {m.n_needs_reply}
                      </strong>{' '}
                      requests missed
                    </p>
                    <div className="flex justify-between flex-wrap gap-1">
                      <span>
                        {m.fp_unnecessary_calls}/{m.n_no_reply} unnecessary calls
                      </span>
                      <span>
                        {m.n_needs_reply
                          ? `95% CI ${m.bootstrap_ci95.missed_request_rate_ci95.map((x) => (100 * x).toFixed(1)).join('–')}%`
                          : 'No requests'}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
            <div className="lg:col-span-7 min-w-0 bg-surface border border-border rounded-card p-3.5 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-sm text-ink font-medium">
                  <SlidersHorizontal className="w-3.5 h-3.5 text-brand" />
                  <span>Threshold Trade-Off (Measured Locked Test)</span>
                </div>
                <div className="flex items-center gap-1 text-[11px] font-mono">
                  <button
                    type="button"
                    aria-pressed={scoreMode === 'raw_uncalibrated'}
                    onClick={() => {
                      setScoreMode('raw_uncalibrated');
                      updateThreshold(0.9);
                    }}
                    className={`px-2 py-0.5 rounded border ${
                      scoreMode === 'raw_uncalibrated'
                        ? 'bg-[#2B1F0B] border-caution text-caution'
                        : 'bg-canvas border-border text-muted'
                    }`}
                  >
                    Raw scores
                  </button>
                  <button
                    type="button"
                    aria-pressed={scoreMode === 'calibrated'}
                    onClick={() => {
                      setScoreMode('calibrated');
                      updateThreshold(report.tuning_selection.tuned_threshold);
                    }}
                    className={`px-2 py-0.5 rounded border ${
                      scoreMode === 'calibrated'
                        ? 'bg-elevated border-brand text-ink'
                        : 'bg-canvas border-border text-muted'
                    }`}
                  >
                    Calibrated
                  </button>
                </div>
              </div>

              <div
                className="flex flex-wrap items-center gap-x-5 text-xs font-medium tabular-nums"
                aria-live="polite"
              >
                <span className="text-destructive">
                  ● Missed {sliderData.current.fn}/{sliderData.current.nNeeds}
                </span>
                <span className="text-positive">
                  ◆ Correctly skipped {sliderData.current.tn}/{sliderData.current.nNo}
                </span>
                <span className="text-muted">
                  Unnecessary {sliderData.current.fp}/{sliderData.current.nNo}
                </span>
              </div>
              <div className="relative">
                <svg
                  viewBox={`0 0 ${chartW} ${chartH}`}
                  role="img"
                  aria-label="Missed request rate and correctly skipped no-reply rate by ordered cutoff. Higher cutoffs run the agent more often."
                  className="w-full max-h-[132px] cursor-pointer"
                  onClick={(event) => {
                    const location = event.currentTarget.getScreenCTM();
                    if (!location) return;
                    const x = new DOMPoint(event.clientX, event.clientY).matrixTransform(location.inverse()).x;
                    const ratio = Math.min(1, Math.max(0, (x - padL) / (chartW - padL - padR)));
                    updateThreshold(sliderData.cutoffs[Math.round(ratio * (sliderData.cutoffs.length - 1))]);
                  }}
                >
                  {[0, 0.5, 1].map((r) => (
                    <g key={r}>
                      <line
                        x1={padL}
                        y1={yForRate(r)}
                        x2={chartW - padR}
                        y2={yForRate(r)}
                        stroke="#393943"
                        strokeDasharray="2 3"
                      />
                      <text x={padL - 6} y={yForRate(r) + 4} textAnchor="end" fill="#B4B4BE" fontSize="11">
                        {Math.round(r * 100)}%
                      </text>
                    </g>
                  ))}
                  {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
                    const rank = Math.round(fraction * (sliderData.cutoffs.length - 1));
                    return (
                      <text
                        key={rank}
                        x={xForRank(rank)}
                        y={chartH - 4}
                        textAnchor={fraction === 1 ? 'end' : fraction === 0 ? 'start' : 'middle'}
                        fill="#B4B4BE"
                        fontSize="11"
                        fontFamily="monospace"
                      >
                        {formatScore(sliderData.cutoffs[rank])}
                      </text>
                    );
                  })}
                  {!!sliderData.current.nNo && (
                    <path
                      d={pathFor('avoidedRate')}
                      fill="none"
                      stroke="#4ADE80"
                      strokeWidth="2.3"
                      strokeDasharray="6 3"
                    />
                  )}
                  {!!sliderData.current.nNeeds && (
                    <path d={pathFor('missedRate')} fill="none" stroke="#F87171" strokeWidth="2.3" />
                  )}
                  <g transform={`translate(${xForRank(sliderData.rank)},0)`}>
                    <line y1={padT} y2={chartH - padB} stroke="#FAFAFA" strokeDasharray="3 2" />
                    {!!sliderData.current.nNo && (
                      <path
                        d="M0,-6 L6,0 L0,6 L-6,0 Z"
                        transform={`translate(0,${yForRate(sliderData.current.avoidedRate)})`}
                        fill="#4ADE80"
                        stroke="#111113"
                      />
                    )}
                    {!!sliderData.current.nNeeds && (
                      <circle
                        cy={yForRate(sliderData.current.missedRate)}
                        r="4.4"
                        fill="#F87171"
                        stroke="#111113"
                      />
                    )}
                  </g>
                </svg>
              </div>
              <div className="flex flex-wrap items-center gap-x-3 gap-y-2 text-xs">
                <label htmlFor="slack-threshold-value" className="text-muted">
                  Skip if P(no reply) ≥
                </label>
                <input
                  key={threshold}
                  id="slack-threshold-value"
                  type="number"
                  min={0}
                  max={1}
                  step="any"
                  defaultValue={threshold}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') e.currentTarget.blur();
                  }}
                  onBlur={(e) => {
                    if (e.currentTarget.validity.valid && e.currentTarget.value)
                      updateThreshold(e.currentTarget.valueAsNumber);
                    else e.currentTarget.value = String(threshold);
                  }}
                  className="rounded border border-border px-1.5 py-1 font-mono bg-canvas text-ink w-28"
                />
                <input
                  id="slack-threshold-slider"
                  type="range"
                  min={0}
                  max={sliderData.cutoffs.length - 1}
                  step={1}
                  value={sliderData.rank}
                  aria-label="Ranked no-reply cutoff"
                  aria-valuetext={String(threshold)}
                  onChange={(e) => updateThreshold(sliderData.cutoffs[e.target.valueAsNumber])}
                  className="flex-1 min-w-32 agno-slider"
                />
              </div>
              <p className="text-[11px] text-muted">
                Cutoffs are spaced by rank to separate clustered scores. Drag or enter an exact value.
              </p>
            </div>

            <div className="lg:col-span-5 min-w-0 bg-surface border border-border rounded-card p-3.5 flex flex-col justify-between gap-2">
              <div className="flex items-center justify-between gap-2 text-sm">
                <h3 className="text-ink font-medium">Inspect a decision</h3>
                {sliderData.featured && (
                  <span
                    className={`text-xs ${sliderData.featured.row_kind === 'missed_request' ? 'text-destructive' : 'text-caution'}`}
                  >
                    {kindLabel[sliderData.featured.row_kind]}
                  </span>
                )}
              </div>

              {sliderData.featured ? (
                <div key={sliderData.featured.sample_id} className="space-y-2 text-xs [overflow-wrap:anywhere]">
                  <div className="text-muted flex flex-wrap justify-between gap-1">
                    <span>
                      {sliderData.featured.repo} ·{' '}
                      {sliderData.featured.label_source === 'human_reviewed' ? 'Human label' : 'Automated label'}
                    </span>
                    <span className="font-mono">
                      Δ {sliderData.featured.logit_margin_yes_minus_no.toFixed(2)} nats
                    </span>
                  </div>
                  <blockquote className="border-l-2 border-brand pl-3 text-sm text-ink max-h-[60px] overflow-auto">
                    {sliderData.featured.text}
                  </blockquote>
                  <div className="flex flex-wrap gap-x-2 text-muted">
                    {sliderData.featured.gate_error ? (
                      'Gate error · agent runs'
                    ) : (
                      <>
                        P(no reply){' '}
                        <b className="text-ink font-mono">
                          {formatScore(sliderData.featured.score_used)}{' '}
                          {sliderData.featured.score_used >= threshold ? '≥' : '<'} {formatScore(threshold)}
                        </b>
                        → {sliderData.featured.score_used >= threshold ? 'Skip' : 'Run agent'}
                      </>
                    )}
                    <span>· Label {sliderData.featured.label.replaceAll('_', ' ')}</span>
                  </div>
                  <details>
                    <summary className="cursor-pointer text-muted">
                      Prior messages ({sliderData.featured.prior_thread.length})
                    </summary>
                    <div className="mt-2 space-y-2 text-muted max-h-40 overflow-auto">
                      {sliderData.featured.prior_thread.map((message, i) => (
                        <p key={i}>
                          <b className="text-ink">{message.speaker}</b> {message.text}
                        </p>
                      ))}
                    </div>
                  </details>
                </div>
              ) : (
                <p className="text-xs text-muted">
                  {showErrorTable ? 'No cases match this filter.' : 'No errors at this cutoff.'}
                </p>
              )}
              <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-border text-xs">
                <button
                  type="button"
                  aria-expanded={showErrorTable}
                  onClick={() => {
                    setShowErrorTable(!showErrorTable);
                    setFilterKind('all_errors');
                    setSelectedErrorId(null);
                  }}
                  className="inline-flex items-center gap-1 text-brand hover:underline"
                >
                  {showErrorTable
                    ? 'Hide cases'
                    : `Browse errors (${sliderData.errors.length}) & ambiguous (${sliderData.ambiguousCount})`}
                  {showErrorTable ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                </button>
                <button
                  type="button"
                  aria-expanded={showDetails}
                  onClick={() => setShowDetails(!showDetails)}
                  className="inline-flex items-center gap-1 text-muted hover:text-ink"
                >
                  {showDetails ? 'Hide diagnostics' : 'Bias diagnosis & provenance'}
                </button>
              </div>
            </div>
          </div>

          {/* Collapsible Full Error Table */}
          {showErrorTable && (
            <div className="bg-surface border border-border rounded-card p-3.5 space-y-2.5">
              <div className="flex flex-wrap items-center gap-1.5 text-xs font-mono">
                {(
                  [
                    ['missed_request', `Missed Requests (${sliderData.current.fn})`],
                    ['unnecessary_call', `Unnecessary Calls (${sliderData.current.fp})`],
                    ['all_errors', `All Errors (${sliderData.errors.length})`],
                    ['ambiguous', `Ambiguous Excluded (${sliderData.ambiguousCount})`],
                  ] as const
                ).map(([k, lbl]) => (
                  <button
                    key={k}
                    type="button"
                    aria-pressed={filterKind === k}
                    onClick={() => {
                      setFilterKind(k);
                      setSelectedErrorId(null);
                    }}
                    className={`px-2 py-1 rounded border ${
                      filterKind === k ? 'bg-elevated border-brand text-ink' : 'bg-canvas border-border text-muted'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>

              <div className="overflow-x-auto max-h-64 overflow-y-auto border border-border rounded">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="sticky top-0 bg-elevated">
                    <tr className="border-b border-border text-[11px] font-mono text-muted uppercase">
                      <th className="py-1.5 px-2.5">Kind</th>
                      <th className="py-1.5 px-2.5">Repo · Source</th>
                      <th className="py-1.5 px-2.5">Reply</th>
                      <th className="py-1.5 px-2.5">Score</th>
                      <th className="py-1.5 px-2.5">Margin</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border/70">
                    {sliderData.filteredRows.map((row) => (
                      <tr
                        key={row.sample_id}
                        onClick={() => setSelectedErrorId(row.sample_id)}
                        className={`cursor-pointer hover:bg-elevated/50 ${
                          selectedErrorId === row.sample_id ? 'bg-elevated' : ''
                        }`}
                      >
                        <td className="py-1.5 px-2.5 font-mono text-[11px] whitespace-nowrap">
                          <span
                            className={
                              row.row_kind === 'missed_request'
                                ? 'text-destructive'
                                : row.row_kind === 'unnecessary_call'
                                  ? 'text-caution'
                                  : 'text-muted'
                            }
                          >
                            {kindLabel[row.row_kind]}
                          </span>
                        </td>
                        <td className="py-1.5 px-2.5 font-mono text-[11px] text-muted whitespace-nowrap">
                          {row.repo} · {row.label_source}
                        </td>
                        <td className="py-1.5 px-2.5 text-ink max-w-md">
                          <button
                            type="button"
                            className="block w-full truncate text-left"
                            aria-pressed={selectedErrorId === row.sample_id}
                          >
                            {row.text}
                          </button>
                        </td>
                        <td className="py-1.5 px-2.5 font-mono text-ink whitespace-nowrap">
                          {formatScore(row.score_used)}
                        </td>
                        <td className="py-1.5 px-2.5 font-mono text-muted whitespace-nowrap">
                          {row.logit_margin_yes_minus_no.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Collapsible Diagnostics: Bias Diagnosis (Tuning-Only), Paired Incident, Downstream Samples, Provenance */}
          {showDetails && (
            <div className="space-y-3">
              <div className="rounded-card border border-border bg-surface p-3 text-sm space-y-1">
                <p>{report.verdict}</p>
                <p className="text-xs text-muted">
                  Loss per binary reply counts each missed request five times and each unnecessary call once. 95%
                  intervals resample whole threads.
                </p>
                <p className="text-xs text-muted">
                  Stock {stock.weighted_loss_5x_miss.toFixed(4)} · Tuned {tuned.weighted_loss_5x_miss.toFixed(4)} ·
                  Always run {report.locked_test_policies.always_run.weighted_loss_5x_miss.toFixed(4)}
                </p>
              </div>
              {report.bias_diagnosis_v2 && (
                <div className="bg-surface border border-border rounded-card p-3.5 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-xs font-mono uppercase tracking-wider text-ink">
                      YES/NO Prior Bias Diagnosis (Tuning Split Only · Locked Test Untouched)
                    </h3>
                    <span className="text-[11px] font-mono text-muted">
                      {report.bias_diagnosis_v2.second_model_status}
                    </span>
                  </div>
                  <p className="text-xs text-muted">{report.bias_diagnosis_v2.summary}</p>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse text-xs font-mono">
                      <thead>
                        <tr className="border-b border-border text-[11px] text-muted uppercase">
                          <th className="py-1.5 pr-3">Arm</th>
                          <th className="py-1.5 px-2">Model</th>
                          <th className="py-1.5 px-2">Mean P(no)</th>
                          <th className="py-1.5 px-2">Margin Sep</th>
                          <th className="py-1.5 px-2">ROC-AUC</th>
                          <th className="py-1.5 pl-2">Stock 0.90 Misses</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border/60">
                        {report.bias_diagnosis_v2.arms.map((arm) => (
                          <tr key={arm.arm}>
                            <td className="py-1.5 pr-3 text-ink">{arm.arm}</td>
                            <td className="py-1.5 px-2 text-muted">{arm.model_repo.split('/').pop()}</td>
                            <td className="py-1.5 px-2 text-ink">{arm.mean_p_no_reply_uncalibrated.toFixed(3)}</td>
                            <td className="py-1.5 px-2 text-ink">{arm.margin_separation.toFixed(2)}</td>
                            <td className="py-1.5 px-2 text-positive">{arm.roc_auc_ranking.toFixed(3)}</td>
                            <td className="py-1.5 pl-2 text-destructive">
                              {arm.stock_0_90_missed_requests}/{arm.n_needs_reply} (
                              {(arm.stock_0_90_missed_rate * 100).toFixed(0)}%)
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <p className="text-[11px] text-muted">{report.bias_diagnosis_v2.caveat}</p>
                </div>
              )}

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                {report.paired_incident_demo.map((p) => (
                  <div
                    key={p.case_id}
                    className="bg-surface border border-border rounded-card p-3 text-xs space-y-1.5"
                  >
                    <div className="flex justify-between font-mono text-[11px]">
                      <span className="text-muted">{p.case_id}</span>
                      <span
                        className={
                          p.true_label === 'needs_reply' && p.stock_0_90_skipped
                            ? 'text-destructive'
                            : 'text-positive'
                        }
                      >
                        Stock 0.90: {p.stock_0_90_skipped ? 'SKIPPED' : 'WAKE'}
                      </span>
                    </div>
                    <div className="font-mono text-ink">“{p.text}”</div>
                    <div className="font-mono text-[11px] text-muted">
                      raw P(no)={p.p_no_uncalibrated.toFixed(4)} · margin={p.logit_margin_yes_minus_no.toFixed(2)} ·
                      tuned={p.tuned_policy_skipped ? 'SKIP' : 'WAKE'}
                    </div>
                  </div>
                ))}
              </div>

              <div className="bg-surface border border-border rounded-card p-3.5 text-[11px] text-muted space-y-1">
                <div className="font-mono text-ink">
                  Downstream Local Samples: {report.downstream_cost_samples.n_measured} measured (
                  {report.downstream_cost_samples.n_counterfactual_forced} forced counterfactuals) · median{' '}
                  {report.downstream_cost_samples.p50_latency_ms.toFixed(0)} ms,{' '}
                  {report.downstream_cost_samples.p50_total_tokens.toFixed(0)} tok. No cloud dollar extrapolation.
                </div>
                <p>
                  {report.dataset_manifest.proxy_notice} {report.dataset_manifest.labeling_notice}
                </p>
                <div className="font-mono text-[10px] flex flex-wrap gap-3 break-all">
                  <span>pilot: {report.dataset_manifest.split_sha256_hashes.pilot?.slice(0, 12)}</span>
                  <span>tuning: {report.dataset_manifest.split_sha256_hashes.tuning?.slice(0, 12)}</span>
                  <span>locked_test: {report.dataset_manifest.split_sha256_hashes.locked_test?.slice(0, 12)}</span>
                  <span>snapshot: {report.snapshot_sha256}</span>
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
