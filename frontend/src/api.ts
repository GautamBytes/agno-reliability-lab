import type {
  FlightFixturePayload,
  HealthInfo,
  IncidentResponse,
  MemoryDebugReport,
  MemoryTrialResult,
  PlaybackResult,
  RegressionReport,
  SlackBenchmarkReport,
} from './types';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  });
  if (!res.ok) {
    const raw = await res.text();
    let detail = `HTTP ${res.status}`;
    try {
      const body = JSON.parse(raw);
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body);
    } catch {
      detail = raw.slice(0, 240) || detail;
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export type Workflow = 'webhook' | 'inventory';

export const api = {
  health: () => requestJson<HealthInfo>('/api/health'),
  incident: () => requestJson<IncidentResponse>('/api/incident'),
  reset: () => requestJson<{ status: string; removed_runtime_files: string[] }>('/api/reset', { method: 'POST' }),

  // Task 1
  getFlightFixture: (workflow: Workflow = 'webhook') => requestJson<FlightFixturePayload>(`/api/flight-recorder/fixture?workflow=${workflow}`),
  recordLiveFlight: (asyncMode: boolean, isCounterfactual: boolean) =>
    requestJson<FlightFixturePayload>('/api/flight-recorder/record', {
      method: 'POST',
      body: JSON.stringify({ async_mode: asyncMode, is_counterfactual: isCounterfactual, seed: 42 }),
    }),
  runPassivePlayback: (workflow: Workflow = 'webhook') => requestJson<PlaybackResult>(`/api/flight-recorder/playback?workflow=${workflow}`, { method: 'POST' }),
  runFlightRegression: (mutate: boolean, asyncMode = false, workflow: Workflow = 'webhook') =>
    requestJson<{ mutation_applied: string; report: RegressionReport }>(`/api/flight-recorder/regress?workflow=${workflow}`, {
      method: 'POST',
      body: JSON.stringify({ mutate, async_mode: asyncMode }),
    }),

  // Task 2
  getSlackReport: (view: 'baseline' | 'reviewed' = 'reviewed') =>
    requestJson<SlackBenchmarkReport>(`/api/slack/report?view=${view}`),
  scoreSlackLive: (text: string, speaker = 'user_dev') =>
    requestJson<Record<string, unknown>>('/api/slack/score-live', {
      method: 'POST',
      body: JSON.stringify({ text, speaker }),
    }),
  getReviewQueue: (split = 'locked_test', limit = 15, offset = 0) =>
    requestJson<{ total_matching: number; items: Array<Record<string, unknown>> }>(
      `/api/slack/review-queue?split=${encodeURIComponent(split)}&limit=${limit}&offset=${offset}`
    ),
  submitHumanReview: (
    sampleId: string,
    label: 'needs_reply' | 'no_reply' | 'ambiguous',
    rationale: string,
    reviewer: string
  ) =>
    requestJson<{ status: string; review: Record<string, unknown> }>('/api/slack/review', {
      method: 'POST',
      body: JSON.stringify({ sample_id: sampleId, label, rationale, reviewer }),
    }),

  // Task 3
  listMemoryReports: () => requestJson<{ reports: Record<string, MemoryDebugReport> }>('/api/memory/reports'),
  runMemoryDebug: (
    scenario: 'single_cause' | 'rollback' | 'interacting_pair' | 'clean_control' | 'noisy_control',
    mode: 'recorded' | 'live_mlx' | 'deterministic_double',
    controls = 5,
    budget = 48,
    signal?: AbortSignal
  ) =>
    requestJson<{ source_mode: string; artifact_file?: string; position_check?: MemoryDebugReport['position_check'] | null; report: MemoryDebugReport }>('/api/memory/run', {
      method: 'POST',
      body: JSON.stringify({ scenario, mode, controls, budget, seed: 42 }),
      signal,
    }),
  runMemoryTrial: (
    scenario: 'single_cause' | 'rollback' | 'interacting_pair' | 'clean_control',
    subsetIds: string[],
    mode: 'live_mlx' | 'deterministic_double',
    signal?: AbortSignal
  ) =>
    requestJson<{ trial: MemoryTrialResult }>('/api/memory/trial', {
      method: 'POST',
      body: JSON.stringify({ scenario, subset_ids: subsetIds, mode, seed: 42 }),
      signal,
    }),
};
