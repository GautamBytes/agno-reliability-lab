export interface HealthInfo {
  status: string;
  agno_version: string;
  python_version: string;
  machine: string;
  model: {
    repo_id: string;
    revision: string;
    present_locally: boolean;
  };
  artifacts: {
    task1_fixture_ready: boolean;
    task2_report_ready: boolean;
    task3_reports_ready: boolean;
  };
  synthetic_demo_notice: string;
}

export interface IncidentResponse {
  gate_skipped: boolean | null;
  incident: {
    incident_id: string;
    label: string;
    title: string;
    channel: string;
    service: string;
    environment: string;
    prior_thread: Array<{ speaker: string; text: string }>;
    followup_message: { speaker: string; text: string };
    paired_benign_message: { speaker: string; text: string };
    agent_prompt: string;
  };
  runbook_oracle: Record<string, string>;
  memories_single_cause: Array<{
    id: string;
    category: string;
    content: string;
    is_obsolete_seed: boolean;
  }>;
}

export interface PlaybackTimelineEntry {
  seq: number;
  kind: 'model_call' | 'tool_call';
  id: string;
  parent_id: string | null;
  summary: string;
  status: string;
  details: Record<string, unknown>;
}

export interface PlaybackResult {
  mode: string;
  playback_description: string;
  schema_version: string;
  agent_id: string;
  model_id: string;
  execution_mode: string;
  terminal_status: string;
  terminal_content: string;
  terminal_error: string | null;
  model_call_count: number;
  tool_call_count: number;
  total_input_tokens: number;
  total_output_tokens: number;
  redactions_applied: number;
  timeline: PlaybackTimelineEntry[];
}

export interface FlightFixturePayload {
  source_mode: string;
  fixture_path: string;
  fixture: {
    schema_version: string;
    metadata: Record<string, unknown>;
    input_prompt: string;
    registered_tools: string[];
    model_calls: Array<Record<string, unknown>>;
    tool_calls: Array<{
      step_index: number;
      tool_call_id: string;
      parent_model_call_id: string;
      tool_name: string;
      arguments: Record<string, unknown>;
      status: string;
      result: string | null;
      error: string | null;
      latency_ms: number;
    }>;
    terminal: {
      status: string;
      content: string;
      error: string | null;
      normalized_run_id: string;
      normalized_session_id: string | null;
      model_call_count: number;
      tool_call_count: number;
    };
  };
  playback: PlaybackResult;
}

export interface RegressionReport {
  mode: string;
  execution_mode: string;
  passed: boolean;
  first_mismatch: {
    kind: string;
    step_index: number;
    field_path?: string | null;
    expected: Record<string, unknown>;
    actual: Record<string, unknown>;
    message: string;
  } | null;
  halted_before_final_answer: boolean;
  model_calls_verified: number;
  tool_calls_verified: number;
  expected_model_calls: number;
  expected_tool_calls: number;
  expected_final_content: string;
  actual_final_content: string | null;
  recorded_override_final_content: string | null;
  final_answer_identical: boolean | null;
  override_final_content_matches_expected: boolean | null;
  expected_terminal_status: string;
  actual_terminal_status: string;
  live_tools_executed: number;
  trace: Array<Record<string, unknown>>;
}

export interface SlackLockedRecord {
  sample_id: string;
  thread_id: string;
  repo: string;
  license: string;
  label: 'needs_reply' | 'no_reply' | 'ambiguous';
  label_source: 'rubric_reviewed_agent' | 'human_reviewed';
  speaker: string;
  text: string;
  prior_thread: Array<{ speaker: string; text: string }>;
  raw_p_no_uncalibrated: number;
  calibrated_p_no_reply: number;
  logit_margin_yes_minus_no: number;
  exact_label_mass: number;
  gate_latency_ms: number;
  gate_input_tokens: number;
  gate_error: string | null;
}

export interface SlackPolicyMetrics {
  score_mode: string;
  threshold: number;
  n_binary: number;
  n_ambiguous_excluded: number;
  n_needs_reply: number;
  n_no_reply: number;
  tp_reply: number;
  fn_missed_requests: number;
  tn_avoided_calls: number;
  fp_unnecessary_calls: number;
  missed_request_rate: number;
  unnecessary_call_rate: number;
  avoided_no_reply_rate: number;
  weighted_loss_5x_miss: number;
  gate_error_fallbacks: number;
  gate_overhead: {
    mean_latency_ms: number;
    p50_latency_ms: number;
    p95_latency_ms: number;
    mean_input_tokens: number;
    total_gate_tokens: number;
  };
  bootstrap_ci95: {
    n_threads: number;
    n_resamples: number;
    missed_request_rate_ci95: [number, number];
    unnecessary_call_rate_ci95: [number, number];
    avoided_no_reply_rate_ci95: [number, number];
  };
}

export interface BiasDiagnosisArm {
  arm: string;
  model_repo: string;
  model_revision: string;
  n_samples: number;
  n_needs_reply: number;
  n_no_reply: number;
  mean_p_no_reply_uncalibrated: number;
  mean_margin_needs_reply: number;
  mean_margin_no_reply: number;
  margin_separation: number;
  roc_auc_ranking: number;
  stock_0_90_missed_requests: number;
  stock_0_90_missed_rate: number;
  stock_0_90_unnecessary_calls: number;
  stock_0_90_avoided_calls: number;
  mean_exact_label_mass: number;
  mean_latency_ms: number;
}

export interface SlackBenchmarkReport {
  generated_at_utc: string;
  agno_version: string;
  agno_function: string;
  stock_threshold: number;
  view_mode?: 'baseline' | 'reviewed';
  is_immutable_baseline?: boolean;
  snapshot_sha256?: string;
  human_reviewed_count?: number;
  reviewed_in_locked_test?: number;
  model: { repo: string; revision: string; raw_scores_calibrated: boolean };
  dataset_manifest: {
    proxy_notice: string;
    labeling_notice: string;
    licenses: string[];
    total_samples: number;
    total_threads: number;
    split_thread_counts: Record<string, number>;
    split_sample_counts: Record<string, number>;
    split_label_counts: Record<string, Record<string, number>>;
    split_sha256_hashes: Record<string, string>;
    thread_leakage_verified: boolean;
  };
  counts: Record<string, number>;
  paired_incident_demo: Array<{
    case_id: string;
    true_label: string;
    speaker: string;
    text: string;
    stock_0_90_skipped: boolean;
    tuned_policy_skipped: boolean;
    p_yes_uncalibrated: number;
    p_no_uncalibrated: number;
    calibrated_p_no_reply: number;
    logp_yes: number;
    logp_no: number;
    logit_margin_yes_minus_no: number;
    exact_label_mass: number;
    gate_latency_ms: number;
    counterfactual_note: string;
  }>;
  calibration_fit_on_tuning_only: { slope_a: number; intercept_b: number; n_fit: number };
  tuning_selection: { tuned_threshold: number; miss_penalty_weight: number };
  locked_test_policies: Record<string, SlackPolicyMetrics>;
  verdict: string;
  threshold_sweep_calibrated?: Array<{
    threshold: number;
    fn_missed_requests: number;
    fp_unnecessary_calls: number;
    tn_avoided_calls: number;
    missed_request_rate: number;
    avoided_no_reply_rate: number;
  }>;
  threshold_sweep_raw_uncalibrated?: Array<{
    threshold: number;
    fn_missed_requests: number;
    fp_unnecessary_calls: number;
    tn_avoided_calls: number;
    missed_request_rate: number;
    avoided_no_reply_rate: number;
  }>;
  downstream_cost_samples: {
    n_measured: number;
    n_counterfactual_forced: number;
    mean_latency_ms: number;
    p50_latency_ms: number;
    mean_total_tokens: number;
    p50_total_tokens: number;
    note: string;
    samples: Array<Record<string, unknown>>;
  };
  locked_test_records: SlackLockedRecord[];
  bias_diagnosis_v2?: {
    schema_version: string;
    split_used: string;
    summary: string;
    caveat: string;
    second_model_status: string;
    arms: BiasDiagnosisArm[];
  } | null;
}

export interface MemoryTrialResult {
  trial_key: string;
  scenario_id: string;
  execution_backend: 'real_mlx_local' | 'deterministic_test_double';
  subset_ids: string[];
  subset_size: number;
  seed: number;
  temperature: number;
  outcome: 'pass' | 'fail' | 'tool_divergence' | 'model_error';
  cached: boolean;
  injected_user_memory_block: string;
  injected_memory_count: number;
  tool_calls_made: Array<{ tool_name: string; arguments: Record<string, unknown> }>;
  tool_divergence: {
    tool_name: string;
    actual_arguments: Record<string, unknown>;
    allowed_signatures: Array<Record<string, unknown>>;
    message: string;
  } | null;
  parsed_recommendation: Record<string, unknown> | null;
  mismatched_fields: Record<string, { expected: string; actual: string }>;
  raw_output_preview: string;
  error_detail: string | null;
  latency_ms: number;
  input_tokens: number;
  output_tokens: number;
}

export interface MemoryDebugReport {
  position_check?: {
    id: string;
    fresh: number;
    path: number[];
    removal_passes: number;
    removals: number;
    restoration_failures: number;
    restorations: number;
  };
  report_version?: string;
  generated_at_utc: string;
  scenario_id: string;
  execution_backend: 'real_mlx_local' | 'deterministic_test_double';
  model_id: string;
  model_revision: string;
  status: string;
  summary: string;
  guarantees_and_caveats: string[];
  live_memories_deleted: number;
  memory_catalog: Array<{
    id: string;
    category: string;
    content: string;
    char_length?: number;
  }>;
  full_control: {
    repetitions: number;
    pass_count: number;
    fail_count: number;
    tool_divergence_count: number;
    model_error_count: number;
    trials: MemoryTrialResult[];
  };
  empty_control: {
    repetitions: number;
    pass_count: number;
    fail_count: number;
    tool_divergence_count: number;
    model_error_count: number;
    trials: MemoryTrialResult[];
  };
  suspect_ids: string[];
  necessary_single_ids?: string[];
  suspect_items: Array<{ id: string; category: string; content: string }>;
  observed_1_minimal: boolean;
  verification: {
    removal_flips_to_pass: boolean;
    removal_pass_count?: number;
    removal_repetitions?: number;
    reintroduction_reproduces_fail: boolean;
    reintroduction_fail_count?: number;
    reintroduction_repetitions?: number;
    suspect_only_reproduces_fail: boolean;
    every_single_item_removal_checked: boolean;
    observed_1_minimal: boolean;
    removal_trial: MemoryTrialResult | null;
    reintroduction_trial: MemoryTrialResult | null;
    suspect_only_trial: MemoryTrialResult | null;
    one_item_removal_trials: MemoryTrialResult[];
    length_matched_control?: {
      replaced_ids: string[];
      matched_char_lengths: Record<string, number>;
      pass_count: number;
      fail_count: number;
      repetitions: number;
      semantic_text_effect_supported: boolean;
      trials: MemoryTrialResult[];
    } | null;
  } | null;
  trial_budget: number;
  reserved_verification_budget?: number;
  fresh_trials_executed: number;
  cache_hits: number;
  total_probe_steps: number;
  search_trace: Array<{
    step: number;
    phase: string;
    subset_ids: string[];
    subset_size: number;
    seed: number;
    outcome: string;
    cached: boolean;
    latency_ms: number;
    recommended_api_version: string | null;
  }>;
}
