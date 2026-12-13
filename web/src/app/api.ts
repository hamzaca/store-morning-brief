import { HttpErrorResponse } from '@angular/common/http';

export interface User { username: string; role: 'admin' | 'manager'; store_id: string | null }

export interface Store { store_id: string; name: string; city: string; region: string }

export interface Meta {
  stores: Store[];
  dates: { min: string; max: string };
  routings: string[];
  default_routing: string;
  issue_types: string[];
  profile: string;
  endpoint: string | null;
}

export interface Action {
  priority: number; issue_type: string; sku: string | null; action: string; why: string; owner: string;
  evidence: Record<string, unknown>;
}

export interface Brief { headline: string; actions: Action[] }

export interface Agent {
  role: string; model: string; ok: boolean; escalated: boolean; latency_ms: number; error: string | null;
  steps: { thought?: string; tool_calls?: { name: string; args: unknown }[] }[];
}

/** What the agents did to produce a brief. Admins only. */
export interface Run {
  routing: string;
  findings: { type: string; title: string; sku: string | null; severity: number }[];
  investigations: { finding: string; sku: string | null; root_cause: string; confidence: number }[];
  critiques: { ok: boolean; problems: string[] }[];
  agents: Agent[];
  cost: {
    calls: number; cost_usd: number; input_tokens: number; output_tokens: number; cache_hits: number;
    cost_by_role: Record<string, number>; events: string[];
  };
  latency_ms: number;
  metrics: { recall: number; precision: number; numeric_faithfulness: number; missed: string[]; n_issues: number };
}

export interface StoredBrief {
  store_id: string; brief_date: string; brief: Brief; published: boolean; updated_at: string; updated_by: string;
  run?: Run | null;
}

export interface StoreRow extends Store {
  brief: { published: boolean; headline: string; updated_at: string; updated_by: string } | null;
}

export interface StoreData {
  sales_vs_forecast: { sku: string; name: string; forecast: number; sales: number; ratio: number; on_promo: boolean }[];
  low_stock: { sku: string; name: string; closing_stock: number; days_of_cover: number }[];
  neighbor_stock: Record<string, { store_id: string; name: string; transferable_units: number }[]>;
  promos: { sku: string; name: string; discount_pct: number; expected_uplift: number; realised_uplift: number }[];
  staffing: { required_hours: number; planned_hours: number; gap_hours: number };
  weather: { today: { temp_c: number; rain_mm: number; condition: string }; temp_change_c: number };
  events: { name: string; date: string; impact: string }[];
}

export interface BenchConfig {
  recall: number; recall_ci: [number, number]; judge_overall: number | null;
  cost_per_brief: number; cost_month_projection: number; llm_cache_hit_rate: number; llm_calls_per_brief: number;
}

export interface Bench {
  run: string;
  configs: Record<string, BenchConfig>;
  baseline: string;
  pareto: string[];
  recommended: string | null;
  projection: { stores: number };
  judge_cost?: { cost_usd: number };
  judge_calibration?: { spearman_coverage_vs_recall?: number | null; pairwise_position_consistency?: number | null };
  meta: { profile: string; models: Record<string, string>; n_store_days: number; dates: string[] };
}

/** One line of the usage dashboard: everything spent on one store, model, agent, user or day. */
export interface UsageRow {
  key: string | null; provider?: string; calls: number; briefs: number;
  input_tokens: number; cached_input_tokens: number; output_tokens: number;
  cost_usd: number; saved_usd: number; cache_hits: number; invalid_outputs: number; escalations: number;
}

export interface Usage {
  total: Omit<UsageRow, 'key'>;
  by_store: UsageRow[]; by_model: UsageRow[]; by_agent: UsageRow[]; by_user: UsageRow[]; by_day: UsageRow[];
}

/** A model the agents can run on. Prices are USD per 1M tokens. */
export interface ModelInfo { alias: string; provider: string; model: string; input: number; output: number; cached_input: number | null }

/** An admin's choice for one tier: a catalogue model (alias), or another model of the tier's provider (model + prices). */
export interface TierModel { alias: string | null; model: string | null; input: number; output: number; cached_input: number | null }

export interface ModelSettings {
  tiers: Record<string, TierModel>;
  routing: string;
  role_tiers: Record<string, string>;
  budget_usd: number | null;
  critic: boolean;
  cache: boolean;
  max_investigations: number;
}

export interface Models {
  profile: string; endpoint: string | null; settings: ModelSettings; problem: string | null;
  defaults: Record<string, ModelInfo>; active: Record<string, ModelInfo>; catalogue: ModelInfo[];
  roles: string[]; routings: Record<string, Record<string, string>>;
}

export interface CheckRow {
  tier: string; alias: string; provider: string; model: string; ok: boolean; same_as_above: boolean;
  seconds?: number; input_tokens?: number; output_tokens?: number; cost_usd?: number;
  adapted?: string[]; reply?: string; note?: string; error?: string;
}

export interface LogEvent {
  id: number; started: string; ended: string | null; username: string; action: string;
  status: 'Ongoing' | 'Success' | 'Failed'; store_id: string | null; detail: Record<string, unknown>;
}

export interface Logs { logs: LogEvent[]; total: number; filtered_total: number }

export interface LogCount { key: string; n: number; failed: number; last: string }

export interface LogStats {
  total: number; today: number; failed: number; ongoing: number; first: string | null; last: string | null;
  per_user: LogCount[]; per_action: LogCount[]; daily: { date: string; n: number; failed: number }[];
  actions: string[]; statuses: string[];
}

/** A day as the date inputs and the API write it, in local time. */
export function isoDay(d: Date): string {
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

export function daysAgo(n: number): string {
  const d = new Date();
  d.setDate(d.getDate() - n);
  return isoDay(d);
}

/** Query parameters without the empty ones: an empty filter means "no filter", not "equal to nothing". */
export function filled(q: Record<string, string | number | null | undefined>): Record<string, string | number> {
  return Object.fromEntries(Object.entries(q).filter(([, v]) => v !== '' && v != null)) as Record<string, string | number>;
}

/** "GenerateBrief" -> "Generate brief" */
export function words(s: string): string {
  return label(s.replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase());
}

/** "promo_underperform" -> "Promo underperform" */
export function label(s: string): string {
  const t = s.replace(/_/g, ' ');
  return t.charAt(0).toUpperCase() + t.slice(1);
}

export function show(v: unknown): string {
  return v !== null && typeof v === 'object' ? JSON.stringify(v) : String(v);
}

/** The server refused a save because the brief changed since it was loaded. */
export function isConflict(e: unknown): boolean {
  return e instanceof HttpErrorResponse && e.status === 409;
}

export function isMissing(e: unknown): boolean {
  return e instanceof HttpErrorResponse && e.status === 404;
}

/** The API answers errors as {detail: "..."} (or a list, for a rejected form); anything else means it did not answer. */
export function errorText(e: unknown): string {
  const d = e instanceof HttpErrorResponse ? e.error?.detail : null;
  if (typeof d === 'string') return d;
  if (Array.isArray(d)) return d.map((x) => x.msg).join('. ');
  return 'The brief service did not answer. Try again in a moment; if it keeps failing, tell your admin.';
}
