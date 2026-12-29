export type ControllerId = "baseline" | "mpc";

export const CONTROLLERS: ControllerId[] = ["baseline", "mpc"];

export interface MpcPlan {
  solved_at_s: number;
  target_supply_c: number;
  target_flow_lpm: number;
  horizon_s: number[];
  t_chip_c: number[];
  cooling_kw: number[];
  supply_setpoint_c: number[];
  planned_load_kw: number[];
  cost_per_h: number;
  min_margin_k: number;
  feasible: boolean;
  candidates: number;
  solve_ms: number;
  chip_bias_k: number;
  hotspot_ratio: number;
  contingency_ready: boolean;
  learned_correction_k: number;
  learning: LearningStatus | null;
}

export interface LearningStatus {
  samples: number;
  trusted: boolean;
  applied: boolean;
  rmse_physics_k: number;
  rmse_hybrid_k: number;
  weights: Record<string, number>;
}

export interface RunTotals {
  sim_s: number;
  it_kwh: number;
  cooling_kwh: number;
  pump_kwh: number;
  chiller_kwh: number;
  fan_kwh: number;
  heat_recovered_kwh: number;
  water_l: number;
  cost: number;
  co2_kg: number;
  throttle_s: number;
  lost_compute_kwh: number;
  peak_t_chip_c: number;
  min_margin_k: number;
  average_ppue: number;
}

export interface Telemetry {
  /** hottest accelerator in the rack */
  t_chip: number;
  t_chip_mean: number;
  t_return: number;
  t_supply: number;
  t_supply_sp: number;
  t_facility: number;
  t_facility_return: number;
  t_plant_sp: number;
  t_after_dh: number;
  t_after_dry: number;
  t_plant_out: number;
  flow_lpm: number;
  dp_bar: number;
  pump_speed: number;
  valve: number;
  it_kw: number;
  it_demand_kw: number;
  throttle: number;
  q_hx_kw: number;
  eps_hx: number;
  /** heat sold; in booster mode the recovered heat plus the compressor work */
  dh_kw: number;
  /** heat taken out of the facility water */
  dh_source_kw: number;
  heat_pump_kw: number;
  heat_pump_cop: number;
  dh_mode: DhMode;
  dh_demand_kw: number;
  dry_cooler_kw: number;
  chiller_kw_th: number;
  chiller_cop: number;
  chiller_kw: number;
  fan_kw: number;
  pump_kw: number;
  fws_pump_kw: number;
  adiabatic: boolean;
  chiller_saturated: boolean;
  cooling_kw: number;
  ppue: number;
  wue: number;
  water_l_h: number;
  margin_k: number;
  cost_per_h: number;
  ere: number;
  co2_kg_h: number;
  fouling_est: number;
  pump_health_est: number;
  hotspot_ratio_est: number;
  /** per tray, index 0 is the bottom tray (tray 1) */
  tray_t_chip: number[];
  tray_t_out: number[];
  tray_flow_lpm: number[];
  tray_throttle: number[];
  /** 1-based tray number */
  hottest_tray: number;
  hotspot_k: number;
  flow_spread_pct: number;
  supervisor: Record<string, number>;
  totals: RunTotals;
  plan?: MpcPlan;
}

export interface Environment {
  t_db_c: number;
  rh_pct: number;
  t_wb_c: number;
  it_demand_kw: number;
  planned_kw: number;
  dh_demand_kw: number;
}

export interface BurstStatus {
  phase: "scheduled" | "running";
  starts_in_s: number;
  remaining_s: number;
  level_kw: number;
}

export type ManifoldLayout = "U" | "Z";

export type DhMode = "direct" | "booster";

export interface ScenarioStatus {
  burst: BurstStatus | null;
  heatwave: boolean;
  hx_fouling: number;
  pump_health: number;
  blocked_cold_plate: { tray: number; blocked_pct: number } | null;
  tim_degradation: number;
  manifold: ManifoldLayout;
  dh_mode: DhMode;
  base_load_kw: number;
  nominal_ambient_c: number;
  nominal_rh_pct: number;
}

export type Severity = "info" | "warning" | "critical";

export interface AnomalyEvent {
  seq?: number;
  t_s: number;
  controller: ControllerId;
  kind: string;
  severity: Severity;
  state: "raised" | "cleared";
  message: string;
  value: number;
}

export interface Frame {
  session_id: string;
  t_s: number;
  speed: number;
  effective_speed?: number;
  env: Environment;
  scenario: ScenarioStatus;
  mpc_learning: boolean;
  plants: Record<ControllerId, Telemetry>;
  events: AnomalyEvent[];
}

export const HISTORY_KEYS = [
  "t_chip", "t_supply", "t_return", "t_supply_sp", "t_facility", "flow_lpm", "dp_bar", "cooling_kw", "ppue", "wue",
  "margin_k", "cost_per_h", "dh_kw", "chiller_kw", "pump_kw", "fan_kw", "it_kw", "valve",
] as const;

export type HistoryKey = (typeof HISTORY_KEYS)[number];

export interface CompactFrame {
  t_s: number;
  env: Environment;
  plants: Record<ControllerId, Pick<Telemetry, HistoryKey>>;
}

export interface OpenSessionResponse {
  snapshot: Frame;
  history: CompactFrame[];
  anomalies: AnomalyEvent[];
}

export type ScenarioAction =
  | "burst"
  | "end_burst"
  | "heatwave"
  | "end_heatwave"
  | "fouling"
  | "pump_degradation"
  | "cold_plate_blockage"
  | "tim_aging"
  | "clear_faults"
  | "clear_all";

export interface SettingsPatch {
  base_load_kw?: number;
  ambient_c?: number;
  rh_pct?: number;
  speed?: number;
  manifold?: ManifoldLayout;
  mpc_learning?: boolean;
  dh_mode?: DhMode;
}

export interface SweepPoint {
  flow_lpm: number;
  r_scale: number;
  supply_c: number;
  peak_t_chip_c: number;
  cooling_kw: number;
  pump_kw: number;
  dp_bar: number;
  feasible: boolean;
}

export interface SweepResult {
  points: SweepPoint[];
  frontier: number[];
  knee: number | null;
  t_limit_c: number;
  max_flow_by_r_scale: Record<string, number>;
  n_points: number;
  compute_s: number;
}

export interface SweepRequest {
  flows_lpm: number[];
  r_scales: number[];
  supply_temps_c: number[];
  ambient_c: number;
}

export interface AnnualRequest {
  dh_mode: DhMode;
  training_share_pct: number;
}

export interface AnnualTotals {
  it_mwh: number;
  cooling_mwh: number;
  pump_mwh: number;
  fan_mwh: number;
  chiller_mwh: number;
  heat_sold_mwh: number;
  heat_pump_mwh: number;
  water_m3: number;
  cost_k: number;
  co2_t: number;
  ppue: number;
  wue_l_per_kwh: number;
  ere: number;
  chiller_hours: number;
  adiabatic_hours: number;
  unmet_hours: number;
  min_margin_k: number;
}

export interface AnnualPolicy {
  totals: AnnualTotals;
  monthly: { cooling_mwh: number[]; heat_sold_mwh: number[]; cost_k: number[]; ppue: number[] };
  daily: { cooling_kwh: number[]; supply_c: number[] };
  /** hourly supply temperature sorted warmest first, every 24th hour */
  supply_duration_c: number[];
}

export interface AnnualResult {
  spec: { dh_mode: DhMode; training_share: number; seed: number };
  climate: { monthly_mean_c: number[]; daily_mean_c: number[]; min_c: number; max_c: number };
  training_hours: number;
  days_in_month: number[];
  baseline: AnnualPolicy;
  mpc: AnnualPolicy;
  summary: { cooling_energy_saving_pct: number; cost_saving_k: number; co2_saving_t: number };
}

export interface CounterfactualRun {
  peak_t_chip_c: number;
  min_margin_k: number;
  throttle_s: number;
  average_cooling_kw: number;
  series: { t_s: number[]; t_chip: number[]; cooling_kw: number[]; flow_lpm: number[]; t_supply: number[] };
}

export interface CounterfactualResult {
  spec: Record<string, number | boolean | string[]>;
  results: Record<ControllerId, { faulted: CounterfactualRun; nominal: CounterfactualRun | null }>;
  compute_s: number;
}

export interface ToolCall {
  name: string;
  arguments: Record<string, unknown>;
  summary: string;
  result: unknown;
  duration_ms: number;
}

export interface CopilotReply {
  answer: string;
  provider: string;
  model: string | null;
  tool_calls: ToolCall[];
  latency_ms: number;
  fallback_reason: string | null;
}

export interface CopilotInfo {
  provider: string;
  model: string | null;
  reason: string | null;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  toolCalls?: ToolCall[];
  provider?: string;
  model?: string | null;
  latencyMs?: number;
  fallbackReason?: string | null;
}

export interface RunRecord {
  id: number;
  session_id: string;
  kind: string;
  created_at: string;
  sim_duration_s: number;
  summary: Record<string, unknown>;
}
