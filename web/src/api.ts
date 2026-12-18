// Hàm gọi API có kiểu. Mọi lỗi HTTP ném ApiError kèm detail/hint từ JSON của server.

export interface SpaceInfo {
  id: string;
  method: string;
  n: number;
  created_at: string;
}

export interface MapPoint {
  id: string;
  x: number;
  y: number;
  cluster: number | null;
  density: number | null;
  kind: string;
  source: string | null;
  app_id: string | null;
  advertiser: string | null; // tên đối thủ (null với creative của mình)
  color: string;
}

export interface LegendItem {
  value: string | number | null; // null = nhiễu / không rõ
  label: string;
  color: string;
}

export interface Legend {
  type: "category" | "continuous";
  items?: LegendItem[];
  min?: number;
  max?: number;
  label: string;
  missing_color?: string;
}

export interface PointsResponse {
  space: SpaceInfo | null;
  points: MapPoint[];
  legend: Legend | null; // null khi chưa có bản đồ
  hint: string | null;
}

export interface AxisDef {
  name: string;
  title: string;
}

export interface AxesResponse {
  version: string;
  axes: AxisDef[];
}

export interface TagEntry {
  field: string;
  value: unknown;
  source: string | null;
  model: string | null;
  confidence: number | null;
}

export interface AxisValue {
  name: string;
  title: string;
  value: number | null;
  reason: string | null;
  inputs: Record<string, unknown>;
}

export interface NetworkMetrics {
  network: string;
  spend: number | null;
  impressions: number | null;
  clicks: number | null;
  installs: number | null;
}

export interface Metrics {
  spend: number | null;
  impressions: number | null;
  clicks: number | null;
  installs: number | null;
  ctr: number | null;
  cpi: number | null;
  ipm: number | null;
  by_network: NetworkMetrics[];
}

export interface CreativeDetail {
  id: string;
  kind: string;
  source: string | null;
  mime: string | null;
  width: number | null;
  height: number | null;
  duration_s: number | null;
  created_at: string | null;
  thumb_url: string;
  proxy_url: string;
  point: { x: number; y: number; cluster: number | null; density: number | null; space_id: string } | null;
  tags: Record<string, TagEntry[]>;
  axes: AxisValue[];
  metrics: Metrics;
  apps: { id: string; name: string | null }[];
  competitor: CompetitorAdInfo[]; // rỗng với creative của mình
}

export interface CompetitorAdInfo {
  source: string;
  ext_id: string;
  advertiser: string | null;
  app_name: string | null;
  platform: string | null;
  ad_format: string | null;
  first_seen: string | null;
  last_seen: string | null;
  regions: string[] | null;
  media_ref: string | null;
  duration_days: number | null;
  event: boolean | null;
  left_censored: boolean | null;
  right_censored: boolean | null;
  start_known: boolean | null;
  predicted_days: number | null;
  horizon_days?: number;
}

export interface CompetitorSourceSummary {
  source: string;
  n_ads: number;
  with_file: number;
  window_start: string | null;
  window_end: string | null;
  km_median_days: number | null;
  n_longevity: number;
}

export interface CompetitorSummary {
  sources: CompetitorSourceSummary[];
  model: { run_id: string; c_index: number | null; n_train: number; n_test: number; created_at: string } | null;
  hint: string | null;
}

export function fetchCompetitorSummary(signal?: AbortSignal): Promise<CompetitorSummary> {
  return getJson<CompetitorSummary>("/api/competitor/summary", signal);
}

export interface SearchResult {
  id: string;
  score: number;
  x: number | null; // null nếu creative chưa nằm trên bản đồ hiện hành
  y: number | null;
}

export interface SearchResponse {
  results: SearchResult[];
  hint?: string;
}

export interface HelpEntry {
  id: string;
  cycle_step: number;
  title: string;
  summary: string;
  inputs: string[];
  outputs: string[];
  prev: string | null;
  next: string | null;
  cli: string[];
  api: string[];
  web: string | null;
}

export interface CycleStep {
  step: number;
  key: string;
  title: string;
}

export interface CycleResponse {
  steps: CycleStep[];
}

export class ApiError extends Error {
  status: number;
  detail: string;
  hint: string | null;

  constructor(status: number, detail: string, hint: string | null) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.hint = hint;
  }
}

function asText(v: unknown): string {
  if (typeof v === "string") return v;
  if (v == null) return "";
  try {
    return JSON.stringify(v);
  } catch {
    return String(v);
  }
}

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, { headers: { Accept: "application/json" }, signal });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new ApiError(0, "Không kết nối được tới server. Kiểm tra `ms serve` còn chạy không.", null);
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    let hint: string | null = null;
    try {
      const body = (await res.json()) as { detail?: unknown; hint?: unknown };
      if (body.detail != null) detail = asText(body.detail);
      if (body.hint != null) hint = asText(body.hint);
    } catch {
      /* thân không phải JSON */
    }
    throw new ApiError(res.status, detail, hint);
  }
  return (await res.json()) as T;
}

export interface AxisRange {
  name: string;
  lo: number;
  hi: number;
}

export function fetchPoints(
  colorBy: string,
  filters: AxisRange[],
  signal?: AbortSignal,
  source?: string | null,
): Promise<PointsResponse> {
  const qs = new URLSearchParams();
  qs.set("color_by", colorBy);
  if (source) qs.set("source", source);
  for (const f of filters) qs.append("filter", `${f.name}:${f.lo}:${f.hi}`);
  return getJson<PointsResponse>(`/api/points?${qs.toString()}`, signal);
}

export function fetchAxes(): Promise<AxesResponse> {
  return getJson<AxesResponse>("/api/axes");
}

export function fetchCreative(id: string, signal?: AbortSignal): Promise<CreativeDetail> {
  return getJson<CreativeDetail>(`/api/creative/${encodeURIComponent(id)}`, signal);
}

export function searchText(q: string, k = 20): Promise<SearchResponse> {
  const qs = new URLSearchParams({ q, k: String(k) });
  return getJson<SearchResponse>(`/api/search?${qs.toString()}`);
}

export function fetchSimilar(id: string, k = 20): Promise<SearchResponse> {
  return getJson<SearchResponse>(`/api/similar/${encodeURIComponent(id)}?k=${k}`);
}

const helpCache = new Map<string, Promise<HelpEntry>>();
let cycleCache: Promise<CycleResponse> | null = null;

export function fetchHelp(id: string): Promise<HelpEntry> {
  let p = helpCache.get(id);
  if (!p) {
    p = getJson<HelpEntry>(`/api/help/${encodeURIComponent(id)}`);
    p.catch(() => helpCache.delete(id));
    helpCache.set(id, p);
  }
  return p;
}

export function fetchCycle(): Promise<CycleResponse> {
  if (!cycleCache) {
    cycleCache = getJson<CycleResponse>("/api/help/cycle");
    cycleCache.catch(() => {
      cycleCache = null;
    });
  }
  return cycleCache;
}

export interface TerrainResponse {
  space_id: string | null;
  run_id: string | null;
  grid: number;
  bbox: [number, number, number, number] | null; // [xmin, ymin, xmax, ymax], cùng hệ toạ độ x/y với /api/points
  cells: (number | null)[][]; // cells[gy][gx], điểm số 0–1; gy=0 là hàng ymin; [] khi chưa có dữ liệu
  support: number[][]; // cùng hình dạng; tổng trọng số kernel (thấp ⇒ vẽ mờ)
  created_at: string | null;
  reason: null | "no_model" | "no_terrain" | "no_space";
}

export function fetchTerrain(signal?: AbortSignal): Promise<TerrainResponse> {
  return getJson<TerrainResponse>("/api/terrain", signal);
}

// --- Động lực học (Phase 6) ---

export type HotStatus = "hot" | "cooling" | "stable" | "insufficient";

export interface HotItem {
  cluster: number;
  rank: number | null;
  status: HotStatus;
  growth: number; // log tăng trưởng mỗi tuần
  growth_lo: number;
  growth_hi: number;
  win_growth: number;
  shift: number;
  drift: number;
  competitor_growth: number;
  score: number | null;
  spend_share: number | null; // 0–1
  cx: number | null;
  cy: number | null;
}

export interface HotResponse {
  run_id: string | null;
  space_id: string | null;
  as_of: string | null;
  created_at: string | null;
  stale: boolean;
  items: HotItem[];
  reason: string | null;
}

export interface FatigueItem {
  creative_id: string;
  status: "ok";
  model: string;
  end_date: string;
  end_date_lo: string | null;
  end_date_hi: string | null;
  days_left: number;
  current_ratio: number | null;
  soon: boolean;
}

export interface FatigueResponse {
  run_id: string | null;
  as_of: string | null;
  axis: "days" | "impressions" | null;
  horizon_days: number | null;
  created_at: string | null;
  counts: Record<string, number>;
  items: FatigueItem[];
  reason: string | null;
}

export function fetchDynamicsHot(signal?: AbortSignal): Promise<HotResponse> {
  return getJson<HotResponse>("/api/dynamics/hot", signal);
}

export function fetchDynamicsFatigue(limit = 50, signal?: AbortSignal): Promise<FatigueResponse> {
  return getJson<FatigueResponse>(`/api/dynamics/fatigue?limit=${limit}`, signal);
}

/** Genome của một app hoặc một thể loại (chưa dùng trên UI; kiểu để mở). */
export type GenomeResponse = Record<string, unknown>;

export function fetchDynamicsGenome(
  by: { app: string } | { genre: string },
  signal?: AbortSignal,
): Promise<GenomeResponse> {
  const qs = new URLSearchParams("app" in by ? { app: by.app } : { genre: by.genre });
  return getJson<GenomeResponse>(`/api/dynamics/genome?${qs.toString()}`, signal);
}

// --- Sinh thái creative (Phase 13) ---
// Khi chưa có phân tích: items = [] và reason là câu tiếng Việt kèm lệnh `ms …` cần chạy.

export interface EcologyParam {
  name: string;
  value: number;
  lo: number | null;
  hi: number | null;
  truth: number | null; // chỉ có với dữ liệu mô phỏng
}

export interface EcologySummary {
  run_id: string | null;
  created_at: string | null;
  as_of: string | null;
  space_id: string | null;
  stale: boolean;
  metric: string | null;
  sigma: number | null;
  n_units: number | null;
  n_creatives: number | null;
  proxy_note: string | null;
  warnings: string[] | null;
  note: string | null;
  items: EcologyParam[];
  reason: string | null;
}

export type DeathLabel = "wearout" | "imitated" | "insufficient" | "alive";

export interface EcologyCreativeWeek {
  week: string;
  fitted: number | null;
  crowd_own: number | null;
  crowd_comp: number | null;
  freq_term: number | null;
  age_term: number | null;
}

export interface EcologyCreative {
  creative_id: string;
  run_id: string | null;
  as_of: string | null;
  stale: boolean;
  crowding: number | null;
  crowding_pct: number | null; // 0–1
  death: DeathLabel | null;
  decline: number | null;
  wear_part: number | null;
  comp_part: number | null;
  wear_share: number | null;
  share_lo: number | null;
  share_hi: number | null;
  n_weeks: number | null;
  reason_text: string | null;
  items: EcologyCreativeWeek[];
  reason: string | null;
}

export interface InvadeCandidate {
  cand_key: string;
  x: number;
  y: number;
  fitness: number;
  lo: number | null;
  hi: number | null;
  baseline: number | null;
  rank: number | null;
}

export interface MotifBranch {
  motif: string;
  cx: number | null;
  cy: number | null;
  density: number | null;
  grad_norm: number | null;
  curvature: number | null;
  branching: boolean;
}

export interface InvadeEval {
  spearman: number | null;
  spearman_baseline: number | null;
  precision_at_k: number | null;
  precision_baseline: number | null;
  k: number | null;
  n: number | null;
}

export interface EcologyInvade {
  run_id: string | null;
  created_at: string | null;
  near_creative_id: string | null;
  geo: string | null;
  week: string | null;
  stale: boolean;
  items: InvadeCandidate[];
  branches: MotifBranch[] | null;
  eval: InvadeEval | null;
  note: string | null;
  reason: string | null;
}

export interface GrammarScore {
  model: "order" | "bag";
  metric: string;
  value: number | null;
  lo: number | null;
  hi: number | null;
  n: number | null;
}

export interface Storyboard {
  idx: number;
  base_creative_id: string | null;
  tokens: { token: string; label: string }[];
  ops: string[];
  grammar_score: number | null;
  fitness: number | null;
  lo: number | null;
  hi: number | null;
}

export interface EcologyStoryboards {
  run_id: string | null;
  created_at: string | null;
  better: boolean | null;
  diff: number | null;
  diff_lo: number | null;
  diff_hi: number | null;
  grammar: GrammarScore[] | null;
  items: Storyboard[];
  reason: string | null;
}

export interface EcologyTerrain {
  run_id: string | null;
  space_id: string | null;
  stale: boolean;
  weeks: string[] | null;
  week: string | null;
  grid: number | null;
  bbox: [number, number, number, number] | null; // cùng hệ toạ độ với /api/points
  cells: (number | null)[][] | null; // fitness, [gy][gx]
  crowding: (number | null)[][] | null;
  items: unknown[];
  reason: string | null;
}

export interface EcologyReport {
  run_id: string | null;
  markdown: string | null;
  items: unknown[];
  reason: string | null;
}

export function fetchEcologySummary(signal?: AbortSignal): Promise<EcologySummary> {
  return getJson<EcologySummary>("/api/ecology/summary", signal);
}

export function fetchEcologyCreative(id: string, signal?: AbortSignal): Promise<EcologyCreative> {
  return getJson<EcologyCreative>(`/api/ecology/creative/${encodeURIComponent(id)}`, signal);
}

export function fetchEcologyInvade(signal?: AbortSignal): Promise<EcologyInvade> {
  return getJson<EcologyInvade>("/api/ecology/invade", signal);
}

export function fetchEcologyStoryboards(signal?: AbortSignal): Promise<EcologyStoryboards> {
  return getJson<EcologyStoryboards>("/api/ecology/storyboards", signal);
}

export function fetchEcologyTerrain(week: string | null, signal?: AbortSignal): Promise<EcologyTerrain> {
  const qs = week ? `?${new URLSearchParams({ week }).toString()}` : "";
  return getJson<EcologyTerrain>(`/api/ecology/terrain${qs}`, signal);
}

export function fetchEcologyReport(signal?: AbortSignal): Promise<EcologyReport> {
  return getJson<EcologyReport>("/api/ecology/report", signal);
}

// ---- Sinh vào vùng trống + bandit (P8) — chỉ đọc --------------------------------------------------------

export interface GenVoid {
  key: string;
  geo: string;
  near_creative_id: string;
  x: number | null;
  y: number | null;
  fitness: number | null;
  lo: number | null;
  hi: number | null;
  baseline: number | null;
  rank: number;
  rank_baseline: number | null;
  has_storyboard: boolean;
  candidate_id: string | null;
  status: string | null;
}

export interface GenVoids {
  run_id: string | null;
  fit_run: string | null;
  week: string | null;
  compare: { k: number; overlap_top_k: number; spearman_fitness_baseline: number | null } | null;
  note: string;
  items: GenVoid[];
  reason: string | null;
}

export interface GenCandidate {
  id: string;
  status: string;
  near_creative_id: string | null;
  creative_id: string | null;
  fitness: number | null;
  fitness_lo: number | null;
  fitness_hi: number | null;
  predicted_score: number | null;
  score_pct: number | null;
  score_source: string | null;
  generator: string | null;
  reason: string | null;
  title: string | null;
}

export interface GenCandidates {
  items: GenCandidate[];
  reason: string | null;
}

export interface BanditArm {
  arm_id: string;
  candidate_id: string | null;
  creative_id: string | null;
  status: string | null;
  succ: number | null;
  trials: number | null;
  post_mean: number | null;
  post_lo: number | null;
  post_hi: number | null;
  p_best: number | null;
  share: number | null;
  budget: number | null;
  rank: number | null;
}

export interface BanditState {
  bandit_id: string;
  metric: string | null;
  run_id: string | null;
  items: BanditArm[];
  note: string;
  reason: string | null;
}

export function fetchGenerateVoids(signal?: AbortSignal): Promise<GenVoids> {
  return getJson<GenVoids>("/api/generate/voids", signal);
}

export function fetchGenerateCandidates(status: string | null, signal?: AbortSignal): Promise<GenCandidates> {
  const qs = status ? `?${new URLSearchParams({ status }).toString()}` : "";
  return getJson<GenCandidates>(`/api/generate/candidates${qs}`, signal);
}

export function fetchBandit(signal?: AbortSignal): Promise<BanditState> {
  return getJson<BanditState>("/api/bandit", signal);
}
