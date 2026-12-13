export type Run = {
  run_id: string;
  sector: number | null;
  vetted: boolean;
  vet_paused?: boolean;
  has_events: boolean;
  has_summary: boolean;
  n_raw_events: number | null;
  n_survivors: number | null;
  n_rejected: number | null;
  n_known: number | null;
  n_stars: number | null;
  n_promising: number | null;
  updated_at: string | null;
  summary?: Record<string, unknown>;
  record?: Record<string, unknown>;
};

export type CandidateRow = {
  event_id: string;
  tic_id: number;
  sector: number;
  rank_in_star?: number;
  t0: number;
  duration_h: number;
  depth_ppm: number;
  depth_err_ppm?: number;
  snr_emp: number;
  snr_white?: number;
  template_family?: string;
  verdict?: string | null;
  stopped_at?: string | null;
  n_fail?: number | null;
  n_uncertain?: number | null;
  tmag?: number | null;
  teff_k?: number | null;
  radius_rsun?: number | null;
  toi_at_time?: boolean | null;
  toi_id?: number | null;
  spoc_tce?: boolean | null;
  m1_score?: number | null;
  m2_score?: number | null;
  lead_grade?: string | null;
};

export type TestRow = {
  tier: number;
  test: string;
  status: string;
  note?: string;
  metrics?: Record<string, unknown> | string;
  thresholds?: Record<string, unknown> | string;
};

export type CandidateDetail = {
  event: Record<string, unknown> & CandidateRow;
  verdict?: { verdict: string; stopped_at: string | null; reasons: string[] } & Record<string, unknown>;
  tests: TestRow[];
  star?: Record<string, unknown> | null;
  other_events: string[];
  record?: Record<string, unknown>;
};

export type LightCurve = {
  tic_id: number;
  sector: number;
  source: string;
  author: string;
  cadence_s: number;
  n_points: number;
  n_shown: number;
  time: number[];
  flux: number[];
  flat: number[] | null;
  gaps: { start: number; end: number; kind: string; note: string }[];
};

export type LogEntry = {
  ts: string;
  actor: string;
  kind: string;
  message: string;
  run_id: string | null;
  payload?: { event_id?: string; rating?: number } & Record<string, unknown>;
};

export type Cutout = {
  event_id: string;
  t0: number;
  duration_h: number;
  depth_ppm: number;
  window_h: number;
  hours: number[];
  flux: number[];
  bin_hours: number[];
  bin_flux: number[];
  bin_err: number[];
  flattened: boolean;
};

export type Health = { ok: boolean; version: string; data_root: string; demo?: boolean; data_root_exists?: boolean; tour_example?: boolean };

export type Settings = {
  data_dir: string | null;
  max_parallel: number | null;
  data_root: string;
  app_home: string;
  auto_update: boolean;
  tutorial_done: boolean;
  intro_seen: boolean;
  gentle: boolean;
};

export type ChangeEntry = { version: string; date: string; items: string[] };

export type Downloads = {
  installs: number;
  updates: number;
  before_releases: { what: string; count: number }[];
  releases: { version: string; date: string; draft: boolean; files: { name: string; count: number }[]; installs: number; updates: number }[];
  checked: string;
};

/** Sent when a check has just found (or ruled out) an update, so the bar at the top looks at once. */
export const UPDATE_CHANGED = "solo-update-changed";

export type Cite = { text: string; bibtex: string; doi: string; url: string; version: string };

export type MlRow = {
  event_id: string; tic_id: number; sector?: number; t0?: number; duration_h?: number; measured_duration_h?: number | null;
  depth_ppm?: number; snr_emp?: number; m1_score?: number | null; m2_score?: number | null; m1_rank?: number;
  shortlist_pos?: number | null; ml_verdict: string; ml_why?: string; ml_veto?: string; m2_disagrees?: boolean;
  m1_reasons?: string; p2_verdict?: string | null; p2_lead_grade?: string; known?: boolean; catalogue?: string; qlp_status?: string;
};
export type ModelChoice = { id: string; name: string; about: string; facts: string[]; n_inputs: number; ready: boolean };
export type Models = { installed: boolean; folder: string; veto_mode?: string; choices?: ModelChoice[] };
export type RunMl = {
  run_id: string; scored: boolean; n_dips?: number; n_kept?: number; kept?: MlRow[]; new?: MlRow[];
  dropped_by?: Record<string, number>; health?: Record<string, unknown>; models: Models; scored_with?: { id: string; name: string }; model?: string | null;
};
export type Completeness = Record<string, string | number | null>;
export type InjectionRun = { name: string; finished: boolean; n_fakes: number | null; planned?: number | null; rules_version?: number | null; created?: string | null; sources?: string[] };
export type InjectionDetail = {
  name: string; n_fakes: number; levels: { key: string; label: string }[];
  overall: Completeness[]; by_size: Completeness[]; by_length: Completeness[]; by_brightness: Completeness[]; by_host: Completeness[]; grid?: Completeness[];
};

export type Review = { rating: number | null; label: string; reasons: string[] };
export type DipBrief = { brief: string[]; review: Review; ml: MlRow | null };
export type AiStatus = {
  installed: boolean; supported: boolean; why_not: string; downloading: boolean; done_bytes: number; total_bytes: number;
  error: string | null; model: string; approx_bytes: number; folder: string;
};
export type Answer = { text: string; done: boolean; error: string | null };

export type UpdateStatus = {
  status: "idle" | "checking" | "current" | "available" | "preparing" | "pausing" | "installing" | "error";
  current: string;
  version?: string;
  changes?: ChangeEntry[];
  step?: string;
  error?: string | null;
  checked?: string | null;
  can_install: boolean;
  auto: boolean;
  deferred_until?: number;
  just_updated?: { from: string; to: string; ok: boolean; message: string; at: string };
};

export type Device = {
  system: string;
  machine: string;
  cpu: string;
  cores_physical: number;
  cores_logical: number;
  cpu_mhz: number | null;
  cpu_busy_percent: number;
  memory_total_gb: number;
  memory_free_gb: number;
  disk_path: string;
  disk_total_gb: number;
  disk_free_gb: number;
  disk_floor_gb: number;
  battery: { percent: number; plugged_in: boolean } | null;
  advice: {
    sectors_at_once: number;
    workers_each: number;
    limits: Record<string, number>;
    tightest: string;
    per_sector: { memory_gb: number; download_gb: number; cores: number; system_reserve_gb: number; hard_cap: number };
    notes: string[];
  };
};

export type Job = {
  id: number;
  kind: "plan" | "fetch" | "search" | "vet" | "ml" | "report";
  title: string;
  params: Record<string, unknown>;
  run_id: string | null;
  after: number | null;
  status: "queued" | "waiting" | "running" | "stopping" | "pausing" | "paused" | "done" | "failed" | "stopped" | "cancelled";
  created: string;
  started: string | null;
  ended: string | null;
  exit_code: number | null;
  output?: string;
  plain_status?: string | null;
  time_left?: { minutes_left: number | null; scope?: string | null; working_out?: boolean } | null;
};

export type Ratings = Record<string, { rating: number; ts: string }>;

async function send<T>(url: string, body: unknown): Promise<T> {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}) });
  if (!res.ok) {
    const b = await res.json().catch(() => ({}));
    const d = b.detail;
    throw new Error(typeof d === "string" ? d : Array.isArray(d) ? d.map((x: { msg?: string }) => x.msg).join("; ") : `${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

async function get<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

const enc = encodeURIComponent;

/**
 * Dip lists kept for this window. A whole-sector list is several MB, and every dip
 * page needs it, so it is fetched once and then only checked with a tiny "has it
 * changed?" question. A changed run (new verdicts, ratings, model scores) is fetched again.
 */
const DIP_LISTS = new Map<string, { version: string; rows: Promise<CandidateRow[]> }>();
const DIP_LISTS_MAX = 6;

async function keptCandidates(id: string, verdict?: string): Promise<CandidateRow[]> {
  const url = `/api/runs/${enc(id)}/candidates${verdict ? `?verdict=${enc(verdict)}` : ""}`;
  let version: string | null = null;
  try {
    version = (await get<{ version: string }>(`/api/runs/${enc(id)}/candidates_version`)).version;
  } catch {
    version = null; // an older SOLO, or a hiccup: just fetch the list
  }
  const hit = DIP_LISTS.get(url);
  if (version !== null && hit && hit.version === version) {
    DIP_LISTS.delete(url);
    DIP_LISTS.set(url, hit);
    return hit.rows;
  }
  const rows = get<CandidateRow[]>(url);
  if (version !== null) {
    DIP_LISTS.set(url, { version, rows });
    rows.catch(() => DIP_LISTS.get(url)?.rows === rows && DIP_LISTS.delete(url));
    while (DIP_LISTS.size > DIP_LISTS_MAX) DIP_LISTS.delete(DIP_LISTS.keys().next().value as string);
  }
  return rows;
}

export const api = {
  health: () => get<Health>("/api/health"),
  settings: () => get<Settings>("/api/settings"),
  saveSettings: (v: {
    data_dir?: string;
    create_folder?: boolean;
    max_parallel?: number | null;
    auto_update?: boolean;
    tutorial_done?: boolean;
    intro_seen?: boolean;
    gentle?: boolean;
  }) =>
    send<Settings>("/api/settings", v),
  changelog: () => get<{ current: string; entries: ChangeEntry[] }>("/api/changelog"),
  update: () => get<UpdateStatus>("/api/update"),
  downloads: () => get<Downloads>("/api/downloads"),
  cite: () => get<Cite>("/api/cite"),
  runMl: (id: string) => get<RunMl>(`/api/runs/${encodeURIComponent(id)}/ml`),
  models: () => get<Models>("/api/models"),
  injections: () => get<InjectionRun[]>("/api/injections"),
  dipBrief: (run: string, ev: string) => get<DipBrief>(`/api/runs/${encodeURIComponent(run)}/candidates/${encodeURIComponent(ev)}/brief`),
  runBrief: (run: string) => get<{ brief: string[] }>(`/api/runs/${encodeURIComponent(run)}/brief`),
  ai: () => get<AiStatus>("/api/ai"),
  aiDownload: () => send<AiStatus>("/api/ai/download", {}),
  aiRemove: () => send<AiStatus>("/api/ai/remove", {}),
  ask: (question: string, run_id?: string, event_id?: string) => send<{ id: number }>("/api/ask", { question, run_id, event_id }),
  answer: (id: number) => get<Answer>(`/api/ask/${id}`),
  injection: (name: string) => get<InjectionDetail>(`/api/injections/${encodeURIComponent(name)}`),
  bugInfo: () => get<{ version: string; system: string; log: string; repo: string }>("/api/bugreport"),
  openLink: (url: string) => send<{ opened: boolean }>("/api/open", { url }),
  updateCheck: () => send<UpdateStatus>("/api/update/check", {}),
  updateApply: () => send<UpdateStatus>("/api/update/apply", {}),
  updateLater: () => send<UpdateStatus>("/api/update/later", {}),
  updateSeen: () => send<UpdateStatus>("/api/update/seen", {}),
  device: () => get<Device>("/api/device"),
  jobs: () => get<{ jobs: Job[]; max_parallel: number; demo: boolean }>("/api/jobs"),
  job: (id: number) => get<Job>(`/api/jobs/${id}`),
  addJob: (kind: string, params: Record<string, unknown>, after?: number) => send<Job>("/api/jobs", { kind, params, after }),
  pipeline: (p: { sector: number; run_id: string; workers?: number; tmag_max?: number; limit?: number; max_tier?: number; download?: boolean; model?: string }) =>
    send<Job[]>("/api/jobs/pipeline", p),
  stopJob: (id: number) => send<Job>(`/api/jobs/${id}/stop`, {}),
  runs: () => get<Run[]>("/api/runs"),
  tourExample: (on: boolean) => send<{ active: boolean }>("/api/tour/example", { on }),
  run: (id: string) => get<Run>(`/api/runs/${enc(id)}`),
  candidates: (id: string, verdict?: string) => keptCandidates(id, verdict),
  candidate: (id: string, ev: string) =>
    get<CandidateDetail>(`/api/runs/${enc(id)}/candidates/${enc(ev)}`),
  lightcurve: (id: string, tic: number, sector: number) =>
    get<LightCurve>(`/api/runs/${enc(id)}/lightcurve?tic=${tic}&sector=${sector}`),
  cutout: (id: string, ev: string) => get<Cutout>(`/api/runs/${enc(id)}/cutout/${enc(ev)}`),
  ratings: (id: string) => get<Ratings>(`/api/runs/${enc(id)}/ratings`),
  log: () => get<LogEntry[]>("/api/log"),
  addLog: async (entry: { message?: string; kind: string; run_id?: string | null; event_id?: string; rating?: number }) => {
    const res = await fetch("/api/log", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(entry),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(typeof body.detail === "string" ? body.detail : "could not save the note");
    }
    return (await res.json()) as LogEntry;
  },
};
