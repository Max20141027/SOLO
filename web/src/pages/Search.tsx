import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { api, type Device, type Job } from "../api";
import { useLoad } from "../hooks";
import { ErrorNote, PageHeader } from "../components/Shell";
import { ModelPicker } from "../components/ModelChoice";

const STATUS: Record<Job["status"], { word: string; cls: string }> = {
  queued: { word: "Waiting for a free slot", cls: "text-muted" },
  waiting: { word: "Waiting for the step before", cls: "text-muted" },
  running: { word: "Running", cls: "text-accent" },
  stopping: { word: "Stopping", cls: "text-warn" },
  pausing: { word: "Pausing", cls: "text-warn" },
  paused: { word: "Paused; continues when SOLO opens", cls: "text-warn" },
  done: { word: "Done", cls: "text-good" },
  failed: { word: "Failed", cls: "text-bad" },
  stopped: { word: "Stopped", cls: "text-warn" },
  cancelled: { word: "Cancelled", cls: "text-faint" },
};
const ACTIVE = new Set(["queued", "waiting", "running", "stopping", "pausing", "paused"]);

function today() {
  const d = new Date();
  return `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, "0")}${String(d.getDate()).padStart(2, "0")}`;
}

function timeLeft(j: Job) {
  const t = j.time_left;
  if (!t) return "";
  const where = t.scope ? ` in ${t.scope}` : "";
  if (t.minutes_left == null) return t.working_out ? "working out time left" : "";
  const m = Math.round(t.minutes_left);
  if (m < 1) return `under a minute left${where}`;
  const said = m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
  return `about ${said} left${where}`;
}

/**
 * The newest sector whose files are probably out. TESS started Sector 1 on 25 July 2018 and
 * each sector lasts about 27.3 days; the light curves come out roughly 130 days after a
 * sector starts (on 7 Nov 2026 the newest was 107). A sector that turns out not to be out
 * yet stops at once with a plain "not released yet" message.
 */
function latestSector(now = new Date()): number {
  const days = (now.getTime() - Date.UTC(2018, 6, 25)) / 86_400_000;
  return Math.max(107, Math.floor((days - 130) / 27.3) + 1);
}

/** Every sector as a button; click to pick or unpick. Sectors already searched here are marked. */
function SectorPicker({ picked, onChange, searched }: { picked: number[]; onChange: (s: number[]) => void; searched: Map<number, string[]> }) {
  const last = Math.max(latestSector(), ...searched.keys());
  const all = Array.from({ length: last }, (_, i) => i + 1);
  const toggle = (n: number) => onChange(picked.includes(n) ? picked.filter((x) => x !== n) : [...picked, n].sort((a, b) => a - b));
  return (
    <div>
      <div className="grid grid-cols-10 gap-1" role="group" aria-label="Sectors">
        {all.map((n) => {
          const on = picked.includes(n);
          const runs = searched.get(n);
          return (
            <button
              key={n}
              type="button"
              data-sector={n}
              aria-pressed={on}
              title={runs ? `Sector ${n}: already searched on this computer (${runs.join(", ")})` : `Sector ${n}`}
              onClick={() => toggle(n)}
              className={`num relative rounded-sm border py-0.5 text-xs transition-colors ${
                on ? "border-accent bg-accent text-white" : runs ? "border-line bg-raised text-faint hover:border-accent" : "border-line hover:border-accent"
              }`}
            >
              {n}
              {runs && !on && <span className="absolute right-0.5 top-0.5 h-1 w-1 rounded-full bg-good" />}
            </button>
          );
        })}
      </div>
      <div className="mt-1 flex items-center gap-3 text-xs text-faint">
        <span><span className="mr-1 inline-block h-1.5 w-1.5 rounded-full bg-good align-middle" />already searched here</span>
        {picked.length > 0 && <button type="button" className="link" onClick={() => onChange([])}>Clear</button>}
      </div>
    </div>
  );
}

/** A warning when more sectors are picked than this computer should run at once. */
function TooMany({ n, advice }: { n: number; advice: Device["advice"] }) {
  const at = Math.max(1, advice.sectors_at_once);
  const gb = advice.per_sector.download_gb;
  const room = advice.limits.disk * gb;
  const why: Record<string, string> = { memory: "its memory", processor: "its processor", disk: "its free disk space", "tested limit": "the most SOLO has been tested with" };
  if (n <= at && n <= advice.limits.disk) return null;
  return (
    <div className="mt-2 border-l-2 border-warn bg-warn/5 px-3 py-2 text-xs leading-relaxed">
      {n > at && (
        <p>
          <b>That is more than this computer should run at once.</b> It is suggested for {at} sector{at === 1 ? "" : "s"} at a time
          (limited by {why[advice.tightest] ?? advice.tightest}). SOLO will run {at} at a time and the rest wait their turn, so all {n} will
          take a long while, and the computer will be busy and warm the whole time.
        </p>
      )}
      {n > advice.limits.disk && (
        <p className={n > at ? "mt-1" : ""}>
          <b>Not enough disk space for all of them.</b> {n} sectors need about {Math.round(n * gb)} GB the first time; there is room for
          about {Math.round(room)} GB. Downloads stop when the disk gets too full.
        </p>
      )}
    </div>
  );
}


function took(j: Job) {
  if (!j.started) return "";
  const end = j.ended ? Date.parse(j.ended) : Date.now();
  const m = Math.max(0, Math.round((end - Date.parse(j.started)) / 60000));
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

function Field({ label, hint, tour, children }: { label: string; hint?: string; tour?: string; children: ReactNode }) {
  return (
    <label data-tour={tour} className="grid grid-cols-[150px_1fr] items-center gap-x-3 gap-y-0.5 py-1.5 text-sm">
      <span className="text-muted">{label}</span>
      <span>{children}</span>
      {hint && <span className="col-start-2 text-xs text-faint">{hint}</span>}
    </label>
  );
}

function JobLog({ id, live }: { id: number; live: boolean }) {
  const job = useLoad(() => api.job(id), [id]);
  const pre = useRef<HTMLPreElement>(null);
  useEffect(() => {
    if (!live) return;
    const t = setInterval(() => job.reload(), 2000);
    return () => clearInterval(t);
  }, [id, live, job.reload]);
  useEffect(() => {
    const el = pre.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [job.data?.output]);
  return (
    <pre ref={pre} className="num max-h-[340px] overflow-auto whitespace-pre-wrap bg-raised px-3 py-2 text-xs leading-relaxed">
      {job.data?.output || (job.loading ? "…" : "No output yet.")}
    </pre>
  );
}

export default function Search() {
  const jobs = useLoad(() => api.jobs(), []);
  const dev = useLoad(() => api.device(), []);
  const runs = useLoad(() => api.runs(), []);
  const planetModels = useLoad(() => api.models(), []);
  const [model, setModel] = useState("base");
  const [sectors, setSectors] = useState<number[]>([]);
  const [name, setName] = useState("");
  const [named, setNamed] = useState(false);
  const [download, setDownload] = useState(true);
  const [tmag, setTmag] = useState("");
  const [limit, setLimit] = useState("");
  const [workers, setWorkers] = useState("");
  const [tier, setTier] = useState("2");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState<number | null>(null);
  const [runPick, setRunPick] = useState("");
  const [confirming, setConfirming] = useState(false);

  // Right after SOLO starts (or reopens after an update) the run list can come back
  // empty or fail while the server is still reading; try again for about a minute.
  const runTries = useRef(0);
  useEffect(() => {
    if (runs.loading || runTries.current >= 12) return;
    if (!runs.error && (runs.data?.length ?? 0) > 0) return;
    const t = setTimeout(() => {
      runTries.current += 1;
      runs.reload();
    }, 5000);
    return () => clearTimeout(t);
  }, [runs.loading, runs.error, runs.data, runs.reload]);

  useEffect(() => {
    if (jobs.loading || !jobs.error) return;
    const t = setTimeout(() => jobs.reload(), 5000);
    return () => clearTimeout(t);
  }, [jobs.loading, jobs.error, jobs.reload]);

  const list = jobs.data?.jobs ?? [];
  const anyActive = list.some((j) => ACTIVE.has(j.status));
  useEffect(() => {
    if (!anyActive) return;
    const t = setInterval(() => jobs.reload(), 2000);
    return () => clearInterval(t);
  }, [anyActive, jobs.reload]);
  useEffect(() => {
    if (!named) setName(sectors.length === 1 ? `s${sectors[0]}_${today()}` : sectors.length > 1 ? `search_${today()}` : "");
  }, [sectors, named]);
  useEffect(() => setConfirming(false), [sectors, download]);
  const advice = dev.data?.advice;
  const demo = jobs.data?.demo ?? false;
  const runIds = useMemo(() => (runs.data ?? []).map((r) => r.run_id), [runs.data]);
  const searched = useMemo(() => {
    const m = new Map<number, string[]>();
    for (const r of runs.data ?? []) if (r.sector != null) m.set(r.sector, [...(m.get(r.sector) ?? []), r.run_id]);
    return m;
  }, [runs.data]);

  const act = async (f: () => Promise<unknown>) => {
    setErr(null);
    setBusy(true);
    try {
      await f();
      jobs.reload();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const runFor = (n: number) => (sectors.length > 1 ? `${name}_s${n}` : name);
  // With one model on this computer there is nothing to pick, and the run uses that one.
  const modelChoices = planetModels.data?.choices ?? [];
  const pickModel = modelChoices.length > 1;
  const p = (n: number) => ({
    sector: n,
    run_id: runFor(n),
    download,
    tmag_max: tmag ? Number(tmag) : undefined,
    limit: limit ? Number(limit) : undefined,
    workers: workers ? Number(workers) : undefined,
    max_tier: Number(tier),
    model: pickModel ? model : undefined,
  });

  return (
    <>
      <PageHeader title="Search" meta={<span>Search a TESS sector for single dips, then run the checks and write the report. Each step starts when the one before finishes.</span>} />
      {demo && (
        <div className="mb-5 border-l-2 border-warn bg-warn/5 px-3 py-2 text-sm">
          This is the example with made-up stars, so it can't start a real search. Open your own data folder in{" "}
          <Link className="link" to="/settings">Settings</Link>.
        </div>
      )}
      <div className="grid gap-x-10 gap-y-8 xl:grid-cols-[440px_minmax(0,1fr)]">
        <section>
          <h2 className="section-title mb-1 border-b border-line pb-1">New search</h2>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const taken = sectors.map(runFor).filter((r) => runIds.includes(r));
              if (taken.length) { setErr(`There is already a run called ${taken.join(", ")}. Pick another run name.`); return; }
              // Never download without saying how much first.
              if (download && !confirming) { setConfirming(true); return; }
              setConfirming(false);
              act(async () => {
                for (const n of sectors) await api.pipeline(p(n));
              });
            }}
          >
            <div data-tour="sector" className="py-1.5 text-sm">
              <div className="mb-1 flex items-baseline justify-between gap-3">
                <span className="text-muted">Sectors</span>
                <span className="text-xs text-faint">
                  {sectors.length === 0
                    ? "Click the ones to search."
                    : sectors.length === 1
                      ? `Sector ${sectors[0]}`
                      : sectors.length <= 3
                        ? `${sectors.length} sectors, each its own run (${sectors.map(runFor).join(", ")})`
                        : `${sectors.length} sectors, each its own run (${runFor(sectors[0])} and so on)`}
                </span>
              </div>
              <SectorPicker picked={sectors} onChange={setSectors} searched={searched} />
              {advice && sectors.length > 0 && <TooMany n={sectors.length} advice={advice} />}
            </div>
            <Field label="Run name" hint="Letters, digits, _ and - only.">
              <input className="field num w-full" value={name} onChange={(e) => { setNamed(true); setName(e.target.value.replace(/[^\w.-]/g, "")); }} required />
            </Field>
            <Field label="Download first" hint={`A whole sector is about ${advice?.per_sector.download_gb ?? 26} GB the first time. Files already on this computer are skipped.`}>
              <input type="checkbox" checked={download} onChange={(e) => setDownload(e.target.checked)} className="accent-accent" />
            </Field>
            <Field label="Faintest star" hint="Optional TESS magnitude, e.g. 11. Empty = every star.">
              <input className="field num w-24" value={tmag} onChange={(e) => setTmag(e.target.value.replace(/[^\d.]/g, ""))} />
            </Field>
            <Field tour="limit" label="Only the brightest" hint="Optional: search only this many stars. Good for a quick test.">
              <input className="field num w-24" value={limit} onChange={(e) => setLimit(e.target.value.replace(/\D/g, ""))} />
            </Field>
            <Field label="Workers" hint={advice ? `Suggested ${advice.workers_each} for this computer.` : undefined}>
              <input className="field num w-24" value={workers} onChange={(e) => setWorkers(e.target.value.replace(/\D/g, "").slice(0, 3))} placeholder={advice ? String(advice.workers_each) : "auto"} />
            </Field>
            <Field tour="tier" label="Checks up to" hint="Stage 2 is the usual choice. Stage 3 also downloads other sectors for every star that passes, which can add several hours.">
              <select className="field" value={tier} onChange={(e) => setTier(e.target.value)}>
                <option value="0">stage 0: light curve</option>
                <option value="1">stage 1: catalogues</option>
                <option value="2">stage 2: pixels</option>
                <option value="3">stage 3: everything</option>
              </select>
            </Field>
            {pickModel && (
              <div className="py-1.5 text-sm">
                <div className="mb-1 flex items-baseline justify-between gap-3">
                  <span className="text-muted">Planet model</span>
                  <span className="text-xs text-faint">Scores the dips of this search after the checks.</span>
                </div>
                <ModelPicker name="search-planet-model" choices={modelChoices} value={model} onChange={setModel} disabled={demo} compact />
                <p className="mt-1 text-xs text-faint">
                  The checks and their results are the same with either model. Later you can score the run again with the
                  other one, on its Planet models page.
                </p>
              </div>
            )}
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <button data-tour="start" className="btn-accent" disabled={busy || demo || !sectors.length || !name}>{sectors.length > 1 ? `Start ${sectors.length} searches` : "Start"}</button>
              <button type="button" className="btn" disabled={busy || demo || !sectors.length} onClick={() => act(async () => {
                for (const n of sectors) await api.addJob("plan", { sector: n, tmag_max: tmag || undefined, limit: limit || undefined });
              })}>
                How big is the download?
              </button>
            </div>
            {confirming && (() => {
              const per = advice?.per_sector.download_gb ?? 26;
              const free = dev.data?.disk_free_gb ?? null;
              const floor = dev.data?.disk_floor_gb ?? 0;
              // "Only the brightest" caps the light curves at about 2 MB a star, and checks that
              // stop before stage 2 never fetch pixel images.
              const stars = Number(limit) || 0;
              const each = stars ? Math.min(per, stars * 0.002) : per;
              const need = sectors.length * each;
              const pixels = Number(tier) >= 2 ? sectors.length * 8 : 0;
              const size = (gb: number) => (gb >= 1 ? `${Math.round(gb)} GB` : `${Math.max(1, Math.round(gb * 1000))} MB`);
              const short = free !== null && need + pixels > free - floor;
              return (
                <div className={`mt-3 border-l-2 px-3 py-2 text-sm ${short ? "border-bad bg-bad/5" : "border-accent bg-accent/5"}`} role="alertdialog" aria-label="Confirm download">
                  <p>
                    This downloads up to <b className="num">{size(need)}</b> of light curves ({sectors.length} sector{sectors.length === 1 ? "" : "s"} ×{" "}
                    {stars ? `${stars} stars at about 2 MB each` : `about ${per} GB`}),{" "}
                    {pixels
                      ? <>then up to <b className="num">{pixels} GB</b> of pixel images during the checks (a very bright star's can be over 1 GB).</>
                      : <>and no pixel images, because the checks you picked stop before them.</>}{" "}
                    Files already on this computer are skipped.
                  </p>
                  {free !== null && (
                    <p className="mt-1">
                      Free space in the data folder: <b className="num">{Math.round(free)} GB</b>
                      {floor ? <> (SOLO always leaves <span className="num">{Math.round(floor)} GB</span> free)</> : null}.
                      {short && <span className="text-bad"> That may not be enough: downloads stop when the disk gets too full.</span>}
                    </p>
                  )}
                  <div className="mt-2 flex gap-2">
                    <button type="submit" className="btn-accent text-sm" disabled={busy || demo}>Download and start</button>
                    <button type="button" className="btn text-sm" onClick={() => setConfirming(false)}>Cancel</button>
                  </div>
                </div>
              );
            })()}
            <p className="mt-2 text-xs text-muted">
              Up to <span className="num text-ink">{jobs.data?.max_parallel ?? "–"}</span> downloads run at once, from the{" "}
              <Link className="link" to="/computer">computer check</Link>. Searches run one at a time, and so do the checks; the
              others wait their turn and start by themselves.
            </p>
          </form>

          <h2 className="section-title mb-1 mt-8 border-b border-line pb-1">For a run you already have</h2>
          <div className="flex flex-wrap items-center gap-2 py-1.5">
            <select className="field num min-w-0 flex-1" value={runPick} onChange={(e) => setRunPick(e.target.value)} aria-label="Run">
              <option value="">Pick a run</option>
              {runIds.map((r) => <option key={r} value={r}>{r}</option>)}
            </select>
            <button className="btn" disabled={!runPick || busy || demo} onClick={() => act(() => api.addJob("vet", { run_id: runPick, max_tier: Number(tier) }))}>Run the checks</button>
            <button className="btn" disabled={!runPick || busy || demo} onClick={() => act(() => api.addJob("report", { run_id: runPick }))}>Write the report</button>
          </div>
          {err && <ErrorNote>{err}</ErrorNote>}
        </section>

        <section data-tour="jobs" className="min-w-0">
          <div className="mb-1 flex items-baseline border-b border-line pb-1">
            <h2 className="section-title">Jobs</h2>
            <span className="ml-auto text-xs text-faint">Closing or updating SOLO pauses running jobs; they continue when it opens again.</span>
          </div>
          {jobs.error && <ErrorNote>{jobs.error}</ErrorNote>}
          {list.length === 0 && <p className="py-2 text-sm text-faint">Nothing started yet.</p>}
          {list.length > 0 && (
            <table className="table">
              <thead>
                <tr>
                  <th>Job</th>
                  <th>Status</th>
                  <th className="text-right">Time</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {list.map((j) => {
                  const st = STATUS[j.status];
                  const isOpen = open === j.id;
                  return (
                    <Fragment key={j.id}>
                      <tr className="cursor-pointer" data-selected={isOpen} onClick={() => setOpen(isOpen ? null : j.id)}>
                        <td>
                          <span className="num text-faint">#{j.id}</span> {j.title}
                        </td>
                        <td className={st.cls}>
                          {st.word}
                          {j.plain_status && <div className="max-w-[420px] text-xs font-normal text-muted">{j.plain_status}</div>}
                        </td>
                        <td className="num text-right text-muted">{took(j)}</td>
                        <td className="whitespace-nowrap text-right" onClick={(e) => e.stopPropagation()}>
                          {j.status === "running" && timeLeft(j) && <span className="mr-2 text-xs text-muted">{timeLeft(j)}</span>}
                          {ACTIVE.has(j.status) && (
                            <button className="btn py-0.5 text-xs" onClick={() => act(() => api.stopJob(j.id))} title={j.status === "stopping" || j.status === "pausing" ? "End it now; progress since the last save is lost" : "Stop gently, like Ctrl+C"}>
                              {j.status === "stopping" || j.status === "pausing" ? "End now" : j.status === "paused" ? "Cancel" : "Stop"}
                            </button>
                          )}
                          {j.kind === "search" && (j.status === "stopped" || j.status === "failed") && (
                            <button className="btn py-0.5 text-xs" onClick={() => act(async () => {
                              const s = await api.addJob("search", { ...j.params, resume: true });
                              const v = await api.addJob("vet", { run_id: j.run_id, max_tier: j.params.max_tier ?? 2, model: j.params.model }, s.id);
                              await api.addJob("report", { run_id: j.run_id }, v.id);
                            })}>
                              Continue
                            </button>
                          )}
                          {j.kind === "fetch" && (j.status === "stopped" || j.status === "failed") && (
                            <button className="btn py-0.5 text-xs" title="Download the rest (files already on the drive are skipped), then search, check and report as planned" onClick={() => act(async () => {
                              const f = await api.addJob("fetch", { ...j.params });
                              if (j.run_id) {
                                const s = await api.addJob("search", { ...j.params }, f.id);
                                const v = await api.addJob("vet", { run_id: j.run_id, max_tier: j.params.max_tier ?? 2, model: j.params.model }, s.id);
                                await api.addJob("report", { run_id: j.run_id }, v.id);
                              }
                            })}>
                              Continue
                            </button>
                          )}
                          {j.kind === "vet" && j.run_id && ["stopped", "failed", "done", "cancelled"].includes(j.status) && (
                            <button className="btn ml-2 py-0.5 text-xs" title="Run all the checks on this run again from the start" onClick={() => act(async () => {
                              const v = await api.addJob("vet", { ...j.params, restart: true });
                              await api.addJob("report", { run_id: j.run_id }, v.id);
                            })}>
                              Run checks again
                            </button>
                          )}
                          {j.status === "failed" && (
                            <Link className="link ml-2 text-xs" to="/report">Report this</Link>
                          )}
                          {j.run_id && j.status === "done" && j.kind !== "plan" && (
                            <Link className="link ml-2 text-xs" to={`/runs/${encodeURIComponent(j.run_id)}`}>Open run</Link>
                          )}
                        </td>
                      </tr>
                      {isOpen && (
                        <tr>
                          <td colSpan={4} className="!p-0">
                            <JobLog id={j.id} live={ACTIVE.has(j.status)} />
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          )}
        </section>
      </div>
    </>
  );
}
