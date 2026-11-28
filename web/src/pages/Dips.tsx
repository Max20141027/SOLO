import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, type CandidateRow } from "../api";
import { checkLabel } from "../checks";
import { fmt, planetRadius } from "../format";
import { Size } from "../components/Shell";
import { useKeys, useLoad } from "../hooks";
import { setOrder } from "../order";
import Sparkline from "../components/Sparkline";
import { Empty, ErrorNote, Loading, PageHeader, RatingTag, VerdictTag } from "../components/Shell";
import { AskBox, Brief } from "../components/Ai";

type Filter = "lead" | "survivor" | "known" | "rejected" | "all";
type SortKey = "strength" | "tic_id" | "t0" | "duration_h" | "depth_ppm" | "snr_emp" | "tmag" | "radius_rsun" | "size" | "rating";

/** Ready-made orders for the "Order" menu: key, direction and what it means. */
const ORDERS: { key: SortKey; dir: 1 | -1; label: string; hint: string }[] = [
  { key: "strength", dir: -1, label: "Strongest candidates first", hint: "Leads first, then dips that passed the checks, then fewest failed and unsure checks, then the planet models' scores, then signal-to-noise." },
  { key: "snr_emp", dir: -1, label: "Clearest dip (signal-to-noise)", hint: "How clearly the dip stands out from the star's own noise." },
  { key: "depth_ppm", dir: -1, label: "Deepest dip", hint: "Biggest drop in brightness." },
  { key: "duration_h", dir: -1, label: "Longest dip", hint: "Long dips can mean a planet far from its star." },
  { key: "size", dir: 1, label: "Smallest if a planet", hint: "Planet size worked out from the dip depth and star size." },
  { key: "tmag", dir: 1, label: "Brightest star", hint: "Brighter stars are easier to follow up with a telescope." },
  { key: "rating", dir: -1, label: "Your rating", hint: "Your own 1 to 5 ratings, highest first." },
  { key: "t0", dir: 1, label: "Time in the sector", hint: "Earliest dip first." },
];

const VERDICT_ORDER: Record<string, number> = { survivor: 0, known: 2, rejected: 3 };

/** A single number for "how strong a candidate is so far": higher is stronger. */
function strength(r: CandidateRow): number {
  const tier = r.lead_grade ? -1 : r.verdict ? (VERDICT_ORDER[r.verdict] ?? 1) : 1;
  const models = [r.m1_score, r.m2_score].filter((v): v is number => typeof v === "number");
  const model = models.length ? models.reduce((a, b) => a + b, 0) / models.length : 0.5;
  const snr = Math.min(Math.max(r.snr_emp ?? 0, 0), 99.9);
  return -tier * 1e6 - (r.n_fail ?? 0) * 1e4 - (r.n_uncertain ?? 0) * 1e3 + model * 100 + snr;
}

const FILTER_TEXT: Record<Filter, string> = { lead: "Leads", survivor: "Passed", known: "Known", rejected: "Rejected", all: "All" };

const PAGE = 300;

export default function Dips() {
  const { runId = "" } = useParams();
  const nav = useNavigate();
  const run = useLoad(() => api.run(runId), [runId]);
  const runBrief = useLoad(() => api.runBrief(runId), [runId]);
  const rows = useLoad(() => api.candidates(runId), [runId]);
  const ratings = useLoad(() => api.ratings(runId), [runId]);
  const vetted = (rows.data ?? []).some((r) => r.verdict);
  // While SOLO is still working on this run, re-read the list every minute so the order
  // keeps up as checks finish (the checks save their results after each stage).
  const [live, setLive] = useState(false);
  useEffect(() => {
    let stop = false;
    const look = async () => {
      try {
        const j = await api.jobs();
        const busy = j.jobs.some((x) => x.run_id === runId && ["running", "queued", "waiting", "pausing", "stopping"].includes(x.status));
        if (stop) return;
        setLive(busy);
        if (busy) rows.reload();
      } catch {
        /* the list just stays as it is */
      }
    };
    look();
    const t = setInterval(look, 60_000);
    return () => { stop = true; clearInterval(t); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId]);
  const [filter, setFilter] = useState<Filter>("survivor");
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: "strength", dir: -1 });
  const [sel, setSel] = useState(0);
  const search = useRef<HTMLInputElement>(null);
  const body = useRef<HTMLTableSectionElement>(null);

  const counts = useMemo(() => {
    const c: Record<Filter, number> = { lead: 0, survivor: 0, known: 0, rejected: 0, all: 0 };
    for (const r of rows.data ?? []) {
      c.all++;
      if (r.lead_grade) c.lead++;
      if (r.verdict === "survivor" || r.verdict === "known" || r.verdict === "rejected") c[r.verdict]++;
    }
    return c;
  }, [rows.data]);
  const active: Filter = vetted ? filter : "all";
  // How many dips each star has in this run, for the "dip 2 of 3 on this star" label.
  const perStar = useMemo(() => {
    const m = new Map<number, number>();
    for (const r of rows.data ?? []) m.set(r.tic_id, (m.get(r.tic_id) ?? 0) + 1);
    return m;
  }, [rows.data]);

  const value = (r: CandidateRow, k: SortKey): number | null => {
    if (k === "size") return planetRadius(r.depth_ppm, r.radius_rsun)?.earth ?? null;
    if (k === "rating") return ratings.data?.[r.event_id]?.rating ?? null;
    if (k === "strength") return strength(r);
    const v = r[k];
    return typeof v === "number" ? v : null;
  };

  const shown = useMemo(() => {
    let list = rows.data ?? [];
    if (active === "lead") list = list.filter((r) => r.lead_grade);
    else if (active !== "all") list = list.filter((r) => r.verdict === active);
    const q = query.trim();
    if (q) list = list.filter((r) => String(r.tic_id).includes(q) || r.event_id.includes(q));
    return [...list].sort((a, b) => {
      const x = value(a, sort.key), y = value(b, sort.key);
      if (x === y) return 0;
      if (x === null) return 1;
      if (y === null) return -1;
      return (x < y ? -1 : 1) * sort.dir;
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rows.data, active, query, sort, ratings.data]);

  // A whole sector can have tens of thousands of dips; drawing them all at once froze the
  // page. Show them a few hundred at a time (j/k still step through every one).
  const [limit, setLimit] = useState(PAGE);
  useEffect(() => setLimit(PAGE), [runId, active, query, sort]);
  useEffect(() => {
    if (sel >= limit) setLimit((l) => Math.max(l, Math.ceil((sel + 1) / PAGE) * PAGE));
  }, [sel, limit]);
  const drawn = shown.length > limit ? shown.slice(0, limit) : shown;

  useEffect(() => {
    setOrder(runId, shown.map((r) => r.event_id));
    setSel((s) => Math.min(s, Math.max(0, shown.length - 1)));
  }, [runId, shown]);

  useEffect(() => {
    body.current?.querySelector(`[data-row="${sel}"]`)?.scrollIntoView({ block: "nearest" });
  }, [sel]);

  const open = (r?: CandidateRow) => r && nav(`/runs/${encodeURIComponent(runId)}/dip/${encodeURIComponent(r.event_id)}`);
  useKeys(
    {
      j: () => setSel((s) => Math.min(s + 1, shown.length - 1)),
      ArrowDown: () => setSel((s) => Math.min(s + 1, shown.length - 1)),
      k: () => setSel((s) => Math.max(s - 1, 0)),
      ArrowUp: () => setSel((s) => Math.max(s - 1, 0)),
      Enter: () => open(shown[sel]),
      "/": () => search.current?.focus(),
    },
    [shown, sel],
  );

  const head = (k: SortKey, label: string, right = true, title?: string) => (
    <th
      className={`cursor-pointer select-none whitespace-nowrap ${right ? "text-right" : ""}`}
      title={title}
      aria-sort={sort.key === k ? (sort.dir === 1 ? "ascending" : "descending") : "none"}
      onClick={() => setSort((s) => ({ key: k, dir: s.key === k ? ((-s.dir) as 1 | -1) : k === "tic_id" || k === "t0" ? 1 : -1 }))}
    >
      {label}
      <span className="ml-0.5 inline-block w-2 text-accent">{sort.key === k ? (sort.dir === 1 ? "↑" : "↓") : ""}</span>
    </th>
  );

  const r = run.data;
  return (
    <>
      <PageHeader
        crumbs={[{ to: "/", label: "Runs" }]}
        title={<span className="num">{runId}</span>}
        meta={
          r && (
            <>
              {r.sector !== null && <span>Sector <span className="num text-ink">{r.sector}</span></span>}
              {r.n_stars !== null && <span><span className="num text-ink">{fmt(r.n_stars)}</span> stars searched</span>}
              <span><span className="num text-ink">{fmt(r.n_raw_events ?? counts.all)}</span> dips</span>
              {r.record?.vetting_rules ? <span>rules <span className="num text-ink">{String(r.record.vetting_rules)}</span></span> : null}
              {r.record?.run_started_utc ? <span>started <span className="num text-ink">{String(r.record.run_started_utc).slice(0, 16).replace("T", " ")}</span> UTC</span> : null}
            </>
          )
        }
      />
      {runBrief.data && (
        <div className="mb-4 grid gap-4 lg:grid-cols-2">
          <div data-tour="run-brief"><Brief lines={runBrief.data.brief} title="SOLO brief for this run" /></div>
          <div data-tour="run-ask"><AskBox runId={runId} placeholder="For example: which new dip looks best, and why?" /></div>
        </div>
      )}
      <div className="mb-2 flex flex-wrap items-center gap-2">
        {vetted && (
          <Link data-tour="models-button" className="btn order-last ml-auto text-sm" to={`/runs/${encodeURIComponent(runId)}/models`}>Planet models</Link>
        )}
        {vetted && (
          <div data-tour="dip-filter" className="seg" role="group" aria-label="Show">
            {((counts.lead ? ["lead", "survivor", "known", "rejected", "all"] : ["survivor", "known", "rejected", "all"]) as Filter[]).map((f) => (
              <button key={f} aria-pressed={active === f} onClick={() => { setFilter(f); setSel(0); }}>
                {FILTER_TEXT[f]} <span className="num text-faint">{counts[f]}</span>
              </button>
            ))}
          </div>
        )}
        {!vetted && rows.data && rows.data.length > 0 && (
          <span className="text-sm text-warn">These dips have not been through the checks yet. Run <code className="num">solo vet --run-id {runId}</code>.</span>
        )}
        <label className="ml-auto flex items-center gap-2 text-sm" title={ORDERS.find((o) => o.key === sort.key)?.hint}>
          <span className="text-muted">Order</span>
          <select
            data-tour="dip-order"
            className="field"
            value={ORDERS.some((o) => o.key === sort.key) ? sort.key : ""}
            onChange={(e) => {
              const o = ORDERS.find((x) => x.key === e.target.value);
              if (o) { setSort({ key: o.key, dir: o.dir }); setSel(0); }
            }}
          >
            {!ORDERS.some((o) => o.key === sort.key) && <option value="">By column</option>}
            {ORDERS.map((o) => <option key={o.key} value={o.key}>{o.label}</option>)}
          </select>
        </label>
        {live && <span className="text-xs text-accent" title="SOLO is still checking this run. The list re-reads itself every minute.">updating as checks finish</span>}
        <input ref={search} className="field w-56" placeholder="TIC number   ( / )" value={query} onChange={(e) => { setQuery(e.target.value.replace(/[^\d\-S]/gi, "")); setSel(0); }} aria-label="Find a star" />
        <span className="hidden text-2xs text-faint md:inline"><span className="kbd">j</span> <span className="kbd">k</span> move · <span className="kbd">Enter</span> open</span>
      </div>
      {rows.loading && !rows.data && <Loading what="Reading dips" rows={6} />}
      {rows.error && <ErrorNote>Couldn't read this run: {rows.error}</ErrorNote>}
      {rows.data && rows.data.length === 0 && <Empty title="No dips in this run">SOLO found nothing above its signal threshold.</Empty>}
      {rows.data && rows.data.length > 0 && (
        <div data-tour="dip-list" className="max-h-[calc(100vh-220px)] overflow-auto border-y border-line">
          <table className="table">
            <thead>
              <tr>
                <th className="w-[104px]">Dip</th>
                {head("tic_id", "Star (TIC)", false)}
                {head("t0", "Mid-time BTJD", true, "Middle of the dip, in TESS days (BJD − 2457000)")}
                {head("duration_h", "Length h")}
                {head("depth_ppm", "Depth ppm")}
                {head("snr_emp", "S/N", true, "Signal-to-noise, measured from the star's own noise")}
                {head("tmag", "Tmag", true, "TESS magnitude: smaller is brighter")}
                {head("radius_rsun", "Star R☉", true, "Star radius in Sun radii")}
                {head("size", "If a planet", true, "Planet size from depth and star size: rough, ignores dilution and grazing")}
                <th>Result</th>
                {head("rating", "Yours")}
              </tr>
            </thead>
            <tbody ref={body}>
              {drawn.map((row, i) => (
                <tr key={row.event_id} data-row={i} data-selected={i === sel} className="cursor-pointer" onClick={() => open(row)} onMouseEnter={() => setSel(i)}>
                  <td className="py-1"><Sparkline runId={runId} eventId={row.event_id} /></td>
                  <td className="num">
                    <span className="link">{row.tic_id}</span>
                    {(perStar.get(row.tic_id) ?? 1) > 1 && (
                      <span className="ml-1 whitespace-nowrap text-2xs text-faint" title="This star has more than one dip in this run. 1 is its strongest dip, 2 the next, and so on. Each star is counted on its own.">
                        dip {row.rank_in_star ?? 1} of {perStar.get(row.tic_id)}
                      </span>
                    )}
                  </td>
                  <td className="num text-right">{fmt(row.t0, 3)}</td>
                  <td className="num text-right">{fmt(row.duration_h, 1)}</td>
                  <td className="num text-right">{fmt(row.depth_ppm, 0)}</td>
                  <td className="num text-right">{fmt(row.snr_emp, 1)}</td>
                  <td className="num text-right">{fmt(row.tmag, 2)}</td>
                  <td className="num text-right">{fmt(row.radius_rsun, 2)}</td>
                  <td className="num text-right"><Size r={planetRadius(row.depth_ppm, row.radius_rsun)} /></td>
                  <td className="whitespace-nowrap">
                    <VerdictTag verdict={row.verdict as never} />
                    {row.lead_grade && <span className="ml-2 rounded-sm border border-accent px-1 text-2xs text-accent" title="SOLO named this dip a lead while checking: worth a close look by hand.">lead{row.lead_grade !== "lead" ? ` ${row.lead_grade}` : ""}</span>}
                    {row.verdict === "rejected" && row.stopped_at && <span className="ml-2 text-xs text-muted">{checkLabel(row.stopped_at)}</span>}
                  </td>
                  <td className="text-right"><RatingTag rating={ratings.data?.[row.event_id]?.rating} /></td>
                </tr>
              ))}
              {shown.length === 0 && (
                <tr><td colSpan={11} className="py-8 text-center text-muted">No dips match.</td></tr>
              )}
              {shown.length > drawn.length && (
                <tr>
                  <td colSpan={11} className="py-3 text-center">
                    <button className="btn text-sm" onClick={() => setLimit((l) => l + PAGE)}>
                      Show {Math.min(PAGE, shown.length - drawn.length).toLocaleString()} more
                    </button>
                    <span className="ml-3 text-xs text-faint">{drawn.length.toLocaleString()} of {shown.length.toLocaleString()} shown</span>
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
