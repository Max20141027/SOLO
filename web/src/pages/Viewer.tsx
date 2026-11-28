import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api";
import { fmt } from "../format";
import { useLoad } from "../hooks";
import SectorPlot from "../components/SectorPlot";
import { Empty, ErrorNote, Loading, PageHeader } from "../components/Shell";

export default function Viewer() {
  const [params, setParams] = useSearchParams();
  const runs = useLoad(() => api.runs(), []);
  const runId = params.get("run") ?? "";
  const tic = Number(params.get("tic") ?? 0);
  const rows = useLoad(() => (runId ? api.candidates(runId) : Promise.resolve([])), [runId]);
  const [ticText, setTicText] = useState(tic ? String(tic) : "");

  useEffect(() => {
    if (!runId && runs.data?.length) {
      const first = runs.data.find((r) => r.has_events);
      if (first) setParams({ run: first.run_id }, { replace: true });
    }
  }, [runId, runs.data, setParams]);
  useEffect(() => setTicText(tic ? String(tic) : ""), [tic]);

  type Star = { sector: number; n: number; best: number; lead: boolean; passed: number };
  const [show_, setShow] = useState<"lead" | "passed" | "all">("all");
  const allStars = useMemo(() => {
    const m = new Map<number, Star>();
    for (const r of rows.data ?? []) {
      const s = m.get(r.tic_id);
      m.set(r.tic_id, {
        sector: r.sector,
        n: (s?.n ?? 0) + 1,
        best: Math.max(s?.best ?? 0, r.snr_emp),
        lead: (s?.lead ?? false) || !!r.lead_grade,
        passed: (s?.passed ?? 0) + (r.verdict === "survivor" ? 1 : 0),
      });
    }
    // Leads first, then stars with dips that passed the checks, then the rest; strongest first in each.
    const rank = (x: Star) => (x.lead ? 0 : x.passed ? 1 : 2);
    return [...m.entries()].sort((a, b) => rank(a[1]) - rank(b[1]) || b[1].best - a[1].best);
  }, [rows.data]);
  const nLead = allStars.filter(([, x]) => x.lead).length;
  const nPassed = allStars.filter(([, x]) => x.passed).length;
  useEffect(() => setShow(nLead ? "lead" : "all"), [runId, nLead > 0]); // eslint-disable-line react-hooks/exhaustive-deps
  const stars = show_ === "lead" ? allStars.filter(([, x]) => x.lead) : show_ === "passed" ? allStars.filter(([, x]) => x.passed) : allStars;
  const runSector = runs.data?.find((r) => r.run_id === runId)?.sector ?? stars[0]?.[1].sector ?? 0;
  const sector = Number(params.get("sector") ?? 0) || allStars.find(([t]) => t === tic)?.[1].sector || runSector || 0;
  const dips = (rows.data ?? []).filter((r) => r.tic_id === tic);
  const lc = useLoad(() => (runId && tic && sector ? api.lightcurve(runId, tic, sector) : Promise.resolve(null)), [runId, tic, sector]);

  const show = (t: number) => t && setParams({ run: runId, tic: String(t), sector: String(allStars.find(([x]) => x === t)?.[1].sector ?? runSector) });

  return (
    <>
      <PageHeader title="Light curves" meta={<span>Any star in a run whose light curve is already on this computer. Nothing is downloaded from here.</span>} />
      <div className="grid gap-4 lg:grid-cols-12">
        <aside data-tour="viewer-pick" className="min-w-0 border-r-0 lg:col-span-3 lg:border-r lg:border-line lg:pr-4">
          <div className="space-y-2 border-b border-line pb-3">
            <label className="block text-xs text-muted" htmlFor="viewer-run">Run</label>
            <select id="viewer-run" className="field w-full" value={runId} onChange={(e) => setParams({ run: e.target.value })}>
              {(runs.data ?? []).filter((r) => r.has_events).map((r) => (
                <option key={r.run_id} value={r.run_id}>{r.run_id}{r.sector ? ` · S${r.sector}` : ""}</option>
              ))}
            </select>
            <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); show(Number(ticText)); }}>
              <input id="viewer-tic" className="field min-w-0 flex-1" placeholder="Any TIC number" value={ticText} onChange={(e) => setTicText(e.target.value.replace(/\D/g, ""))} />
              <button className="btn">Show</button>
            </form>
          </div>
          <div className="seg mt-2 w-full" role="group" aria-label="Show">
            {([["lead", "Leads", nLead], ["passed", "Passed", nPassed], ["all", "All", allStars.length]] as const).map(([k, label, n]) => (
              <button key={k} className="flex-1" aria-pressed={show_ === k} onClick={() => setShow(k)}>
                {label} <span className="num text-faint">{n}</span>
              </button>
            ))}
          </div>
          <div className="pt-2 text-xs text-muted">
            {show_ === "lead" ? "Stars SOLO named as leads" : show_ === "passed" ? "Stars with a dip that passed the checks" : "Leads first, then stars with dips that passed, then the rest"}
          </div>
          <ul className="max-h-[60vh] overflow-auto py-1">
            {stars.map(([t, s]) => (
              <li key={t}>
                <button onClick={() => show(t)} className={`flex w-full items-center gap-2 px-1 py-1 text-left text-sm hover:bg-raised ${t === tic ? "bg-accent/10" : ""}`}>
                  <span className="num">{t}</span>
                  {s.lead && <span className="rounded-sm border border-accent px-1 text-2xs text-accent">lead</span>}
                  {!s.lead && s.passed > 0 && <span className="text-2xs text-good">passed</span>}
                  <span className="num ml-auto text-2xs text-faint">{s.n} dip{s.n > 1 ? "s" : ""} · S/N {fmt(s.best, 1)}</span>
                </button>
              </li>
            ))}
            {rows.data && stars.length === 0 && <li className="px-3 py-2 text-sm text-faint">{allStars.length ? "None in this run yet." : "No dips in this run."}</li>}
          </ul>
        </aside>
        <div className="min-w-0 lg:col-span-9">
          {runs.error && <ErrorNote>{runs.error}</ErrorNote>}
          {!tic && <Empty title="Pick a star">Choose one from the list, or type any TIC number from this run.</Empty>}
          {tic > 0 && lc.loading && <Loading rows={6} />}
          {tic > 0 && lc.error && <ErrorNote>There's no light curve for TIC {tic} in sector {sector || "?"} on this computer.</ErrorNote>}
          {lc.data && (
            <section>
              <div className="mb-1.5 flex flex-wrap items-baseline gap-3 border-b border-line pb-1">
                <span className="num text-sm text-ink">TIC {lc.data.tic_id}</span>
                <span className="text-muted">Sector {lc.data.sector}</span>
                <span className="ml-auto flex flex-wrap gap-2">
                  {dips.map((d) => (
                    <Link
                      key={d.event_id}
                      className={`num text-xs ${d.verdict === "rejected" ? "text-faint hover:underline" : "link"}`}
                      title={d.verdict === "rejected" ? "This dip was thrown out by the checks" : undefined}
                      to={`/runs/${encodeURIComponent(runId)}/dip/${encodeURIComponent(d.event_id)}`}
                    >
                      dip at {fmt(d.t0, 2)}
                      {d.lead_grade ? <span className="ml-1 rounded-sm border border-accent px-1 text-2xs text-accent">lead</span> : d.verdict === "survivor" ? <span className="ml-1 text-2xs text-good">passed</span> : d.verdict === "rejected" ? <span className="ml-1 text-2xs">rejected</span> : null} →
                    </Link>
                  ))}
                </span>
              </div>
              <div className="frame"><SectorPlot lc={lc.data} marks={dips.map((d) => ({ t0: d.t0, duration_h: d.duration_h, current: d.verdict !== "rejected" }))} height={460} /></div>
            </section>
          )}
        </div>
      </div>
    </>
  );
}
