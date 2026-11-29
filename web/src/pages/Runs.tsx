import { Link, useNavigate } from "react-router-dom";
import { api, type CandidateRow, type Run } from "../api";
import { useLoad } from "../hooks";
import { fmt, planetRadius } from "../format";
import { Empty, ErrorNote, Loading, PageHeader } from "../components/Shell";
import Sparkline from "../components/Sparkline";

const enc = encodeURIComponent;

/** The most planet-like dips that passed every check and have no rating yet. */
function useWaiting(runs: Run[] | null) {
  const recent = (runs ?? [])
    .filter((r) => r.vetted && (r.n_survivors ?? 0) > 0)
    .sort((a, b) => (b.updated_at ?? "").localeCompare(a.updated_at ?? ""))
    .slice(0, 6);
  const key = recent.map((r) => r.run_id).join(",");
  return useLoad(async () => {
    const out: { run: string; row: CandidateRow }[] = [];
    for (const r of recent) {
      const [rows, rated] = await Promise.all([api.candidates(r.run_id, "survivor"), api.ratings(r.run_id).catch(() => ({}))]);
      for (const row of rows) {
        if (row.verdict !== "survivor" || row.event_id in rated) continue;
        if (row.toi_at_time || row.spoc_tce) continue; // already on NASA's lists
        const size = planetRadius(row.depth_ppm, row.radius_rsun);
        if (size ? size.jupiter > 2.2 : row.depth_ppm > 30000) continue; // too big for a planet
        out.push({ run: r.run_id, row });
      }
    }
    // Fewest unsure checks first, then signal strength; one line per star.
    out.sort((a, b) => (a.row.n_uncertain ?? 0) - (b.row.n_uncertain ?? 0) || b.row.snr_emp - a.row.snr_emp);
    const seen = new Set<number>();
    return out.filter(({ row }) => (seen.has(row.tic_id) ? false : (seen.add(row.tic_id), true)));
  }, [key]);
}

export default function Runs() {
  const runs = useLoad(() => api.runs(), []);
  const health = useLoad(() => api.health(), []);
  const nav = useNavigate();
  const list = runs.data ?? [];
  const waiting = useWaiting(runs.data);
  const sectors = new Set(list.map((r) => r.sector).filter((s) => s !== null));
  const dips = list.reduce((a, r) => a + (r.n_raw_events ?? 0), 0);
  const passed = list.reduce((a, r) => a + (r.n_survivors ?? 0), 0);
  const w = waiting.data ?? [];
  return (
    <>
      <PageHeader
        title="Runs"
        meta={
          list.length > 0 && (
            <span>
              {list.length} {list.length === 1 ? "run" : "runs"} covering {sectors.size} {sectors.size === 1 ? "sector" : "sectors"}.
              SOLO found {dips.toLocaleString()} single dips; {passed.toLocaleString()} passed every check.
            </span>
          )
        }
      />
      {runs.loading && <Loading what="Looking for runs" />}
      {runs.error && <ErrorNote>Couldn't read the runs: {runs.error}</ErrorNote>}
      {health.data && !health.data.demo && !health.data.data_root_exists && (
        <div className="mb-4 border-l-2 border-warn bg-warn/5 px-3 py-2 text-sm">
          SOLO can't find the data folder <span className="num">{health.data.data_root}</span>. Choose your SOLO data folder in{" "}
          <Link className="link" to="/settings">Settings</Link>.
        </div>
      )}
      {runs.data && list.length === 0 && (
        <Empty title="No runs here yet">
          Start one on the <Link className="link" to="/search">Search</Link> page, or from a terminal with{" "}
          <code className="num text-ink">solo sector --sector 1</code>.
        </Empty>
      )}

      {list.length > 0 && (
        <div className="grid gap-x-8 gap-y-6 xl:grid-cols-[minmax(0,1fr)_340px]">
          <section data-tour="runs-table">
            <div className="overflow-x-auto border-y border-line">
              <table className="table">
                <thead>
                  <tr>
                    <th>Run</th>
                    <th className="text-right">Sector</th>
                    <th className="text-right">Stars</th>
                    <th className="text-right">Dips</th>
                    <th className="text-right">Passed</th>
                    <th className="text-right">Rejected</th>
                    <th>Checks</th>
                    <th>Last change (UTC)</th>
                  </tr>
                </thead>
                <tbody>
                  {list.map((r) => (
                    <tr key={r.run_id} className={r.has_events ? "cursor-pointer" : ""} onClick={() => r.has_events && nav(`/runs/${enc(r.run_id)}`)}>
                      <td className="num">{r.has_events ? <span className="link">{r.run_id}</span> : <span className="text-muted">{r.run_id}</span>}</td>
                      <td className="num text-right">{fmt(r.sector)}</td>
                      <td className="num text-right">{fmt(r.n_stars)}</td>
                      <td className="num text-right">{fmt(r.n_raw_events)}</td>
                      <td className="num text-right">{fmt(r.n_survivors)}</td>
                      <td className="num text-right text-muted">{fmt(r.n_rejected)}</td>
                      <td className="text-sm">{r.vet_paused ? <span className="text-warn" title="The checks stopped part-way, for example at the download limit. Start them again from the Search page.">paused</span> : r.vetted ? "done" : r.has_events ? <span className="text-warn">not run yet</span> : <span className="text-faint">no dips</span>}</td>
                      <td className="num text-muted">{r.updated_at?.slice(0, 16).replace("T", " ") ?? "–"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-3 max-w-[80ch] text-sm text-muted">
              Each run is one sector searched for single dips, then put through the checks. Open a run to step through its dips with{" "}
              <span className="kbd">j</span> and <span className="kbd">k</span>, and rate the ones you look at from <span className="kbd">1</span> to{" "}
              <span className="kbd">5</span>. Press <span className="kbd">?</span> for every shortcut.
            </p>
            <p className="mt-2 max-w-[80ch] text-sm text-muted">
              If SOLO helps you find or check a candidate, please cite it: <Link className="link" to="/cite">how to cite SOLO</Link>.
            </p>
          </section>

          <section data-tour="not-looked">
            <h2 className="section-title mb-1">Not looked at yet</h2>
            <p className="mb-2 text-sm text-muted">
              Dips from your newest runs that passed every check, are not on NASA's lists, are small enough to be a planet, and have
              no rating in SOLO yet. One per star, fewest unsure checks first. Ratings you made outside SOLO don't count here.
            </p>
            {waiting.loading && <Loading what="Reading dips" rows={4} />}
            {waiting.data && w.length === 0 && <p className="text-sm text-faint">Nothing waiting. Every dip that passed has a rating.</p>}
            {w.length > 0 && (
              <ul className="border-t border-line">
                {w.slice(0, 8).map(({ run, row }) => (
                  <li key={run + row.event_id} className="border-b border-line">
                    <Link to={`/runs/${enc(run)}/dip/${enc(row.event_id)}`} className="flex items-center gap-3 py-1.5 hover:bg-raised">
                      <Sparkline runId={run} eventId={row.event_id} width={88} height={26} />
                      <span className="min-w-0 flex-1">
                        <span className="num link">TIC {row.tic_id}</span>
                        <span className="num block text-xs text-muted">
                          {fmt(row.depth_ppm, 0)} ppm · {fmt(row.duration_h, 1)} h · S/N {fmt(row.snr_emp, 1)}
                        </span>
                      </span>
                      <span className="num text-xs text-faint">S{row.sector}</span>
                    </Link>
                  </li>
                ))}
              </ul>
            )}
            {w.length > 8 && <p className="mt-2 text-sm text-muted">and {w.length - 8} more stars in those runs.</p>}
          </section>
        </div>
      )}
    </>
  );
}
