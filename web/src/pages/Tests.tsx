import { useEffect, useState } from "react";
import { api, type Completeness } from "../api";
import { useLoad } from "../hooks";
import { fmt } from "../format";
import { Empty, ErrorNote, Loading, PageHeader } from "../components/Shell";

const pct = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? `${Math.round(v * 100)}%` : "–");

function Rate({ row, level }: { row: Completeness; level: string }) {
  const c = row[`c_${level}`], lo = row[`lo_${level}`], hi = row[`hi_${level}`];
  return (
    <span className="num">
      {pct(c)} <span className="text-xs text-faint">({pct(lo)} to {pct(hi)})</span>
    </span>
  );
}

function RateTable({ title, rows, by, label, levels }: { title: string; rows: Completeness[]; by: string; label: (v: unknown) => string; levels: { key: string; label: string }[] }) {
  if (!rows.length) return null;
  return (
    <section>
      <h2 className="section-title mb-2">{title}</h2>
      <div className="overflow-x-auto border-y border-line">
        <table className="table">
          <thead>
            <tr>
              <th />
              <th className="text-right">Fakes</th>
              {levels.map((l) => <th key={l.key} className="text-right">{l.label}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td className="num">{label(r[by])}</td>
                <td className="num text-right">{fmt(r.n)}</td>
                {levels.map((l) => <td key={l.key} className="text-right"><Rate row={r} level={l.key} /></td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Grid({ rows }: { rows: Completeness[] }) {
  const sizes = [...new Set(rows.map((r) => Number(r.rp_rearth)))].sort((a, b) => a - b);
  const lengths = [...new Set(rows.map((r) => Number(r.t14_h)))].sort((a, b) => a - b);
  const at = (s: number, l: number) => rows.find((r) => Number(r.rp_rearth) === s && Number(r.t14_h) === l);
  return (
    <section>
      <h2 className="section-title mb-2">Found by the search, by planet size and dip length</h2>
      <div className="overflow-x-auto">
        <table className="text-sm">
          <thead>
            <tr>
              <th className="px-2 py-1 text-left text-xs font-normal text-muted">Size (Earths) / length (hours)</th>
              {lengths.map((l) => <th key={l} className="num px-2 py-1 text-right text-xs font-normal text-muted">{l}</th>)}
            </tr>
          </thead>
          <tbody>
            {sizes.map((s) => (
              <tr key={s}>
                <td className="num px-2 py-1">{s}</td>
                {lengths.map((l) => {
                  const r = at(s, l);
                  const c = r ? Number(r.c_recovered) : NaN;
                  return (
                    <td key={l} className="num px-2 py-1 text-right" title={r ? `${r.k_recovered} of ${r.n}` : ""}
                      style={Number.isFinite(c) ? { background: `rgb(var(--accent) / ${0.08 + 0.45 * c})` } : undefined}>
                      {pct(c)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function Tests() {
  const list = useLoad(() => api.injections(), []);
  const done = (list.data ?? []).filter((r) => r.finished);
  const [name, setName] = useState<string | null>(null);
  useEffect(() => {
    if (!name && done.length) setName(done[done.length - 1].name);
  }, [done, name]);
  const detail = useLoad(() => (name ? api.injection(name) : Promise.resolve(null)), [name]);
  const d = detail.data;

  return (
    <>
      <PageHeader title="Fake-planet tests" meta={d && <span><span className="num text-ink">{fmt(d.n_fakes)}</span> fake planets</span>} />
      {list.loading && <Loading />}
      {list.error && <ErrorNote>{list.error}</ErrorNote>}
      {list.data && done.length === 0 && (
        <Empty title="No fake-planet tests on this computer yet">
          A fake-planet test hides made-up planet dips in real light curves of stars with no known planet, then runs SOLO's
          search and checks to see how many it finds. Start one in a terminal with <span className="num">solo inject</span>; its
          results appear here.
        </Empty>
      )}
      {done.length > 0 && (
        <div className="space-y-7">
          <p className="max-w-[860px] text-sm text-muted">
            Made-up planet dips were hidden in real light curves of stars with no known planet, and SOLO searched and checked
            them like any other star. The percentages say how many it found. The range in brackets is where the true rate very
            likely lies (95%), given how many fakes were tried.
          </p>
          {done.length > 1 && (
            <label className="flex items-center gap-2 text-sm">
              Test
              <select className="field" value={name ?? ""} onChange={(e) => setName(e.target.value)}>
                {done.map((r) => <option key={r.name} value={r.name}>{r.name}{r.rules_version ? ` (rules ${r.rules_version})` : ""}</option>)}
              </select>
            </label>
          )}
          {detail.loading && <Loading />}
          {detail.error && <ErrorNote>{detail.error}</ErrorNote>}
          {d && (
            <>
              <RateTable title="Overall" rows={d.overall} by="all" label={() => "All fakes"} levels={d.levels} />
              {d.grid && d.grid.length > 0 && <Grid rows={d.grid} />}
              <RateTable title="By planet size (Earths)" rows={d.by_size} by="rp_rearth" label={(v) => fmt(v, 1)} levels={d.levels} />
              <RateTable title="By dip length (hours)" rows={d.by_length} by="t14_h" label={(v) => fmt(v, 1)} levels={d.levels} />
              <RateTable title="By star brightness (TESS magnitude)" rows={d.by_brightness} by="tmag_bin" label={(v) => String(v)} levels={d.levels} />
              <RateTable title="By kind of star" rows={d.by_host} by="host_kind" label={(v) => (v === "quiet" ? "quiet stars" : v === "noisy" ? "noisy stars" : String(v))} levels={d.levels} />
            </>
          )}
        </div>
      )}
    </>
  );
}
