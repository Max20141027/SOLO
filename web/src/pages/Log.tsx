import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { useLoad } from "../hooks";
import { PREVIEW } from "../preview";
import { NoteComposer } from "../components/Notes";
import { ErrorNote, Loading, PageHeader } from "../components/Shell";

const KIND_CLS: Record<string, string> = {
  decision: "text-accent", result: "text-good", deviation: "text-bad", question: "text-info", rating: "text-data", observation: "text-warn",
};

export default function Log() {
  const log = useLoad(() => api.log(), []);
  const [kind, setKind] = useState("all");
  const [q, setQ] = useState("");
  const kinds = useMemo(() => [...new Set((log.data ?? []).map((e) => e.kind))].sort(), [log.data]);
  const days = useMemo(() => {
    const needle = q.trim().toLowerCase();
    const list = [...(log.data ?? [])]
      .filter((e) => (kind === "all" || e.kind === kind) && (!needle || e.message.toLowerCase().includes(needle)))
      .reverse();
    const out: [string, typeof list][] = [];
    for (const e of list) {
      const day = e.ts.slice(0, 10);
      if (!out.length || out[out.length - 1][0] !== day) out.push([day, []]);
      out[out.length - 1][1].push(e);
    }
    return out;
  }, [log.data, kind, q]);

  return (
    <>
      <PageHeader
        title="Research log"
        meta={<span>A dated record of what was done and decided. Entries are only ever added, never changed or removed, so it can be checked later.</span>}
        actions={!PREVIEW && (
          <>
            <a className="btn" href="/api/log/export.md">Save as Markdown</a>
            <button className="btn" onClick={() => window.print()}>Print / PDF</button>
          </>
        )}
      />
      <div className="grid gap-x-8 gap-y-6 lg:grid-cols-12">
        <div className="min-w-0 space-y-5 lg:col-span-8">
          <div className="no-print flex flex-wrap items-center gap-2">
            <div className="seg" role="group" aria-label="Kind">
              {["all", ...kinds].map((k) => <button key={k} aria-pressed={kind === k} onClick={() => setKind(k)}>{k}</button>)}
            </div>
            <input className="field ml-auto w-56" placeholder="Search entries" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search entries" />
          </div>
          {log.loading && <Loading rows={5} />}
          {log.error && <ErrorNote>{log.error}</ErrorNote>}
          {log.data && log.data.length === 0 && <p className="text-sm text-muted">No entries yet. Write the first one on the right.</p>}
          {days.map(([day, entries]) => (
            <section key={day}>
              <h2 className="num section-title border-b border-line pb-1">{day}</h2>
              <ol>
                {entries.map((e, i) => (
                  <li key={e.ts + i} className="grid grid-cols-[72px_88px_1fr] gap-x-3 border-b border-line py-2 text-sm">
                    <span className="num text-faint">{e.ts.slice(11, 19)}</span>
                    <span className={`text-xs leading-5 ${KIND_CLS[e.kind] ?? "text-muted"}`}>{e.kind}</span>
                    <div className="min-w-0">
                      <p className="whitespace-pre-wrap">{e.message}</p>
                      <div className="mt-0.5 flex flex-wrap gap-3 text-2xs text-faint">
                        <span>by {e.actor === "user" ? "you" : "SOLO"}</span>
                        {e.run_id && <Link className="num hover:text-accent" to={`/runs/${encodeURIComponent(e.run_id)}`}>run {e.run_id}</Link>}
                        {e.run_id && e.payload?.event_id && (
                          <Link className="num hover:text-accent" to={`/runs/${encodeURIComponent(e.run_id)}/dip/${encodeURIComponent(e.payload.event_id)}`}>dip {e.payload.event_id}</Link>
                        )}
                      </div>
                    </div>
                  </li>
                ))}
              </ol>
            </section>
          ))}
        </div>
        <aside className="no-print min-w-0 lg:col-span-4">
          <section className="lg:sticky lg:top-16">
            <h2 className="section-title mb-2 border-b border-line pb-1">New entry</h2>
            <NoteComposer onSaved={log.reload} />
          </section>
        </aside>
      </div>
    </>
  );
}
