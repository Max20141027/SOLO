import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, type MlRow } from "../api";
import { useLoad } from "../hooks";
import { fmt } from "../format";
import { Empty, ErrorNote, Loading, PageHeader } from "../components/Shell";
import { ModelPicker } from "../components/ModelChoice";

const VETO_WORDS: Record<string, string> = {
  codip: "same dip in nearby stars",
  known_object: "already a catalogued object",
  stellar_companion: "companion star",
  neighbour_leak: "light leak from a nearby star",
  sector_coincidence: "other stars dipping at the same time",
  time_cluster: "many stars dipping at the same moment",
  qlp_crosscheck: "MIT's own light curve shows no dip",
  "both models low": "both models score it low",
};

function Score({ v }: { v?: number | null }) {
  if (v === null || v === undefined || !Number.isFinite(v)) return <span className="text-faint">–</span>;
  return <span className={`num ${v >= 0.9 ? "text-ink font-medium" : "text-muted"}`}>{v.toFixed(2)}</span>;
}

function MlTable({ rows, runId, total }: { rows: MlRow[]; runId: string; total: number }) {
  const nav = useNavigate();
  return (
    <div className="overflow-x-auto border-y border-line">
      <table className="table">
        <thead>
          <tr>
            <th className="text-right">#</th>
            <th>Star</th>
            <th className="text-right">Hours</th>
            <th className="text-right">Depth (ppm)</th>
            <th className="text-right" title="Model 1 reads the check results">Model 1</th>
            <th className="text-right" title="Model 2 looks at the dip's shape">Model 2</th>
            <th>Checks</th>
            <th>Why model 1 scored it so</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.event_id} className="cursor-pointer" onClick={() => nav(`/runs/${encodeURIComponent(runId)}/dip/${encodeURIComponent(r.event_id)}`)}>
              <td className="num text-right text-faint" title={`rank ${r.m1_rank} of ${total}`}>{i + 1}</td>
              <td className="num">
                <span className="link">TIC {r.tic_id}</span>
                {(r.known || r.p2_verdict === "known") && <span className="ml-2 text-xs text-muted">catalogued</span>}
              </td>
              <td className="num text-right">{fmt(r.duration_h, 1)}{r.measured_duration_h ? <span className="text-faint"> ({fmt(r.measured_duration_h, 1)})</span> : null}</td>
              <td className="num text-right">{fmt(Math.round(r.depth_ppm ?? NaN))}</td>
              <td className="text-right"><Score v={r.m1_score} /></td>
              <td className="text-right">
                <Score v={r.m2_score} />
                {r.m2_disagrees && <span className="ml-1 text-xs text-warn" title="The two models disagree strongly">disagrees</span>}
              </td>
              <td className="text-sm">{r.p2_verdict ?? "–"}{r.p2_lead_grade ? <span className="text-accent"> lead {r.p2_lead_grade}</span> : null}</td>
              <td className="max-w-[420px] text-xs text-muted">{r.m1_reasons}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Models() {
  const { runId = "" } = useParams();
  const [tick, setTick] = useState(0);
  const [note, setNote] = useState<string | null>(null);
  const ml = useLoad(() => api.runMl(runId), [runId, tick]);
  const d = ml.data;

  const [pick, setPick] = useState<string | null>(null);

  async function score(model?: string) {
    try {
      await api.addJob("ml", { run_id: runId, model });
      setNote("Started. Follow it on the Search page; this page shows the result when it's done.");
      setTick((t) => t + 1);
    } catch (e) {
      setNote(String(e));
    }
  }

  const usedName = d?.scored_with?.name;
  const choices = d?.models.choices ?? [];
  const several = choices.length > 1;
  // What the picker starts on: the model this run was scored with, or the one picked when it was started.
  const usedId = d?.scored_with?.id ?? d?.model ?? "base";
  const picked = choices.find((c) => c.id === (pick ?? usedId)) ?? choices[0];

  return (
    <>
      <PageHeader
        crumbs={[{ to: "/", label: "Runs" }, { to: `/runs/${encodeURIComponent(runId)}`, label: runId }]}
        title="Planet models"
        meta={d?.scored && (
          <span>
            <span className="num text-ink">{fmt(d.n_kept)}</span> of <span className="num text-ink">{fmt(d.n_dips)}</span> dips kept
          </span>
        )}
      />
      {ml.loading && <Loading />}
      {ml.error && <ErrorNote>{ml.error}</ErrorNote>}
      {d && !d.scored && (
        <Empty title="This run hasn't been scored by the planet models yet">
          {d.models.installed ? (
            <>
              <p>Runs checked with SOLO 0.7 or later are scored by themselves. For this one, start it here; it takes a few minutes.</p>
              {several && picked && (
                <div className="mt-3 max-w-[720px] text-left">
                  <ModelPicker name="run-planet-model" choices={choices} value={picked.id} onChange={setPick} />
                </div>
              )}
              <button className="btn-accent mt-3" onClick={() => score(several ? picked?.id : undefined)} disabled={!!note || (several && !picked?.ready)}>
                {several && picked ? `Score with ${picked.name}` : "Score with the planet models"}
              </button>
            </>
          ) : (
            <p>
              The planet model files are missing from this copy of SOLO. They come with SOLO, so installing SOLO again puts them
              back. The checks work the same without them.
            </p>
          )}
          {note && <p className="mt-2 text-accent">{note}</p>}
        </Empty>
      )}
      {d?.scored && (
        <div className="space-y-7">
          <p className="max-w-[860px] text-sm text-muted">
            Two models give every dip a planet score from 0 to 1: model 1 reads the results of the checks, model 2 looks only
            at the dip's shape. They are a second opinion next to SOLO's checks, not a replacement. A dip is dropped only
            when a strong check failed, both models score it low, many stars dip at the same moment, or MIT's own light curve
            clearly shows no dip. Hours in brackets are the length measured on the unsmoothed light.
          </p>
          <div className="max-w-[860px] text-sm">
            <p>
              Model 1 for this run: <span className="font-semibold text-ink">{usedName ?? "Base"}</span>.
            </p>
            {several && picked && (
              <details className="mt-2 rounded border border-line bg-raised p-3">
                <summary className="cursor-pointer text-ink">Score this run again with another model</summary>
                <p className="mb-2 mt-2 text-muted">
                  Scoring again replaces the scores on this page with the picked model's. The checks are not run again, and
                  it takes a few minutes. Other runs keep their own model.
                </p>
                <ModelPicker name="run-planet-model" choices={choices} value={picked.id} onChange={setPick} />
                <button className="btn-accent mt-3" onClick={() => score(picked.id)} disabled={!picked.ready || !!note || picked.id === usedId}>
                  {picked.id === usedId ? `Already scored with ${picked.name}` : `Score again with ${picked.name}`}
                </button>
                {note && <p className="mt-2 text-accent">{note}</p>}
              </details>
            )}
          </div>
          <section>
            <h2 className="section-title mb-2">New dips: not on any catalogue we checked ({fmt(d.new?.length ?? 0)} shown)</h2>
            {d.new && d.new.length > 0 ? <MlTable rows={d.new} runId={runId} total={d.n_dips ?? 0} /> : <p className="text-sm text-muted">None kept.</p>}
          </section>
          <section>
            <h2 className="section-title mb-2">All kept dips, best score first</h2>
            <MlTable rows={d.kept ?? []} runId={runId} total={d.n_dips ?? 0} />
          </section>
          <section className="max-w-[560px]">
            <h2 className="section-title mb-2">Why dips were dropped</h2>
            <table className="table">
              <tbody>
                {Object.entries(d.dropped_by ?? {}).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
                  <tr key={k}><td>{VETO_WORDS[k] ?? k}</td><td className="num text-right">{fmt(v)}</td></tr>
                ))}
              </tbody>
            </table>
          </section>
          <p className="text-xs text-muted">
            See also the <Link className="link" to="/tests">fake-planet tests</Link>, which measure how many planets SOLO finds.
          </p>
        </div>
      )}
    </>
  );
}
