import { useMemo, useRef, useState, type ReactNode } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, type CandidateDetail, type TestRow } from "../api";
import { CHECKS, STAGE_NAMES, checkLabel } from "../checks";
import { btjdToUtc, fmt, planetRadius } from "../format";
import { useKeys, useLoad } from "../hooks";
import { getOrder } from "../order";
import { PREVIEW } from "../preview";
import DipPlot from "../components/DipPlot";
import SectorPlot from "../components/SectorPlot";
import { EntryList, NoteComposer, RatingBar } from "../components/Notes";
import { ErrorNote, Loading, PageHeader, Size, StatusMark, Unit, VerdictTag } from "../components/Shell";
import { AskBox, Brief, SoloReview } from "../components/Ai";

/** A plain section: a heading over a rule. Figures get a thin frame, like in a paper. */
function Panel({ title, right, children, figure = false }: { title: string; right?: ReactNode; children: ReactNode; figure?: boolean }) {
  return (
    <section>
      <div className="mb-1.5 flex items-baseline gap-3 border-b border-line pb-1">
        <h2 className="section-title shrink-0">{title}</h2>
        {right && <span className="ml-auto min-w-0 truncate text-right text-xs text-faint">{right}</span>}
      </div>
      {figure ? <div className="frame">{children}</div> : children}
    </section>
  );
}

function Rows({ rows }: { rows: [ReactNode, ReactNode, string?][] }) {
  return (
    <table className="w-full text-sm">
      <tbody>
        {rows.map(([k, v, hint], i) => (
          <tr key={i} className="border-b border-line last:border-0" title={hint}>
            <th className="w-[45%] py-1 pr-3 text-left font-normal text-muted">{k}</th>
            <td className="num py-1 text-right">{v}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function MetricTable({ m }: { m: Record<string, unknown> }) {
  const entries = Object.entries(m);
  if (!entries.length) return null;
  return (
    <table className="mt-2 w-full text-2xs">
      <tbody>
        {entries.map(([k, v]) => (
          <tr key={k} className="border-t border-line">
            <td className="num py-0.5 pr-2 text-faint">{k}</td>
            <td className="num py-0.5 text-right">{typeof v === "number" ? fmt(v, Math.abs(v) < 10 ? 3 : 1) : typeof v === "object" ? JSON.stringify(v) : fmt(v)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Checks({ tests }: { tests: TestRow[] }) {
  const [open, setOpen] = useState<string | null>(() => tests.find((t) => t.status === "fail" || t.status === "uncertain")?.test ?? null);
  if (!tests.length) return <p className="py-1 text-sm text-muted">The checks have not been run on this dip yet.</p>;
  const stages = [...new Set(tests.map((t) => t.tier))].sort();
  const counts = tests.reduce<Record<string, number>>((a, t) => ({ ...a, [t.status]: (a[t.status] ?? 0) + 1 }), {});
  return (
    <div>
      <div className="flex gap-3 py-1 text-xs text-muted">
        {(["pass", "fail", "uncertain", "not_run"] as const).filter((s) => counts[s]).map((s) => (
          <span key={s} className="flex items-center gap-1"><StatusMark status={s} /><span className="num">{counts[s]}</span> {s === "pass" ? "passed" : s === "fail" ? "failed" : s === "uncertain" ? "unsure" : "not run"}</span>
        ))}
      </div>
      {stages.map((st) => (
        <div key={st}>
          <div className="mt-2 border-b border-line pb-0.5 text-xs font-medium text-muted">{STAGE_NAMES[st] ?? `Stage ${st}`}</div>
          <ul>
            {tests.filter((t) => t.tier === st).map((t) => {
              const isOpen = open === t.test;
              return (
                <li key={t.test} className="border-b border-line last:border-0">
                  <button className="flex w-full items-center gap-2 py-1 text-left text-sm hover:bg-raised" aria-expanded={isOpen} onClick={() => setOpen(isOpen ? null : t.test)}>
                    <StatusMark status={t.status} />
                    <span className={t.status === "not_run" ? "text-faint" : ""}>{checkLabel(t.test)}</span>
                    <span className="num ml-auto text-2xs text-faint">{t.test}</span>
                  </button>
                  {isOpen && (
                    <div className="pb-2 pl-5 text-xs text-muted">
                      {CHECKS[t.test]?.asks && <p>{CHECKS[t.test].asks}</p>}
                      {t.note && <p className="mt-1 text-ink">{t.note}</p>}
                      {t.metrics && typeof t.metrics === "object" && <MetricTable m={t.metrics} />}
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </div>
  );
}

function summaryText(runId: string, d: CandidateDetail, cite: string): string {
  const e = d.event;
  const r = d.record ?? {};
  const lines = [
    "SOLO dip summary",
    `Star            TIC ${e.tic_id}`,
    `TESS sector     ${e.sector}`,
    `Mid-time        BTJD ${fmt(e.t0, 5)}${e.t0_err ? ` ± ${fmt(Number(e.t0_err) * 24 * 60, 1)} min` : ""} (about ${btjdToUtc(e.t0)} UTC)`,
    `Length          ${fmt(e.duration_h, 2)} h`,
    `Depth           ${fmt(e.depth_ppm, 0)} ± ${fmt(e.depth_err_ppm, 0)} ppm`,
    `S/N             ${fmt(e.snr_emp, 1)}`,
    `Result          ${d.verdict?.verdict ?? "not vetted"}${d.verdict?.stopped_at ? ` (stopped at ${d.verdict.stopped_at})` : ""}`,
    `Run             ${runId}`,
    "",
    "Checks",
    ...d.tests.map((t) => `  ${t.status.padEnd(9)} stage ${t.tier}  ${t.test}`),
    "",
    "SOLO run record (an aid to honesty, not proof)",
  ];
  for (const [k, label] of [["run_started_utc", "Run started (UTC)"], ["run_solo_version", "SOLO version"], ["code_commit", "Code version"], ["settings_fingerprint", "Settings fingerprint"], ["vetting_rules", "Vetting rules"], ["exported_at_utc", "This file made (UTC)"]])
    if (r[k] !== null && r[k] !== undefined) lines.push(`${label.padEnd(22)}${r[k]}`);
  lines.push("", "Please credit SOLO (Maxwell Gergely) for any candidate found with it.");
  if (cite) lines.push(`How to cite: ${cite}`);
  lines.push("");
  return lines.join("\n");
}

function saveText(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

export default function Dip() {
  const { runId = "", eventId = "" } = useParams();
  const nav = useNavigate();
  const detail = useLoad(() => api.candidate(runId, eventId), [runId, eventId]);
  const cut = useLoad(() => api.cutout(runId, eventId), [runId, eventId]);
  const brief = useLoad(() => api.dipBrief(runId, eventId), [runId, eventId]);
  const e = detail.data?.event;
  const lc = useLoad(() => (e ? api.lightcurve(runId, e.tic_id, e.sector) : Promise.resolve(null)), [runId, e?.tic_id, e?.sector]);
  const siblings = useLoad(() => api.candidates(runId), [runId]);
  const ratings = useLoad(() => api.ratings(runId), [runId]);
  const log = useLoad(() => api.log(), []);
  const cite = useLoad(() => api.cite(), []);
  const [zoom, setZoom] = useState(false);
  const [busy, setBusy] = useState(false);
  const noteRef = useRef<HTMLTextAreaElement>(null);

  const order = useMemo(() => getOrder(runId) ?? (siblings.data ?? []).map((r) => r.event_id), [runId, siblings.data]);
  const pos = order.indexOf(eventId);
  const go = (step: number) => {
    const next = order[pos + step];
    if (next) nav(`/runs/${encodeURIComponent(runId)}/dip/${encodeURIComponent(next)}`);
  };
  const rating = ratings.data?.[eventId]?.rating;
  const rate = async (n: number) => {
    if (n === rating || busy) return;
    setBusy(true);
    try {
      await api.addLog({ kind: "rating", rating: n, run_id: runId, event_id: eventId });
      ratings.reload();
      log.reload();
    } finally {
      setBusy(false);
    }
  };
  useKeys(
    {
      j: () => go(1), ArrowRight: () => go(1), k: () => go(-1), ArrowLeft: () => go(-1),
      Escape: () => nav(`/runs/${encodeURIComponent(runId)}`),
      z: () => setZoom((z) => !z),
      n: () => noteRef.current?.focus(),
      "1": () => rate(1), "2": () => rate(2), "3": () => rate(3), "4": () => rate(4), "5": () => rate(5),
    },
    [order, pos, runId, eventId, rating, busy],
  );

  if (detail.loading && !detail.data) return <Loading what="Reading the dip" rows={8} />;
  if (detail.error || !detail.data || !e) return <ErrorNote>Couldn't find this dip: {detail.error ?? "not in this run"}</ErrorNote>;
  const d = detail.data;
  const star = d.star ?? {};
  const size = planetRadius(e.depth_ppm, star.radius_rsun);
  const sameStar = (siblings.data ?? []).filter((r) => r.tic_id === e.tic_id);
  const notes = (log.data ?? []).filter((x) => x.payload?.event_id === eventId).reverse();
  const ingress = typeof e.ingress_frac === "number" ? e.ingress_frac : undefined;
  const failed = d.verdict?.stopped_at;

  return (
    <>
      <PageHeader
        crumbs={[{ to: "/", label: "Runs" }, { to: `/runs/${encodeURIComponent(runId)}`, label: runId }]}
        title={
          <span className="flex flex-wrap items-center gap-3">
            <span className="num">TIC {e.tic_id}</span>
            <VerdictTag verdict={d.verdict?.verdict as never} />
          </span>
        }
        meta={
          <>
            <span>Sector <span className="num text-ink">{e.sector}</span></span>
            <span>dip <span className="num text-ink">{e.rank_in_star ?? 1}</span> of <span className="num text-ink">{Math.max(1, sameStar.length)}</span> on this star</span>
            <span className="num text-faint">{e.event_id}</span>
          </>
        }
        actions={
          <>
            {!PREVIEW && <button className="btn" title="A text file with this dip's numbers, its checks and how to cite SOLO" onClick={() => saveText(`SOLO_TIC${e.tic_id}_S${e.sector}.txt`, summaryText(runId, d, cite.data?.text ?? ""))}>Save summary</button>}
            <div className="seg" role="group" aria-label="Step through dips">
              <button onClick={() => go(-1)} disabled={pos <= 0} title="Previous (k)">←</button>
              <button className="num pointer-events-none" tabIndex={-1}>{pos >= 0 ? `${pos + 1} / ${order.length}` : "–"}</button>
              <button onClick={() => go(1)} disabled={pos < 0 || pos >= order.length - 1} title="Next (j)">→</button>
            </div>
          </>
        }
      />

      {d.verdict?.verdict === "rejected" && failed && (
        <div className="mb-4 border-l-2 border-bad bg-bad/5 px-3 py-2 text-sm">
          <span className="font-medium">Rejected by “{checkLabel(failed)}”.</span>{" "}
          <span className="text-muted">{CHECKS[failed]?.asks}</span>
          {d.verdict.reasons?.length > 0 && <div className="num mt-1 text-xs text-muted">{d.verdict.reasons.join(" · ")}</div>}
        </div>
      )}

      <p className="num mb-5 text-[15px]">
        <span className="text-muted">depth</span> {fmt(e.depth_ppm, 0)} <span className="text-faint">± {fmt(e.depth_err_ppm, 0)} ppm</span>
        <span className="mx-2 text-line">|</span><span className="text-muted">length</span> {fmt(e.duration_h, 1)} h
        <span className="mx-2 text-line">|</span><span className="text-muted">S/N</span> {fmt(e.snr_emp, 1)}
        {size && <><span className="mx-2 text-line">|</span><span className="text-muted">if a planet</span> <Size r={size} /></>}
      </p>

      <div className="grid gap-x-8 gap-y-6 lg:grid-cols-12">
        <div className="min-w-0 space-y-6 lg:col-span-8">
          <div data-tour="dip-brief"><Brief lines={brief.data?.brief} /></div>
          <div data-tour="dip-plot"><Panel
            figure
            title="The dip"
            right={cut.data && <span>{cut.data.flattened ? "flattened" : "levelled with a straight line"} · line = trapezoid with the measured depth and length</span>}
          >
            {cut.loading && <div className="p-3"><Loading rows={5} /></div>}
            {cut.error && <p className="p-3 text-sm text-muted">The light curve for this star isn't on this computer, so the dip can't be drawn.</p>}
            {cut.data && <div className="anim-fade"><DipPlot cut={cut.data} ingressFrac={ingress} /></div>}
          </Panel></div>
          <Panel
            figure
            title="Whole sector"
            right={<button className="btn py-0.5 text-xs" onClick={() => setZoom((z) => !z)}>{zoom ? "Show whole sector" : "Zoom to dip"} <span className="kbd">z</span></button>}
          >
            {lc.loading && <div className="p-3"><Loading rows={3} /></div>}
            {lc.error && <p className="p-3 text-sm text-muted">The light curve for this star isn't on this computer.</p>}
            {lc.data && (
              <SectorPlot
                lc={lc.data}
                marks={sameStar.map((r) => ({ t0: r.t0, duration_h: r.duration_h, current: r.event_id === eventId }))}
                focus={zoom ? { t0: e.t0, duration_h: e.duration_h } : null}
              />
            )}
          </Panel>
          {sameStar.length > 1 && (
            <Panel title="Other dips on this star">
              <table className="table">
                <tbody>
                  {sameStar.filter((r) => r.event_id !== eventId).map((r) => (
                    <tr key={r.event_id} className="cursor-pointer" onClick={() => nav(`/runs/${encodeURIComponent(runId)}/dip/${encodeURIComponent(r.event_id)}`)}>
                      <td className="num link">{r.event_id}</td>
                      <td className="num text-right">BTJD {fmt(r.t0, 3)}</td>
                      <td className="num text-right">{fmt(r.depth_ppm, 0)} ppm</td>
                      <td className="num text-right">{fmt(r.duration_h, 1)} h</td>
                      <td className="num text-right">Δt {fmt(r.t0 - e.t0, 3)} d</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Panel>
          )}
        </div>

        <div className="min-w-0 space-y-6 lg:col-span-4">
          <div data-tour="dip-review"><SoloReview review={brief.data?.review} /></div>
          <div data-tour="dip-rating"><Panel title="Your rating" right="keys 1–5 · saved to the research log">
            <div className="space-y-3 pt-1">
              <RatingBar value={rating} onRate={rate} busy={busy} />
              <NoteComposer ref={noteRef} runId={runId} eventId={eventId} compact onSaved={() => log.reload()} />
              {notes.length > 0 && <div className="border-t border-line pt-2"><EntryList entries={notes} /></div>}
            </div>
          </Panel></div>
          <div data-tour="dip-ask"><AskBox runId={runId} eventId={eventId} /></div>
          <Panel title="Measured">
            <Rows
              rows={[
                ["Depth", <>{fmt(e.depth_ppm, 0)} <span className="text-faint">± {fmt(e.depth_err_ppm, 0)} ppm</span></>, "How much the star dimmed, in parts per million"],
                ["Length", `${fmt(e.duration_h, 2)} h`],
                ["Mid-time", <>BTJD {fmt(e.t0, 4)}{typeof e.t0_err === "number" && <span className="text-faint"> ± {fmt(e.t0_err * 1440, 0)} min</span>}</>],
                ["", <span className="text-faint">≈ {btjdToUtc(e.t0)} UTC</span>],
                ["S/N", <>{fmt(e.snr_emp, 1)} <span className="text-faint">(white noise {fmt(e.snr_white, 1)})</span></>, "Signal-to-noise from the star's own noise; the white-noise value assumes ideal noise"],
                ["Shape fit", <>{fmt(e.template_family)}{ingress !== undefined && <span className="text-faint"> · edges {fmt(ingress * 100, 0)}%</span>}</>],
                ["Covered by data", typeof e.coverage_frac === "number" ? `${fmt(e.coverage_frac * 100, 0)}%` : "–"],
                ["If a planet", size ? <>{fmt(size.earth, 1)}<Unit of="earth" /> <span className="text-faint">= {fmt(size.jupiter, 2)}</span><Unit of="jupiter" className="text-faint" /></> : "–", "√depth × star radius; rough: ignores light from other stars and grazing paths"],
              ]}
            />
          </Panel>
          <Panel title="Star">
            <Rows
              rows={[
                ["TESS mag", fmt(star.tmag, 2)],
                ["Temperature", star.teff_k ? `${fmt(star.teff_k, 0)} K` : "–"],
                ["Radius", star.radius_rsun ? <>{fmt(star.radius_rsun, 2)}<Unit of="sun" /></> : "–"],
                ...(star.ra_deg !== undefined && star.ra_deg !== null ? [["RA, Dec", `${fmt(star.ra_deg, 5)}, ${fmt(star.dec_deg, 5)}`] as [string, string]] : []),
              ]}
            />
          </Panel>
          <div data-tour="dip-checks"><Panel title="Checks"><Checks key={eventId} tests={d.tests} /></Panel></div>
          {d.record && (
            <Panel title="Run record" right="an aid to honesty, not proof">
              <Rows
                rows={[
                  ["Run started", d.record.run_started_utc ? `${String(d.record.run_started_utc).slice(0, 16).replace("T", " ")} UTC` : "–"],
                  ["SOLO version", fmt(d.record.run_solo_version ?? d.record.exported_by_solo_version)],
                  ["Code commit", d.record.code_commit ? `${String(d.record.code_commit).slice(0, 10)}${d.record.code_had_local_changes ? " + local changes" : ""}` : "–"],
                  ["Settings", d.record.settings_fingerprint ? String(d.record.settings_fingerprint).slice(0, 12) : "–"],
                  ["Vetting rules", fmt(d.record.vetting_rules)],
                ]}
              />
            </Panel>
          )}
          <p className="text-2xs text-faint">
            <Link className="hover:text-accent" to={`/viewer?run=${encodeURIComponent(runId)}&tic=${e.tic_id}&sector=${e.sector}`}>Open in the light-curve viewer</Link>
          </p>
        </div>
      </div>
    </>
  );
}
