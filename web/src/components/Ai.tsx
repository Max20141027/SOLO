import { useEffect, useRef, useState } from "react";
import { api, type AiStatus, type Review } from "../api";
import { useLoad } from "../hooks";

const gb = (n: number) => `${(n / 1e9).toFixed(1)} GB`;

export function Brief({ lines, title = "SOLO brief" }: { lines?: string[]; title?: string }) {
  if (!lines || lines.length === 0) return null;
  return (
    <section className="frame px-4 py-3">
      <h2 className="section-title mb-1">{title}</h2>
      <p className="text-sm leading-relaxed">{lines.join(" ")}</p>
    </section>
  );
}

export function SoloReview({ review }: { review?: Review }) {
  if (!review) return null;
  return (
    <section className="frame px-4 py-3">
      <h2 className="section-title mb-1 flex items-baseline gap-2">
        SOLO's suggestion
        <span className="text-2xs font-normal text-faint">by fixed rules · not your rating</span>
      </h2>
      <p className="text-sm">
        {review.rating !== null && <span className="num mr-1 text-ink">{review.rating}</span>}
        <span className="font-medium">{review.label}</span>
      </p>
      <ul className="mt-1 list-disc space-y-0.5 pl-5 text-xs text-muted">
        {review.reasons.map((r) => <li key={r}>{r}</li>)}
      </ul>
    </section>
  );
}

export function AiDownload({ status, onChange }: { status: AiStatus; onChange: () => void }) {
  const [err, setErr] = useState<string | null>(null);
  if (!status.supported) return <p className="text-xs text-muted">Ask SOLO doesn't work on this computer: {status.why_not}.</p>;
  if (status.downloading) {
    const pct = status.total_bytes ? Math.round((100 * status.done_bytes) / status.total_bytes) : 0;
    return (
      <div className="text-xs text-muted">
        Downloading SOLO AI: {gb(status.done_bytes)} of {gb(status.total_bytes || status.approx_bytes)} ({pct}%).
        <div className="mt-1 h-1.5 w-full bg-line"><div className="h-1.5 bg-accent" style={{ width: `${pct}%` }} /></div>
      </div>
    );
  }
  return (
    <div className="text-xs text-muted">
      <button className="btn" onClick={() => api.aiDownload().then(onChange).catch((e) => setErr(String(e)))}>
        Download SOLO AI ({gb(status.approx_bytes)})
      </button>
      <p className="mt-1">
        A small free model ({status.model}) that runs on this computer. Downloaded once from its public page; your
        questions never leave this computer.
      </p>
      {(err || status.error) && <p className="mt-1 text-bad">{err || `The last download stopped: ${status.error}`}</p>}
    </div>
  );
}

export function AskBox({ runId, eventId, placeholder }: { runId?: string; eventId?: string; placeholder?: string }) {
  const [tick, setTick] = useState(0);
  const st = useLoad(() => api.ai(), [tick]);
  const [q, setQ] = useState("");
  const [answer, setAnswer] = useState<{ text: string; done: boolean; error: string | null } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const timer = useRef<number | null>(null);

  useEffect(() => {
    if (st.data?.downloading) {
      const t = window.setTimeout(() => setTick((n) => n + 1), 1500);
      return () => window.clearTimeout(t);
    }
  }, [st.data]);
  useEffect(() => () => { if (timer.current) window.clearInterval(timer.current); }, []);

  async function ask() {
    setErr(null);
    setAnswer({ text: "", done: false, error: null });
    try {
      const { id } = await api.ask(q, runId, eventId);
      timer.current = window.setInterval(async () => {
        try {
          const a = await api.answer(id);
          setAnswer(a);
          if (a.done && timer.current) window.clearInterval(timer.current);
        } catch (e) {
          setErr(String(e));
          if (timer.current) window.clearInterval(timer.current);
        }
      }, 400);
    } catch (e) {
      setErr(String(e));
      setAnswer(null);
    }
  }

  const s = st.data;
  return (
    <section className="frame px-4 py-3">
      <h2 className="section-title mb-2 flex items-baseline gap-2">
        Ask SOLO <span className="text-2xs font-normal text-faint">AI on this computer · can be wrong</span>
      </h2>
      {s && !s.installed && <AiDownload status={s} onChange={() => setTick((n) => n + 1)} />}
      {s?.installed && (
        <>
          <div className="flex gap-2">
            <input className="field min-w-0 flex-1 text-sm" value={q} maxLength={1000} onChange={(e) => setQ(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && q.trim() && (!answer || answer.done)) ask(); }}
              placeholder={placeholder ?? "For example: why was this dip thrown out?"} aria-label="Question for SOLO" />
            <button className="btn-accent" disabled={!q.trim() || (answer !== null && !answer.done)} onClick={ask}>Ask</button>
          </div>
          {answer && (
            <div className="mt-2 whitespace-pre-wrap text-sm">
              {answer.text || (!answer.done && <span className="text-muted">Thinking (the first answer takes longest)…</span>)}
              {answer.error && <p className="text-bad">{answer.error}</p>}
            </div>
          )}
        </>
      )}
      {err && <p className="mt-1 text-xs text-bad">{err}</p>}
    </section>
  );
}
