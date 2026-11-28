import { forwardRef, useState } from "react";
import { api, type LogEntry } from "../api";
import { RATINGS } from "../checks";

export function RatingBar({ value, onRate, busy }: { value?: number; onRate: (n: number) => void; busy?: boolean }) {
  return (
    <div>
      <div className="grid grid-cols-5 overflow-hidden rounded border border-line" role="radiogroup" aria-label="Your rating">
        {RATINGS.map((r) => {
          const on = value === r.n;
          const tone = r.n >= 4 ? "bg-good text-panel" : r.n === 3 ? "bg-warn text-panel" : "bg-faint text-panel";
          return (
            <button
              key={r.n}
              role="radio"
              aria-checked={on}
              disabled={busy}
              onClick={() => onRate(r.n)}
              title={`${r.n}: ${r.word} (key ${r.n})`}
              className={`border-r border-line py-2 text-center transition-colors last:border-r-0 ${on ? tone : "text-muted hover:bg-raised hover:text-ink"}`}
            >
              <div className="num text-base font-medium leading-none">{r.n}</div>
            </button>
          );
        })}
      </div>
      <div className="mt-1 flex justify-between text-2xs text-faint">
        <span>ruled out</span>
        <span>{value ? RATINGS[value - 1].word : "not rated"}</span>
        <span>confirmed</span>
      </div>
    </div>
  );
}

export const NoteComposer = forwardRef<HTMLTextAreaElement, { runId?: string; eventId?: string; onSaved?: (e: LogEntry) => void; compact?: boolean }>(
  function NoteComposer({ runId, eventId, onSaved, compact }, ref) {
    const [text, setText] = useState("");
    const [kind, setKind] = useState("note");
    const [err, setErr] = useState<string | null>(null);
    const [busy, setBusy] = useState(false);
    const save = async () => {
      setBusy(true);
      setErr(null);
      try {
        const e = await api.addLog({ message: text.trim(), kind, run_id: runId ?? null, event_id: eventId });
        setText("");
        onSaved?.(e);
      } catch (e) {
        setErr((e as Error).message);
      } finally {
        setBusy(false);
      }
    };
    return (
      <form className="space-y-2" onSubmit={(e) => { e.preventDefault(); if (text.trim()) save(); }}>
        <textarea
          ref={ref}
          id={eventId ? `note-${eventId}` : "note-general"}
          className={`field w-full resize-y ${compact ? "h-16" : "h-24"}`}
          placeholder={eventId ? "What do you see in this dip?" : "What did you do, see or decide?"}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && text.trim()) save(); }}
        />
        <div className="flex flex-wrap items-center gap-2">
          <select className="field" value={kind} onChange={(e) => setKind(e.target.value)} aria-label="Kind of entry">
            {["note", "observation", "decision", "result", "question", "deviation"].map((k) => <option key={k}>{k}</option>)}
          </select>
          <button type="submit" className="btn-accent" disabled={!text.trim() || busy}>Add to log</button>
          <span className="text-2xs text-faint">Ctrl+Enter · entries can't be changed later</span>
          {err && <span className="text-xs text-bad">{err}</span>}
        </div>
      </form>
    );
  },
);

export function EntryList({ entries, empty }: { entries: LogEntry[]; empty?: string }) {
  if (!entries.length) return <p className="text-sm text-faint">{empty ?? "Nothing yet."}</p>;
  return (
    <ol className="space-y-2">
      {entries.map((e, i) => (
        <li key={e.ts + i} className="text-sm">
          <div className="flex items-baseline gap-2 text-2xs text-faint">
            <span className="num">{e.ts.slice(0, 16).replace("T", " ")} UTC</span>
            <span>{e.kind}</span>
          </div>
          <p className="whitespace-pre-wrap">{e.message}</p>
        </li>
      ))}
    </ol>
  );
}
