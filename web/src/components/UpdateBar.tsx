import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, UPDATE_CHANGED, type UpdateStatus } from "../api";

const AUTO_WAIT_S = 60;
// SOLO looks for an update a few seconds after it opens; look again once that is done,
// instead of leaving the bar empty until the next once-a-minute look.
const FIRST_LOOKS_MS = [8000, 20000];

/** A thin bar under the header: an update is ready, installing, or just installed. */
export default function UpdateBar() {
  const [u, setU] = useState<UpdateStatus | null>(null);
  const [count, setCount] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    const load = () => api.update().then((x) => live && setU(x)).catch(() => {});
    load();
    const busy = u && ["preparing", "pausing", "installing", "checking"].includes(u.status);
    const t = setInterval(load, busy ? 3000 : 60000);
    // A check started from Settings says so, and the bar shows its result at once.
    window.addEventListener(UPDATE_CHANGED, load);
    return () => { live = false; clearInterval(t); window.removeEventListener(UPDATE_CHANGED, load); };
  }, [u?.status]);

  useEffect(() => {
    const timers = FIRST_LOOKS_MS.map((ms) => setTimeout(() => api.update().then(setU).catch(() => {}), ms));
    return () => timers.forEach(clearTimeout);
  }, []);

  const deferred = !!u?.deferred_until && u.deferred_until * 1000 > Date.now();
  const ready = u?.status === "available" && u.can_install && !deferred;

  // Automatic updates: a minute's notice, with a way out.
  useEffect(() => {
    if (ready && u?.auto && count === null) setCount(AUTO_WAIT_S);
    if (!ready) setCount(null);
  }, [ready, u?.auto, count]);
  useEffect(() => {
    if (count === null) return;
    if (count <= 0) { install(); return; }
    const t = setTimeout(() => setCount((c) => (c === null ? null : c - 1)), 1000);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [count]);

  const install = async () => {
    setCount(null);
    setErr(null);
    try { setU(await api.updateApply()); } catch (e) { setErr((e as Error).message); }
  };
  const later = async () => { setCount(null); setU(await api.updateLater()); };
  const seen = async () => setU(await api.updateSeen());

  if (!u) return null;
  const bar = "no-print border-t border-line px-4 py-1.5 text-sm";
  if (["preparing", "pausing", "installing"].includes(u.status))
    return (
      <div className={`${bar} bg-accent/5`}>
        <span className="font-medium">Updating to SOLO {u.version}.</span> <span className="text-muted">{u.step}.</span>{" "}
        {u.status === "installing" && <span className="text-muted">This window closes and SOLO reopens by itself.</span>}
      </div>
    );
  if (u.just_updated)
    return (
      <div className={`${bar} ${u.just_updated.ok ? "bg-good/5" : "bg-warn/10"}`}>
        {u.just_updated.message}{" "}
        {u.just_updated.ok && <Link className="link" to="/changelog" onClick={seen}>Changelog</Link>}
        <button className="ml-3 text-muted hover:text-ink" onClick={seen}>Dismiss</button>
      </div>
    );
  if (ready)
    return (
      <div className={`${bar} bg-accent/5`}>
        <span className="font-medium">SOLO {u.version} is ready.</span>{" "}
        {u.changes?.[0]?.items?.[0] && <span className="text-muted">{u.changes[0].items[0]} </span>}
        <Link className="link" to="/changelog">Changelog</Link>
        <span className="ml-3 inline-flex gap-2 align-middle">
          <button className="btn-accent py-0.5 text-xs" onClick={install}>{count !== null ? `Updating in ${count} s` : "Update now"}</button>
          <button className="btn py-0.5 text-xs" onClick={later}>Later</button>
        </span>
        <span className="ml-3 text-xs text-faint">Running searches pause and continue after the update.</span>
        {err && <span className="ml-3 text-bad">{err}</span>}
      </div>
    );
  return null;
}
