import { useEffect, useState } from "react";
import Intro from "../components/Intro";
import { Link } from "react-router-dom";
import { api } from "../api";
import { useLoad } from "../hooks";
import { ErrorNote, Loading, PageHeader } from "../components/Shell";
import { useTheme } from "../theme";
import { AiDownload } from "../components/Ai";

export default function Settings() {
  const s = useLoad(() => api.settings(), []);
  const health = useLoad(() => api.health(), []);
  const { mode, setMode } = useTheme();
  const [folder, setFolder] = useState("");
  const [parallel, setParallel] = useState("");
  const [introAgain, setIntroAgain] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  useEffect(() => {
    if (s.data) {
      setFolder(s.data.data_root);
      setParallel(s.data.max_parallel ? String(s.data.max_parallel) : "");
    }
  }, [s.data]);
  const demo = !!health.data?.demo;
  const up = useLoad(() => api.update(), []);
  const [key, setKey] = useState("");
  const [upMsg, setUpMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const saveKey = async (value: string) => {
    setUpMsg(null);
    try {
      await api.saveSettings({ github_token: value });
      setKey("");
      s.reload();
      const st = await api.updateCheck();
      up.setData(st);
      setUpMsg(st.status === "error" ? { ok: false, text: st.error ?? "check failed" } : { ok: true, text: value ? "Key saved and working." : "Key removed." });
    } catch (e) {
      setUpMsg({ ok: false, text: (e as Error).message });
    }
  };
  const checkNow = async () => {
    setUpMsg(null);
    const st = await api.updateCheck();
    up.setData(st);
    if (st.status === "error") setUpMsg({ ok: false, text: st.error ?? "check failed" });
    else setUpMsg({ ok: true, text: st.status === "available" ? `SOLO ${st.version} is ready (see the bar at the top).` : "You have the newest version." });
  };
  const u = up.data;

  const save = async () => {
    setMsg(null);
    try {
      await api.saveSettings({ data_dir: folder, max_parallel: parallel ? Number(parallel) : null });
      s.reload();
      health.reload();
      setMsg({ ok: true, text: "Saved." });
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    }
  };

  return (
    <>
      <PageHeader title="Settings" />
      {s.loading && !s.data && <Loading />}
      {s.error && <ErrorNote>{s.error}</ErrorNote>}
      {s.data && (
        <div className="max-w-[720px] space-y-8">
          <section data-tour="data-folder">
            <h2 className="section-title mb-2 border-b border-line pb-1">Data folder</h2>
            <p className="mb-2 text-sm text-muted">
              Where SOLO keeps downloads and runs. Runs are read from the <code className="num">runs</code> folder inside it, and
              your ratings and notes go to <code className="num">research_log</code>.
            </p>
            <div className="flex gap-2">
              <input className="field num min-w-0 flex-1" value={folder} onChange={(e) => setFolder(e.target.value)} disabled={demo} aria-label="Data folder" placeholder="D:\SOLO_data" />
            </div>
            {health.data && !health.data.data_root_exists && !demo && (
              <p className="mt-2 text-sm text-warn">There is no folder at {health.data.data_root} yet. Type the full path of your SOLO data folder.</p>
            )}
            {demo && <p className="mt-2 text-sm text-muted">This is the example with made-up stars, so the folder can't be changed here.</p>}
          </section>

          <section>
            <h2 className="section-title mb-2 border-b border-line pb-1">Searches at once</h2>
            <p className="mb-2 text-sm text-muted">
              Leave empty to follow the check on <Link className="link" to="/computer">This computer</Link>. Downloads and searches
              count; checks and reports are light and always run.
            </p>
            <input className="field num w-24" inputMode="numeric" value={parallel} onChange={(e) => setParallel(e.target.value.replace(/\D/g, "").slice(0, 2))} disabled={demo} aria-label="Searches at once" placeholder="auto" />
          </section>

          {!demo && (
            <div className="flex items-center gap-3">
              <button className="btn-accent" onClick={save}>Save</button>
              {msg && <span className={`text-sm ${msg.ok ? "text-good" : "text-bad"}`}>{msg.text}</span>}
            </div>
          )}

          <section>
            <h2 className="section-title mb-2 border-b border-line pb-1">Be gentle</h2>
            <label className="flex items-start gap-2 text-sm">
              <input type="checkbox" className="mt-1 accent-accent" checked={!!s.data.gentle} disabled={demo}
                onChange={async (e) => { await api.saveSettings({ gentle: e.target.checked }); s.reload(); }} />
              <span>
                Use only two processor cores per job and run one job at a time, so the computer stays cool and usable for other things.
                Searches take longer. Applies to searches started after you turn it on.
              </span>
            </label>
            <button className="link mt-2 text-xs" onClick={() => setIntroAgain(true)}>What SOLO does on this computer and online</button>
            <Intro open={introAgain} onDone={() => setIntroAgain(false)} doneLabel="Close" />
          </section>

          <section data-tour="updates">
            <h2 className="section-title mb-2 border-b border-line pb-1">Updates</h2>
            <p className="mb-2 text-sm text-muted">
              You have SOLO <span className="num text-ink">{u?.current ?? "–"}</span> (<Link className="link" to="/changelog">changelog</Link>).
              SOLO looks for a new version every 6 hours. Before installing, it lets running checks finish and pauses searches; they
              continue by themselves afterwards.
            </p>
            <div className="mb-3 flex flex-wrap items-center gap-3 text-sm">
              <button className="btn" onClick={checkNow} disabled={demo}>Check now</button>
              <label className="flex items-center gap-2">
                <input type="checkbox" className="accent-accent" checked={u?.auto ?? false} disabled={demo}
                  onChange={async (e) => { await api.saveSettings({ auto_update: e.target.checked }); up.reload(); }} />
                Install updates by themselves (with a minute's notice). Off: SOLO asks first.
              </label>
            </div>
            {u && !u.can_install && <p className="mb-2 text-xs text-faint">This copy of SOLO was not set up by the installer, so it can't update itself.</p>}
            <div className="mt-4">
              <div className="mb-1 text-sm">GitHub key <span className="text-muted">(only while SOLO's code is private)</span></div>
              <p className="mb-2 text-xs text-muted">
                {s.data.has_github_token
                  ? "A key is saved on this computer. It is never shown again or sent anywhere except GitHub."
                  : "No key saved, so SOLO looks for public releases. Once SOLO is public, no key is needed."}
              </p>
              <div className="flex gap-2">
                <input className="field num min-w-0 flex-1" type="password" autoComplete="off" value={key} onChange={(e) => setKey(e.target.value.trim())}
                  placeholder={s.data.has_github_token ? "saved" : "github_pat_..."} disabled={demo} aria-label="GitHub key" />
                <button className="btn" disabled={demo || !key} onClick={() => saveKey(key)}>Save key</button>
                {s.data.has_github_token && <button className="btn" disabled={demo} onClick={() => saveKey("")}>Remove</button>}
              </div>
            </div>
            {upMsg && <p className={`mt-2 text-sm ${upMsg.ok ? "text-good" : "text-bad"}`}>{upMsg.text}</p>}
          </section>

          <AiSection />
          <section>
            <h2 className="section-title mb-2 border-b border-line pb-1">Colours</h2>
            <div className="seg" role="group" aria-label="Colour theme">
              {(["light", "dark", "system"] as const).map((m) => (
                <button key={m} aria-pressed={mode === m} onClick={() => setMode(m)}>
                  {m === "system" ? "Follow this computer" : m === "light" ? "Light" : "Dark"}
                </button>
              ))}
            </div>
          </section>

          <section>
            <h2 className="section-title mb-2 border-b border-line pb-1">About</h2>
            <table className="kv">
              <tbody>
                <tr><th>SOLO version</th><td>{health.data?.version ?? "–"}</td></tr>
                <tr><th>App files</th><td className="break-all">{s.data.app_home}</td></tr>
              </tbody>
            </table>
            <p className="mt-2 text-xs text-muted">
              SOLO runs only on this computer. It has no accounts and sends none of your results anywhere. It downloads public
              TESS data from NASA when you start a search, and asks GitHub whether there is a newer SOLO. Please credit SOLO
              (Maxwell Gergely) for any candidate found with it: <Link className="link" to="/cite">how to cite SOLO</Link>.
            </p>
          </section>
        </div>
      )}
    </>
  );
}

function AiSection() {
  const [tick, setTick] = useState(0);
  const st = useLoad(() => api.ai(), [tick]);
  useEffect(() => {
    if (st.data?.downloading) {
      const t = window.setTimeout(() => setTick((n) => n + 1), 1500);
      return () => window.clearTimeout(t);
    }
  }, [st.data]);
  const s = st.data;
  return (
    <section data-tour="ai">
      <h2 className="section-title mb-2 border-b border-line pb-1">SOLO AI</h2>
      <p className="mb-2 text-sm text-muted">
        Briefs, status lines and SOLO's suggested rating are always on and need nothing extra. "Ask SOLO" answers questions
        with a small free model that runs on this computer.
      </p>
      {s && !s.installed && <AiDownload status={s} onChange={() => setTick((n) => n + 1)} />}
      {s?.installed && (
        <p className="text-sm">
          Installed: {s.model}.{" "}
          <button className="btn ml-2 py-0.5 text-xs" onClick={() => api.aiRemove().then(() => setTick((n) => n + 1))}>Remove (frees about 2.8 GB)</button>
        </p>
      )}
    </section>
  );
}
