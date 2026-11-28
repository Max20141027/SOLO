import { useState } from "react";
import { api } from "../api";
import { useLoad } from "../hooks";
import { ErrorNote, Loading, PageHeader } from "../components/Shell";

const LIMIT_TEXT: Record<string, string> = {
  memory: "Memory",
  processor: "Processor cores",
  disk: "Free disk space",
  "tested limit": "Tested limit",
};

export default function Computer() {
  const dev = useLoad(() => api.device(), []);
  const settings = useLoad(() => api.settings(), []);
  const health = useLoad(() => api.health(), []);
  const [saved, setSaved] = useState<string | null>(null);
  const d = dev.data;
  const a = d?.advice;
  const chosen = settings.data?.max_parallel;

  const use = async (n: number | null) => {
    try {
      await api.saveSettings({ max_parallel: n });
      settings.reload();
      setSaved(n ? `SOLO will now run up to ${n} at once.` : "SOLO will follow this check.");
    } catch (e) {
      setSaved((e as Error).message);
    }
  };

  return (
    <>
      <PageHeader
        title="This computer"
        meta={<span>What this computer has, and how many whole sectors it can safely search at the same time.</span>}
        actions={<button className="btn" onClick={() => dev.reload()} disabled={dev.loading}>Check again</button>}
      />
      {dev.loading && !d && <Loading what="Looking at this computer" rows={6} />}
      {dev.error && <ErrorNote>Couldn't read this computer: {dev.error}</ErrorNote>}
      {d && a && (
        <div className="grid gap-x-10 gap-y-8 lg:grid-cols-2">
          <section data-tour="computer">
            <p className="text-[17px] leading-snug">
              {a.sectors_at_once === 0 ? (
                <>This computer should not search a whole sector right now.</>
              ) : (
                <>
                  This computer can safely search <span className="num font-semibold">{a.sectors_at_once}</span>{" "}
                  {a.sectors_at_once === 1 ? "sector" : "sectors"} at once, with <span className="num font-semibold">{a.workers_each}</span>{" "}
                  workers each.
                </>
              )}
            </p>
            <p className="mt-1 text-sm text-muted">
              The tightest limit is <span className="text-ink">{(LIMIT_TEXT[a.tightest] ?? a.tightest).toLowerCase()}</span>.
              {a.sectors_at_once > 1 && " SOLO downloads that many together, but searches them one after another: two searches at once were slower than one after the other."}
            </p>
            {a.notes.length > 0 && (
              <ul className="mt-3 space-y-1 border-l-2 border-warn pl-3 text-sm">
                {a.notes.map((n) => <li key={n}>{n}</li>)}
              </ul>
            )}
            {!health.data?.demo && (
              <div className="mt-4 flex flex-wrap items-center gap-2 text-sm">
                {chosen ? (
                  <>
                    <span className="text-muted">Your setting: up to <span className="num text-ink">{chosen}</span> at once.</span>
                    <button className="btn" onClick={() => use(null)}>Follow this check instead</button>
                  </>
                ) : (
                  <span className="text-muted">Searches you start follow this check.</span>
                )}
                {a.sectors_at_once > 0 && chosen !== a.sectors_at_once && chosen && (
                  <button className="btn" onClick={() => use(a.sectors_at_once)}>Use {a.sectors_at_once}</button>
                )}
                {saved && <span className="text-good">{saved}</span>}
              </div>
            )}

            <h2 className="section-title mb-1 mt-8 border-b border-line pb-1">How this was worked out</h2>
            <table className="kv">
              <tbody>
                <tr>
                  <th>Memory</th>
                  <td>({d.memory_total_gb} − {a.per_sector.system_reserve_gb} GB kept free) ÷ {a.per_sector.memory_gb} GB each = {a.limits.memory}</td>
                </tr>
                <tr>
                  <th>Processor</th>
                  <td>{d.cores_physical} cores ÷ {a.per_sector.cores} per search = {a.limits.processor}</td>
                </tr>
                <tr>
                  <th>Disk</th>
                  <td>({d.disk_free_gb} − {d.disk_floor_gb} GB kept free) ÷ {a.per_sector.download_gb} GB each = {a.limits.disk}</td>
                </tr>
                <tr>
                  <th>Tested limit</th>
                  <td>{a.limits["tested limit"]}</td>
                </tr>
                <tr>
                  <th className="font-medium text-ink">Smallest</th>
                  <td className="font-medium">{a.sectors_at_once}{d.battery && !d.battery.plugged_in ? " (1 on battery)" : ""}</td>
                </tr>
              </tbody>
            </table>
            <p className="mt-3 max-w-[70ch] text-xs text-muted">
              The costs per sector were measured on real runs: about {a.per_sector.memory_gb} GB of memory and{" "}
              {a.per_sector.download_gb} GB of downloads each. Five searches at once ran hot and were barely faster than one after
              another, so SOLO never suggests more than {a.per_sector.hard_cap}. These are estimates; watch the first run.
            </p>
          </section>

          <section>
            <h2 className="section-title mb-1 border-b border-line pb-1">What SOLO found</h2>
            <table className="kv">
              <tbody>
                <tr><th>System</th><td>{d.system} ({d.machine})</td></tr>
                <tr><th>Processor</th><td className="!font-sans">{d.cpu || "unknown"}</td></tr>
                <tr><th>Cores</th><td>{d.cores_physical} ({d.cores_logical} threads)</td></tr>
                {d.cpu_mhz ? <tr><th>Speed</th><td>{(d.cpu_mhz / 1000).toFixed(1)} GHz</td></tr> : null}
                <tr><th>Busy right now</th><td>{Math.round(d.cpu_busy_percent)}%</td></tr>
                <tr><th>Memory</th><td>{d.memory_total_gb} GB ({d.memory_free_gb} GB free now)</td></tr>
                <tr><th>Data folder</th><td className="break-all">{d.disk_path}</td></tr>
                <tr><th>Disk there</th><td>{d.disk_free_gb} GB free of {d.disk_total_gb} GB</td></tr>
                <tr>
                  <th>Power</th>
                  <td>{d.battery ? `battery ${d.battery.percent}%, ${d.battery.plugged_in ? "plugged in" : "not plugged in"}` : "mains"}</td>
                </tr>
              </tbody>
            </table>
          </section>
        </div>
      )}
    </>
  );
}
