import { api } from "../api";
import { useLoad } from "../hooks";
import { ErrorNote, Loading, PageHeader } from "../components/Shell";

export default function Downloads() {
  const d = useLoad(() => api.downloads(), []);
  const data = d.data;
  return (
    <>
      <PageHeader
        title="Downloads"
        meta={data && <span>Checked <span className="num text-ink">{data.checked.replace("T", " ").replace("+00:00", " UTC")}</span>.</span>}
      />
      {d.loading && <Loading />}
      {d.error && <ErrorNote>{d.error}</ErrorNote>}
      {data && (
        <div className="max-w-[760px] space-y-7">
          <p className="text-sm">
            SOLO has been installed <span className="num text-lg text-ink">{data.installs}</span>{" "}
            {data.installs === 1 ? "time" : "times"}, and copies of it have updated themselves{" "}
            <span className="num text-lg text-ink">{data.updates}</span> {data.updates === 1 ? "time" : "times"}.
          </p>
          <section>
            <h2 className="section-title mb-1 border-b border-line pb-1">By version</h2>
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-muted">
                <tr>
                  <th className="py-1 font-normal">Version</th>
                  <th className="font-normal">Date</th>
                  <th className="text-right font-normal">Installed</th>
                  <th className="text-right font-normal">Updated to it</th>
                </tr>
              </thead>
              <tbody>
                {data.releases.filter((r) => !r.draft).map((r) => (
                  <tr key={r.version} className="border-t border-line" title={r.files.map((f) => `${f.name}: ${f.count}`).join("\n")}>
                    <td className="num py-1">{r.version}</td>
                    <td className="num text-muted">{r.date}</td>
                    <td className="num text-right">{r.installs}</td>
                    <td className="num text-right">{r.updates}</td>
                  </tr>
                ))}
                {data.before_releases.map((b) => (
                  <tr key={b.what} className="border-t border-line">
                    <td className="py-1" colSpan={2}>{b.what}</td>
                    <td className="num text-right">{b.count}</td>
                    <td className="num text-right text-faint">–</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
          <p className="text-xs text-muted">
            These are GitHub's own counts, which anyone can look up. GitHub counts each time one of SOLO's install files is
            fetched, and each time a copy of SOLO fetches its update. SOLO itself never sends anything about the people who
            use it. The numbers are rough: one person installing twice counts twice, copies passed on by hand are not counted,
            and "updated to it" is only counted for versions after 0.6.2. Versions up to 0.6.1 also include a few fetches by
            SOLO's own test machines. Hold the mouse over a row to see each file.
          </p>
        </div>
      )}
    </>
  );
}
