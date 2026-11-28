import { Link } from "react-router-dom";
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
            SOLO has been downloaded <span className="num text-lg text-ink">{data.total}</span>{" "}
            {data.total === 1 ? "time" : "times"}.
          </p>
          <section>
            <h2 className="section-title mb-1 border-b border-line pb-1">By version</h2>
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-muted">
                <tr><th className="py-1 font-normal">Version</th><th className="font-normal">Date</th><th className="font-normal">Files</th><th className="text-right font-normal">Downloads</th></tr>
              </thead>
              <tbody>
                {data.releases.filter((r) => !r.draft).map((r) => (
                  <tr key={r.version} className="border-t border-line">
                    <td className="num py-1">{r.version}</td>
                    <td className="num text-muted">{r.date}</td>
                    <td className="text-muted">{r.files.map((f) => `${f.name} (${f.count})`).join(", ") || "none"}</td>
                    <td className="num text-right">{r.count}</td>
                  </tr>
                ))}
                {data.before_releases.map((b) => (
                  <tr key={b.what} className="border-t border-line">
                    <td className="py-1" colSpan={3}>{b.what}</td>
                    <td className="num text-right">{b.count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
          <p className="text-xs text-muted">
            GitHub counts each download of a SOLO installer from a release page. SOLO itself never sends anything about the
            people who use it. Copies passed on by hand aren't counted, and one person downloading twice counts twice. Only
            your copy can see this page, because it needs the GitHub key in <Link className="link" to="/settings">Settings</Link>.
          </p>
        </div>
      )}
    </>
  );
}
