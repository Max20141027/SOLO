import { api } from "../api";
import { useLoad } from "../hooks";
import { ErrorNote, Loading, PageHeader } from "../components/Shell";

export default function Changelog() {
  const log = useLoad(() => api.changelog(), []);
  const up = useLoad(() => api.update(), []);
  const next = up.data?.status === "available" ? up.data.changes ?? [] : [];
  return (
    <>
      <PageHeader title="Changelog" meta={log.data && <span>You have SOLO <span className="num text-ink">{log.data.current}</span>.</span>} />
      {log.loading && <Loading />}
      {log.error && <ErrorNote>{log.error}</ErrorNote>}
      <div className="max-w-[760px] space-y-7">
        {next.map((e) => (
          <section key={"n" + e.version}>
            <h2 className="mb-1 flex items-baseline gap-3 border-b border-line pb-1">
              <span className="num section-title">{e.version}</span>
              <span className="text-xs text-accent">ready to install</span>
              <span className="num ml-auto text-xs text-faint">{e.date}</span>
            </h2>
            <ul className="list-disc space-y-1 pl-5 text-sm">{e.items.map((i) => <li key={i}>{i}</li>)}</ul>
          </section>
        ))}
        {(log.data?.entries ?? []).map((e) => (
          <section key={e.version}>
            <h2 className="mb-1 flex items-baseline gap-3 border-b border-line pb-1">
              <span className="num section-title">{e.version}</span>
              {e.version === log.data?.current && <span className="text-xs text-muted">your version</span>}
              <span className="num ml-auto text-xs text-faint">{e.date}</span>
            </h2>
            <ul className="list-disc space-y-1 pl-5 text-sm">{e.items.map((i) => <li key={i}>{i}</li>)}</ul>
          </section>
        ))}
      </div>
    </>
  );
}
