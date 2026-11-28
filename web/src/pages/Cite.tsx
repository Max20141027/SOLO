import { useState } from "react";
import { api } from "../api";
import { useLoad } from "../hooks";
import { ErrorNote, Loading, PageHeader } from "../components/Shell";

/** One reference with a button that copies it. */
function Copyable({ label, text, mono = false }: { label: string; text: string; mono?: boolean }) {
  const [note, setNote] = useState("");
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setNote("Copied.");
    } catch {
      setNote("Couldn't copy by itself. Select the text and copy it by hand.");
    }
  }
  return (
    <section>
      <div className="mb-1 flex items-baseline justify-between border-b border-line pb-1">
        <h2 className="section-title">{label}</h2>
        <span className="text-xs text-muted">{note}</span>
      </div>
      <pre className={`frame whitespace-pre-wrap p-3 text-sm ${mono ? "num" : "font-sans"}`}>{text}</pre>
      <button className="btn mt-2 text-sm" onClick={copy}>Copy</button>
    </section>
  );
}

export default function Cite() {
  const c = useLoad(() => api.cite(), []);
  const data = c.data;
  return (
    <>
      <PageHeader title="How to cite SOLO" />
      {c.loading && <Loading />}
      {c.error && <ErrorNote>{c.error}</ErrorNote>}
      {data && (
        <div className="max-w-[760px] space-y-7">
          <p className="text-sm">
            If SOLO helped you find or check a candidate, please cite it. The reference below names the version you are
            using now (<span className="num text-ink">{data.version}</span>). Its number always leads to the newest version.
          </p>
          <Copyable label="For a report, a poster or a paper" text={data.text} />
          <Copyable label="For BibTeX" text={data.bibtex} mono />
          <p className="text-sm">
            The number is a DOI, a permanent address for SOLO at Zenodo:{" "}
            <button className="link num" onClick={() => api.openLink(data.url).catch(() => {})}>{data.url}</button>
          </p>
          <p className="text-xs text-muted">
            SOLO works with data from NASA's TESS mission, so please credit TESS and the MAST archive as well. Whatever SOLO
            finds is a candidate, never a discovery, until it is confirmed.
          </p>
        </div>
      )}
    </>
  );
}
