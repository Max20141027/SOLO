import { useState } from "react";
import { api } from "../api";
import { useLoad } from "../hooks";
import { ErrorNote, Loading, PageHeader } from "../components/Shell";

const MAX_URL = 7000; // GitHub refuses very long links

export default function Report() {
  const info = useLoad(() => api.bugInfo(), []);
  const [what, setWhat] = useState("");
  const [doing, setDoing] = useState("");
  const [withLog, setWithLog] = useState(true);
  const [note, setNote] = useState<string | null>(null);
  const d = info.data;

  const body = d
    ? [
        "**What went wrong**", what.trim() || "(not filled in)", "",
        "**What I was doing**", doing.trim() || "(not filled in)", "",
        `**SOLO** ${d.version} on ${d.system}`,
        ...(withLog && d.log ? ["", "<details><summary>Recent log</summary>", "", "```", d.log, "```", "</details>"] : []),
      ].join("\n")
    : "";
  const title = what.trim().split("\n")[0].slice(0, 80) || "Problem report";

  function issueUrl(): string {
    const base = `https://github.com/${d!.repo}/issues/new?labels=bug&title=${encodeURIComponent(title)}&body=`;
    let b = body;
    while (base.length + encodeURIComponent(b).length > MAX_URL && b.length > 200) {
      b = b.slice(0, Math.floor(b.length * 0.8)) + "\n```\n(log shortened; use Copy report for all of it)";
    }
    return base + encodeURIComponent(b);
  }

  async function sendGithub() {
    try {
      await api.openLink(issueUrl());
      setNote("Your browser opened GitHub with the report filled in. Check it and press \"Create\" there to send it.");
    } catch (e) {
      setNote(String(e));
    }
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(`${title}\n\n${body}`);
      setNote("Copied. Paste it wherever you were asked to send it.");
    } catch {
      setNote("Couldn't copy here; select the text below and copy it by hand.");
    }
  }

  return (
    <>
      <PageHeader title="Report a problem" />
      {info.loading && <Loading />}
      {info.error && <ErrorNote>{info.error}</ErrorNote>}
      {d && (
        <div className="max-w-[760px] space-y-5 text-sm">
          <p className="text-muted">
            Tell us what went wrong and it goes to the people who build SOLO. Nothing is sent until you press Send on the
            GitHub page, and you see the whole report first. Folder names on your computer and star numbers in the log are
            hidden. A report sent on GitHub is public: anyone can read it, so leave out anything you want to keep to yourself.
          </p>
          <label className="block">
            <span className="section-title">What went wrong?</span>
            <textarea className="field mt-1 h-28 w-full" value={what} onChange={(e) => setWhat(e.target.value)}
              placeholder="For example: the vet stopped with an error at stage 2." />
          </label>
          <label className="block">
            <span className="section-title">What were you doing just before?</span>
            <textarea className="field mt-1 h-20 w-full" value={doing} onChange={(e) => setDoing(e.target.value)}
              placeholder="For example: searching sector 81 with 200 stars." />
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" className="accent-accent" checked={withLog} onChange={(e) => setWithLog(e.target.checked)} />
            Include the last lines of SOLO's log (helps a lot)
          </label>
          <div className="flex flex-wrap gap-2">
            <button className="btn-accent" disabled={!what.trim()} onClick={sendGithub}>Send on GitHub</button>
            <button className="btn" disabled={!what.trim()} onClick={copy}>Copy report</button>
          </div>
          {note && <p className="text-accent">{note}</p>}
          <section>
            <h2 className="section-title mb-1 border-b border-line pb-1">The report</h2>
            <pre className="frame max-h-[420px] overflow-auto whitespace-pre-wrap p-3 text-2xs">{title}{"\n\n"}{body}</pre>
          </section>
          <p className="text-xs text-muted">Sending on GitHub needs a free GitHub account.</p>
        </div>
      )}
    </>
  );
}
