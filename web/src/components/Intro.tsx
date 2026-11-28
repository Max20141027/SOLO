import { useState } from "react";

/** Websites SOLO talks to, and why. Kept in step with the clients in solo/data and solo/app. */
const SITES: [string, string][] = [
  ["NASA's MAST archive (archive.stsci.edu, mast.stsci.edu)", "TESS light curves, pixel images and the star catalogue"],
  ["MIT TESS pages (tess.mit.edu)", "which stars each sector watched, and MIT's own light curves for a cross-check"],
  ["NASA Exoplanet Archive and ExoFOP (Caltech)", "lists of known planets and candidates, so SOLO can say a dip is already known"],
  ["Gaia archive (ESA, or the Heidelberg copy)", "nearby stars that could be the real source of a dip"],
  ["SIMBAD and VizieR (Strasbourg, or the Harvard copy)", "what is already known about a star"],
  ["IMCCE SkyBoT and NASA JPL", "asteroids passing in front of a star"],
  ["GitHub", "checking for a new version of SOLO; it asks before installing"],
  ["Hugging Face", "only if you choose to download SOLO AI"],
];

/** Shown once to a new user, before the tour: what SOLO touches on this computer and online. */
export default function Intro({ open, onDone, doneLabel = "Got it, show me around" }: { open: boolean; onDone: () => void; doneLabel?: string }) {
  const [more, setMore] = useState(false);
  if (!open) return null;
  return (
    <div className="anim-fade fixed inset-0 z-40 flex items-start justify-center overflow-auto bg-black/35 px-4 py-10">
      <div className="frame w-[min(620px,100%)] bg-panel p-5" role="dialog" aria-label="Welcome to SOLO">
        <h2 className="mb-1 text-lg font-semibold">Welcome to SOLO</h2>
        <p className="mb-4 text-sm text-muted">
          SOLO searches NASA's TESS data for single dips in starlight, the kind a long-orbit planet makes. Before you start, here
          is exactly what it does on this computer and online.
        </p>
        <h3 className="section-title mb-1">On this computer</h3>
        <ul className="mb-4 list-disc space-y-1 pl-5 text-sm">
          <li>It only reads and writes in <b>the data folder you choose</b>, plus a small folder for its own settings and job list.
            It never looks at your other files.</li>
          <li>Searching a whole sector means downloading about <b>26 GB</b> of public NASA data. SOLO shows the size and your free
            space and waits for your OK before any download. Files it already has are never downloaded twice.</li>
          <li>A search keeps the processor busy for hours and can make a laptop warm. <b>Be gentle</b> in Settings makes it use fewer
            cores and run one job at a time.</li>
          <li>Nothing about you or your results is sent anywhere. There are no accounts and no tracking.</li>
        </ul>
        <h3 className="section-title mb-1">Online</h3>
        <p className="mb-2 text-sm">
          It downloads data and looks stars up in public astronomy catalogues, straight from this computer.{" "}
          <button className="link" onClick={() => setMore((m) => !m)}>{more ? "Hide the list" : "Which websites?"}</button>
        </p>
        {more && (
          <ul className="mb-3 space-y-1 border-l-2 border-line pl-3 text-xs">
            {SITES.map(([site, why]) => (
              <li key={site}><b>{site}</b>: <span className="text-muted">{why}</span></li>
            ))}
          </ul>
        )}
        <p className="mb-4 text-sm">Updates: SOLO tells you when a new version is out and asks before installing it. You can turn on automatic updates in Settings.</p>
        <div className="flex items-center gap-3">
          <button className="btn-accent" onClick={onDone}>{doneLabel}</button>
          {doneLabel !== "Close" && <span className="text-xs text-faint">You can read this again from Settings.</span>}
        </div>
      </div>
    </div>
  );
}
