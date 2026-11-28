import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { api, type Device, type Health } from "../api";
import { RATINGS } from "../checks";

const KEY = "solo-tutorial-done"; // used when settings can't be saved (the example)
const CARD_W = 380;
const GAP = 12;

type Ctx = { run: string | null; dip: string | null; demo: boolean; example: boolean };
type Step = {
  title: string;
  body: ReactNode;
  /** The page to open for this step. */
  route?: string | ((c: Ctx) => string | null);
  /** The data-tour name of the thing to highlight. */
  target?: string;
  /** Shows how it works on the page; returns a function that undoes it. */
  show?: (el: HTMLElement) => () => void;
  needsRun?: boolean;
};

/** Types into a React text box the way a person would, and puts the old text back afterwards. */
function typeInto(text: string) {
  return (el: HTMLElement) => {
    const input = el.querySelector("input");
    if (!input) return () => {};
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
    const put = (v: string) => { setter.call(input, v); input.dispatchEvent(new Event("input", { bubbles: true })); };
    const before = input.value;
    let i = 0;
    put("");
    const t = setInterval(() => {
      i += 1;
      put(text.slice(0, i));
      if (i >= text.length) clearInterval(t);
    }, 140);
    return () => { clearInterval(t); put(before); };
  };
}

/** Clicks sector buttons the way a person would, and unclicks them afterwards. */
function clickSectors(numbers: number[]) {
  return (el: HTMLElement) => {
    const timers: number[] = [];
    const clicked: number[] = [];
    numbers.forEach((n, i) => {
      timers.push(window.setTimeout(() => {
        const b = el.querySelector<HTMLButtonElement>(`[data-sector="${n}"]`);
        if (b && b.getAttribute("aria-pressed") !== "true") { b.click(); clicked.push(n); }
      }, 500 + i * 600));
    });
    return () => {
      timers.forEach(clearTimeout);
      for (const n of clicked) el.querySelector<HTMLButtonElement>(`[data-sector="${n}"][aria-pressed="true"]`)?.click();
    };
  };
}

const runPage = (c: Ctx) => (c.run ? `/runs/${encodeURIComponent(c.run)}` : null);
const dipPage = (c: Ctx) => (c.run && c.dip ? `/runs/${encodeURIComponent(c.run)}/dip/${encodeURIComponent(c.dip)}` : null);

/** A guided tour: it opens each page, highlights the part it is talking about and shows how it works. */
export default function Tutorial({ open, onClose }: { open: boolean; onClose: () => void }) {
  const nav = useNavigate();
  const [step, setStep] = useState(0);
  const [health, setHealth] = useState<Health | null>(null);
  const [dev, setDev] = useState<Device | null>(null);
  const [ctx, setCtx] = useState<Ctx | null>(null);
  const [folder, setFolder] = useState("");
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [rect, setRect] = useState<DOMRect | null>(null);
  const [lost, setLost] = useState(false);
  const card = useRef<HTMLDivElement>(null);
  const [cardH, setCardH] = useState(260);

  useEffect(() => {
    if (!open) return;
    setStep(0);
    setMsg(null);
    setCtx(null);
    api.health().then((h) => { setHealth(h); setFolder(h.data_root); }).catch(() => {});
    api.device().then(setDev).catch(() => {});
    (async () => {
      let run: string | null = null;
      let dip: string | null = null;
      let demo = false;
      let example = false;
      try {
        demo = !!(await api.health()).demo;
        // A brand-new user has nothing to show yet, so SOLO lends the tour a made-up run.
        example = (await api.tourExample(true)).active;
        const runs = (await api.runs()).filter((r) => r.has_events);
        const pick = runs.find((r) => r.vetted && (r.n_survivors ?? 0) > 0) ?? runs.find((r) => r.vetted) ?? runs[0];
        if (pick) {
          run = pick.run_id;
          const rows = await api.candidates(pick.run_id);
          dip = (rows.find((r) => r.verdict === "survivor") ?? rows[0])?.event_id ?? null;
        }
      } catch { /* no runs yet */ }
      setCtx({ run, dip, demo, example });
    })();
  }, [open]);

  const a = dev?.advice;
  const demo = !!health?.demo;

  const example = !!ctx?.example;
  const finish = useCallback(async (to?: string) => {
    try { localStorage.setItem(KEY, "1"); } catch { /* storage blocked */ }
    if (!demo) await api.saveSettings({ tutorial_done: true }).catch(() => {});
    await api.tourExample(false).catch(() => {});
    onClose();
    // The example run is gone now; reload so no page still shows it.
    if (example) window.location.assign(to ?? "/");
    else if (to) nav(to);
  }, [demo, onClose, example, nav]);

  const chooseFolder = async (create: boolean) => {
    setMsg(null);
    try {
      await api.saveSettings({ data_dir: folder, create_folder: create });
      const h = await api.health();
      setHealth(h);
      setMsg({ ok: true, text: create ? "Folder ready." : "Saved. SOLO now reads this folder." });
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    }
  };

  const all: Step[] = [
    {
      title: "Welcome to SOLO",
      body: (
        <>
          <p>
            SOLO searches NASA's TESS light curves for planets on long orbits. Such a planet crosses its star only once while
            TESS watches, leaving a single dip in the star's light. Most searches need two or more dips, so they miss these.
          </p>
          <p className="mt-2">
            This tour opens each page and points at the parts that matter. Use <b>Next</b> or the arrow keys; <span className="kbd">Esc</span> ends it.
            You can start it again from <b>Tour</b> at the top right.
          </p>
        </>
      ),
    },
    {
      title: "Where SOLO keeps its data",
      route: "/settings",
      target: "data-folder",
      body: demo ? (
        <p>This is the example with made-up stars, so there is no data folder to choose. In the installed app you choose it here, in Settings.</p>
      ) : (
        <>
          <p>
            A whole sector is about {a?.per_sector.download_gb ?? 26} GB, so pick a drive with plenty of space. Downloads, runs and
            your research log all go in this folder. You can change it later on this page.
          </p>
          <div className="mt-3 flex gap-2">
            <input className="field num min-w-0 flex-1" value={folder} onChange={(e) => setFolder(e.target.value)} aria-label="Data folder" />
            {health?.data_root_exists && folder === health.data_root ? (
              <span className="self-center text-sm text-good">In use</span>
            ) : (
              <>
                <button className="btn" onClick={() => chooseFolder(false)}>Use this</button>
                <button className="btn" onClick={() => chooseFolder(true)}>Make it</button>
              </>
            )}
          </div>
          {msg && <p className={`mt-2 text-sm ${msg.ok ? "text-good" : "text-bad"}`}>{msg.text}</p>}
        </>
      ),
    },
    {
      title: "How much this computer can do",
      route: "/computer",
      target: "computer",
      body: a ? (
        <p>
          SOLO looked at this computer: {dev!.cores_physical} cores, {dev!.memory_total_gb} GB of memory and {dev!.disk_free_gb} GB
          free. {a.sectors_at_once > 0 ? <>It can safely search <b className="num">{a.sectors_at_once}</b> {a.sectors_at_once === 1 ? "sector" : "sectors"} at once,</> : <>It shouldn't search a whole sector yet,</>}{" "}
          and SOLO keeps to that limit by itself.
        </p>
      ) : (
        <p>This page shows what this computer has and how many sectors it can search at once. SOLO keeps to that limit by itself.</p>
      ),
    },
    {
      title: "Pick a sector",
      route: "/search",
      target: "sector",
      show: clickSectors([81, 82]),
      body: (
        <p>
          A search starts here. Every TESS sector is listed: click the ones you want, like this, and each gets its own run.
          A green dot means you already searched it. If you pick more than this computer should handle at once, SOLO warns you.
        </p>
      ),
    },
    {
      title: "Try a small one first",
      route: "/search",
      target: "limit",
      show: typeInto("200"),
      body: (
        <p>
          For a first try, put <b className="num">200</b> in <b>Only the brightest</b>. That searches 200 stars in a few minutes
          instead of a whole sector over a few hours.
        </p>
      ),
    },
    {
      title: "Start",
      route: "/search",
      target: "start",
      body: (
        <p>
          <b>Start</b> downloads the sector, searches it, runs the checks and writes a report, one step after another.{" "}
          <b>How big is the download?</b> tells you first without starting anything. The tour won't press it for you.
        </p>
      ),
    },
    {
      title: "Follow your jobs",
      route: "/search",
      target: "jobs",
      body: (
        <>
          <p>
            Each step shows up here. A running job says what it is doing and about how many minutes are left, next to{" "}
            <b>Stop</b>. Click a job to read its full log. When it's done, <b>Open run</b> takes you to the dips.
          </p>
          <p className="mt-2 text-muted">Closing SOLO pauses a search; it carries on the next time you open SOLO.</p>
        </>
      ),
    },
    {
      title: "Your runs",
      route: "/",
      target: "runs-table",
      body: (
        <p>
          Every search becomes a run, listed here with how many dips passed the checks. Click one to open it.
          {ctx?.example && <> The run shown here is a <b>made-up example</b> so the tour has something to show. It disappears when the tour ends.</>}
          {ctx && !ctx.run && <> You have no runs yet, so the tour skips the dip pages. Take it again after your first search.</>}
        </p>
      ),
    },
    {
      title: "SOLO's brief",
      route: runPage,
      target: "run-brief",
      needsRun: true,
      body: (
        <p>
          Each run opens with a short summary: how many stars, how many dips, what the checks and the planet models made of
          them. Next to it, <b>Ask SOLO</b> answers questions about the run, using a small model on this computer.
        </p>
      ),
    },
    {
      title: "Which dips to show",
      route: runPage,
      target: "dip-filter",
      needsRun: true,
      body: <p>Switch between dips that passed the checks, ones already known, ones thrown out, or all of them.</p>,
    },
    {
      title: "Step through the dips",
      route: runPage,
      target: "dip-list",
      needsRun: true,
      body: (
        <p>
          Each line is one dip with a small picture of it. Move with <span className="kbd">j</span> and <span className="kbd">k</span>{" "}
          and press <span className="kbd">Enter</span> to open one, or just click it.
        </p>
      ),
    },
    {
      title: "Planet models",
      route: runPage,
      target: "models-button",
      needsRun: true,
      body: <p>This opens the two planet models' second opinion on this run: new dips not on any catalogue, best score first.</p>,
    },
    {
      title: "The dip up close",
      route: dipPage,
      target: "dip-plot",
      needsRun: true,
      body: (
        <p>
          Here is one dip. The dots are the star's light, the line is the shape SOLO fitted. Press{" "}
          <span className="kbd">z</span> to zoom the whole-sector picture below to the dip.
        </p>
      ),
    },
    {
      title: "Every check it went through",
      route: dipPage,
      target: "dip-checks",
      needsRun: true,
      body: <p>Each check, in plain words, with what it found: passed, failed, or unsure. A failed strong check throws a dip out.</p>,
    },
    {
      title: "SOLO's suggestion",
      route: dipPage,
      target: "dip-review",
      needsRun: true,
      body: (
        <p>
          SOLO suggests a rating with its reasons. It never goes above 3, because a higher rating needs evidence SOLO can't
          see, like another dip or another telescope. It is only a suggestion.
        </p>
      ),
    },
    {
      title: "Your rating counts",
      route: dipPage,
      target: "dip-rating",
      needsRun: true,
      body: (
        <>
          <p>Rate each dip you look at with the keys 1 to 5, and press <span className="kbd">n</span> for a note:</p>
          <table className="kv mt-1">
            <tbody>
              {RATINGS.map((r) => (
                <tr key={r.n}><th className="num w-8">{r.n}</th><td className="!text-left !font-sans">{r.word}</td></tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-muted">Ratings and notes go into the research log with the date.</p>
        </>
      ),
    },
    {
      title: "Ask about this dip",
      route: dipPage,
      target: "dip-ask",
      needsRun: true,
      body: (
        <p>
          Ask anything about this dip, like "why did this pass?". The model is downloaded once (about 2.8 GB) and runs on this
          computer, so your questions never leave it. It can be wrong, so check what it says.
        </p>
      ),
    },
    {
      title: "How good is SOLO?",
      route: "/tests",
      target: "page",
      body: (
        <p>
          <b>Fake-planet tests</b> hide made-up planet dips in real light curves and count how many SOLO finds, by planet size,
          dip length and star brightness. It tells you what SOLO can and can't see.
        </p>
      ),
    },
    {
      title: "Any star's light curve",
      route: "/viewer",
      target: "viewer-pick",
      body: <p>Pick a run and a star, or type any TIC number, to see its whole light curve with its dips marked. Nothing is downloaded here.</p>,
    },
    {
      title: "Research log",
      route: "/log",
      target: "page",
      body: (
        <p>
          A dated record of everything you rated, noted and ran. Entries are only ever added, never changed, so you can show
          later what you saw and when. Save it as Markdown or print it.
        </p>
      ),
    },
    {
      title: "Updates",
      route: "/settings",
      target: "updates",
      body: <p>SOLO looks for a new version every 6 hours and asks before installing it. <b>Check now</b> looks straight away; the changelog lists what changed.</p>,
    },
    {
      title: "SOLO AI",
      route: "/settings",
      target: "ai",
      body: <p>Download or remove the Ask SOLO model here. The briefs and suggestions work without it.</p>,
    },
    {
      title: "Something wrong?",
      target: "report",
      body: <p>This button is on every page. It fills in a problem report with your SOLO version and the recent log, ready to send. Reports go to SOLO's public GitHub page, and you see the whole report before anything is sent.</p>,
    },
    {
      title: "What a result means",
      body: (
        <>
          <p>
            "Passed every check" means SOLO could not explain the dip away. It does not mean a planet. Most dips that pass turn
            out to be a neighbouring star, a spacecraft effect or a star that varies. A real candidate needs a second look:
            another dip, other telescopes, an astronomer's opinion.
          </p>
          <p className="mt-2">
            Call it a <b>candidate</b>, never a discovery, until it is confirmed. If you report one, please credit SOLO
            (Maxwell Gergely).
          </p>
        </>
      ),
    },
    {
      title: "That's it",
      body: (
        <>
          <p>Press <span className="kbd">?</span> on any page for the keyboard shortcuts. Start this tour again from <b>Tour</b> at the top right.</p>
          <p className="mt-3 flex flex-wrap gap-2">
            <button className="btn-accent" onClick={() => finish("/search")}>Go to Search</button>
            <button className="btn" onClick={() => finish("/")}>Go to Runs</button>
          </p>
        </>
      ),
    },
  ];
  const steps = all.filter((s) => !s.needsRun || (ctx?.run && (s.route !== dipPage || ctx.dip)));
  const at = Math.min(step, steps.length - 1);
  const s = steps[at];
  const last = at === steps.length - 1;

  // Open the step's page.
  const route = s && ctx ? (typeof s.route === "function" ? s.route(ctx) : s.route) : undefined;
  useEffect(() => {
    if (open && route) nav(route);
  }, [open, route, nav]);

  // Find what to highlight; pages load their data after opening, so keep looking.
  const target = s?.target;
  useEffect(() => {
    setRect(null);
    setLost(false);
    if (!open || !target || !ctx) return;
    let el: HTMLElement | null = null;
    let undo: (() => void) | null = null;
    let tries = 0;
    let scrolled = false;
    const tick = () => {
      el = document.querySelector<HTMLElement>(`[data-tour="${target}"]`);
      if (!el) {
        tries += 1;
        if (tries > 20) setLost(true);
        return;
      }
      setLost(false);
      if (!scrolled) {
        scrolled = true;
        el.scrollIntoView({ block: "center", behavior: "smooth" });
        if (s?.show) undo = s.show(el);
      }
      const r = el.getBoundingClientRect();
      setRect((old) => (old && old.top === r.top && old.left === r.left && old.width === r.width && old.height === r.height ? old : r));
    };
    const first = setTimeout(tick, 60);
    const t = setInterval(tick, 200);
    return () => { clearTimeout(first); clearInterval(t); undo?.(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, target, at, ctx]);

  useLayoutEffect(() => {
    if (card.current) setCardH(card.current.offsetHeight);
  }, [at, rect, lost, ctx, health, dev, msg]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes((e.target as HTMLElement)?.tagName)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "Escape") finish();
      else if (e.key === "ArrowRight" && !last) setStep(at + 1);
      else if (e.key === "ArrowLeft" && at > 0) setStep(at - 1);
      else if (e.key === "Enter" || e.key === " " || e.key === "Tab") {
        e.stopPropagation(); // still presses the focused button in the card, but not the page's own keys
        return;
      }
      // Any other key (ratings 1-5, notes, j/k) would act on the page behind the tour.
      e.preventDefault();
      e.stopPropagation();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [open, at, last, finish]);

  if (!open || !s) return null;

  // Place the card next to the highlighted part, or in the middle.
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const w = Math.min(CARD_W, vw - 24);
  let pos: { left: number; top: number } | null = null;
  if (rect && !lost) {
    const clampX = (x: number) => Math.max(12, Math.min(x, vw - w - 12));
    const clampY = (y: number) => Math.max(12, Math.min(y, vh - cardH - 12));
    if (vw - rect.right >= w + GAP * 2) pos = { left: rect.right + GAP, top: clampY(rect.top) };
    else if (rect.left >= w + GAP * 2) pos = { left: rect.left - w - GAP, top: clampY(rect.top) };
    else if (vh - rect.bottom >= cardH + GAP) pos = { left: clampX(rect.left), top: rect.bottom + GAP };
    else if (rect.top >= cardH + GAP) pos = { left: clampX(rect.left), top: rect.top - cardH - GAP };
    else pos = { left: clampX(rect.left), top: vh - cardH - 12 };
  }
  const pad = 6;

  return (
    <div className="fixed inset-0 z-40" role="dialog" aria-label="SOLO tour">
      {/* Catches clicks so the page can't be changed by accident during the tour. */}
      <div className={`absolute inset-0 ${rect && !lost ? "" : "bg-black/35"}`} />
      {rect && !lost && (
        <div
          className="tour-spot pointer-events-none fixed rounded"
          style={{ left: rect.left - pad, top: rect.top - pad, width: rect.width + pad * 2, height: rect.height + pad * 2 }}
        />
      )}
      <div
        ref={card}
        key={at}
        className={`frame anim-fade fixed ${pos ? "" : "left-1/2 top-[10vh] -translate-x-1/2"}`}
        style={pos ? { left: pos.left, top: pos.top, width: w } : { width: Math.min(560, vw - 24) }}
      >
        <div className="flex items-baseline border-b border-line px-4 py-2.5">
          <h2 className="text-[15px] font-semibold">{s.title}</h2>
          <span className="num ml-auto text-xs text-faint">{at + 1} / {steps.length}</span>
        </div>
        <div className="max-h-[50vh] overflow-auto px-4 py-3 text-sm leading-relaxed">
          {s.body}
          {s.target && lost && <p className="mt-2 text-xs text-faint">(This part isn't on the page right now, so there's nothing to point at.)</p>}
          {!ctx && s.route && <p className="mt-2 text-xs text-faint">Opening the page…</p>}
        </div>
        <div className="flex items-center gap-2 border-t border-line px-4 py-2.5">
          <button className="text-sm text-muted hover:text-ink" onClick={() => finish()}>{last ? "Close" : "End the tour"}</button>
          <span className="ml-auto" />
          {at > 0 && <button className="btn" onClick={() => setStep(at - 1)}>Back</button>}
          {!last && <button className="btn-accent" onClick={() => setStep(at + 1)}>Next</button>}
        </div>
      </div>
    </div>
  );
}

export function tutorialSeen(): boolean {
  try { return localStorage.getItem(KEY) === "1"; } catch { return false; }
}
