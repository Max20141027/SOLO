import { useEffect, useState, type ReactNode } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { api } from "../api";
import logo from "../assets/solo-logo.png";
import UpdateBar from "./UpdateBar";
import Intro from "./Intro";
import Tutorial, { tutorialSeen } from "./Tutorial";
import { useKeys, useLoad } from "../hooks";
import { PREVIEW } from "../preview";
import { VERDICT_TEXT, sizeParts, type Verdict } from "../format";

const NAV = [
  { to: "/", label: "Runs", end: true },
  { to: "/search", label: "Search" },
  { to: "/viewer", label: "Light curves" },
  { to: "/tests", label: "Fake-planet tests" },
  { to: "/log", label: "Research log" },
  { to: "/computer", label: "This computer" },
  { to: "/settings", label: "Settings" },
];

function Wordmark() {
  return (
    <Link to="/" className="flex shrink-0 items-center pr-3 sm:pr-4" aria-label="SOLO home">
      <span
        className="block h-[17px] w-[62px] bg-ink"
        style={{ WebkitMask: `url(${logo}) center / contain no-repeat`, mask: `url(${logo}) center / contain no-repeat` }}
        aria-hidden="true"
      />
    </Link>
  );
}

const SHORTCUTS: [string, string][] = [
  ["j / ↓", "Next dip"],
  ["k / ↑", "Previous dip"],
  ["Enter", "Open the selected dip"],
  ["1 – 5", "Rate the dip you are looking at"],
  ["n", "Write a note about this dip"],
  ["z", "Zoom the light curve to the dip, or back out"],
  ["Esc", "Back to the list"],
  ["/", "Search"],
  ["?", "Show or hide this list"],
];

export function Shell() {
  const health = useLoad(() => api.health(), []);
  const [help, setHelp] = useState(false);
  const [tour, setTour] = useState(false);
  const [intro, setIntro] = useState(false);
  useEffect(() => {
    if (PREVIEW || tutorialSeen()) return;
    api.settings().then((s) => {
      // A brand-new user first sees what SOLO touches, then the tour.
      if (!s.tutorial_done) { if (s.intro_seen) setTour(true); else setIntro(true); }
    }).catch(() => {});
  }, []);
  const where = useLocation();
  useKeys({ "?": () => setHelp((h) => !h) }, []);
  return (
    <div className="relative flex min-h-screen flex-col">
      <header className="sticky top-0 z-20 border-b border-line bg-panel">
        <div className="mx-auto flex h-11 max-w-[1440px] items-center gap-1 px-4">
          <Wordmark />
          <nav data-tour="nav" className="flex min-w-0 items-center gap-0.5 overflow-x-auto whitespace-nowrap">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={n.to}
                end={n.end}
                className={({ isActive }) =>
                  `px-2.5 py-1 text-sm ${isActive ? "font-medium text-ink underline decoration-accent decoration-2 underline-offset-[13px]" : "text-muted hover:text-ink"}`
                }
              >
                {n.label}
              </NavLink>
            ))}
          </nav>
          <div className="ml-auto flex shrink-0 items-center gap-3 pl-2">
            {health.data?.demo && <span className="hidden text-xs text-warn md:inline">Example data</span>}
            {health.error && <span className="text-xs text-bad">SOLO server not reachable</span>}
            <Link className="btn text-sm" to="/cite" title="The reference to give when SOLO helped your work">How to cite</Link>
            <Link data-tour="report" className="btn text-sm" to="/report" title="Something wrong? Tell us.">Report a problem</Link>
            <button className="btn text-sm" onClick={() => setTour(true)} title="A guided tour of SOLO">Tour</button>
            <button className="btn hidden px-2 sm:inline-flex" onClick={() => setHelp(true)} aria-label="Keyboard shortcuts" title="Keyboard shortcuts (?)">
              <span className="kbd">?</span>
            </button>
          </div>
        </div>
        {!PREVIEW && <UpdateBar />}
        {PREVIEW && (
          <div className="border-t border-line bg-warn/10 px-4 py-1.5 text-center text-xs text-ink">
            Preview with made-up stars. The installed app reads your own runs. Ratings and notes you add here are lost when you close the page.
          </div>
        )}
      </header>
      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 pb-16 pt-5">
        <div key={where.pathname} className="anim-fade">
          <Outlet />
        </div>
      </main>
      <footer className="border-t border-line px-4 py-2 text-center text-2xs text-faint">
        <Link className="hover:text-accent" to="/changelog">SOLO {health.data?.version ?? ""}</Link> · runs only on this computer and sends none of your results anywhere · please credit SOLO (Maxwell Gergely) for any candidate found with it ·{" "}
        <Link className="hover:text-accent" to="/cite">How to cite</Link> ·{" "}
        <button className="hover:text-accent" onClick={() => setTour(true)}>Tour</button> ·{" "}
        <Link className="hover:text-accent" to="/report">Report a problem</Link> ·{" "}
        <Link className="hover:text-accent" to="/downloads">Downloads</Link>
      </footer>
      <Intro open={intro} onDone={() => { setIntro(false); api.saveSettings({ intro_seen: true }).catch(() => {}); setTour(true); }} />
      <Tutorial open={tour} onClose={() => setTour(false)} />
      {help && (
        <div className="anim-fade fixed inset-0 z-30 flex items-start justify-center bg-black/30 pt-24" onClick={() => setHelp(false)}>
          <div className="frame w-[min(420px,92vw)]" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Keyboard shortcuts">
            <div className="section-title border-b border-line px-3 py-2">Keyboard shortcuts</div>
            <table className="w-full text-sm">
              <tbody>
                {SHORTCUTS.map(([k, what]) => (
                  <tr key={k} className="border-b border-line last:border-0">
                    <td className="w-24 px-3 py-1.5"><span className="kbd">{k}</span></td>
                    <td className="px-3 py-1.5 text-muted">{what}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

export function PageHeader({ crumbs, title, meta, actions }: { crumbs?: { to: string; label: string }[]; title: ReactNode; meta?: ReactNode; actions?: ReactNode }) {
  return (
    <div data-tour="page" className="mb-4 flex flex-wrap items-end gap-x-6 gap-y-2 border-b border-line pb-3">
      <div className="min-w-0">
        {crumbs && crumbs.length > 0 && (
          <nav className="mb-1 flex flex-wrap items-center gap-1 text-xs text-faint" aria-label="Breadcrumb">
            {crumbs.map((c, i) => (
              <span key={c.to} className="flex items-center gap-1">
                {i > 0 && <span aria-hidden="true">/</span>}
                <Link className="hover:text-accent" to={c.to}>{c.label}</Link>
              </span>
            ))}
          </nav>
        )}
        <h1 className="text-[22px] font-semibold leading-tight">{title}</h1>
        {meta && <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-muted">{meta}</div>}
      </div>
      {actions && <div className="ml-auto flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Loading({ what = "Loading", rows = 3 }: { what?: string; rows?: number }) {
  return (
    <div className="space-y-2" aria-busy="true" aria-label={what}>
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="h-6 bg-raised" style={{ width: `${90 - i * 12}%` }} />
      ))}
    </div>
  );
}

export function ErrorNote({ children }: { children: ReactNode }) {
  return <div className="border-l-2 border-bad bg-bad/5 px-3 py-2 text-sm">{children}</div>;
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="border-y border-line px-2 py-8">
      <div className="font-medium">{title}</div>
      {children && <div className="mt-2 max-w-[70ch] text-sm text-muted">{children}</div>}
    </div>
  );
}

const MARK: Record<string, { glyph: string; cls: string; word: string }> = {
  pass: { glyph: "✓", cls: "text-good", word: "Passed" },
  fail: { glyph: "✕", cls: "text-bad", word: "Failed" },
  uncertain: { glyph: "?", cls: "text-warn", word: "Unsure" },
  known: { glyph: "◆", cls: "text-info", word: "Known" },
  not_run: { glyph: "·", cls: "text-faint", word: "Not run" },
};

export function StatusMark({ status, withWord = false }: { status: string; withWord?: boolean }) {
  const m = MARK[status] ?? { glyph: "·", cls: "text-faint", word: status };
  return (
    <span className={`inline-flex items-center gap-1.5 ${m.cls}`} title={m.word}>
      <span className="num w-3 text-center font-semibold" aria-hidden="true">{m.glyph}</span>
      {withWord && <span className="text-sm">{m.word}</span>}
    </span>
  );
}

export function VerdictTag({ verdict }: { verdict: Verdict }) {
  const cls =
    verdict === "survivor" ? "text-good font-medium"
    : verdict === "rejected" ? "text-muted"
    : verdict === "known" ? "text-info"
    : "text-faint";
  return (
    <span className={`whitespace-nowrap text-sm ${cls}`}>
      {verdict ? VERDICT_TEXT[verdict] ?? verdict : "Not vetted"}
    </span>
  );
}

/** Astronomical radius units: R⊕ (Earth), R_J (Jupiter), R☉ (Sun), drawn the same in every font. */
export function Unit({ of, className = "text-muted" }: { of: "earth" | "jupiter" | "sun"; className?: string }) {
  const sym =
    of === "jupiter" ? <span className="text-[0.75em]">J</span>
    : (
      <svg viewBox="0 0 10 10" className="inline-block h-[0.62em] w-[0.62em] align-baseline" aria-hidden="true">
        <circle cx="5" cy="5" r="4.1" fill="none" stroke="currentColor" strokeWidth="1.2" />
        {of === "earth" ? <path d="M5 0.9v8.2M0.9 5h8.2" stroke="currentColor" strokeWidth="1.1" /> : <circle cx="5" cy="5" r="1.2" fill="currentColor" />}
      </svg>
    );
  const word = of === "earth" ? "Earth radii" : of === "jupiter" ? "Jupiter radii" : "Sun radii";
  return (
    <span className={`ml-0.5 whitespace-nowrap font-sans text-xs ${className}`} title={word} aria-label={word}>
      R<sub className="ml-px">{sym}</sub>
    </span>
  );
}

export function Size({ r }: { r: { earth: number; jupiter: number } | null }) {
  const p = sizeParts(r);
  if (!p || !r) return <span className="text-faint">–</span>;
  return <>{p[0]}<Unit of={r.earth >= 6 ? "jupiter" : "earth"} /></>;
}

export function RatingTag({ rating }: { rating?: number }) {
  if (!rating) return <span className="text-faint">–</span>;
  const cls = rating >= 4 ? "text-good" : rating === 3 ? "text-warn" : "text-muted";
  return <span className={`num font-medium ${cls}`}>{rating}/5</span>;
}
