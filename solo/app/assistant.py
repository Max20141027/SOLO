"""SOLO AI, part 1: briefs, a suggested review and plain status lines.

Written from SOLO's own numbers by fixed rules, so it works on every computer, needs
no download and never makes anything up. The suggested rating is SOLO's opinion only;
the person's own rating is the one that counts.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from typing import Any

__all__ = ["ProgressClock", "dip_brief", "facts_text", "job_status", "run_brief"]

CHECK_NAMES = {
    "systematics_window": "spacecraft timing",
    "shape": "dip shape",
    "depth_radius": "size makes sense",
    "flare_artifact": "flare or glitch",
    "secondary": "second eclipse",
    "sector_coincidence": "other stars dimming at the same time",
    "known_object": "already known",
    "neighbours": "nearby stars",
    "asteroid": "passing asteroid",
    "centroid": "light-centre shift",
    "pixel_blur": "pixel check",
    "multi_sector": "other sectors",
    "bkg_excursion": "background light",
    "codip": "same dip in neighbouring stars",
    "dump_jitter": "pointing jitter",
    "flux_recovery": "returns to normal",
    "sap_concordance": "raw vs corrected light",
    "stellar_companion": "hidden companion",
    "neighbour_leak": "light leak from a nearby star",
    "variability": "the star's own wobble",
    "wave": "regular wave in the light",
}
RATING_WORDS = {
    1: "Ruled out",
    2: "Weak",
    3: "Real dip, much unknown",
    4: "Strong",
    5: "Confirmed planet",
}
EARTH_PER_SUN = 109.08
JUPITER_PER_SUN = 9.731
STRONG_FAILS = {
    "codip",
    "sector_coincidence",
    "stellar_companion",
    "neighbour_leak",
    "depth_radius",
    "flare_artifact",
    "systematics_window",
}


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _name(test: str) -> str:
    return CHECK_NAMES.get(test, test.replace("_", " "))


def _list(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def _size(depth_ppm: float | None, radius_rsun: float | None) -> str | None:
    if not depth_ppm or depth_ppm <= 0 or not radius_rsun:
        return None
    r_sun = math.sqrt(depth_ppm * 1e-6) * radius_rsun
    earth = r_sun * EARTH_PER_SUN
    if earth < 6:
        return f"about {earth:.1f} times the size of Earth"
    return f"about {r_sun * JUPITER_PER_SUN:.2f} times the size of Jupiter"


def _review(
    verdict: str, fails: list[str], unsure: list[str], ml: dict[str, Any] | None, snr: float | None
) -> dict[str, Any]:
    """SOLO's suggested rating, by fixed rules. Never above 3: 4 and 5 need evidence
    SOLO can't see by itself (more dips that fit an orbit, another telescope)."""
    reasons: list[str] = []
    m1 = _num((ml or {}).get("m1_score"))
    m2 = _num((ml or {}).get("m2_score"))
    if verdict == "known":
        return {
            "rating": None,
            "label": "Already catalogued",
            "reasons": [
                "This star is already on a list of planets, planet candidates or eclipsing stars."
            ],
        }
    strong = [t for t in fails if t in STRONG_FAILS]
    if strong:
        reasons.append(f"A strong check failed: {_list([_name(t) for t in strong])}.")
        return {"rating": 1, "label": RATING_WORDS[1], "reasons": reasons}
    if verdict == "rejected" or fails:
        if fails:
            reasons.append(f"Failed: {_list([_name(t) for t in fails])}.")
        else:
            reasons.append("SOLO's checks threw it out.")
        return {"rating": 1, "label": RATING_WORDS[1], "reasons": reasons}
    rating = 2
    if m1 is not None and m2 is not None:
        if m1 >= 0.95 and m2 >= 0.8:
            reasons.append(f"Both planet models rate it highly ({m1:.2f} and {m2:.2f}).")
            rating = 3
        elif m1 < 0.5 and m2 < 0.5:
            reasons.append(f"Both planet models rate it low ({m1:.2f} and {m2:.2f}).")
        else:
            reasons.append(
                f"The planet models are mixed ({m1:.2f} from the checks, {m2:.2f} from the shape)."
            )
    else:
        reasons.append("It passed the checks, but the planet models haven't scored it.")
    if snr is not None and snr < 9:
        reasons.append(f"The dip is faint (signal-to-noise {snr:.1f}), so it could be noise.")
        rating = min(rating, 2)
    if len(unsure) >= 3:
        reasons.append(
            f"{len(unsure)} checks were unsure ({_list([_name(t) for t in unsure[:4]])})."
        )
        rating = min(rating, 2)
    elif unsure:
        reasons.append(f"Unsure: {_list([_name(t) for t in unsure])}.")
    reasons.append(
        "A higher rating needs things SOLO can't check alone: more dips that fit one orbit, or another telescope seeing it."
    )
    return {"rating": rating, "label": RATING_WORDS[rating], "reasons": reasons}


def dip_brief(cand: dict[str, Any], ml: dict[str, Any] | None = None) -> dict[str, Any]:
    ev = cand.get("event") or {}
    star = cand.get("star") or {}
    vd = cand.get("verdict") or {}
    tests = cand.get("tests") or []
    verdict = str(vd.get("verdict") or "not checked yet")
    fails = [t["test"] for t in tests if t.get("status") == "fail"]
    unsure = [t["test"] for t in tests if t.get("status") == "uncertain"]
    passed = [t["test"] for t in tests if t.get("status") == "pass"]
    depth = _num(ev.get("depth_ppm"))
    hours = _num(ev.get("duration_h"))
    snr = _num(ev.get("snr_emp"))
    rstar = _num(star.get("radius_rsun"))
    tmag = _num(star.get("tmag"))
    teff = _num(star.get("teff_k"))

    lines: list[str] = []
    what = (
        f"TIC {ev.get('tic_id')} dimmed by {depth / 1e4:.2f}%"
        if depth
        else f"TIC {ev.get('tic_id')} dimmed"
    )
    if hours:
        what += f" for about {hours:.1f} hours"
    if ev.get("sector") is not None:
        what += f" in sector {ev.get('sector')}"
    if snr:
        what += f"; the dip stands out {snr:.1f} times above the noise"
    lines.append(what + ".")
    about = []
    if tmag is not None:
        about.append(f"magnitude {tmag:.1f}")
    if teff:
        about.append(f"about {teff:,.0f} K")
    if rstar:
        about.append(f"{rstar:.2f} times the Sun's size")
    size = _size(depth, rstar)
    if about:
        s = f"The star is {_list(about)}."
        if size:
            s += f" If the dip is a planet, the planet is {size}."
        lines.append(s)
    if verdict == "survivor":
        s = f"It passed SOLO's checks ({len(passed)} passed"
        s += f", {len(unsure)} unsure)." if unsure else ")."
        lines.append(s)
    elif verdict == "rejected":
        why = vd.get("stopped_at") or (fails[0] if fails else None)
        lines.append(
            f"SOLO threw it out at the {_name(str(why))} check." if why else "SOLO threw it out."
        )
    elif verdict == "known":
        lines.append(
            "The star is already catalogued (a known planet, candidate or eclipsing star)."
        )
    if fails:
        lines.append(f"Failed: {_list([_name(t) for t in fails])}.")
    if unsure:
        lines.append(f"Unsure: {_list([_name(t) for t in unsure])}.")
    if ml:
        m1, m2 = _num(ml.get("m1_score")), _num(ml.get("m2_score"))
        if m1 is not None or m2 is not None:
            part = "The planet models give it "
            bits = []
            if m1 is not None:
                bits.append(f"{m1:.2f} from the checks")
            if m2 is not None:
                bits.append(f"{m2:.2f} from the dip's shape")
            lines.append(part + _list(bits) + " (0 to 1).")
        md = _num(ml.get("measured_duration_h"))
        if md and hours and (md > 2 * hours or md < hours / 2):
            lines.append(
                f"Measured on the unsmoothed light the dip lasts {md:.1f} hours, quite different from {hours:.1f}."
            )
    others = cand.get("other_events") or []
    if others:
        lines.append(
            f"SOLO found {len(others)} other dip{'s' if len(others) > 1 else ''} on this star in this run."
        )
    review = _review(verdict, fails, unsure, ml, snr)
    return {"brief": lines, "review": review}


def run_brief(summary: dict[str, Any], ml: dict[str, Any] | None = None) -> list[str]:
    lines: list[str] = []
    n_stars = summary.get("n_stars")
    n_dips = summary.get("n_raw_events")
    sector = summary.get("sector")
    s = f"Sector {sector}: " if sector is not None else ""
    if n_stars:
        s += f"SOLO searched {n_stars:,} stars"
        s += f" and found {n_dips:,} dips." if n_dips is not None else "."
        lines.append(s)
    if summary.get("vetted"):
        lines.append(
            f"After the checks, {summary.get('n_survivors') or 0:,} passed, {summary.get('n_known') or 0:,} were already "
            f"known and {summary.get('n_rejected') or 0:,} were thrown out."
        )
    else:
        lines.append("The checks haven't run on this run yet.")
    if ml and ml.get("scored"):
        new = ml.get("new") or []
        lines.append(
            f"The planet models kept {ml.get('n_kept', 0):,} of {ml.get('n_dips', 0):,} dips; "
            f"{len(new)} of the kept ones aren't on any catalogue we checked."
        )
        if new:
            top = new[0]
            lines.append(
                f"The best new one is TIC {top.get('tic_id')} (score {(_num(top.get('m1_score')) or 0):.2f}); "
                "open it for its brief and SOLO's review."
            )
    return lines


STATUS_PATTERNS = (
    re.compile(r"^\[\d{1,2}:\d{2}\]\s+(.*)$"),
    re.compile(r"^(So far: .*)$"),
    re.compile(r"^(First screening done: .*)$"),
    re.compile(r"^(Vetting stage \d of \d: .*)$"),
    re.compile(r"^(Reading all \d+ light curves.*)$"),
    re.compile(r"^\s*(compared \d+ of \d+ light curves)$"),
    re.compile(r"^(Searched \d+ of \d+.*)$"),
    re.compile(r"^(Downloaded .*)$"),
)


SLOW_MODE_NOTE = (
    "Windows would not start SOLO's helper processes, so this step is going one star "
    "at a time (much slower). It still finishes, and it tries the helpers again every "
    "5 minutes on its own."
)


def job_status(log_text: str) -> str | None:
    """The newest plain-English progress line in a job's output."""
    status = _job_status(log_text)
    recent = log_text[-200_000:]
    fell_back = recent.rfind("jobs.pool.unusable_running_in_process")
    if fell_back >= 0 and recent.rfind("jobs.pool.recovered") < fell_back:
        return f"{status} {SLOW_MODE_NOTE}" if status else SLOW_MODE_NOTE
    return status


def _job_status(log_text: str) -> str | None:
    for line in reversed(log_text.splitlines()[-400:]):
        line = line.strip()
        if not line or line.startswith(("20", "{", "Traceback")) or "[warning" in line:
            continue
        for pat in STATUS_PATTERNS:
            m = pat.match(line)
            if m:
                return m.group(1)
    return None


_LEFT = re.compile(r"About (?:(\d+) h)?\s*(?:(\d+) min)? left", re.I)
_SOON = re.compile(r"Less than a minute left", re.I)
_UNSURE = re.compile(r"Still working out how long", re.I)
_ETA_H = re.compile(r"eta_h[\"']?\s*[=:]\s*([\d.]+)")
_FRACTION = re.compile(r"(\d[\d,]*) of (\d[\d,]*)\b")
_PROGRESS_HINT = ("stars done", "bulk.progress", "light curves", " of ")


def _fraction(line: str) -> tuple[str, float] | None:
    m = _FRACTION.search(line)
    if not m:
        return None
    done, total = (int(x.replace(",", "")) for x in m.groups())
    if total <= 0 or done > total:
        return None
    key = _FRACTION.sub("#", re.sub(r"^\[\d{1,2}:\d{2}\]\s*", "", line))[:80]
    return key, done / total


class ProgressClock:
    """Works out how many minutes a running job has left.

    It first uses the estimate SOLO itself prints ("About 12 min left"). When a step
    prints only "N of M", it times how fast N grows between looks.
    """

    MIN_SECONDS = 45.0
    # A new estimate moves the shown one only gradually (about two thirds of the way
    # in this many seconds), and in between the shown one counts down with the clock.
    # So one slow or fast minute no longer swings the number by hours.
    SMOOTH_SECONDS = 240.0

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self.clock = clock
        self._seen: dict[int, tuple[str, float, float]] = {}
        self._shown: dict[int, tuple[str | None, float, float]] = {}

    def minutes_left(self, job_id: int, log_text: str) -> dict[str, Any] | None:
        out = self._raw_minutes_left(job_id, log_text)
        if out is None or out.get("minutes_left") is None:
            return out
        raw = float(out["minutes_left"])
        now = self.clock()
        scope = out.get("scope")
        prev = self._shown.get(job_id)
        if prev is None or prev[0] != scope or raw <= 1.0:
            self._shown[job_id] = (scope, now, raw)
            return out
        _, then, shown = prev
        dt = max(now - then, 0.0)
        expected = max(shown - dt / 60.0, 0.5)
        weight = 1.0 - math.exp(-dt / self.SMOOTH_SECONDS)
        steady = expected + weight * (raw - expected)
        self._shown[job_id] = (scope, now, steady)
        return {**out, "minutes_left": round(steady, 1)}

    def _raw_minutes_left(self, job_id: int, log_text: str) -> dict[str, Any] | None:
        lines = [ln.strip() for ln in log_text.splitlines()[-400:] if ln.strip()]
        stage = None
        for line in reversed(lines):
            m = re.search(r"Vetting stage (\d) of (\d)", line)
            if m:
                stage = f"stage {m.group(1)} of {m.group(2)}"
                break
        for line in reversed(lines):
            if line.startswith("Traceback") or "[warning" in line:
                continue
            found: float | None = None
            if _SOON.search(line):
                found = 0.5
            elif (m := _LEFT.search(line)) and (m.group(1) or m.group(2)):
                found = int(m.group(1) or 0) * 60 + int(m.group(2) or 0)
            elif (m := _ETA_H.search(line)) and "bulk.progress" in line:
                found = float(m.group(1)) * 60
            elif _UNSURE.search(line):
                return {"minutes_left": None, "scope": stage, "working_out": True}
            if found is not None:
                return {"minutes_left": round(found, 1), "scope": stage}
            if not any(h in line for h in _PROGRESS_HINT):
                continue
            frac = _fraction(line)
            if frac is None:
                continue
            return self._timed(job_id, *frac, stage)
        return None

    def _timed(
        self, job_id: int, key: str, frac: float, stage: str | None
    ) -> dict[str, Any] | None:
        now = self.clock()
        first = self._seen.get(job_id)
        if first is None or first[0] != key or frac < first[2]:
            self._seen[job_id] = (key, now, frac)
            return {"minutes_left": None, "scope": stage, "working_out": True}
        _, t0, f0 = first
        if frac >= 1.0:
            return {"minutes_left": 0.5, "scope": stage}
        if now - t0 < self.MIN_SECONDS or frac <= f0:
            return {"minutes_left": None, "scope": stage, "working_out": True}
        rate = (frac - f0) / (now - t0)
        return {"minutes_left": round((1.0 - frac) / rate / 60.0, 1), "scope": stage}

    def forget(self, keep: set[int]) -> None:
        for jid in list(self._seen):
            if jid not in keep:
                del self._seen[jid]
        for jid in list(self._shown):
            if jid not in keep:
                del self._shown[jid]


def facts_text(cand: dict[str, Any], ml: dict[str, Any] | None, brief: dict[str, Any]) -> str:
    """Everything SOLO knows about a dip, as text for the question model."""
    ev = cand.get("event") or {}
    keep = (
        "event_id",
        "tic_id",
        "sector",
        "t0",
        "duration_h",
        "depth_ppm",
        "depth_err_ppm",
        "snr_emp",
        "template_family",
    )
    rows = [f"{k}: {ev.get(k)}" for k in keep if ev.get(k) is not None]
    star = cand.get("star") or {}
    rows += [
        f"star {k}: {v}"
        for k, v in star.items()
        if k in ("tmag", "teff_k", "radius_rsun") and v is not None
    ]
    vd = cand.get("verdict") or {}
    rows.append(f"SOLO verdict: {vd.get('verdict')} (stopped at: {vd.get('stopped_at')})")
    for t in cand.get("tests") or []:
        note = f" - {t['note']}" if t.get("note") else ""
        rows.append(f"check '{_name(t['test'])}' (stage {t.get('tier')}): {t.get('status')}{note}")
    if ml:
        for k in (
            "m1_score",
            "m2_score",
            "m1_rank",
            "ml_verdict",
            "ml_why",
            "m1_reasons",
            "measured_duration_h",
            "qlp_status",
        ):
            if ml.get(k) not in (None, ""):
                rows.append(f"planet models {k}: {ml.get(k)}")
    rows.append("Brief: " + " ".join(brief["brief"]))
    r = brief["review"]
    rows.append(f"SOLO's suggested rating: {r['rating']} ({r['label']}): " + " ".join(r["reasons"]))
    return "\n".join(rows)
