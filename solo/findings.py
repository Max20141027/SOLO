from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from solo.config import SoloConfig
from solo.models import EventRecord, PipelineFlags, Verdict, VettingResult
from solo.stages.s4_vetting.cascade import (
    LEAD_NOT_FAIL_TESTS,
    LEAD_PASS_TESTS,
    LEAD_STATUS_TESTS,
    decide,
)

__all__ = [
    "Lead",
    "Tally",
    "console_line",
    "decide_all",
    "final_leads_sentence",
    "fit",
    "heartbeat_message",
    "lead_phrase",
    "lead_popup",
    "load_inverted",
    "lost_popup",
    "lost_reason",
    "reason_phrase",
    "select_leads",
    "stage0_line",
    "stage_done_sentence",
    "tally_verdicts",
]

REASONS = {
    "systematics_window": "too close to a data gap or spacecraft pause",
    "shape": "the dip has the wrong shape",
    "depth_radius": "too deep to be a planet",
    "flare_artifact": "a flare explains the dip",
    "secondary": "it looks like a pair of stars",
    "sector_coincidence": "an instrument glitch time",
    "known_object": "already a known object",
    "neighbours": "a neighbouring star could explain it",
    "asteroid": "a moving object (asteroid)",
    "centroid": "the pixel images point to a different star",
    "multi_sector": "other sectors do not support it",
    "variability": "the star itself varies as much as the dip",
    "bkg_excursion": (
        "the dip mirrors a rise in the sky-background estimate (a passing asteroid or "
        "scattered light), so the star did not dim"
    ),
    "sap_concordance": "the dip appears only in the corrected light curve, not in the raw flux",
    "dump_jitter": "the telescope wobbled before a momentum dump and blurred the star",
    "codip": "neighbouring stars on the same detector dip at the same moment",
    "flux_recovery": "the star never returned to its previous brightness after the dip",
    "periodic_wave": "the dip is a trough of the star's own regular wave",
    "pixel_blur": "the star's image blurred rather than dimmed",
    "stellar_companion": "the star is an eclipsing binary or is on the exclusion list",
    "neighbour_leak": "light leaking from a nearby star that dims much more explains the dip",
}
SHOWN_REASONS = 4
SHOWN_LEADS = 3
MAX_LINE_CHARS = 320
MAX_POPUP_CHARS = 250
POPUP_LEADS = 3
FALLBACK_LOST = "a later check was not clear"
# Leads matter more than the reasons list, so drop reasons first when the line is too long.
LINE_PLANS = ((4, 3), (3, 3), (2, 3), (1, 3), (0, 3), (0, 2), (0, 1), (0, 0))


@dataclass(frozen=True)
class Tally:
    total: int
    rejected: int
    known: int
    standing: int
    by_test: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Lead:
    event_id: str
    tic_id: int
    duration_h: float
    snr: float
    sentence: str
    grade: str = ""


def reason_phrase(test: str) -> str:
    return REASONS.get(test, test.replace("_", " "))


def fit(text: str, limit: int = MAX_POPUP_CHARS) -> str:
    if len(text) <= limit:
        return text
    cut = text[: max(limit - 3, 0)]
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:.") + "..."


def count_noun(count: int, noun: str) -> str:
    return f"{count:,} {noun}" if count == 1 else f"{count:,} {noun}s"


def decide_all(
    events: Mapping[str, EventRecord], rows: Mapping[str, Mapping[str, VettingResult]]
) -> dict[str, Verdict]:
    return {
        event_id: decide(event, list(rows.get(event_id, {}).values()))
        for event_id, event in events.items()
    }


def tally_verdicts(verdicts: Mapping[str, Verdict]) -> Tally:
    labels = Counter(verdict.verdict for verdict in verdicts.values())
    stopped = Counter(
        verdict.stopped_at or "unknown"
        for verdict in verdicts.values()
        if verdict.verdict == "rejected"
    )
    ordered = sorted(stopped.items(), key=lambda item: (-item[1], item[0]))
    return Tally(
        total=len(verdicts),
        rejected=labels.get("rejected", 0),
        known=labels.get("known", 0),
        standing=labels.get("survivor", 0),
        by_test=tuple(ordered),
    )


def ruled_out(verdict: Verdict | None, rows: Mapping[str, VettingResult]) -> bool:
    if verdict is not None and verdict.verdict != "survivor":
        return True
    if any(rows[test].status in {"fail", "uncertain"} for test in LEAD_PASS_TESTS if test in rows):
        return True
    return any(rows[test].status == "fail" for test in LEAD_NOT_FAIL_TESTS if test in rows)


def lost_reason(verdict: Verdict | None) -> str:
    if verdict is None:
        return FALLBACK_LOST
    if verdict.verdict == "rejected" and verdict.stopped_at:
        return reason_phrase(verdict.stopped_at)
    if verdict.verdict == "known":
        return reason_phrase("known_object")
    return FALLBACK_LOST


def lead_phrase(lead: Lead) -> str:
    grade = f", grade {lead.grade}" if lead.grade else ""
    return (
        f"TIC {lead.tic_id} ({lead.duration_h:.1f}-hour dip, signal-to-noise {lead.snr:.0f}{grade})"
    )


def _metric(rows: Mapping[str, VettingResult], test: str, key: str) -> Any:
    row = rows.get(test)
    return None if row is None else row.metrics.get(key)


def _lead_record(
    event: EventRecord,
    rows: Mapping[str, VettingResult],
    flag: PipelineFlags | None,
    star: Mapping[str, Any],
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "event_id": event.event_id,
        "tic_id": event.tic_id,
        "t0": event.t0,
        "duration_h": event.duration_h,
        "depth_ppm": event.depth_ppm,
        "snr_emp": event.snr_emp,
        "tmag": star.get("tmag"),
        "radius_rsun": star.get("radius_rsun"),
        "verdict": "survivor",
        "spoc_tce": bool(flag.spoc_tce) if flag is not None else False,
        "toi_at_time": bool(flag.toi_at_time) if flag is not None else False,
        "qlp_public": bool(flag.qlp_public) if flag is not None else False,
        "partial": event.partial,
        "coverage_frac": event.coverage_frac,
        "gap_adjacent": event.gap_adjacent,
        "periodic_would_detect": event.periodic.get("would_detect"),
        "l1_trap_ingress_frac": event.level1_shape.get("trap_ingress_frac"),
        "l1_dbic_u_v": event.level1_shape.get("dbic_u_v"),
        "psf_min_required_depth": _metric(rows, "neighbours", "psf_min_required_depth"),
    }
    for test in LEAD_STATUS_TESTS:
        row = rows.get(test)
        if row is not None:
            record[f"status_{test}"] = row.status
    return record


def select_leads(
    events: Mapping[str, EventRecord],
    rows: Mapping[str, Mapping[str, VettingResult]],
    verdicts: Mapping[str, Verdict],
    flags: Mapping[str, PipelineFlags],
    stars: Mapping[int, Mapping[str, Any]],
    cfg: SoloConfig,
    inverted: pd.DataFrame | None = None,
) -> list[Lead]:
    from solo.report import PROMISING_SNR_MARGIN, noise_columns, promising_candidates

    floor = cfg.search.snr_threshold + PROMISING_SNR_MARGIN
    records: list[dict[str, Any]] = []
    for event_id, verdict in verdicts.items():
        event = events.get(event_id)
        if verdict.verdict != "survivor" or event is None or event.snr_emp < floor:
            continue
        flag = flags.get(event_id)
        if flag is not None and (flag.spoc_tce or flag.toi_at_time or flag.qlp_public):
            continue
        own = rows.get(event_id, {})
        if not all(test in own and own[test].status == "pass" for test in LEAD_PASS_TESTS):
            continue
        records.append(_lead_record(event, own, flag, stars.get(event.tic_id, {})))
    if not records:
        return []
    table = noise_columns(pd.DataFrame(records), inverted)
    promising = promising_candidates(table, cfg)
    return [
        Lead(
            event_id=str(row["event_id"]),
            tic_id=int(row["tic_id"]),
            duration_h=float(row["duration_h"]),
            snr=float(row["snr_emp"]),
            sentence=str(row["description"]),
            grade=str(row["grade"]),
        )
        for row in promising.to_dict("records")
    ]


def load_inverted(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    return pd.read_parquet(path, columns=["tic_id", "t0", "snr_emp"])


def _reasons_text(tally: Tally, shown: int) -> str:
    if not tally.rejected:
        return ""
    if len(tally.by_test) - shown == 1:
        shown += 1
    top = tally.by_test[:shown]
    parts = [f"{count:,} {reason_phrase(test)}" for test, count in top]
    rest = tally.by_test[shown:]
    if rest:
        more = sum(count for _, count in rest)
        label = "other reason" if len(rest) == 1 else "other reasons"
        parts.append(f"and {more:,} more for {len(rest)} {label}")
    return f" ({', '.join(parts)})"


def _leads_text(leads: Sequence[Lead], shown: int) -> str:
    if not leads:
        return ", none of them looks like a new lead yet"
    head = (
        ", 1 of them a possible lead"
        if len(leads) == 1
        else f", {len(leads):,} of them possible leads"
    )
    if shown <= 0:
        return head
    named = ", ".join(lead_phrase(lead) for lead in leads[:shown])
    left = len(leads) - shown
    tail = f", and {left:,} more" if left > 0 else ""
    return f"{head}: {named}{tail}"


def _known_text(tally: Tally) -> str:
    return f", {tally.known:,} already known" if tally.known else ""


def console_line(tally: Tally, leads: Sequence[Lead], leads_note: str | None = None) -> str:
    text = ""
    for shown_reasons, shown_leads in LINE_PLANS:
        leads_text = f", {leads_note}" if leads_note else _leads_text(leads, shown_leads)
        text = (
            f"So far: {count_noun(tally.total, 'event')} checked, {tally.rejected:,} rejected"
            f"{_reasons_text(tally, shown_reasons)}{_known_text(tally)}, "
            f"{tally.standing:,} still standing{leads_text}."
        )
        if len(text) <= MAX_LINE_CHARS:
            return text
    return fit(text, MAX_LINE_CHARS)


def stage0_line(tally: Tally) -> str:
    text = ""
    for shown_reasons, _ in LINE_PLANS:
        text = (
            f"First screening done: {count_noun(tally.total, 'event')}, "
            f"{tally.rejected:,} already rejected{_reasons_text(tally, shown_reasons)}"
            f"{_known_text(tally)}, {tally.standing:,} go forward to the next checks."
        )
        if len(text) <= MAX_LINE_CHARS:
            return text
    return fit(text, MAX_LINE_CHARS)


def _lead_count_text(count: int) -> str:
    if count == 0:
        return "no possible leads yet"
    return "1 possible lead" if count == 1 else f"{count:,} possible leads"


def stage_done_sentence(tally: Tally, n_leads: int) -> str:
    return (
        f"So far {tally.rejected:,} of {tally.total:,} events are rejected, "
        f"{tally.standing:,} still standing, {_lead_count_text(n_leads)}."
    )


def heartbeat_message(
    position: int, total_stages: int, percent: int, tally: Tally, n_leads: int
) -> str:
    return fit(
        f"Stage {position} of {total_stages} is {percent}% done. {tally.rejected:,} events "
        f"rejected so far, {tally.standing:,} still standing, {_lead_count_text(n_leads)}."
    )


def lead_popup(new: Sequence[Lead], total: int) -> tuple[str, str]:
    if len(new) == 1:
        lead = new[0]
        title = "New possible lead"
        if len(lead.sentence) <= MAX_POPUP_CHARS:
            return title, lead.sentence
        return title, fit(f"{lead_phrase(lead)}. Nothing in the automatic checks has ruled it out.")
    shown = ", ".join(lead_phrase(lead) for lead in new[:POPUP_LEADS])
    left = len(new) - POPUP_LEADS
    tail = f" and {left} more" if left > 0 else ""
    title = f"{len(new)} new possible leads"
    return title, fit(f"{shown}{tail}. {total} possible leads in all so far.")


def lost_popup(lost: Sequence[tuple[Lead, str]]) -> tuple[str, str]:
    if len(lost) == 1:
        lead, why = lost[0]
        return "A lead was ruled out", fit(f"{lead_phrase(lead)} is out: {why}.")
    shown = "; ".join(f"TIC {lead.tic_id}: {why}" for lead, why in lost[:POPUP_LEADS])
    left = len(lost) - POPUP_LEADS
    tail = f"; and {left} more" if left > 0 else ""
    return f"{len(lost)} leads were ruled out", fit(f"{shown}{tail}.")


def final_leads_sentence(promising: pd.DataFrame) -> str:
    if promising.empty:
        return "No possible leads."
    top = promising.iloc[0]
    best = Lead(
        event_id=str(top["event_id"]),
        tic_id=int(top["tic_id"]),
        duration_h=float(top["duration_h"]),
        snr=float(top["snr_emp"]),
        sentence=str(top["description"]),
        grade=str(top.get("grade", "")),
    )
    if len(promising) == 1:
        return f"1 possible lead: {lead_phrase(best)}."
    return f"{len(promising):,} possible leads, the best is {lead_phrase(best)}."
