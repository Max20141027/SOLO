from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from solo.config import SoloConfig
from solo.data.clients import GaiaClient, SimbadClient
from solo.data.tables import KnownSources
from solo.io.rundir import RunDir
from solo.models import EventRecord, Verdict, VettingResult
from solo.stages.s4_vetting.background import background_rows
from solo.stages.s4_vetting.binaries import MIN_COMPANION_SNR, stellar_companions
from solo.stages.s4_vetting.cascade import TEST_SPECS, TestSpec, decide
from solo.stages.s4_vetting.codip import codip_rows
from solo.stages.s4_vetting.context import VetContext, detrend_for_event
from solo.stages.s4_vetting.ensemble import Ensemble
from solo.stages.s4_vetting.pointing import pointing_rows
from solo.stages.s4_vetting.recovery import recovery_rows
from solo.stages.s4_vetting.tier0 import run_tier0
from solo.stages.s4_vetting.tier0 import shape as shape_test
from solo.stages.s4_vetting.tier1 import Tier1Services, known_object, run_tier1

__all__ = [
    "FAKE_RUN_ID",
    "PIXEL_NOTE",
    "FakeVetting",
    "OfflineSession",
    "offline_services",
    "sibling_depth_failures",
    "vet_fake",
]

FAKE_RUN_ID = "inject"
PIXEL_NOTE = "pixel checks are not run on fake planets"
SIMBAD_DOWN_PREFIX = "SIMBAD unavailable"
MAX_TIER = 2
PIXEL_TIER = 2

_LOCK = threading.RLock()
_SIBLINGS: dict[str, dict[int, list[tuple[EventRecord, VettingResult]]]] = {}


class OfflineSession(requests.Session):
    def request(self, *args: Any, **kwargs: Any) -> requests.Response:
        raise requests.RequestException("offline: fake-planet runs make no network calls")


@dataclass
class FakeVetting:
    event: EventRecord
    rows: list[VettingResult]
    verdict: Verdict
    lc_verdict: Verdict
    reached: list[str] = field(default_factory=list)
    simbad_cached: bool = False
    gaia_cached: bool = False


def offline_services(cfg: SoloConfig, known: KnownSources) -> Tier1Services:
    return Tier1Services(
        known=known,
        gaia=GaiaClient(cfg, session=OfflineSession()),
        simbad=SimbadClient(cfg, session=OfflineSession()),
        skybot=None,
    )


def sibling_depth_failures(run_root: Path) -> dict[int, list[tuple[EventRecord, VettingResult]]]:
    key = str(run_root)
    with _LOCK:
        cached = _SIBLINGS.get(key)
    if cached is not None:
        return cached
    from solo.io.records import read_events

    run = RunDir.open(Path(run_root).parent.parent, Path(run_root).name)
    failed: dict[str, VettingResult] = {}
    if run.vetting_path.is_file():
        frame = pd.read_parquet(
            run.vetting_path,
            filters=[("test", "==", "depth_radius"), ("status", "==", "fail")],
        )
        for record in frame.to_dict("records"):
            for name in ("metrics", "thresholds"):
                record[name] = json.loads(record[name]) if record[name] else {}
            failed[str(record["event_id"])] = VettingResult.model_validate(record)
    found: dict[int, list[tuple[EventRecord, VettingResult]]] = {}
    if failed:
        for event in read_events(run.enriched_events_path):
            match = failed.get(event.event_id)
            if match is not None and event.snr_emp >= MIN_COMPANION_SNR:
                found.setdefault(event.tic_id, []).append((event, match))
    with _LOCK:
        _SIBLINGS[key] = found
    return found


def _context(
    event: EventRecord, products: Any, cfg: SoloConfig, every: list[EventRecord]
) -> VetContext:
    detrends = list(products.detrends)
    return VetContext(
        event=event,
        lc=products.lc,
        det=detrend_for_event(event, detrends),
        target=products.target,
        cfg=cfg,
        star_events=every,
        detrends=detrends,
    )


def _companion(
    event: EventRecord,
    rows: Mapping[str, VettingResult],
    siblings: Sequence[tuple[EventRecord, VettingResult]],
    exclusions: Mapping[int, str],
    half_d: float,
) -> VettingResult | None:
    probe = event.model_copy(update={"event_id": f"{event.event_id}#fake"})
    others = [(e, r) for e, r in siblings if abs(e.t0 - event.t0) > half_d]
    results: dict[str, dict[str, VettingResult]] = {probe.event_id: dict(rows)}
    for other, sibling_row in others:
        results[other.event_id] = {sibling_row.test: sibling_row}
    flagged = stellar_companions([probe, *(e for e, _ in others)], results, exclusions)
    found = flagged.get(probe.event_id)
    return found.model_copy(update={"event_id": event.event_id}) if found is not None else None


def _guard(
    event: EventRecord, spec: TestSpec, run: Callable[[], list[VettingResult]], what: str
) -> list[VettingResult]:
    from solo.vet import _not_run_row

    try:
        return run()
    except Exception as exc:
        return [_not_run_row(event, spec, f"the {what} check failed: {type(exc).__name__}: {exc}")]


def _stage_var(
    event: EventRecord, every: list[EventRecord], products: Any, path: Path, cfg: SoloConfig
) -> list[VettingResult]:
    from solo.vet import BACKGROUND_SPECS, POINTING_SPEC, _not_run_row, _variability_rows

    rows = _variability_rows([event], every, products, cfg)
    try:
        rows.extend(background_rows([event], path, cfg.vetting.sap_concordance))
    except Exception as exc:
        note = f"the sky-background check failed: {type(exc).__name__}: {exc}"
        rows.extend(_not_run_row(event, spec, note) for spec in BACKGROUND_SPECS)
    rows.extend(
        _guard(event, POINTING_SPEC, lambda: pointing_rows([event], path, cfg), "dump-jitter")
    )
    return rows


def _tier1(ctx: VetContext, services: Tier1Services) -> tuple[list[VettingResult], bool, bool]:
    rows = run_tier1(ctx, services)
    simbad_cached = True
    for index, row in enumerate(rows):
        if (
            row.test == "known_object"
            and row.status == "not_run"
            and row.note.startswith(SIMBAD_DOWN_PREFIX)
        ):
            rows[index] = known_object(ctx, services.known, None)
            simbad_cached = False
    gaia_cached = not any(
        row.test == "neighbours" and row.status == "not_run" and "offline" in row.note
        for row in rows
    )
    return rows, simbad_cached, gaia_cached


def _fill_note(
    event: EventRecord,
    spec: TestSpec,
    present: Mapping[str, VettingResult],
    var_tests: frozenset[str],
) -> str:
    from solo.vet import CASCADE_NOTE, KNOWN_NOTE

    if spec.name == "sector_coincidence":
        return "sector-level result missing"
    if spec.name in var_tests:
        earlier = [r for r in present.values() if r.test not in var_tests and r.tier <= spec.tier]
    elif spec.tier == 0:
        return "tier-0 result missing"
    else:
        earlier = [r for r in present.values() if r.tier < spec.tier]
    if earlier:
        verdict = decide(event, earlier)
        if verdict.verdict == "rejected":
            return f"{CASCADE_NOTE} at {verdict.stopped_at}"
        if verdict.verdict == "known" and spec.tier >= PIXEL_TIER:
            return KNOWN_NOTE
    if spec.tier >= PIXEL_TIER:
        return PIXEL_NOTE
    return "not completed"


def _filled(event: EventRecord, present: Mapping[str, VettingResult]) -> list[VettingResult]:
    from solo.vet import STAGE_VAR_SPECS, STAGE_VAR_TESTS, _not_run_row

    specs = [s for s in TEST_SPECS if s.tier <= MAX_TIER]
    order = [
        *(s for s in specs if s.tier == 0),
        *STAGE_VAR_SPECS,
        *(s for s in specs if s.tier > 0),
    ]
    out: list[VettingResult] = []
    for spec in order:
        if spec.name not in present:
            out.append(_not_run_row(event, spec, _fill_note(event, spec, present, STAGE_VAR_TESTS)))
    return out


def vet_fake(
    event: EventRecord,
    products: Any,
    path: Path,
    cfg: SoloConfig,
    *,
    ensemble: Ensemble | None,
    sector_rows: Callable[[EventRecord], Mapping[str, VettingResult]] | None,
    siblings: Sequence[tuple[EventRecord, VettingResult]],
    exclusions: Mapping[int, str],
    services: Tier1Services,
    half_d: float,
) -> FakeVetting:
    from solo.vet import VET_RULES_TAG, _attach_deep

    every = list(products.events)
    ctx = _context(event, products, cfg, every)
    rows: dict[str, VettingResult] = {
        r.test: r for r in run_tier0(ctx) if r.event_id == event.event_id
    }
    if sector_rows is not None:
        rows.update(sector_rows(event))
    rows.update({r.test: r for r in codip_rows([event], ensemble, cfg.vetting.codip).values()})
    rows.update(
        {r.test: r for r in recovery_rows([event], ensemble, cfg.vetting.flux_recovery).values()}
    )
    companion = _companion(event, rows, siblings, exclusions, half_d)
    if companion is not None:
        rows[companion.test] = companion
    reached = ["tier0"]
    simbad_cached = gaia_cached = False
    if decide(event, list(rows.values())).verdict != "rejected":
        reached.append("vet_var")
        rows.update({r.test: r for r in _stage_var(event, every, products, path, cfg)})
    lc_verdict = decide(event, list(rows.values()))
    if lc_verdict.verdict != "rejected":
        reached.append("vet_t1")
        found, simbad_cached, gaia_cached = _tier1(ctx, services)
        rows.update({r.test: r for r in found})
    if decide(event, list(rows.values())).verdict not in {"rejected", "known"}:
        reached.append("vet_l2")
        try:
            deep = _attach_deep([event], products, cfg)
        except Exception:
            reached.append("vet_l2_failed")
            deep = []
        if deep:
            event = deep[0]
            every = [event if e.event_id == event.event_id else e for e in every]
            try:
                rows["shape"] = shape_test(_context(event, products, cfg, every))
            except Exception:
                reached.append("shape_rerun_failed")
    verdict = decide(event, list(rows.values()))
    table = [
        r.model_copy(update={"rules_tag": VET_RULES_TAG})
        for r in [*rows.values(), *_filled(event, rows)]
    ]
    return FakeVetting(
        event=event,
        rows=table,
        verdict=verdict.model_copy(update={"rules_tag": VET_RULES_TAG}),
        lc_verdict=lc_verdict,
        reached=reached,
        simbad_cached=simbad_cached,
        gaia_cached=gaia_cached,
    )
