from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from solo.data.tpf import TpfData
from solo.logging import get_logger
from solo.models import EventRecord, Verdict, VettingResult
from solo.models.vetting import VerdictLabel
from solo.stages.s4_vetting.context import VetContext
from solo.stages.s4_vetting.tier0 import RJUP_PER_RSUN, run_tier0
from solo.stages.s4_vetting.tier1 import Tier1Services, run_tier1
from solo.stages.s4_vetting.tier2 import centroid, pixel_blur
from solo.stages.s4_vetting.tier3 import OtherSector, multi_sector

log = get_logger(__name__)

__all__ = [
    "GRADE_A",
    "GRADE_B",
    "LEAD_MAX_DBIC_U_V",
    "LEAD_MAX_INGRESS_FRAC",
    "LEAD_MAX_RP_RJUP",
    "LEAD_MIN_COVERAGE",
    "LEAD_NOT_FAIL_TESTS",
    "LEAD_PASS_TESTS",
    "LEAD_SNR_MARGIN",
    "LEAD_STATUS_TESTS",
    "SUPPLEMENTARY_HARD_TESTS",
    "SUPPLEMENTARY_TIERS",
    "TEST_SPECS",
    "VARIABILITY_STAGE_TESTS",
    "TestSpec",
    "decide",
    "lead_clean",
    "lead_grade",
    "min_radius_rjup",
    "vet_event",
]

MAX_TIER = 3
SECTOR_LEVEL_TESTS = frozenset({"sector_coincidence"})
VARIABILITY_STAGE_TESTS = (
    "variability",
    "bkg_excursion",
    "sap_concordance",
    "dump_jitter",
    "periodic_wave",
)
SUPPLEMENTARY_HARD_TESTS = frozenset(
    {*VARIABILITY_STAGE_TESTS, "stellar_companion", "neighbour_leak", "codip", "flux_recovery"}
)
SUPPLEMENTARY_TIERS = {name: 0 for name in sorted(SUPPLEMENTARY_HARD_TESTS)}
LEAD_PASS_TESTS = (
    "variability",
    "bkg_excursion",
    "sap_concordance",
    "dump_jitter",
    "codip",
    "flux_recovery",
    "asteroid",
    "known_object",
)
LEAD_NOT_FAIL_TESTS = (
    "secondary",
    "systematics_window",
    "flare_artifact",
    "centroid",
    "pixel_blur",
    "periodic_wave",
)
LEAD_STATUS_TESTS = (*LEAD_PASS_TESTS, *LEAD_NOT_FAIL_TESTS, "neighbours")
LEAD_SNR_MARGIN = 1.0
LEAD_MAX_INGRESS_FRAC = 0.30
LEAD_MAX_DBIC_U_V = 10.0
LEAD_MAX_RP_RJUP = 2.0
LEAD_MIN_COVERAGE = 0.7
GRADE_MIN_REQUIRED_DEPTH = 0.5
GRADE_A = "A"
GRADE_B = "B"
NEIGHBOUR_RAN = frozenset({"pass", "uncertain", "fail"})


@dataclass(frozen=True)
class TestSpec:
    name: str
    tier: int
    hard: bool


TEST_SPECS: tuple[TestSpec, ...] = (
    TestSpec("systematics_window", 0, True),
    TestSpec("shape", 0, True),
    TestSpec("depth_radius", 0, True),
    TestSpec("flare_artifact", 0, True),
    TestSpec("secondary", 0, False),
    TestSpec("sector_coincidence", 0, True),
    TestSpec("known_object", 1, True),
    TestSpec("neighbours", 1, True),
    TestSpec("asteroid", 1, True),
    TestSpec("centroid", 2, True),
    TestSpec("pixel_blur", 2, True),
    TestSpec("multi_sector", 3, False),
)

_SPEC_BY_NAME = {spec.name: spec for spec in TEST_SPECS}
_ORDER = {spec.name: index for index, spec in enumerate(TEST_SPECS)}


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def min_radius_rjup(radius_rsun: Any, depth_ppm: Any) -> float | None:
    radius, depth = _finite(radius_rsun), _finite(depth_ppm)
    if radius is None or radius <= 0.0 or depth is None:
        return None
    return radius * math.sqrt(max(depth, 0.0) * 1.0e-6) * RJUP_PER_RSUN


def lead_clean(
    statuses: Mapping[str, str],
    *,
    ingress_frac: Any,
    dbic_u_v: Any,
    radius_rsun: Any,
    depth_ppm: Any,
    coverage_frac: Any = None,
) -> bool:
    if any(statuses.get(test) != "pass" for test in LEAD_PASS_TESTS):
        return False
    coverage = _finite(coverage_frac)
    if coverage is not None and coverage < LEAD_MIN_COVERAGE:
        return False
    if any(statuses.get(test) == "fail" for test in LEAD_NOT_FAIL_TESTS):
        return False
    ingress, dbic = _finite(ingress_frac), _finite(dbic_u_v)
    if ingress is None or dbic is None:
        return False
    if ingress > LEAD_MAX_INGRESS_FRAC or dbic > LEAD_MAX_DBIC_U_V:
        return False
    radius = min_radius_rjup(radius_rsun, depth_ppm)
    return radius is not None and radius <= LEAD_MAX_RP_RJUP


def lead_grade(
    centroid_status: str | None, neighbours_status: str | None, psf_min_required_depth: Any
) -> str:
    if centroid_status == "pass":
        return GRADE_A
    if neighbours_status not in NEIGHBOUR_RAN:
        return GRADE_B
    required = _finite(psf_min_required_depth)
    if required is None:
        return GRADE_B
    return GRADE_A if required > GRADE_MIN_REQUIRED_DEPTH else GRADE_B


def _order(test: str) -> int:
    return _ORDER.get(test, len(TEST_SPECS))


def _is_hard(test: str) -> bool:
    if test in SUPPLEMENTARY_HARD_TESTS:
        return True
    spec = _SPEC_BY_NAME.get(test)
    return spec is not None and spec.hard


def _tier_of(result: VettingResult) -> int:
    spec = _SPEC_BY_NAME.get(result.test)
    return spec.tier if spec is not None else result.tier


def decide(event: EventRecord, results: Sequence[VettingResult]) -> Verdict:
    ordered = sorted(results, key=lambda r: _order(r.test))
    failures = [r for r in ordered if r.status == "fail"]
    hard_failures = [r for r in failures if _is_hard(r.test)]
    n_known = sum(1 for r in results if r.status == "known")
    label: VerdictLabel = "survivor"
    stopped_at: str | None = None
    if hard_failures:
        label = "rejected"
        stopped_at = hard_failures[0].test
    elif n_known:
        label = "known"
    return Verdict(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        verdict=label,
        stopped_at=stopped_at,
        n_fail=len(failures),
        n_uncertain=sum(1 for r in results if r.status == "uncertain"),
        n_known=n_known,
        reasons=[f"{r.test}: {r.note}" for r in failures],
    )


def _not_run(ctx: VetContext, spec: TestSpec, note: str) -> VettingResult:
    return VettingResult(
        event_id=ctx.event.event_id,
        tic_id=ctx.event.tic_id,
        sector=ctx.event.sector,
        tier=spec.tier,
        test=spec.name,
        status="not_run",
        note=note,
    )


def _guarded(
    ctx: VetContext, names: Sequence[str], call: Callable[[], VettingResult | list[VettingResult]]
) -> list[VettingResult]:
    try:
        produced = call()
    except Exception as exc:
        log.warning("vetting.tier_failed", event_id=ctx.event.event_id, error=repr(exc))
        note = f"{type(exc).__name__}: {exc}"
        return [_not_run(ctx, _SPEC_BY_NAME[name], note) for name in names]
    return [produced] if isinstance(produced, VettingResult) else list(produced)


def _run_tier(
    ctx: VetContext,
    tier: int,
    pending: Sequence[str],
    tier1: Tier1Services | None,
    tpf: TpfData | None,
    sources: pd.DataFrame | None,
    others: Sequence[OtherSector] | None,
) -> list[VettingResult]:
    runnable = [name for name in pending if name not in SECTOR_LEVEL_TESTS]
    if not runnable:
        return []
    if tier == 0:
        return _guarded(ctx, runnable, lambda: run_tier0(ctx))
    if tier == 1:
        if tier1 is None:
            return [
                _not_run(ctx, _SPEC_BY_NAME[name], "no tier 1 services supplied")
                for name in runnable
            ]
        return _guarded(ctx, runnable, lambda: run_tier1(ctx, tier1))
    if tier == 2:
        return _guarded(ctx, runnable, lambda: [centroid(ctx, tpf, sources), pixel_blur(ctx, tpf)])
    return _guarded(ctx, runnable, lambda: multi_sector(ctx, others if others is not None else ()))


def vet_event(
    ctx: VetContext,
    *,
    tier1: Tier1Services | None = None,
    tpf: TpfData | None = None,
    sources: pd.DataFrame | None = None,
    others: Sequence[OtherSector] | None = None,
    max_tier: int = MAX_TIER,
    vet_all: bool = False,
    precomputed: Sequence[VettingResult] = (),
) -> tuple[list[VettingResult], Verdict]:
    if not 0 <= max_tier <= MAX_TIER:
        raise ValueError(f"max_tier must be between 0 and {MAX_TIER}, got {max_tier}")
    event = ctx.event
    table: dict[str, VettingResult] = {}
    for result in precomputed:
        if result.event_id != event.event_id:
            raise ValueError(
                f"precomputed result for {result.event_id} supplied while vetting {event.event_id}"
            )
        spec = _SPEC_BY_NAME.get(result.test)
        if spec is None or spec.tier <= max_tier:
            table[result.test] = result
    stopped_at: str | None = None
    for tier in range(max_tier + 1):
        names = [spec.name for spec in TEST_SPECS if spec.tier == tier]
        if stopped_at is None:
            pending = [name for name in names if name not in table]
            for result in _run_tier(ctx, tier, pending, tier1, tpf, sources, others):
                table.setdefault(result.test, result)
        for name in names:
            if name in table:
                continue
            if stopped_at is not None:
                note = f"cascade stopped at {stopped_at}"
            elif name in SECTOR_LEVEL_TESTS:
                note = "sector-level result not supplied"
            else:
                note = "test returned no result"
            table[name] = _not_run(ctx, _SPEC_BY_NAME[name], note)
        if stopped_at is None and not vet_all:
            visible = [r for r in table.values() if _tier_of(r) <= tier]
            verdict = decide(event, visible)
            if verdict.verdict == "rejected":
                stopped_at = verdict.stopped_at
                log.debug("vetting.cascade_stopped", event_id=event.event_id, test=stopped_at)
    results = sorted(table.values(), key=lambda r: _order(r.test))
    return results, decide(event, results)
