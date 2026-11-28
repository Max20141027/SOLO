from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from astropy.wcs import WCS
from solo.config import SoloConfig
from solo.data.tables import KnownSources
from solo.data.tpf import TpfData
from solo.models import (
    DetrendRecord,
    EventRecord,
    LightCurveRecord,
    TargetRecord,
    Verdict,
    VettingResult,
)
from solo.stages.s4_vetting import cascade
from solo.stages.s4_vetting.context import VetContext
from solo.stages.s4_vetting.tier1 import Tier1Services
from solo.stages.s4_vetting.tier3 import OtherSector

TIER0 = ["systematics_window", "shape", "depth_radius", "flare_artifact", "secondary"]
TIER1 = ["known_object", "neighbours", "asteroid"]
ALL_NAMES = [*TIER0, "sector_coincidence", *TIER1, "centroid", "pixel_blur", "multi_sector"]
TIER_OF = {
    **dict.fromkeys([*TIER0, "sector_coincidence"], 0),
    **dict.fromkeys(TIER1, 1),
    "centroid": 2,
    "pixel_blur": 2,
    "multi_sector": 3,
}
RA0 = 80.0
DEC0 = -30.0
PIXEL_SCALE = 21.0
CADENCE_D = 2.0 / 1440.0


def make_event(t0: float = 1354.5, sector: int = 2, duration_h: float = 2.15) -> EventRecord:
    return EventRecord(
        event_id=f"1-S{sector:03d}-01",
        tic_id=1,
        sector=sector,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=1.0e4,
        depth_err_ppm=100.0,
        snr_white=10.0,
        snr_emp=9.0,
        dlogl=50.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )


def make_lc(sector: int, t_start: float, t_end: float) -> LightCurveRecord:
    step = 600.0 / 86400.0
    time = t_start + step * np.arange(round((t_end - t_start) / step) + 1)
    return LightCurveRecord(
        tic_id=1,
        sector=sector,
        author="SPOC",
        cadence_s=600.0,
        flux_column="pdcsap_flux",
        time=time,
        flux=np.ones(time.size),
        flux_err=np.full(time.size, 1e-3),
        quality=np.zeros(time.size, dtype=np.int32),
        usable=np.ones(time.size, dtype=bool),
    )


def make_ctx(cfg: SoloConfig, event: EventRecord | None = None) -> VetContext:
    event = event or make_event()
    lc = make_lc(event.sector, 1330.0, 1357.0)
    n = lc.time.size
    det = DetrendRecord(
        tic_id=1,
        sector=event.sector,
        method="biweight",
        trend=np.ones(n),
        flux_flat=np.ones(n),
        usable=np.ones(n, dtype=bool),
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=100.0,
    )
    return VetContext(
        event=event,
        lc=lc,
        det=det,
        target=TargetRecord(tic_id=1),
        cfg=cfg,
        star_events=[event],
        detrends=[det],
    )


def make_stamp(dip_source: int, depth: float, n: int = 3000) -> tuple[TpfData, EventRecord]:
    rng = np.random.default_rng(2)
    time = 1354.0 + CADENCE_D * np.arange(n)
    t0 = float(time[n // 2])
    in_transit = np.abs(time - t0) <= 0.5 * 2.15 / 24.0
    sigma = 1.5 / 2.3548
    ys, xs = np.mgrid[0:11, 0:11]
    cube = np.zeros((n, 11, 11))
    for index, (col, row, flux) in enumerate(((5.0, 5.0, 2000.0), (7.0, 5.0, 800.0))):
        amplitude = flux * (1.0 - depth * in_transit) if index == dip_source else np.full(n, flux)
        profile = np.exp(-((xs - col) ** 2 + (ys - row) ** 2) / (2 * sigma**2))
        cube += amplitude[:, None, None] * profile[None] / (2 * np.pi * sigma**2)
    cube += rng.normal(0.0, 2.0, cube.shape)
    aperture = np.zeros((11, 11), dtype=bool)
    aperture[4:7, 4:7] = True
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [6.0, 6.0]
    wcs.wcs.crval = [RA0, DEC0]
    wcs.wcs.cdelt = [-PIXEL_SCALE / 3600.0, PIXEL_SCALE / 3600.0]
    wcs.wcs.cunit = ["deg", "deg"]
    data = TpfData(
        tic_id=1,
        sector=2,
        camera=1,
        ccd=1,
        time=time,
        flux=cube,
        flux_err=np.full_like(cube, 2.0),
        quality=np.zeros(n, dtype=np.int32),
        aperture=aperture,
        wcs=wcs,
        ra_deg=RA0,
        dec_deg=DEC0,
        pixel_scale_arcsec=PIXEL_SCALE,
    )
    return data, make_event(t0)


def res(
    event: EventRecord, test: str, status: str = "pass", note: str = "", tier: int | None = None
) -> VettingResult:
    return VettingResult.model_validate(
        {
            "event_id": event.event_id,
            "tic_id": event.tic_id,
            "sector": event.sector,
            "tier": TIER_OF.get(test, 0) if tier is None else tier,
            "test": test,
            "status": status,
            "note": note or f"{test} {status}",
        }
    )


class Fakes:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, statuses: dict[str, str] | None = None):
        self.statuses = statuses or {}
        self.calls: list[str] = []
        self.tier1_services: list[Any] = []
        self.centroid_args: list[tuple[Any, Any]] = []
        self.others_args: list[Any] = []
        monkeypatch.setattr(cascade, "run_tier0", self.run_tier0)
        monkeypatch.setattr(cascade, "run_tier1", self.run_tier1)
        monkeypatch.setattr(cascade, "centroid", self.centroid)
        monkeypatch.setattr(cascade, "pixel_blur", self.pixel_blur)
        monkeypatch.setattr(cascade, "multi_sector", self.multi_sector)

    def result(self, ctx: VetContext, name: str) -> VettingResult:
        return res(ctx.event, name, self.statuses.get(name, "pass"))

    def run_tier0(self, ctx: VetContext) -> list[VettingResult]:
        self.calls.append("tier0")
        return [self.result(ctx, name) for name in TIER0]

    def run_tier1(self, ctx: VetContext, services: Tier1Services) -> list[VettingResult]:
        self.calls.append("tier1")
        self.tier1_services.append(services)
        return [self.result(ctx, name) for name in TIER1]

    def centroid(
        self, ctx: VetContext, tpf: TpfData | None, sources: pd.DataFrame | None = None
    ) -> VettingResult:
        self.calls.append("tier2")
        self.centroid_args.append((tpf, sources))
        return self.result(ctx, "centroid")

    def pixel_blur(self, ctx: VetContext, tpf: TpfData | None, **kwargs: Any) -> VettingResult:
        return self.result(ctx, "pixel_blur")

    def multi_sector(self, ctx: VetContext, others: Sequence[OtherSector]) -> VettingResult:
        self.calls.append("tier3")
        self.others_args.append(others)
        return self.result(ctx, "multi_sector")


def services() -> Tier1Services:
    return Tier1Services(known=KnownSources())


def names_of(results: Sequence[VettingResult]) -> list[str]:
    return [r.test for r in results]


def by_name(results: Sequence[VettingResult]) -> dict[str, VettingResult]:
    return {r.test: r for r in results}


def test_test_specs_list_every_test_in_cascade_order() -> None:
    specs = cascade.TEST_SPECS
    assert [s.name for s in specs] == ALL_NAMES
    assert len({s.name for s in specs}) == len(specs)
    assert {s.name: s.tier for s in specs} == TIER_OF
    soft = {s.name for s in specs if not s.hard}
    assert soft == {"secondary", "multi_sector"}
    assert [s.tier for s in specs] == sorted(s.tier for s in specs)
    with pytest.raises(AttributeError):
        specs[0].hard = False


@pytest.mark.parametrize(
    ("statuses", "label", "stopped_at", "n_fail", "n_uncertain", "n_known"),
    [
        ({}, "survivor", None, 0, 0, 0),
        ({"shape": "fail"}, "rejected", "shape", 1, 0, 0),
        ({"secondary": "fail"}, "survivor", None, 1, 0, 0),
        ({"multi_sector": "fail"}, "survivor", None, 1, 0, 0),
        ({"secondary": "fail", "multi_sector": "fail"}, "survivor", None, 2, 0, 0),
        ({"neighbours": "fail"}, "rejected", "neighbours", 1, 0, 0),
        ({"centroid": "fail"}, "rejected", "centroid", 1, 0, 0),
        ({"sector_coincidence": "fail"}, "rejected", "sector_coincidence", 1, 0, 0),
        ({"known_object": "known"}, "known", None, 0, 0, 1),
        ({"known_object": "known", "secondary": "fail"}, "known", None, 1, 0, 1),
        ({"known_object": "known", "asteroid": "fail"}, "rejected", "asteroid", 1, 0, 1),
        ({"known_object": "fail", "centroid": "fail"}, "rejected", "known_object", 2, 0, 0),
        (
            {"centroid": "fail", "systematics_window": "fail"},
            "rejected",
            "systematics_window",
            2,
            0,
            0,
        ),
        ({"shape": "uncertain", "neighbours": "uncertain"}, "survivor", None, 0, 2, 0),
        ({"asteroid": "not_run", "centroid": "not_run"}, "survivor", None, 0, 0, 0),
        (
            {
                "secondary": "fail",
                "shape": "uncertain",
                "known_object": "known",
                "centroid": "fail",
            },
            "rejected",
            "centroid",
            2,
            1,
            1,
        ),
    ],
)
def test_decide_table(
    statuses: dict[str, str],
    label: str,
    stopped_at: str | None,
    n_fail: int,
    n_uncertain: int,
    n_known: int,
) -> None:
    event = make_event()
    results = [res(event, name, statuses.get(name, "pass")) for name in ALL_NAMES]
    verdict = cascade.decide(event, results)
    assert isinstance(verdict, Verdict)
    assert (verdict.event_id, verdict.tic_id, verdict.sector) == (event.event_id, 1, 2)
    assert verdict.verdict == label
    assert verdict.stopped_at == stopped_at
    assert (verdict.n_fail, verdict.n_uncertain, verdict.n_known) == (n_fail, n_uncertain, n_known)
    fails = [name for name in ALL_NAMES if statuses.get(name) == "fail"]
    assert verdict.reasons == [f"{name}: {name} fail" for name in fails]
    shuffled = cascade.decide(event, list(reversed(results)))
    assert shuffled == verdict


def test_decide_handles_empty_unknown_and_partial_result_lists() -> None:
    event = make_event()
    assert cascade.decide(event, []).verdict == "survivor"
    custom = res(event, "custom_check", "fail", tier=1)
    verdict = cascade.decide(event, [custom])
    assert verdict.verdict == "survivor" and verdict.n_fail == 1
    assert verdict.reasons == ["custom_check: custom_check fail"]
    mixed = cascade.decide(event, [custom, res(event, "shape", "fail")])
    assert mixed.verdict == "rejected" and mixed.stopped_at == "shape"
    assert mixed.reasons == ["shape: shape fail", "custom_check: custom_check fail"]


def test_a_clean_run_calls_every_tier_and_returns_a_complete_table(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes(monkeypatch)
    results, verdict = cascade.vet_event(make_ctx(cfg), tier1=services())
    assert fakes.calls == ["tier0", "tier1", "tier2", "tier3"]
    assert names_of(results) == ALL_NAMES
    table = by_name(results)
    assert table["sector_coincidence"].status == "not_run"
    assert table["sector_coincidence"].note == "sector-level result not supplied"
    assert all(table[n].status == "pass" for n in ALL_NAMES if n != "sector_coincidence")
    assert verdict.verdict == "survivor" and verdict.n_fail == 0
    assert all(r.event_id == "1-S002-01" for r in results)


def test_a_hard_failure_stops_the_cascade_and_marks_the_skipped_tests(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes(monkeypatch, {"shape": "fail"})
    results, verdict = cascade.vet_event(make_ctx(cfg), tier1=services())
    assert fakes.calls == ["tier0"]
    assert names_of(results) == ALL_NAMES
    table = by_name(results)
    for name in [*TIER1, "centroid", "multi_sector"]:
        assert table[name].status == "not_run"
        assert table[name].note == "cascade stopped at shape"
        assert table[name].tier == TIER_OF[name]
    assert table["shape"].status == "fail"
    assert verdict.verdict == "rejected" and verdict.stopped_at == "shape"
    assert verdict.reasons == ["shape: shape fail"]


def test_vet_all_runs_every_tier_after_a_failure(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes(monkeypatch, {"shape": "fail", "centroid": "fail"})
    results, verdict = cascade.vet_event(make_ctx(cfg), tier1=services(), vet_all=True)
    assert fakes.calls == ["tier0", "tier1", "tier2", "tier3"]
    table = by_name(results)
    assert table["centroid"].status == "fail" and table["multi_sector"].status == "pass"
    assert not any(r.note.startswith("cascade stopped") for r in results)
    assert verdict.verdict == "rejected" and verdict.stopped_at == "shape"
    assert verdict.n_fail == 2


@pytest.mark.parametrize(
    ("failing", "calls"),
    [
        ("systematics_window", ["tier0"]),
        ("known_object", ["tier0", "tier1"]),
        ("neighbours", ["tier0", "tier1"]),
        ("asteroid", ["tier0", "tier1"]),
        ("centroid", ["tier0", "tier1", "tier2"]),
    ],
)
def test_the_cascade_stops_after_the_tier_that_rejects(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch, failing: str, calls: list[str]
) -> None:
    fakes = Fakes(monkeypatch, {failing: "fail"})
    results, verdict = cascade.vet_event(make_ctx(cfg), tier1=services())
    assert fakes.calls == calls
    assert verdict.stopped_at == failing and verdict.verdict == "rejected"
    skipped = [r for r in results if r.note == f"cascade stopped at {failing}"]
    assert {r.tier for r in skipped} == set(range(len(calls), 4))
    assert names_of(results) == ALL_NAMES


def test_soft_failures_and_known_matches_do_not_stop_the_cascade(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes(monkeypatch, {"secondary": "fail", "known_object": "known", "shape": "uncertain"})
    results, verdict = cascade.vet_event(make_ctx(cfg), tier1=services())
    assert fakes.calls == ["tier0", "tier1", "tier2", "tier3"]
    assert verdict.verdict == "known" and verdict.stopped_at is None
    assert (verdict.n_fail, verdict.n_uncertain, verdict.n_known) == (1, 1, 1)
    assert len(results) == len(ALL_NAMES)


def test_the_tier_cap_limits_the_scheduled_tests(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes(monkeypatch)
    results, _ = cascade.vet_event(make_ctx(cfg), tier1=services(), max_tier=1)
    assert fakes.calls == ["tier0", "tier1"]
    assert names_of(results) == [*TIER0, "sector_coincidence", *TIER1]
    fakes.calls.clear()
    results, _ = cascade.vet_event(make_ctx(cfg), max_tier=0)
    assert fakes.calls == ["tier0"]
    assert names_of(results) == [*TIER0, "sector_coincidence"]
    fakes.calls.clear()
    results, _ = cascade.vet_event(make_ctx(cfg), tier1=services(), max_tier=2)
    assert fakes.calls == ["tier0", "tier1", "tier2"]
    assert "multi_sector" not in names_of(results)
    for bad in (-1, 4):
        with pytest.raises(ValueError):
            cascade.vet_event(make_ctx(cfg), max_tier=bad)


def test_missing_tier_one_services_are_recorded_not_run(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes(monkeypatch)
    results, verdict = cascade.vet_event(make_ctx(cfg))
    assert "tier1" not in fakes.calls
    table = by_name(results)
    for name in TIER1:
        assert table[name].status == "not_run" and table[name].note == "no tier 1 services supplied"
        assert table[name].tier == 1
    assert verdict.verdict == "survivor"
    given = services()
    cascade.vet_event(make_ctx(cfg), tier1=given)
    assert fakes.tier1_services == [given]


def test_pixel_sources_and_other_sectors_are_passed_through(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes(monkeypatch)
    ctx = make_ctx(cfg)
    stamp, _ = make_stamp(0, 0.01, n=60)
    frame = pd.DataFrame({"ra": [RA0], "dec": [DEC0], "source_id": [1]})
    other = OtherSector(sector=3, lc=make_lc(3, 1400.0, 1420.0), events=[])
    cascade.vet_event(ctx, tier1=services(), tpf=stamp, sources=frame, others=[other])
    assert fakes.centroid_args[0][0] is stamp and fakes.centroid_args[0][1] is frame
    assert list(fakes.others_args[0]) == [other]
    cascade.vet_event(ctx, tier1=services())
    assert fakes.centroid_args[1] == (None, None)
    assert len(fakes.others_args[1]) == 0


def test_precomputed_results_are_merged_once_by_test_name(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes(monkeypatch, {"shape": "fail"})
    ctx = make_ctx(cfg)
    coincidence = res(ctx.event, "sector_coincidence", "pass", "sector level")
    shape = res(ctx.event, "shape", "pass", "computed earlier")
    results, verdict = cascade.vet_event(ctx, tier1=services(), precomputed=[coincidence, shape])
    assert names_of(results) == ALL_NAMES
    assert len(results) == len(set(names_of(results)))
    table = by_name(results)
    assert table["sector_coincidence"] is coincidence
    assert table["shape"] is shape
    assert fakes.calls.count("tier0") == 1
    assert verdict.verdict == "survivor"


def test_a_precomputed_sector_failure_stops_after_tier_zero(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes(monkeypatch)
    ctx = make_ctx(cfg)
    burst = res(ctx.event, "sector_coincidence", "fail", "burst of events")
    results, verdict = cascade.vet_event(ctx, tier1=services(), precomputed=[burst])
    assert fakes.calls == ["tier0"]
    assert verdict.verdict == "rejected" and verdict.stopped_at == "sector_coincidence"
    assert by_name(results)["sector_coincidence"] is burst
    assert by_name(results)["centroid"].note == "cascade stopped at sector_coincidence"


def test_fully_precomputed_tiers_are_not_run_again(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes(monkeypatch)
    ctx = make_ctx(cfg)
    early = [res(ctx.event, name, "pass", "earlier") for name in [*TIER0, *TIER1]]
    results, _ = cascade.vet_event(ctx, tier1=services(), precomputed=early)
    assert fakes.calls == ["tier2", "tier3"]
    assert all(by_name(results)[n].note == "earlier" for n in [*TIER0, *TIER1])
    assert names_of(results) == ALL_NAMES


def test_precomputed_results_of_later_tiers_survive_a_stop_and_the_cap(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    Fakes(monkeypatch, {"shape": "fail"})
    ctx = make_ctx(cfg)
    kept = res(ctx.event, "centroid", "pass", "from an earlier run")
    results, verdict = cascade.vet_event(ctx, precomputed=[kept])
    assert by_name(results)["centroid"] is kept
    assert verdict.stopped_at == "shape"
    capped, _ = cascade.vet_event(
        ctx, max_tier=1, precomputed=[kept, res(ctx.event, "multi_sector")]
    )
    assert "centroid" not in names_of(capped) and "multi_sector" not in names_of(capped)


def test_a_precomputed_result_for_another_event_is_rejected(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    Fakes(monkeypatch)
    stranger = res(make_event(sector=5), "sector_coincidence")
    with pytest.raises(ValueError):
        cascade.vet_event(make_ctx(cfg), precomputed=[stranger])


def test_an_unexpected_exception_becomes_not_run_and_the_cascade_continues(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes(monkeypatch)

    def explode(ctx: VetContext) -> list[VettingResult]:
        raise RuntimeError("boom")

    def explode_centroid(*args: Any, **kwargs: Any) -> VettingResult:
        raise KeyError("pixels")

    monkeypatch.setattr(cascade, "run_tier0", explode)
    monkeypatch.setattr(cascade, "centroid", explode_centroid)
    results, verdict = cascade.vet_event(make_ctx(cfg), tier1=services())
    table = by_name(results)
    for name in TIER0:
        assert table[name].status == "not_run" and table[name].note == "RuntimeError: boom"
    assert table["centroid"].status == "not_run" and "KeyError" in table["centroid"].note
    assert fakes.calls == ["tier1", "tier3"]
    assert verdict.verdict == "survivor"


def test_odd_tier_outputs_are_normalised(cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    Fakes(monkeypatch)
    ctx = make_ctx(cfg)

    def odd(c: VetContext) -> list[VettingResult]:
        return [
            res(c.event, "secondary", "uncertain", "first"),
            res(c.event, "shape", "pass", "kept"),
            res(c.event, "shape", "fail", "duplicate ignored"),
            res(c.event, "extra_check", "uncertain", tier=0),
        ]

    monkeypatch.setattr(cascade, "run_tier0", odd)
    results, verdict = cascade.vet_event(ctx, max_tier=0)
    table = by_name(results)
    assert table["shape"].note == "kept"
    assert table["systematics_window"].status == "not_run"
    assert table["systematics_window"].note == "test returned no result"
    assert names_of(results)[-1] == "extra_check"
    assert names_of(results)[:6] == [
        "systematics_window",
        "shape",
        "depth_radius",
        "flare_artifact",
        "secondary",
        "sector_coincidence",
    ]
    assert verdict.verdict == "survivor" and verdict.n_uncertain == 2


def test_the_cascade_is_repeatable(cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    Fakes(monkeypatch, {"neighbours": "fail"})
    ctx = make_ctx(cfg)
    first = cascade.vet_event(ctx, tier1=services())
    second = cascade.vet_event(ctx, tier1=services())
    assert first == second


def real_tier0_and_tier1_pass(monkeypatch: pytest.MonkeyPatch, *, fail_shape: bool = False) -> None:
    def tier0(ctx: VetContext) -> list[VettingResult]:
        return [
            res(ctx.event, name, "fail" if fail_shape and name == "shape" else "pass")
            for name in TIER0
        ]

    def tier1(ctx: VetContext, services_: Tier1Services) -> list[VettingResult]:
        return [res(ctx.event, name) for name in TIER1]

    monkeypatch.setattr(cascade, "run_tier0", tier0)
    monkeypatch.setattr(cascade, "run_tier1", tier1)


def test_real_tier_two_and_three_reject_a_contaminated_event(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_tier0_and_tier1_pass(monkeypatch)
    stamp, event = make_stamp(dip_source=1, depth=0.2)
    ctx = make_ctx(cfg, event)
    other = OtherSector(sector=3, lc=make_lc(3, 1400.0, 1420.0), events=[])
    results, verdict = cascade.vet_event(ctx, tier1=services(), tpf=stamp, others=[other])
    table = by_name(results)
    assert table["centroid"].status == "fail"
    assert verdict.verdict == "rejected" and verdict.stopped_at == "centroid"
    assert table["multi_sector"].status == "not_run"
    assert table["multi_sector"].note == "cascade stopped at centroid"
    everything, again = cascade.vet_event(
        ctx, tier1=services(), tpf=stamp, others=[other], vet_all=True
    )
    assert by_name(everything)["multi_sector"].status == "pass"
    assert by_name(everything)["multi_sector"].metrics["n_matches"] == 0
    assert again.verdict == "rejected" and again.stopped_at == "centroid"


def test_real_tier_two_and_three_let_a_clean_event_through(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_tier0_and_tier1_pass(monkeypatch)
    stamp, event = make_stamp(dip_source=0, depth=0.01)
    ctx = make_ctx(cfg, event)
    results, verdict = cascade.vet_event(ctx, tier1=services(), tpf=stamp)
    table = by_name(results)
    assert table["centroid"].status in {"pass", "uncertain"}
    assert table["multi_sector"].status == "not_run" and table["multi_sector"].note == (
        "no other sector data"
    )
    assert verdict.verdict == "survivor"
    results, verdict = cascade.vet_event(ctx, tier1=services())
    assert by_name(results)["centroid"].note == "no TPF"


def test_the_real_tier_zero_runs_inside_the_cascade_without_raising(cfg: SoloConfig) -> None:
    ctx = make_ctx(cfg)
    results, verdict = cascade.vet_event(ctx, max_tier=0)
    assert names_of(results) == [*TIER0, "sector_coincidence"]
    assert all(r.event_id == ctx.event.event_id for r in results)
    assert verdict.event_id == ctx.event.event_id
    assert all(r.status in {"pass", "fail", "uncertain", "not_run", "known"} for r in results)


def test_results_and_verdict_round_trip_through_the_record_models(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    Fakes(monkeypatch, {"shape": "fail"})
    results, verdict = cascade.vet_event(make_ctx(cfg), tier1=services())
    for item in results:
        assert VettingResult.model_validate_json(item.model_dump_json()) == item
    assert Verdict.model_validate_json(verdict.model_dump_json()) == verdict


def test_a_variability_failure_rejects_the_event_even_though_it_is_not_a_listed_test() -> None:
    from solo.models import EventRecord, VettingResult
    from solo.stages.s4_vetting.cascade import decide

    event = EventRecord(
        event_id="7-S002-01",
        tic_id=7,
        sector=2,
        t0=1366.0,
        duration_h=3.5,
        depth_ppm=1400.0,
        depth_err_ppm=100.0,
        snr_white=15.0,
        snr_emp=15.0,
        dlogl=100.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )
    rows = [
        VettingResult(
            event_id=event.event_id, tic_id=7, sector=2, tier=0, test="shape", status="pass"
        ),
        VettingResult(
            event_id=event.event_id,
            tic_id=7,
            sector=2,
            tier=0,
            test="variability",
            status="fail",
            note="stellar variability",
        ),
    ]
    verdict = decide(event, rows)
    assert verdict.verdict == "rejected" and verdict.stopped_at == "variability"
    rows[1] = rows[1].model_copy(update={"status": "uncertain"})
    assert decide(event, rows).verdict == "survivor"


@pytest.mark.parametrize("test", ["bkg_excursion", "sap_concordance", "variability"])
def test_the_light_curve_tests_reject_on_a_fail_and_keep_the_event_on_uncertain(
    test: str,
) -> None:
    from solo.models import EventRecord
    from solo.stages.s4_vetting.cascade import decide

    event = EventRecord(
        event_id="7-S002-01",
        tic_id=7,
        sector=2,
        t0=1366.0,
        duration_h=3.5,
        depth_ppm=1400.0,
        depth_err_ppm=100.0,
        snr_white=15.0,
        snr_emp=15.0,
        dlogl=100.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )

    def row(status: str) -> VettingResult:
        return VettingResult(
            event_id=event.event_id,
            tic_id=7,
            sector=2,
            tier=0,
            test=test,
            status=status,  # type: ignore[arg-type]
            note="the dip mirrors the background",
        )

    failed = decide(event, [row("fail")])
    assert failed.verdict == "rejected" and failed.stopped_at == test
    assert failed.reasons == [f"{test}: the dip mirrors the background"]
    for status in ("uncertain", "pass", "not_run"):
        assert decide(event, [row(status)]).verdict == "survivor"


def test_the_supplementary_tests_are_hard_and_sit_in_tier_zero() -> None:
    names = {
        "variability",
        "bkg_excursion",
        "sap_concordance",
        "dump_jitter",
        "stellar_companion",
        "neighbour_leak",
        "codip",
        "flux_recovery",
        "periodic_wave",
    }
    assert names == cascade.SUPPLEMENTARY_HARD_TESTS
    assert {name: 0 for name in names} == cascade.SUPPLEMENTARY_TIERS
    assert set(cascade.VARIABILITY_STAGE_TESTS) == names - {
        "stellar_companion",
        "neighbour_leak",
        "codip",
        "flux_recovery",
    }
    assert not names & {spec.name for spec in cascade.TEST_SPECS}


LEAD_FIELDS: dict[str, Any] = {
    "ingress_frac": 0.2,
    "dbic_u_v": -4.0,
    "radius_rsun": 1.0,
    "depth_ppm": 2000.0,
}


def lead_statuses(**overrides: str) -> dict[str, str]:
    found = {name: "pass" for name in cascade.LEAD_STATUS_TESTS}
    found.update(overrides)
    return found


def test_the_lead_rule_lists_exactly_the_strict_and_the_tolerated_checks() -> None:
    assert cascade.LEAD_PASS_TESTS == (
        "variability",
        "bkg_excursion",
        "sap_concordance",
        "dump_jitter",
        "codip",
        "flux_recovery",
        "asteroid",
        "known_object",
    )
    assert set(cascade.LEAD_NOT_FAIL_TESTS) == {
        "secondary",
        "systematics_window",
        "flare_artifact",
        "centroid",
        "pixel_blur",
        "periodic_wave",
    }
    assert "neighbours" in cascade.LEAD_STATUS_TESTS
    assert set(cascade.LEAD_STATUS_TESTS) == set(cascade.LEAD_PASS_TESTS) | set(
        cascade.LEAD_NOT_FAIL_TESTS
    ) | {"neighbours"}
    assert cascade.LEAD_MAX_INGRESS_FRAC == 0.30
    assert cascade.LEAD_MAX_DBIC_U_V == 10.0
    assert cascade.LEAD_MAX_RP_RJUP == 2.0


def test_the_lead_rule_accepts_a_clean_event_and_tolerates_unrun_pixel_checks() -> None:
    assert cascade.lead_clean(lead_statuses(), **LEAD_FIELDS) is True
    assert cascade.lead_clean({name: "pass" for name in cascade.LEAD_PASS_TESTS}, **LEAD_FIELDS)
    for test in cascade.LEAD_NOT_FAIL_TESTS:
        for status in ("uncertain", "not_run", ""):
            assert cascade.lead_clean(lead_statuses(**{test: status}), **LEAD_FIELDS), (
                test,
                status,
            )
        assert not cascade.lead_clean(lead_statuses(**{test: "fail"}), **LEAD_FIELDS), test
    for test in cascade.LEAD_PASS_TESTS:
        for status in ("uncertain", "not_run", "fail", "known", ""):
            assert not cascade.lead_clean(lead_statuses(**{test: status}), **LEAD_FIELDS), test


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("ingress_frac", 0.30, True),
        ("ingress_frac", 0.3000001, False),
        ("ingress_frac", None, False),
        ("ingress_frac", float("nan"), False),
        ("dbic_u_v", 10.0, True),
        ("dbic_u_v", 10.0000001, False),
        ("dbic_u_v", float("inf"), False),
        ("dbic_u_v", None, False),
        ("radius_rsun", None, False),
        ("radius_rsun", float("nan"), False),
        ("radius_rsun", 0.0, False),
        ("radius_rsun", 5.0, False),
        ("radius_rsun", 0.5, True),
        ("depth_ppm", None, False),
    ],
)
def test_the_lead_rule_checks_the_shape_and_the_minimum_radius(
    field: str, value: float | None, expected: bool
) -> None:
    fields = {**LEAD_FIELDS, field: value}
    assert cascade.lead_clean(lead_statuses(), **fields) is expected


def test_the_minimum_radius_uses_the_depth_and_the_stellar_radius() -> None:
    assert cascade.min_radius_rjup(1.0, 10000.0) == pytest.approx(0.1 * 6.957e8 / 7.1492e7)
    assert cascade.min_radius_rjup(None, 10000.0) is None
    assert cascade.min_radius_rjup(1.0, None) is None
    assert cascade.min_radius_rjup(-1.0, 10000.0) is None
    assert cascade.min_radius_rjup(1.0, -5.0) == 0.0


@pytest.mark.parametrize(
    ("centroid", "neighbours", "required", "grade"),
    [
        ("pass", "not_run", None, "A"),
        ("pass", "pass", 0.01, "A"),
        ("uncertain", "pass", 0.51, "A"),
        ("uncertain", "pass", 0.5, "B"),
        ("not_run", "uncertain", 0.2, "B"),
        ("not_run", "uncertain", None, "B"),
        ("not_run", "pass", float("nan"), "B"),
        ("not_run", "not_run", None, "B"),
        (None, None, None, "B"),
        ("", "", 0.9, "B"),
        ("not_run", "fail", 0.9, "A"),
    ],
)
def test_the_grade_rule(
    centroid: str | None, neighbours: str | None, required: Any, grade: str
) -> None:
    assert cascade.lead_grade(centroid, neighbours, required) == grade
