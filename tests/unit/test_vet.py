from __future__ import annotations

import json
import logging
import os
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests
from solo import vet
from solo.config import SoloConfig
from solo.data import guard
from solo.data.guard import DownloadBlocked, DriveNotConnected
from solo.data.tables import KnownSources, TableError
from solo.io import RunDir, read_events, read_flags, read_verdicts, read_vetting, write_events
from solo.io.vetting import write_vetting
from solo.jobs import JobItem, JobRunner
from solo.models import (
    DetrendRecord,
    EventRecord,
    LightCurveRecord,
    TargetRecord,
    VettingResult,
)
from solo.notify import read_notifications
from solo.sector import StarProducts

SECTOR = 2
RUN_ID = "vetrun"
RA0 = 80.0
DEC0 = -30.0
BASE = 1325.0
BACKGROUND_TESTS = ("bkg_excursion", "sap_concordance")
TIER0_TESTS = ("systematics_window", "shape", "depth_radius", "flare_artifact", "secondary")
BJD_OFFSET = 2457000.0


@pytest.fixture(autouse=True)
def _isolated_guard() -> Iterator[None]:
    guard.reset_implicit_sessions()
    vet._INJECTED.clear()
    yield
    guard.reset_implicit_sessions()
    vet._INJECTED.clear()


@pytest.fixture
def vcfg(cfg: SoloConfig, tmp_path: Path) -> SoloConfig:
    cfg.notify.desktop = False
    cfg.notify.path = tmp_path / "notifications.jsonl"
    return cfg


def make_event(
    tic: int,
    rank: int,
    t0: float,
    *,
    snr: float = 9.0,
    above: bool = True,
    duration_h: float = 3.0,
    depth_ppm: float = 2000.0,
) -> EventRecord:
    return EventRecord(
        event_id=f"{tic}-S{SECTOR:03d}-{rank:02d}",
        tic_id=tic,
        sector=SECTOR,
        run_id=RUN_ID,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=depth_ppm,
        depth_err_ppm=100.0,
        snr_white=snr,
        snr_emp=snr,
        dlogl=50.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=rank,
        above_threshold=above,
        level1_shape={
            "dbic_u_v": 0.5,
            "trap_ingress_frac": 0.2,
            "trap_depth_ppm": depth_ppm,
            "n_points": 120.0,
        },
    )


def tier0_rows(event: EventRecord, failing: str | None = None) -> list[VettingResult]:
    return [
        VettingResult(
            event_id=event.event_id,
            tic_id=event.tic_id,
            sector=event.sector,
            tier=0,
            test=name,
            status="fail" if name == failing else "pass",
            note="written by the sector run",
        )
        for name in TIER0_TESTS
    ]


def gaia_frame(tmag: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source_id": np.array([111], dtype="int64"),
            "ra": RA0,
            "dec": DEC0,
            "pmra": 0.0,
            "pmdec": 0.0,
            "parallax": 1.0,
            "phot_g_mean_mag": tmag,
            "phot_bp_mean_mag": 0.0,
            "phot_rp_mean_mag": 0.0,
            "ruwe": 1.1,
            "in_vari_eb": False,
            "sep_arcsec": 0.4,
            "tmag": tmag,
        }
    )


class FakeGaia:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[float, float, float]] = []

    def cone(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> pd.DataFrame:
        self.calls.append((ra_deg, dec_deg, radius_arcsec))
        if self.error is not None:
            raise self.error
        return gaia_frame(10.0)


class FakeSimbad:
    def __init__(self) -> None:
        self.calls = 0

    def cone(self, ra_deg: float, dec_deg: float, radius_arcsec: float = 10.0) -> pd.DataFrame:
        self.calls += 1
        return pd.DataFrame(
            {
                "main_id": pd.Series([], dtype=object),
                "otype": pd.Series([], dtype=object),
                "ra": pd.Series([], dtype="float64"),
                "dec": pd.Series([], dtype="float64"),
                "sep_arcsec": pd.Series([], dtype="float64"),
            }
        )


class FakeSkybot:
    def __init__(self) -> None:
        self.calls = 0

    def conesearch(
        self,
        ra_deg: float,
        dec_deg: float,
        epoch_jd: float,
        radius_arcsec: float = 60.0,
        observer: str = "C57",
    ) -> pd.DataFrame:
        self.calls += 1
        return pd.DataFrame()


def toi_row(tic: int, epoch: float) -> pd.DataFrame:
    from solo.data.tables import TOI_SCHEMA

    dtypes = {"int64": "int64", "float64": "float64", "str": "object"}
    values: dict[str, Any] = {
        name: {"int64": 0, "float64": np.nan, "str": ""}[k] for name, k in TOI_SCHEMA.items()
    }
    values.update({"tic_id": tic, "toi": 199.01, "epoch_btjd": epoch, "period_d": 5.0})
    return pd.DataFrame(
        {name: pd.Series([values[name]], dtype=dtypes[kind]) for name, kind in TOI_SCHEMA.items()}
    )


class FakeBackground:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.statuses: dict[tuple[str, str], str] = {}
        self.error: Exception | None = None

    def __call__(self, events: Any, path: Any, cfg: Any = None) -> list[VettingResult]:
        self.calls.append([event.event_id for event in events])
        if self.error is not None:
            raise self.error
        rows: list[VettingResult] = []
        for event in events:
            for test in BACKGROUND_TESTS:
                status = self.statuses.get((event.event_id, test), "pass")
                rows.append(
                    VettingResult(
                        event_id=event.event_id,
                        tic_id=event.tic_id,
                        sector=event.sector,
                        tier=0,
                        test=test,
                        status=status,  # type: ignore[arg-type]
                        metrics={"reason": "clean" if status == "pass" else "bkg_mirror"},
                        note="fake background check",
                    )
                )
        return rows


@dataclass
class Env:
    cfg: SoloConfig
    run_dir: RunDir
    services: vet.VetServices
    gaia: FakeGaia
    simbad: FakeSimbad
    skybot: FakeSkybot
    events: dict[int, list[EventRecord]]
    background: FakeBackground = field(default_factory=FakeBackground)

    def run(self, **kwargs: Any) -> dict[str, Any]:
        options: dict[str, Any] = {"services": self.services, "in_process": True}
        options.update(kwargs)
        return vet.vet_run(self.run_dir, self.cfg, **options)

    def verdicts(self) -> dict[str, str]:
        return {v.event_id: v.verdict for v in read_verdicts(self.run_dir.verdicts_path)}

    def table(self) -> dict[tuple[str, str], VettingResult]:
        return {(r.event_id, r.test): r for r in read_vetting(self.run_dir.vetting_path)}


def build_env(cfg: SoloConfig) -> Env:
    run_dir = RunDir.create(cfg.data.root, RUN_ID)
    events = {
        101: [make_event(101, 1, 1330.0, snr=14.0)],
        102: [make_event(102, 1, 1335.0, snr=11.0)],
        103: [make_event(103, 1, 1340.0, snr=9.0)],
        104: [
            make_event(104, 1, 1345.0, snr=8.0),
            make_event(104, 2, 1333.0, snr=5.5, above=False),
        ],
    }
    every = [event for group in events.values() for event in group]
    write_events(every, run_dir.events_path, run_id=RUN_ID)
    stars = pd.DataFrame(
        {
            "tic_id": list(events),
            "sector": SECTOR,
            "tmag": [8.0, 9.0, 10.0, 11.0],
            "camera": 1,
            "ccd": [1, 1, 2, 2],
            "ra_deg": RA0,
            "dec_deg": DEC0,
            "teff_k": 5600.0,
            "radius_rsun": 1.0,
            "crowdsap": 0.99,
            "t_start": BASE,
            "t_end": 1352.0,
            "status": "ok",
            "file_name": [f"tess-s0002-{tic:016d}-0121-s_lc.fits" for tic in events],
        }
    )
    stars.to_parquet(run_dir.stars_path, index=False)
    rows: list[VettingResult] = []
    for event in every:
        if event.above_threshold:
            rows.extend(tier0_rows(event, failing="shape" if event.tic_id == 102 else None))
    write_vetting(rows, run_dir.tier0_path)
    run_dir.sector_path.write_text(json.dumps({"sector": SECTOR}), encoding="utf-8")
    run_dir.config_path.write_text(cfg.to_yaml(), encoding="utf-8")
    manifest = pd.DataFrame(
        {
            "path": [
                str(cfg.data.root / "cache" / "bulk" / "s0002" / name)
                for name in stars["file_name"]
            ],
            "tic_id": list(events),
            "sector": SECTOR,
        }
    )
    manifest.to_parquet(run_dir.manifest_subset_path, index=False)
    gaia, simbad, skybot = FakeGaia(), FakeSimbad(), FakeSkybot()
    known = KnownSources(sector=SECTOR, toi=toi_row(103, 1340.0 - 5.0 + 0.02))
    services = vet.VetServices(
        known=known,
        gaia=gaia,  # type: ignore[arg-type]
        simbad=simbad,  # type: ignore[arg-type]
        skybot=skybot,  # type: ignore[arg-type]
    )
    return Env(cfg, run_dir, services, gaia, simbad, skybot, events)


@pytest.fixture
def env(vcfg: SoloConfig, monkeypatch: pytest.MonkeyPatch) -> Env:
    built = build_env(vcfg)

    def rebuild(item: JobItem, ctx: Any, *, level1: bool = False) -> StarProducts:
        return fake_products(item, built.events[item.tic_id])

    monkeypatch.setattr(vet, "_rebuild_star", rebuild)
    monkeypatch.setattr(vet, "background_rows", built.background)
    monkeypatch.setattr(vet, "pointing_rows", fake_pointing_rows)
    monkeypatch.setattr(vet, "codip_rows", fake_codip_rows)
    monkeypatch.setattr(vet, "recovery_rows", fake_recovery_rows)
    monkeypatch.setattr(vet, "pixel_blur_test", fake_pixel_blur)
    monkeypatch.setattr(vet._Run, "_ensemble", lambda self, *args: None)
    monkeypatch.setattr(vet, "_star_file", lambda item, cfg: Path("star.fits"))
    return built


def fake_row(event: EventRecord, test: str, tier: int = 0) -> VettingResult:
    return VettingResult(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        tier=tier,
        test=test,
        status="pass",
        note=f"fake {test}",
    )


def fake_pointing_rows(events: Any, path: Any, cfg: Any) -> list[VettingResult]:
    return [fake_row(event, "dump_jitter") for event in events]


def fake_codip_rows(events: Any, ensemble: Any, cfg: Any) -> dict[str, VettingResult]:
    return {event.event_id: fake_row(event, "codip") for event in events}


def fake_recovery_rows(events: Any, ensemble: Any, cfg: Any) -> dict[str, VettingResult]:
    return {event.event_id: fake_row(event, "flux_recovery") for event in events}


def fake_pixel_blur(ctx: Any, tpf: Any, *, seed: int = 0) -> VettingResult:
    return fake_row(ctx.event, "pixel_blur", tier=2)


def fake_products(item: JobItem, every: list[EventRecord]) -> StarProducts:
    time = np.arange(BASE, 1352.0, 10.0 / 1440.0)
    n = time.size
    lc = LightCurveRecord(
        tic_id=item.tic_id,
        sector=item.sector,
        author="SPOC",
        cadence_s=600.0,
        flux_column="pdcsap_flux",
        dilution_state="crowding_corrected",
        time=time,
        flux=np.ones(n),
        flux_err=np.full(n, 1e-4),
        quality=np.zeros(n, dtype=np.int32),
        usable=np.ones(n, dtype=bool),
    )
    det = DetrendRecord(
        tic_id=item.tic_id,
        sector=item.sector,
        method="biweight",
        trend=np.ones(n),
        flux_flat=np.ones(n),
        usable=np.ones(n, dtype=bool),
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=100.0,
    )
    target = TargetRecord(tic_id=item.tic_id, ra_deg=RA0, dec_deg=DEC0, tmag=10.0, teff_k=5600.0)
    return StarProducts(lc, [det], list(every), target, 1, True, {})


@dataclass
class Recorder:
    rebuilt: list[tuple[int, str | None]]
    level2: list[list[str]]
    tpf_calls: list[int]
    centroid_calls: list[dict[str, Any]]


@pytest.fixture
def stubs(monkeypatch: pytest.MonkeyPatch, env: Env) -> Recorder:
    recorder = Recorder([], [], [], [])

    def rebuild(item: JobItem, ctx: Any, *, level1: bool = False) -> StarProducts:
        recorder.rebuilt.append((item.tic_id, item.payload.get("file")))
        return fake_products(item, env.events[item.tic_id])

    def level2(
        events: list[EventRecord],
        lc: Any,
        detrends: Any,
        target: Any,
        cfg: Any,
        *,
        seed: int,
        **_: Any,
    ) -> list[EventRecord]:
        recorder.level2.append([event.event_id for event in events])
        evidence = {"lnbf_transit_flat": 12.0, "lnbf_transit_v": 4.0, "n_points": 300.0}
        return [event.model_copy(update={"level2_evidence": evidence}) for event in events]

    def periodic(
        events: list[EventRecord],
        lc: Any,
        detrends: Any,
        target: Any,
        cfg: Any,
        *,
        n_threads: int = 1,
    ) -> list[EventRecord]:
        found = {"would_detect": False, "reason": "single event"}
        return [event.model_copy(update={"periodic": found}) for event in events]

    def obtain(tic_id: int, sector: int, cfg: SoloConfig) -> tuple[Any, int]:
        recorder.tpf_calls.append(tic_id)
        return object(), 48_000_000

    def centroid(ctx: Any, tpf: Any, sources: Any, *, seed: int = 0) -> VettingResult:
        recorder.centroid_calls.append(
            {
                "event_id": ctx.event.event_id,
                "sources": sources,
                "seed": seed,
                "stars": len(ctx.star_events),
            }
        )
        return VettingResult(
            event_id=ctx.event.event_id,
            tic_id=ctx.event.tic_id,
            sector=ctx.event.sector,
            tier=2,
            test="centroid",
            status="pass",
            note="on target",
        )

    monkeypatch.setattr(vet, "_rebuild_star", rebuild)
    monkeypatch.setattr(vet, "_obtain_tpf", obtain)
    monkeypatch.setattr(vet, "centroid_test", centroid)
    monkeypatch.setattr("solo.stages.s3_search.evidence.attach_level2", level2)
    monkeypatch.setattr("solo.stages.s3_search.periodic.attach_periodic", periodic)
    monkeypatch.setattr(
        "solo.stages.s3_search.evidence.limb_darkening", lambda *a, **k: (0.4, 0.25, "approx")
    )
    return recorder


def test_stage0_merges_coincidence_decides_and_writes_every_table(env: Env) -> None:
    counts = env.run(max_tier=0)
    assert counts["n_events"] == 4
    assert counts["n_rejected"] == 1
    assert counts["n_survivors"] == 3
    assert not counts["paused"]
    table = env.table()
    assert len(table) == 4 * 13
    assert table[("101-S002-01", "sector_coincidence")].status == "uncertain"
    for tic in (101, 103, 104):
        assert table[(f"{tic}-S002-01", "variability")].status == "pass"
    stopped = table[("102-S002-01", "variability")]
    assert stopped.status == "not_run" and "cascade stopped at shape" in stopped.note
    assert table[("102-S002-01", "shape")].status == "fail"
    assert env.verdicts() == {
        "101-S002-01": "survivor",
        "102-S002-01": "rejected",
        "103-S002-01": "survivor",
        "104-S002-01": "survivor",
    }
    verdicts = {v.event_id: v for v in read_verdicts(env.run_dir.verdicts_path)}
    assert verdicts["102-S002-01"].stopped_at == "shape"
    assert {e.event_id for e in read_events(env.run_dir.enriched_events_path)} == set(
        env.verdicts()
    )
    flags = read_flags(env.run_dir.flags_path)
    assert len(flags) == 4
    assert env.gaia.calls == []
    state = json.loads((env.run_dir.root / vet.VET_STATE_NAME).read_text(encoding="utf-8"))
    assert state["reached_tier"] == 0 and state["max_tier"] == 0
    assert state["completed_stages"] == [vet.STAGE_VAR]
    known_dir = env.run_dir.root / vet.KNOWN_DIR_NAME
    assert (known_dir / "toi.parquet").is_file()
    assert (known_dir / vet.KNOWN_PROVENANCE_NAME).is_file()


def test_flags_use_the_known_tables_of_the_run(env: Env) -> None:
    env.run(max_tier=0)
    flags = {f.event_id: f for f in read_flags(env.run_dir.flags_path)}
    assert flags["103-S002-01"].toi_at_time is True
    assert flags["101-S002-01"].spoc_tce is False
    assert flags["103-S002-01"].spoc_tce is False


def test_tier1_runs_for_survivors_only_and_marks_known(env: Env) -> None:
    counts = env.run(max_tier=1)
    table = env.table()
    for tic in (101, 103, 104):
        for test in ("known_object", "neighbours", "asteroid"):
            assert table[(f"{tic}-S002-01", test)].status != "not_run", (tic, test)
    assert table[("103-S002-01", "known_object")].status == "known"
    assert table[("101-S002-01", "neighbours")].status == "pass"
    stopped = table[("102-S002-01", "known_object")]
    assert stopped.status == "not_run" and "cascade stopped at shape" in stopped.note
    assert env.verdicts()["103-S002-01"] == "known"
    assert counts["n_known"] == 1 and counts["n_survivors"] == 2 and counts["n_rejected"] == 1
    assert len(env.gaia.calls) == 3
    assert env.skybot.calls > 0 and env.simbad.calls == 3
    assert counts["stages"][vet.STAGE_T1]["done"] == 3
    assert vet.STAGE_L2 not in counts["stages"]


def test_vet_all_runs_later_tiers_on_rejected_events(env: Env) -> None:
    counts = env.run(max_tier=1, vet_all=True)
    table = env.table()
    assert table[("102-S002-01", "neighbours")].status == "pass"
    assert len(env.gaia.calls) == 4
    assert env.verdicts()["102-S002-01"] == "rejected"
    assert counts["n_rejected"] == 1


def test_tier1_cap_marks_dropped_events_not_run(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    env.cfg.vetting.caps.max_tier1_events = 2
    with caplog.at_level(logging.INFO):
        counts = env.run(max_tier=1)
    table = env.table()
    dropped = table[("104-S002-01", "known_object")]
    assert dropped.status == "not_run" and dropped.note == vet.CAP_NOTE
    assert table[("101-S002-01", "known_object")].status != "not_run"
    assert counts["caps"][vet.STAGE_T1] == {"cap": 2, "eligible": 3, "dropped": 1}
    assert counts["caps"][vet.STAGE_VAR] == {"cap": 2, "eligible": 3, "dropped": 1}
    assert len(env.gaia.calls) == 2
    capped = table[("104-S002-01", "variability")]
    assert capped.status == "not_run" and capped.note == vet.CAP_NOTE
    assert counts["not_run"] == {
        "variability": 1,
        "bkg_excursion": 1,
        "sap_concordance": 1,
        "dump_jitter": 1,
        "periodic_wave": 1,
        "known_object": 1,
        "neighbours": 1,
        "asteroid": 1,
    }
    assert "vet.cap_hit" in caplog.text and "dropped=1" in caplog.text
    assert "vet.not_run" in caplog.text and "vet.done" in caplog.text


def test_tier1_service_outage_pauses_and_resume_completes(env: Env) -> None:
    env.gaia.error = requests.ConnectionError("gaia is down")
    counts = env.run(max_tier=1)
    assert counts["paused"] is True and counts["pause_kind"] == vet.PAUSE_SERVICE
    assert "gaia" in counts["pause_reason"]
    assert not any(test == "neighbours" for _, test in env.table())
    notes = read_notifications(env.cfg)
    assert any(n.kind == "job_paused" and n.level == "action_needed" for n in notes)
    assert any("--resume" in n.message for n in notes)
    env.gaia.error = None
    done = env.run(max_tier=1, resume=True)
    assert done["paused"] is False
    assert env.table()[("101-S002-01", "neighbours")].status == "pass"
    assert env.verdicts()["103-S002-01"] == "known"


def test_tier1_resume_does_not_rerun_finished_items(env: Env) -> None:
    env.run(max_tier=1)
    calls = len(env.gaia.calls)
    again = env.run(max_tier=1, resume=True)
    assert len(env.gaia.calls) == calls
    assert again["n_known"] == 1 and again["n_survivors"] == 2


def test_fresh_run_without_resume_restarts_the_vetting_jobs(env: Env) -> None:
    env.run(max_tier=1)
    calls = len(env.gaia.calls)
    env.run(max_tier=1)
    assert len(env.gaia.calls) == 2 * calls


def test_drive_missing_pauses_the_stage_without_failing_items(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = {"gone": True, "calls": 0}

    def check(cfg: SoloConfig, action: str, resume_hint: str = "", *, quiet: bool = True) -> None:
        if "tier-1" in action and state["gone"]:
            state["calls"] += 1
            raise DriveNotConnected("Connect the drive 'Elements' (D:)", label="Elements")

    monkeypatch.setattr(vet, "_drive_check", check)
    counts = env.run(max_tier=1)
    assert counts["paused"] is True and counts["pause_kind"] == vet.PAUSE_DRIVE
    assert state["calls"] == 1
    assert counts["stages"][vet.STAGE_T1]["pending"] == 3
    assert counts["stages"][vet.STAGE_T1]["failed"] == 0
    with JobRunner(env.run_dir.jobs_path) as runner:
        assert runner.failures(vet.STAGE_T1) == []
        assert runner.status(vet.STAGE_T1).pending == 3
    assert env.gaia.calls == []
    notes = read_notifications(env.cfg)
    assert any(
        n.kind == "job_paused" and "--run-id vetrun" in n.message and n.message.endswith("--resume")
        for n in notes
    )
    state["gone"] = False
    done = env.run(max_tier=1, resume=True)
    assert done["paused"] is False
    assert len(env.gaia.calls) == 3
    assert env.table()[("101-S002-01", "known_object")].status == "pass"


def test_drive_missing_at_the_start_raises_with_the_notification_text(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from solo.data import guard as guard_module

    def missing(cfg: SoloConfig) -> guard_module.DriveStatus:
        return guard_module.DriveStatus(
            False, cfg.data.root, "Elements", None, None, "the data drive D: is not connected"
        )

    monkeypatch.setattr(guard_module, "drive_status", missing)
    with pytest.raises(DriveNotConnected) as caught:
        env.run(max_tier=1)
    message = str(caught.value)
    assert "Elements" in message and "uv run solo vet --run-id vetrun" in message
    assert "--data-dir" in message and message.endswith("--resume")
    notes = read_notifications(env.cfg)
    assert [n.kind for n in notes] == ["drive_required"]
    assert not env.run_dir.vetting_path.exists()


def test_level2_stage_attaches_evidence_and_reruns_shape(env: Env, stubs: Recorder) -> None:
    counts = env.run(max_tier=2)
    assert stubs.level2 and all(len(ids) == 1 for ids in stubs.level2)
    assert sorted(i for ids in stubs.level2 for i in ids) == ["101-S002-01", "104-S002-01"]
    enriched = {e.event_id: e for e in read_events(env.run_dir.enriched_events_path)}
    assert enriched["101-S002-01"].level2_evidence["lnbf_transit_flat"] == 12.0
    assert enriched["101-S002-01"].periodic["would_detect"] is False
    assert enriched["102-S002-01"].level2_evidence == {}
    shape = env.table()[("101-S002-01", "shape")]
    assert shape.metrics.get("lnbf_transit_v") == 4.0
    assert counts["stages"][vet.STAGE_L2]["done"] == 2


def test_a_second_start_refuses_to_delete_finished_progress_unless_restart_is_given(
    env: Env, stubs: Recorder
) -> None:
    env.run(max_tier=1)
    with pytest.raises(vet.VetProgressExists) as raised:
        env.run(max_tier=1, restart=False)
    assert "--resume" in str(raised.value) and "--restart" in str(raised.value)
    again = env.run(max_tier=1, restart=True)
    assert again["max_tier"] == 1
    resumed = env.run(max_tier=1, restart=False, resume=True)
    assert resumed["max_tier"] == 1


def test_resume_still_works_when_the_command_flags_differ_from_the_first_start(
    env: Env, stubs: Recorder
) -> None:
    env.run(max_tier=1, command_hint="uv run solo vet --run-id vetrun --max-tier 1 --resume")
    again = env.run(
        max_tier=1,
        resume=True,
        command_hint="uv run solo vet --run-id vetrun --max-tier 1 --workers 3 --resume",
    )
    assert again["max_tier"] == 1


def test_the_first_start_needs_no_restart_flag(env: Env, stubs: Recorder) -> None:
    counts = env.run(max_tier=1, restart=False)
    assert counts["max_tier"] == 1


def test_resume_hint_includes_the_data_directory_and_flags() -> None:
    hint = vet.vet_resume_hint("s2_full", "--max-tier 2", "D:/SOLO_data")
    assert (
        hint == 'uv run solo vet --run-id s2_full --max-tier 2 --data-dir "D:/SOLO_data" --resume'
    )
    assert vet.vet_resume_hint("r") == "uv run solo vet --run-id r --resume"


def fail_variability(
    monkeypatch: pytest.MonkeyPatch, env: Env, failing: set[str], seen: list[tuple[str, int]]
) -> None:
    def verdict(ctx: Any) -> VettingResult:
        seen.append((ctx.event.event_id, len(env.gaia.calls)))
        return VettingResult(
            event_id=ctx.event.event_id,
            tic_id=ctx.event.tic_id,
            sector=ctx.event.sector,
            tier=0,
            test="variability",
            status="fail" if ctx.event.event_id in failing else "pass",
            note="the star's own brightness varies as much as the dip",
        )

    monkeypatch.setattr(vet, "variability", verdict)


def test_variability_runs_first_and_a_failure_never_reaches_the_catalogue_lookups(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, int]] = []
    fail_variability(monkeypatch, env, {"101-S002-01"}, seen)
    counts = env.run(max_tier=1)
    assert [event_id for event_id, _ in seen] == ["101-S002-01", "103-S002-01", "104-S002-01"]
    assert all(gaia_calls == 0 for _, gaia_calls in seen)
    assert counts["completed_stages"] == [vet.STAGE_VAR, vet.STAGE_T1]
    assert list(counts["stages"]) == [vet.STAGE_VAR, vet.STAGE_T1]
    assert counts["stages"][vet.STAGE_VAR]["tier"] == 0
    assert counts["stages"][vet.STAGE_VAR]["events"] == 3
    assert counts["stages"][vet.STAGE_T1]["events"] == 2
    assert counts["stages"][vet.STAGE_T1]["items"] == 2
    assert len(env.gaia.calls) == 2 and env.simbad.calls == 2
    table = env.table()
    assert table[("101-S002-01", "variability")].status == "fail"
    skipped = table[("101-S002-01", "known_object")]
    assert skipped.status == "not_run" and "cascade stopped at variability" in skipped.note
    verdicts = {v.event_id: v for v in read_verdicts(env.run_dir.verdicts_path)}
    assert verdicts["101-S002-01"].verdict == "rejected"
    assert verdicts["101-S002-01"].stopped_at == "variability"
    assert counts["n_rejected"] == 2
    with JobRunner(env.run_dir.jobs_path) as runner:
        assert runner.status(vet.STAGE_T1).total == 2


def test_variability_failures_are_kept_out_of_the_expensive_fits(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    fail_variability(monkeypatch, env, {"101-S002-01"}, [])
    env.run(max_tier=2)
    attached = sorted(i for ids in stubs.level2 for i in ids)
    assert attached == ["104-S002-01"]
    assert 101 not in stubs.tpf_calls


def test_vet_all_checks_variability_but_still_runs_every_later_stage(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    fail_variability(monkeypatch, env, {"101-S002-01"}, [])
    env.run(max_tier=2, vet_all=True)
    assert env.table()[("101-S002-01", "variability")].status == "fail"
    assert env.table()[("101-S002-01", "neighbours")].status == "pass"
    assert env.simbad.calls == 4
    assert "101-S002-01" in {i for ids in stubs.level2 for i in ids}
    assert env.verdicts()["101-S002-01"] == "rejected"


def test_a_crashing_variability_check_is_recorded_as_not_run_and_the_event_carries_on(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(ctx: Any) -> VettingResult:
        raise RuntimeError("bad light curve")

    monkeypatch.setattr(vet, "variability", boom)
    counts = env.run(max_tier=2)
    table = env.table()
    for tic in (101, 103, 104):
        row = table[(f"{tic}-S002-01", "variability")]
        assert row.status == "not_run" and "bad light curve" in row.note
    assert counts["n_failed_items"] == 0 and counts["paused"] is False
    assert counts["not_run"]["variability"] == 3
    assert sorted(i for ids in stubs.level2 for i in ids) == ["101-S002-01", "104-S002-01"]
    assert env.simbad.calls == 3
    assert env.verdicts()["101-S002-01"] == "survivor"


def test_a_variability_failure_beyond_the_level2_cap_is_still_recorded(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.cfg.vetting.caps.max_level2_events = 0
    fail_variability(monkeypatch, env, {"104-S002-01"}, [])
    counts = env.run(max_tier=2)
    table = env.table()
    assert table[("104-S002-01", "variability")].status == "fail"
    verdicts = {v.event_id: v for v in read_verdicts(env.run_dir.verdicts_path)}
    assert verdicts["104-S002-01"].verdict == "rejected"
    assert verdicts["104-S002-01"].stopped_at == "variability"
    assert stubs.level2 == []
    assert counts["caps"][vet.STAGE_L2] == {"cap": 0, "eligible": 1, "dropped": 1}
    assert env.simbad.calls == 2


def test_a_normal_run_does_not_report_variability_as_not_run_before_it_has_run(
    env: Env, stubs: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        counts = env.run(max_tier=1)
    assert counts["not_run"] == {}
    assert "vet.not_run" not in caplog.text


def test_a_missing_variability_row_is_a_not_run_row_never_a_pass(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def rebuild(item: JobItem, ctx: Any, *, level1: bool = False) -> StarProducts:
        if item.tic_id == 103:
            raise RuntimeError("file unreadable")
        return fake_products(item, env.events[item.tic_id])

    monkeypatch.setattr(vet, "_rebuild_star", rebuild)
    counts = env.run(max_tier=1)
    row = env.table()[("103-S002-01", "variability")]
    assert row.status == "not_run" and row.note.startswith("vetting worker failed")
    assert "file unreadable" in row.note
    assert counts["n_failed_items"] == 1
    assert counts["stages"][vet.STAGE_VAR]["failed"] == 1


def test_resume_retries_failed_stars_and_leaves_finished_ones_alone(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = {"on": True}
    good = vet._rebuild_star

    def rebuild(item: JobItem, ctx: Any, *, level1: bool = False) -> StarProducts:
        if broken["on"] and item.tic_id == 103:
            raise RuntimeError("file unreadable")
        return good(item, ctx, level1=level1)

    monkeypatch.setattr(vet, "_rebuild_star", rebuild)
    first = env.run(max_tier=0)
    assert first["n_failed_items"] == 1
    assert env.table()[("103-S002-01", "variability")].status == "not_run"
    built = len(stubs.rebuilt)
    broken["on"] = False
    again = env.run(max_tier=0, resume=True)
    assert [tic for tic, _ in stubs.rebuilt[built:]] == [103]
    assert again["n_failed_items"] == 0
    assert again["stages"][vet.STAGE_VAR]["retried"] == 1
    assert env.table()[("103-S002-01", "variability")].status == "pass"


def test_a_star_that_keeps_failing_is_retried_once_per_resume(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = vet._rebuild_star
    attempts: list[int] = []

    def rebuild(item: JobItem, ctx: Any, *, level1: bool = False) -> StarProducts:
        if item.tic_id == 103:
            attempts.append(item.tic_id)
            raise RuntimeError("file unreadable")
        return good(item, ctx, level1=level1)

    monkeypatch.setattr(vet, "_rebuild_star", rebuild)
    env.run(max_tier=0)
    after_start = len(attempts)
    assert after_start == 2
    second = env.run(max_tier=0, resume=True)
    assert len(attempts) == 2 * after_start
    assert second["n_failed_items"] == 1
    third = env.run(max_tier=0, resume=True)
    assert len(attempts) == 3 * after_start
    assert third["n_failed_items"] == 1


def test_resume_reruns_stars_flagged_inconclusive_and_nothing_else(
    env: Env, stubs: Recorder
) -> None:
    answer = env.gaia.cone
    state = {"fail_next": True}

    def flaky(ra_deg: float, dec_deg: float, radius_arcsec: float) -> pd.DataFrame:
        if state["fail_next"]:
            state["fail_next"] = False
            raise requests.ConnectionError("gaia hiccup")
        return answer(ra_deg, dec_deg, radius_arcsec)

    env.gaia.cone = flaky  # type: ignore[method-assign]
    first = env.run(max_tier=1)
    assert first["paused"] is False
    assert env.table()[("101-S002-01", "neighbours")].status == "not_run"
    assert len(env.gaia.calls) == 2
    again = env.run(max_tier=1, resume=True)
    assert len(env.gaia.calls) == 3
    assert again["stages"][vet.STAGE_T1]["retried"] == 1
    assert again["stages"][vet.STAGE_VAR]["retried"] == 0
    assert env.table()[("101-S002-01", "neighbours")].status == "pass"
    last = env.run(max_tier=1, resume=True)
    assert len(env.gaia.calls) == 3
    assert last["stages"][vet.STAGE_T1]["retried"] == 0


def test_retry_unfinished_resets_only_failed_and_inconclusive_items_of_the_wanted_stars(
    tmp_path: Path,
) -> None:
    db = tmp_path / "jobs.sqlite3"
    with JobRunner(db, workers=1) as runner:
        runner.submit(
            "vet_t1",
            [JobItem(tic, 2) for tic in range(1, 8)],
            "tests.unit.jobs_workers:nothing",
            job_id="vet_t1",
        )
    good = json.dumps({"results": [{"event_id": "x"}], "inconclusive": []})
    flagged = json.dumps({"results": [], "inconclusive": ["gaia"]})
    states = {
        1: ("failed", 2, "boom", "{}"),
        2: ("done", 1, "", good),
        3: ("done", 1, "", flagged),
        4: ("done", 1, "", flagged),
        5: ("failed", 2, "boom", "{}"),
        6: ("pending", 1, "", "{}"),
        7: ("done", 1, "", "not json"),
    }
    conn = sqlite3.connect(db)
    for tic, (state, attempts, error, result) in states.items():
        conn.execute(
            "UPDATE items SET state = ?, attempts = ?, error = ?, result_json = ?"
            " WHERE job_id = 'vet_t1' AND tic_id = ?",
            (state, attempts, error, result, tic),
        )
    conn.commit()
    conn.close()
    wanted = [(1, 2), (2, 2), (3, 2), (6, 2), (7, 2)]
    assert vet._retry_unfinished(db, "vet_t1", wanted) == 2
    conn = sqlite3.connect(db)
    rows = {
        int(r[0]): tuple(r[1:])
        for r in conn.execute(
            "SELECT tic_id, state, attempts, error, result_json FROM items WHERE job_id = 'vet_t1'"
        )
    }
    conn.close()
    assert rows[1] == ("pending", 0, "", "{}")
    assert rows[3] == ("pending", 0, "", "{}")
    assert rows[2] == ("done", 1, "", good)
    assert rows[4] == ("done", 1, "", flagged)
    assert rows[5] == ("failed", 2, "boom", "{}")
    assert rows[6] == ("pending", 1, "", "{}")
    assert rows[7] == ("done", 1, "", "not json")
    assert vet._retry_unfinished(db, "vet_t1", []) == 0


def test_the_stage_tables_agree_and_the_variability_stage_uses_the_processor_workers() -> None:
    assert vet.STAGE_ORDER[0] == vet.STAGE_VAR
    assert vet.STAGE_TIER[vet.STAGE_VAR] == 0
    assert vet.STAGE_CAP_FIELD[vet.STAGE_VAR] == vet.STAGE_CAP_FIELD[vet.STAGE_T1]
    assert {vet.STAGE_VAR, vet.STAGE_L2} == vet.CPU_STAGES
    for table in (
        vet.STAGE_TIER,
        vet.STAGE_TITLES,
        vet.WORKER_PATHS,
        vet.ITEM_TIMEOUT_S,
        vet.STAGE_CAP_FIELD,
    ):
        assert set(table) == set(vet.STAGE_ORDER)
    assert "processor" in vet.STAGE_TITLES[vet.STAGE_VAR]


def test_level2_cap_limits_the_events_by_snr(env: Env, stubs: Recorder) -> None:
    env.cfg.vetting.caps.max_level2_events = 1
    counts = env.run(max_tier=2)
    assert [ids for ids in stubs.level2] == [["101-S002-01"]]
    assert counts["caps"][vet.STAGE_L2] == {"cap": 1, "eligible": 2, "dropped": 1}


def test_a_star_on_the_exclusion_list_is_rejected_by_name(env: Env, stubs: Recorder) -> None:
    (env.cfg.data.root / "excluded_stars.csv").write_text(
        "tic_id,reason\n101,eclipsing binary seen by hand\n", encoding="utf-8"
    )
    counts = env.run(max_tier=2)
    table = env.table()
    row = table[("101-S002-01", "stellar_companion")]
    assert row.status == "fail" and row.note == "excluded by hand: eclipsing binary seen by hand"
    verdicts = {v.event_id: v for v in read_verdicts(env.run_dir.verdicts_path)}
    assert verdicts["101-S002-01"].verdict == "rejected"
    assert verdicts["101-S002-01"].stopped_at == "stellar_companion"
    assert verdicts["104-S002-01"].verdict == "survivor"
    assert 101 not in stubs.tpf_calls
    assert [i for ids in stubs.level2 for i in ids] == ["104-S002-01"]
    assert counts["n_rejected"] == 2
    assert notes_of(env, "vet_lead") == [] or all(
        "101-S002-01" not in note.payload.get("event_ids", []) for note in notes_of(env, "vet_lead")
    )


def test_a_lead_that_is_added_to_the_exclusion_list_is_reported_lost_on_resume(
    env: Env, stubs: Recorder
) -> None:
    env.run(max_tier=2)
    assert any("101-S002-01" in n.payload.get("event_ids", []) for n in notes_of(env, "vet_lead"))
    (env.cfg.data.root / "excluded_stars.csv").write_text(
        "101,found to be a binary\n", encoding="utf-8"
    )
    env.run(max_tier=2, resume=True)
    lost = notes_of(env, "vet_lead_lost")
    assert len(lost) == 1 and "TIC 101" in lost[0].message
    assert "exclusion list" in lost[0].message
    assert env.verdicts()["101-S002-01"] == "rejected"


def test_every_otherwise_clean_event_gets_the_pixel_check_even_beyond_the_cap(
    env: Env, stubs: Recorder
) -> None:
    env.cfg.vetting.caps.max_tier2_events = 1
    counts = env.run(max_tier=2)
    assert sorted(stubs.tpf_calls) == [101, 104]
    assert counts["caps"][vet.STAGE_T2] == {"cap": 2, "eligible": 2, "dropped": 0}


def test_events_that_cannot_become_leads_only_fill_the_remaining_pixel_slots(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.cfg.vetting.caps.max_tier2_events = 1
    monkeypatch.setattr(
        vet._Run, "_clean_before_pixels", lambda self, event_id: event_id == "104-S002-01"
    )
    counts = env.run(max_tier=2)
    assert sorted(stubs.tpf_calls) == [104]
    assert counts["caps"][vet.STAGE_T2] == {"cap": 1, "eligible": 2, "dropped": 1}


def test_the_pixel_candidate_test_follows_the_calibrated_lead_rule(env: Env) -> None:
    run = manual_run(env)
    event = env.events[101][0]
    strict = (
        "variability",
        "bkg_excursion",
        "sap_concordance",
        "dump_jitter",
        "codip",
        "flux_recovery",
        "asteroid",
        "known_object",
    )
    tolerated = ("systematics_window", "flare_artifact", "centroid", "secondary", "periodic_wave")

    def fill(
        status: str = "pass", skip: str | None = None, overrides: dict[str, str] | None = None
    ) -> None:
        statuses = {test: status for test in strict if test != skip}
        statuses.update(overrides or {})
        run.results[event.event_id] = {
            test: VettingResult(
                event_id=event.event_id,
                tic_id=101,
                sector=SECTOR,
                tier=0,
                test=test,
                status=value,  # type: ignore[arg-type]
                note="",
            )
            for test, value in statuses.items()
        }

    fill()
    assert run._clean_before_pixels(event.event_id) is True
    for test in tolerated:
        for value in ("uncertain", "not_run"):
            fill(overrides={test: value})
            assert run._clean_before_pixels(event.event_id) is True, (test, value)
        fill(overrides={test: "fail"})
        assert run._clean_before_pixels(event.event_id) is False, test
    for value in ("pass", "uncertain", "not_run"):
        fill(overrides={"shape": value, "depth_radius": value, "neighbours": value})
        assert run._clean_before_pixels(event.event_id) is True, value
    for test in strict:
        fill(skip=test)
        assert run._clean_before_pixels(event.event_id) is False, test
        for value in ("uncertain", "fail", "not_run"):
            fill(overrides={test: value})
            assert run._clean_before_pixels(event.event_id) is False, (test, value)
    fill()
    run.events[event.event_id] = event.model_copy(update={"snr_emp": 7.5})
    assert run._clean_before_pixels(event.event_id) is False
    assert run._clean_before_pixels("no-such-event") is False


@pytest.mark.parametrize(
    ("shape", "depth_ppm", "radius_rsun", "expected"),
    [
        ({"trap_ingress_frac": 0.30, "dbic_u_v": 10.0}, 2000.0, 1.0, True),
        ({"trap_ingress_frac": 0.31, "dbic_u_v": 0.5}, 2000.0, 1.0, False),
        ({"trap_ingress_frac": 0.2, "dbic_u_v": 10.5}, 2000.0, 1.0, False),
        ({"dbic_u_v": 0.5}, 2000.0, 1.0, False),
        ({"trap_ingress_frac": 0.2}, 2000.0, 1.0, False),
        ({"trap_ingress_frac": 0.2, "dbic_u_v": 0.5}, 50000.0, 1.0, False),
        ({"trap_ingress_frac": 0.2, "dbic_u_v": 0.5}, 50000.0, 0.5, True),
        ({"trap_ingress_frac": 0.2, "dbic_u_v": 0.5}, 2000.0, None, False),
    ],
)
def test_the_pixel_candidate_test_needs_a_flat_bottom_and_a_planet_sized_radius(
    env: Env,
    shape: dict[str, float],
    depth_ppm: float,
    radius_rsun: float | None,
    expected: bool,
) -> None:
    run = manual_run(env)
    event = env.events[101][0]
    run.results[event.event_id] = {
        test: VettingResult(
            event_id=event.event_id,
            tic_id=101,
            sector=SECTOR,
            tier=0,
            test=test,
            status="pass",
            note="",
        )
        for test in (
            "variability",
            "bkg_excursion",
            "sap_concordance",
            "dump_jitter",
            "codip",
            "flux_recovery",
            "asteroid",
            "known_object",
        )
    }
    run.events[event.event_id] = event.model_copy(
        update={"level1_shape": shape, "depth_ppm": depth_ppm}
    )
    run.stars[101] = {**run.stars[101], "radius_rsun": radius_rsun}
    assert run._clean_before_pixels(event.event_id) is expected


def test_rejected_events_never_count_as_pixel_candidates_even_with_vet_all(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.cfg.vetting.caps.max_tier2_events = 1
    run = manual_run(env)
    run.vet_all = True
    monkeypatch.setattr(vet._Run, "_clean_before_pixels", lambda self, event_id: True)
    kept, dropped = run._candidates(vet.STAGE_T2)
    assert run._verdicts()["102-S002-01"].verdict == "rejected"
    assert sorted(e.event_id for e in kept) == ["101-S002-01", "103-S002-01", "104-S002-01"]
    assert [e.event_id for e in dropped] == ["102-S002-01"]
    assert run.caps_info[vet.STAGE_T2] == {"cap": 3, "eligible": 4, "dropped": 1}


def test_the_default_cap_on_the_first_stages_covers_a_full_sector() -> None:
    from solo.config import SoloConfig as Config

    assert Config().vetting.caps.max_tier1_events == 5000


def test_known_objects_do_not_use_up_the_heavy_stage_slots(env: Env, stubs: Recorder) -> None:
    env.cfg.vetting.caps.max_level2_events = 2
    env.cfg.vetting.caps.max_tier2_events = 2
    counts = env.run(max_tier=2)
    assert sorted(i for ids in stubs.level2 for i in ids) == ["101-S002-01", "104-S002-01"]
    assert counts["caps"][vet.STAGE_L2] == {"cap": 2, "eligible": 2, "dropped": 0}
    assert counts["caps"][vet.STAGE_T2] == {"cap": 2, "eligible": 2, "dropped": 0}
    assert sorted(stubs.tpf_calls) == [101, 104]
    skipped = env.table()[("103-S002-01", "centroid")]
    assert skipped.status == "not_run" and skipped.note == vet.KNOWN_NOTE
    assert env.verdicts()["103-S002-01"] == "known"


def test_vet_all_still_sends_known_objects_through_the_heavy_stages(
    env: Env, stubs: Recorder
) -> None:
    env.run(max_tier=2, vet_all=True)
    assert 103 in stubs.tpf_calls
    assert "103-S002-01" in [i for ids in stubs.level2 for i in ids]


def test_rebuild_that_does_not_reproduce_the_event_fails_the_star(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def rebuild(item: JobItem, ctx: Any, *, level1: bool = False) -> StarProducts:
        other = make_event(item.tic_id, 1, 1349.5)
        return fake_products(item, [other])

    monkeypatch.setattr(vet, "_rebuild_star", rebuild)
    counts = env.run(max_tier=2)
    assert counts["n_failed_items"] >= 2
    assert counts["stages"][vet.STAGE_L2]["failed"] == 2


def test_tier2_uses_the_cached_gaia_cone_and_a_per_event_seed(env: Env, stubs: Recorder) -> None:
    counts = env.run(max_tier=2)
    table = env.table()
    for tic in (101, 104):
        assert table[(f"{tic}-S002-01", "centroid")].status == "pass"
    assert sorted(stubs.tpf_calls) == [101, 104]
    assert len(stubs.centroid_calls) == 2
    call = next(c for c in stubs.centroid_calls if c["event_id"] == "104-S002-01")
    assert call["seed"] == vet._event_seed(env.cfg.compute.seed, "104-S002-01")
    assert call["stars"] == 2
    assert isinstance(call["sources"], pd.DataFrame) and len(call["sources"]) == 1
    assert counts["stages"][vet.STAGE_T2]["bytes_downloaded"] == 2 * 48_000_000
    assert counts["stages"][vet.STAGE_T2]["tier"] == 2


def test_event_seed_is_stable_and_differs_between_events() -> None:
    assert vet._event_seed(7, "a-S001-01") == vet._event_seed(7, "a-S001-01")
    assert vet._event_seed(7, "a-S001-01") != vet._event_seed(7, "a-S001-02")
    assert vet._event_seed(7, "a-S001-01") != vet._event_seed(8, "a-S001-01")


def test_tpf_that_cannot_be_fetched_gives_not_run_not_an_exception(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def obtain(tic_id: int, sector: int, cfg: SoloConfig) -> tuple[Any, int]:
        raise LookupError(f"no 2-minute target pixel file for TIC {tic_id}")

    monkeypatch.setattr(vet, "_obtain_tpf", obtain)
    counts = env.run(max_tier=2)
    row = env.table()[("101-S002-01", "centroid")]
    assert row.status == "not_run" and "TPF unavailable" in row.note and "no 2-minute" in row.note
    assert counts["n_failed_items"] == 0
    assert counts["paused"] is False
    assert counts["not_run"]["centroid"] == 3


def test_tpf_network_outage_pauses_instead_of_marking_every_event(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def obtain(tic_id: int, sector: int, cfg: SoloConfig) -> tuple[Any, int]:
        raise requests.ConnectionError("archive unreachable")

    monkeypatch.setattr(vet, "_obtain_tpf", obtain)
    monkeypatch.setattr(vet, "OUTAGE_MIN_STARS", 2)
    counts = env.run(max_tier=2)
    assert counts["paused"] is True and counts["pause_kind"] == vet.PAUSE_SERVICE
    assert "archive" in counts["pause_reason"]
    assert ("101-S002-01", "centroid") not in env.table()


def test_tpf_download_blocked_by_the_ceiling_pauses_the_stage(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def obtain(tic_id: int, sector: int, cfg: SoloConfig) -> tuple[Any, int]:
        raise DownloadBlocked("ceiling", "Automatic downloads would exceed the limit of 2.0 GB")

    monkeypatch.setattr(vet, "_obtain_tpf", obtain)
    counts = env.run(max_tier=2)
    assert counts["paused"] is True and counts["pause_kind"] == vet.PAUSE_BLOCKED
    assert "Automatic downloads would exceed the limit" in counts["pause_reason"]
    stage = counts["stages"][vet.STAGE_T2]
    assert stage["pending"] == 2 and stage["done"] == 0 and stage["requeued"] == 2
    with JobRunner(env.run_dir.jobs_path) as runner:
        assert runner.status(vet.STAGE_T2).pending == 2
    notes = read_notifications(env.cfg)
    assert any(n.kind == "job_paused" and "exceed the limit" in n.message for n in notes)
    assert not any(test == "centroid" for _, test in env.table())


def test_tier2_drive_loss_pauses_and_resume_finishes(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = vet._obtain_tpf
    state = {"gone": True}

    def obtain(tic_id: int, sector: int, cfg: SoloConfig) -> tuple[Any, int]:
        if state["gone"]:
            raise DriveNotConnected("Connect the drive 'Elements' (D:)", label="Elements")
        return good(tic_id, sector, cfg)

    monkeypatch.setattr(vet, "_obtain_tpf", obtain)
    counts = env.run(max_tier=2)
    assert counts["paused"] is True and counts["pause_kind"] == vet.PAUSE_DRIVE
    assert counts["stages"][vet.STAGE_T2]["failed"] == 0
    state["gone"] = False
    done = env.run(max_tier=2, resume=True)
    assert done["paused"] is False
    assert env.table()[("104-S002-01", "centroid")].status == "pass"


def test_tier3_uses_other_sectors_and_reports_no_other_sector_as_not_run(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    from solo.stages.s4_vetting.tier3 import OtherSector

    def other(item: JobItem, ctx: Any) -> vet._OtherSectors:
        if item.tic_id != 101:
            return vet._OtherSectors()
        products = fake_products(JobItem(101, 5), [make_event(101, 1, 1500.0)])
        found = vet._OtherSectors(listed=1, downloaded=2_000_000)
        found.others.append(OtherSector(sector=5, lc=products.lc, events=[]))
        return found

    monkeypatch.setattr(vet, "_other_sectors", other)
    counts = env.run(max_tier=3)
    table = env.table()
    assert table[("101-S002-01", "multi_sector")].status == "pass"
    assert table[("101-S002-01", "multi_sector")].metrics["n_other_sectors"] == 1
    assert table[("104-S002-01", "multi_sector")].status == "not_run"
    assert "no other sector" in table[("104-S002-01", "multi_sector")].note
    assert table[("103-S002-01", "multi_sector")].note == vet.KNOWN_NOTE
    assert counts["stages"][vet.STAGE_T3]["bytes_downloaded"] == 2_000_000
    assert counts["max_tier"] == 3


def test_tier3_failed_sectors_are_reported_in_the_note(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    from solo.stages.s4_vetting.tier3 import OtherSector

    def other(item: JobItem, ctx: Any) -> vet._OtherSectors:
        products = fake_products(JobItem(item.tic_id, 5), [])
        found = vet._OtherSectors(listed=2)
        found.others.append(OtherSector(sector=5, lc=products.lc, events=[]))
        found.failures.append("sector 6: OSError")
        return found

    monkeypatch.setattr(vet, "_other_sectors", other)
    env.run(max_tier=3)
    row = env.table()[("101-S002-01", "multi_sector")]
    assert row.status == "pass"
    assert "sector 6: OSError" in row.note and row.metrics["n_other_sectors_failed"] == 1


def test_tier3_all_other_sectors_failing_is_inconclusive(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def other(item: JobItem, ctx: Any) -> vet._OtherSectors:
        found = vet._OtherSectors(listed=2, service_down=True)
        found.failures.extend(["sector 5: ConnectionError", "sector 6: ConnectionError"])
        return found

    monkeypatch.setattr(vet, "_other_sectors", other)
    monkeypatch.setattr(vet, "OUTAGE_MIN_STARS", 2)
    counts = env.run(max_tier=3)
    assert counts["paused"] is True and counts["pause_kind"] == vet.PAUSE_SERVICE
    assert ("101-S002-01", "multi_sector") not in env.table()


def plan_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if "automatic downloads are limited" in line]


def test_download_plan_is_announced_above_100_mb(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vet, "TPF_BYTES", 72_000_000)
    quiet: list[str] = []
    env.run(max_tier=1, announce=quiet.append)
    assert plan_lines(quiet) == []
    assert any(line.startswith("Vetting stage 2 of 2:") for line in quiet)
    lines: list[str] = []
    env.run(max_tier=2, announce=lines.append)
    plans = plan_lines(lines)
    assert len(plans) == 1
    assert plans[0].startswith("vet_t2: 2 target pixel file(s), about 0.1 GB")
    assert "limited to 2.0 GB per command" in plans[0] and "exceeds" not in plans[0]
    env.cfg.data.max_auto_download_gb = 0.1
    again: list[str] = []
    env.run(max_tier=2, announce=again.append)
    exceeded = plan_lines(again)
    assert len(exceeded) == 1 and "exceeds" in exceeded[0]
    assert "max_auto_download_gb" in exceeded[0]


def test_every_stage_is_introduced_in_plain_english(env: Env, stubs: Recorder) -> None:
    lines: list[str] = []
    env.run(max_tier=2, announce=lines.append)
    intros = [line for line in lines if line.startswith("Vetting stage")]
    assert len(intros) == 4
    assert intros[0].startswith("Vetting stage 1 of 4: checking how steady each star is")
    assert "uses the processor" in intros[0] and "events across" in intros[0]
    assert intros[1].startswith("Vetting stage 2 of 4: checking neighbouring stars")
    assert intros[2].startswith("Vetting stage 3 of 4: fitting transit models")
    assert intros[3].startswith("Vetting stage 4 of 4: checking the pixel images")


def test_the_variability_stage_counts_even_when_only_tier_zero_is_requested(
    env: Env, stubs: Recorder
) -> None:
    lines: list[str] = []
    env.run(max_tier=0, announce=lines.append)
    intros = [line for line in lines if line.startswith("Vetting stage")]
    assert len(intros) == 1 and intros[0].startswith("Vetting stage 1 of 1: checking how steady")
    all_lines: list[str] = []
    env.run(max_tier=3, announce=all_lines.append)
    totals = [line.split(":")[0] for line in all_lines if line.startswith("Vetting stage")]
    assert totals == [f"Vetting stage {n} of 5" for n in range(1, 6)]


def test_payload_carries_the_manifest_path_and_every_star_event(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.run(max_tier=2)
    paths = dict(stubs.rebuilt)
    assert paths[104] is not None and paths[104].endswith(f"{104:016d}-0121-s_lc.fits")


def test_worker_payload_lists_all_events_of_the_star_but_vets_only_the_wanted(
    env: Env, stubs: Recorder
) -> None:
    run = vet._Run(
        env.run_dir,
        env.cfg,
        max_tier=1,
        vet_all=False,
        workers=1,
        network_workers=2,
        services=env.services,
        resume=False,
        in_process=True,
        progress_every_s=30.0,
        announce=None,
    )
    run._prepare()
    run._stage0()
    kept, _ = run._candidates(vet.STAGE_T1)
    items = {item.tic_id: item for item in run._items(kept)}
    assert sorted(items) == [101, 103, 104]
    assert items[104].payload["event_ids"] == ["104-S002-01"]
    assert [e["event_id"] for e in items[104].payload["events"]] == ["104-S002-01", "104-S002-02"]
    assert items[104].payload["star"]["tmag"] == 11.0
    json.dumps(items[104].payload, allow_nan=False)
    json.dumps(run.params)


def test_workers_resolve_by_dotted_path() -> None:
    from solo.jobs import resolve_worker

    for stage, path in vet.WORKER_PATHS.items():
        assert callable(resolve_worker(path)), stage


def test_known_sources_failure_drops_only_the_unavailable_table(
    vcfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from solo.data.tables import empty_table

    def fake(cfg: SoloConfig, sector: int, *, include: tuple[str, ...], **_: Any) -> KnownSources:
        (name,) = include
        if name == "tce":
            raise TableError("no published SPOC TCE file for this sector")
        return KnownSources(sector=sector, **{name: empty_table(name)})

    monkeypatch.setattr(vet, "known_sources", fake)
    known, missing = vet.load_known_sources(vcfg, SECTOR)
    assert missing == ["tce"]
    assert known.sector == SECTOR and len(known.toi) == 0


def test_stage0_without_services_loads_the_tables_and_records_the_missing_one(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from solo.data.tables import empty_table

    def fake(cfg: SoloConfig, sector: int, *, include: tuple[str, ...], **_: Any) -> KnownSources:
        (name,) = include
        if name == "eb":
            raise TableError("table is stale")
        return KnownSources(sector=sector, **{name: empty_table(name)})

    monkeypatch.setattr(vet, "known_sources", fake)
    counts = env.run(max_tier=0, services=None)
    assert counts["missing_tables"] == ["eb"]
    record = json.loads(
        (env.run_dir.root / vet.KNOWN_DIR_NAME / vet.KNOWN_PROVENANCE_NAME).read_text(
            encoding="utf-8"
        )
    )
    assert record["missing"] == ["eb"] and record["sector"] == SECTOR


def test_missing_sector_files_give_clear_errors(vcfg: SoloConfig) -> None:
    run_dir = RunDir.create(vcfg.data.root, "empty")
    with pytest.raises(FileNotFoundError, match=r"s3_events\.parquet"):
        vet.vet_run(run_dir, vcfg, max_tier=0, services=vet.VetServices(known=KnownSources()))
    write_events([make_event(1, 1, 1330.0)], run_dir.events_path, run_id="empty")
    with pytest.raises(FileNotFoundError, match=r"s4_tier0\.parquet"):
        vet.vet_run(run_dir, vcfg, max_tier=0, services=vet.VetServices(known=KnownSources()))


def test_invalid_tier_and_worker_counts_are_rejected(env: Env) -> None:
    with pytest.raises(ValueError, match="max_tier"):
        env.run(max_tier=4)
    with pytest.raises(ValueError, match="network_workers"):
        env.run(network_workers=0)


def test_events_missing_tier0_results_are_listed_as_not_run(env: Env) -> None:
    rows = [row for row in read_vetting(env.run_dir.tier0_path) if row.tic_id != 104]
    write_vetting(rows, env.run_dir.tier0_path)
    counts = env.run(max_tier=0)
    assert counts["n_missing_tier0"] == 1
    row = env.table()[("104-S002-01", "shape")]
    assert row.status == "not_run" and row.note == "tier-0 result missing"


def test_vetting_table_has_one_row_per_event_and_test(env: Env, stubs: Recorder) -> None:
    env.run(max_tier=3)
    rows = read_vetting(env.run_dir.vetting_path)
    keys = [(r.event_id, r.test) for r in rows]
    assert len(keys) == len(set(keys))
    stage_tests = {"variability", "bkg_excursion", "sap_concordance", "dump_jitter"}
    base = {(r.event_id, r.test) for r in rows if r.test not in stage_tests}
    assert len(base) == 4 * 15
    assert {event_id for event_id, test in keys if test in stage_tests} <= {
        event_id for event_id, _ in base
    }
    assert {test for _, test in keys} >= stage_tests
    statuses = {r.status for r in rows}
    assert statuses <= {"pass", "fail", "uncertain", "not_run", "known"}


def test_search_config_of_the_run_is_used_for_rebuilds(env: Env) -> None:
    stored = env.cfg.model_copy(deep=True)
    stored.search.snr_threshold = 8.5
    env.run_dir.config_path.write_text(stored.to_yaml(), encoding="utf-8")
    search = vet.run_search_config(env.run_dir, env.cfg)
    assert search.search.snr_threshold == 8.5
    assert search.data.root == env.cfg.data.root


def test_workers_share_the_whole_download_ceiling(env: Env) -> None:
    # Bug #8: the helpers used to get equal slices (1 + 1 of 2 GB), so one helper given
    # the big files stopped the stage early. Now each sees the whole limit and they
    # count against it together through a shared ledger folder.
    from solo.data.guard import LEDGER_ENV

    env.cfg.data.max_auto_download_gb = 2.0
    os.environ.pop(LEDGER_ENV, None)
    env.run(max_tier=0, network_workers=2)
    worker_cfg = vet._load_config(str(env.run_dir.root / vet.VET_CONFIG_NAME))
    assert worker_cfg.data.max_auto_download_gb == pytest.approx(2.0)
    assert worker_cfg.data.root == env.cfg.data.root
    assert LEDGER_ENV not in os.environ  # restored after the run


def test_service_error_classification() -> None:
    from solo.data.bulk import BulkDownloadError
    from solo.data.mast import MastDownloadError

    assert vet._is_service_error(requests.ConnectionError("down"))
    assert vet._is_service_error(OSError("reset"))
    assert vet._is_service_error(BulkDownloadError("file", "gave up"))
    assert vet._is_service_error(
        MastDownloadError(1, 2, "failed", last_error=requests.Timeout("slow"))
    )
    assert not vet._is_service_error(MastDownloadError(1, 2, "no product"))
    assert not vet._is_service_error(LookupError("no pixel file"))
    assert not vet._is_service_error(DownloadBlocked("ceiling", "limit"))


def test_drive_lost_inside_a_tier1_client_pauses_the_stage(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.gaia.error = DriveNotConnected("Connect the drive 'Elements' (D:)", label="Elements")
    calls = {"n": 0}

    def check(cfg: SoloConfig, action: str, resume_hint: str = "", *, quiet: bool = True) -> None:
        calls["n"] += 1
        if "tier-1" in action and calls["n"] % 2 == 0:
            raise DriveNotConnected("Connect the drive 'Elements' (D:)", label="Elements")

    monkeypatch.setattr(vet, "_drive_check", check)
    counts = env.run(max_tier=1)
    assert counts["paused"] is True and counts["pause_kind"] == vet.PAUSE_DRIVE
    assert counts["stages"][vet.STAGE_T1]["failed"] == 0
    assert not any(test == "neighbours" for _, test in env.table())


def test_search_settings_that_differ_from_the_run_are_reported(env: Env) -> None:
    stored = env.cfg.model_copy(deep=True)
    stored.detrend.biweight.window_d = 0.7
    env.run_dir.config_path.write_text(stored.to_yaml(), encoding="utf-8")
    env.run(max_tier=0)
    state = json.loads((env.run_dir.root / vet.VET_STATE_NAME).read_text(encoding="utf-8"))
    assert state["search_sections_differing"] == ["detrend"]


def notes_of(env: Env, kind: str) -> list[Any]:
    return [note for note in read_notifications(env.cfg) if note.kind == kind]


def failing_centroid(bad_tic: int) -> Any:
    def centroid(ctx: Any, tpf: Any, sources: Any, *, seed: int = 0) -> VettingResult:
        return VettingResult(
            event_id=ctx.event.event_id,
            tic_id=ctx.event.tic_id,
            sector=ctx.event.sector,
            tier=2,
            test="centroid",
            status="fail" if ctx.event.tic_id == bad_tic else "pass",
            note="off target" if ctx.event.tic_id == bad_tic else "on target",
        )

    return centroid


def manual_run(env: Env) -> vet._Run:
    run = vet._Run(
        env.run_dir,
        env.cfg,
        max_tier=1,
        vet_all=False,
        workers=1,
        network_workers=2,
        services=env.services,
        resume=False,
        in_process=True,
        progress_every_s=30.0,
        announce=None,
    )
    run._prepare()
    run._stage0()
    return run


def test_the_console_gets_a_first_screening_line_and_a_findings_line_after_each_stage(
    env: Env,
) -> None:
    lines: list[str] = []
    env.run(max_tier=0, announce=lines.append)
    first = next(i for i, line in enumerate(lines) if line.startswith("First screening done"))
    intro = next(i for i, line in enumerate(lines) if line.startswith("Vetting stage 1 of 1"))
    assert first < intro
    assert "4 events, 1 already rejected" in lines[first]
    assert "3 go forward to the next checks" in lines[first]
    summaries = [line for line in lines if line.startswith("So far:")]
    assert summaries
    assert "4 events checked, 1 rejected" in summaries[-1]
    assert "the dip has the wrong shape" in summaries[-1]
    assert "3 still standing" in summaries[-1]
    assert all(len(line) <= 320 for line in lines)


def test_findings_line_follows_the_progress_line_and_repeats_only_when_it_changes(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vet, "ANNOUNCE_EVERY_S", 0.0)
    lines: list[str] = []
    env.run(max_tier=1, announce=lines.append, progress_every_s=0.0)
    progress = [i for i, line in enumerate(lines) if "stars done" in line]
    assert len(progress) >= 4
    summaries = [line for line in lines if line.startswith("So far:")]
    assert summaries
    assert len(summaries) < len(progress) + 2
    assert any(lines[i + 1].startswith("So far:") for i in progress if i + 1 < len(lines))


def test_a_lead_popup_appears_for_an_event_that_passes_every_check(
    env: Env, stubs: Recorder
) -> None:
    env.run(max_tier=2)
    leads = notes_of(env, "vet_lead")
    assert len(leads) == 1
    assert leads[0].title == "2 new possible leads"
    assert "TIC 101 (3.0-hour dip, signal-to-noise 14, grade A)" in leads[0].message
    assert "TIC 104" in leads[0].message and "TIC 103" not in leads[0].message
    assert leads[0].payload["event_ids"] == ["101-S002-01", "104-S002-01"]
    assert len(leads[0].message) <= 250
    assert notes_of(env, "vet_heartbeat") == []


def test_no_lead_is_announced_when_the_online_checks_do_not_run(env: Env) -> None:
    env.run(max_tier=0)
    assert notes_of(env, "vet_lead") == []


def test_a_lead_that_is_later_rejected_is_reported_with_the_reason(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vet, "centroid_test", failing_centroid(101))
    counts = env.run(max_tier=2)
    assert env.verdicts()["101-S002-01"] == "rejected"
    assert counts["n_rejected"] == 2
    announced = notes_of(env, "vet_lead")
    assert len(announced) == 1
    assert announced[0].payload["event_ids"] == ["101-S002-01", "104-S002-01"]
    lost = notes_of(env, "vet_lead_lost")
    assert len(lost) == 1 and "TIC 101" in lost[0].message
    assert "the pixel images point to a different star" in lost[0].message
    assert lost[0].payload["event_ids"] == ["101-S002-01"]


def test_heartbeat_popups_report_the_stage_and_the_counts(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vet, "HEARTBEAT_EVERY_S", 0.0)
    monkeypatch.setattr(vet, "ANNOUNCE_EVERY_S", 0.0)
    env.run(max_tier=1, progress_every_s=0.0)
    beats = notes_of(env, "vet_heartbeat")
    assert beats
    for beat in beats:
        assert beat.title == "Vetting is still running"
        assert len(beat.message) <= 250
        assert "events rejected so far" in beat.message and "still standing" in beat.message
        assert 0 < beat.payload["percent"] < 100
    assert any(beat.message.startswith("Stage 1 of 2 is ") for beat in beats)
    assert {beat.payload["stage"] for beat in beats} <= {vet.STAGE_VAR, vet.STAGE_T1}


def test_the_stage_done_popup_carries_the_tally(env: Env) -> None:
    env.run(max_tier=1)
    done = notes_of(env, "vet_stage_done")
    assert len(done) == 2
    assert done[0].message.startswith("Finished checking how steady each star is")
    assert "1 of 4 events are rejected" in done[0].message
    assert "3 still standing" in done[0].message
    assert "2 possible leads" in done[1].message
    assert all(len(note.message) <= 250 for note in done)


def test_lead_popups_wait_for_the_minimum_gap(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    run = manual_run(env)

    def pass_online(tic: int) -> None:
        event = env.events[tic][0]
        for test, tier in (
            ("variability", 0),
            ("bkg_excursion", 0),
            ("sap_concordance", 0),
            ("dump_jitter", 0),
            ("codip", 0),
            ("flux_recovery", 0),
            ("periodic_wave", 0),
            ("neighbours", 1),
            ("asteroid", 1),
            ("known_object", 1),
            ("centroid", 2),
        ):
            run.results[event.event_id][test] = VettingResult(
                event_id=event.event_id,
                tic_id=tic,
                sector=SECTOR,
                tier=tier,
                test=test,
                status="pass",
                note="",
            )

    pass_online(101)
    run._live_stage_end()
    assert [n.payload["event_ids"] for n in notes_of(env, "vet_lead")] == [["101-S002-01"]]
    pass_online(104)
    run._live_stage_end()
    assert len(notes_of(env, "vet_lead")) == 1
    monkeypatch.setattr(vet, "LEAD_POPUP_EVERY_S", 0.0)
    run._live_stage_end()
    second = notes_of(env, "vet_lead")
    assert [n.payload["event_ids"] for n in second] == [["101-S002-01"], ["104-S002-01"]]
    ruined = run.results["101-S002-01"]["asteroid"].model_copy(update={"status": "fail"})
    run.results["101-S002-01"]["asteroid"] = ruined
    run._live_stage_end()
    lost = notes_of(env, "vet_lead_lost")
    assert len(lost) == 1 and "a moving object (asteroid)" in lost[0].message


def test_announced_leads_are_remembered_across_a_resume(env: Env, stubs: Recorder) -> None:
    env.run(max_tier=2)
    assert len(notes_of(env, "vet_lead")) == 1
    assert (env.run_dir.root / vet.LEADS_STATE_NAME).is_file()
    env.run(max_tier=2, resume=True)
    assert len(notes_of(env, "vet_lead")) == 1
    assert notes_of(env, "vet_lead_lost") == []
    env.run(max_tier=2)
    assert len(notes_of(env, "vet_lead")) == 2


def test_missing_catalogue_lists_hold_back_lead_announcements(env: Env) -> None:
    run = manual_run(env)
    lines: list[str] = []
    run.announce = lines.append
    run.missing_tables = ["ctoi"]
    for tic in (101, 104):
        event = env.events[tic][0]
        for test, tier in (
            ("variability", 0),
            ("bkg_excursion", 0),
            ("sap_concordance", 0),
            ("dump_jitter", 0),
            ("codip", 0),
            ("flux_recovery", 0),
            ("periodic_wave", 0),
            ("neighbours", 1),
            ("asteroid", 1),
            ("known_object", 1),
        ):
            run.results[event.event_id][test] = VettingResult(
                event_id=event.event_id,
                tic_id=tic,
                sector=SECTOR,
                tier=tier,
                test=test,
                status="pass",
                note="",
            )
    run._live_stage_end()
    assert notes_of(env, "vet_lead") == []
    assert any("catalogue lists could not be loaded" in line for line in lines)
    assert not any("none of them looks like a new lead" in line for line in lines)


def test_a_failing_lead_selection_still_leaves_the_tally_and_the_heartbeat(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = env.run(max_tier=1)
    plain_verdicts = env.verdicts()

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("no leads today")

    monkeypatch.setattr("solo.findings.select_leads", boom)
    monkeypatch.setattr(vet, "HEARTBEAT_EVERY_S", 0.0)
    monkeypatch.setattr(vet, "ANNOUNCE_EVERY_S", 0.0)
    lines: list[str] = []
    broken = env.run(max_tier=1, announce=lines.append, progress_every_s=0.0)
    summaries = [line for line in lines if line.startswith("So far:")]
    assert summaries and all("could not be worked out this time" in line for line in summaries)
    assert any(note.kind == "vet_heartbeat" for note in read_notifications(env.cfg))
    assert broken["n_survivors"] == plain["n_survivors"]
    assert env.verdicts() == plain_verdicts


def test_a_broken_findings_module_changes_nothing_about_the_vet(
    env: Env, stubs: Recorder, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    quiet: list[str] = []
    plain = env.run(max_tier=2, announce=quiet.append)
    plain_verdicts = env.verdicts()
    plain_table = {key: row.status for key, row in env.table().items()}
    assert any(line.startswith("So far:") for line in quiet)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("findings exploded")

    for name in (
        "decide_all",
        "tally_verdicts",
        "select_leads",
        "console_line",
        "stage0_line",
        "heartbeat_message",
        "lead_popup",
        "lost_popup",
        "stage_done_sentence",
        "load_inverted",
    ):
        monkeypatch.setattr(f"solo.findings.{name}", boom)
    monkeypatch.setattr(vet, "HEARTBEAT_EVERY_S", 0.0)
    monkeypatch.setattr(vet, "ANNOUNCE_EVERY_S", 0.0)
    lines: list[str] = []
    with caplog.at_level(logging.WARNING):
        broken = env.run(max_tier=2, announce=lines.append, progress_every_s=0.0)
    assert "vet.findings_failed" in caplog.text
    assert not any(line.startswith(("So far:", "First screening")) for line in lines)
    assert any("stars done" in line for line in lines)
    for key in ("n_events", "n_survivors", "n_known", "n_rejected", "completed_stages", "paused"):
        assert broken[key] == plain[key], key
    assert broken["not_run"] == plain["not_run"]
    assert env.verdicts() == plain_verdicts
    assert {key: row.status for key, row in env.table().items()} == plain_table
    done = notes_of(env, "vet_stage_done")[-4:]
    assert len(done) == 4 and all(n.message.startswith("Finished ") for n in done)


def test_the_live_findings_leave_the_job_parameters_alone(env: Env) -> None:
    env.run(max_tier=1)
    with sqlite3.connect(env.run_dir.jobs_path) as conn:
        before = dict(conn.execute("SELECT job_id, params_json FROM jobs").fetchall())
    keys = {"run_root", "run_id", "config_path", "search_config_path", "known_dir"}
    assert before
    for text in before.values():
        assert set(json.loads(text)) == keys
    counts = env.run(max_tier=1, resume=True)
    assert counts["n_survivors"] == 2 and counts["paused"] is False
    with sqlite3.connect(env.run_dir.jobs_path) as conn:
        after = dict(conn.execute("SELECT job_id, params_json FROM jobs").fetchall())
    assert after == before


def test_the_interim_view_sees_finished_stars_without_changing_the_real_results(
    env: Env,
) -> None:
    run = manual_run(env)
    kept, _ = run._candidates(vet.STAGE_T1)
    items = run._items(kept)
    snapshot = {event_id: dict(found) for event_id, found in run.results.items()}
    done = items[0]
    event_id = done.payload["event_ids"][0]
    bad = VettingResult(
        event_id=event_id,
        tic_id=done.tic_id,
        sector=done.sector,
        tier=1,
        test="neighbours",
        status="fail",
        note="a bright neighbour",
    )
    with JobRunner(env.run_dir.jobs_path, workers=1) as runner:
        runner.submit(vet.STAGE_T1, items, vet.WORKER_PATHS[vet.STAGE_T1], run.params, job_id="t1")
        with sqlite3.connect(env.run_dir.jobs_path) as conn:
            conn.execute(
                "UPDATE items SET state = 'done', result_json = ?"
                " WHERE job_id = 't1' AND tic_id = ? AND sector = ?",
                (json.dumps({"results": [bad.model_dump(mode="json")]}), done.tic_id, done.sector),
            )
        keys = {(item.tic_id, item.sector) for item in items}
        interim = run._interim_rows("t1", runner, keys)
        assert sum(1 for rows in interim.values() if "neighbours" in rows) == 1
    assert interim[event_id]["neighbours"].status == "fail"
    assert run.results == snapshot
    assert "neighbours" not in run.results[event_id]


def test_every_stage_ends_with_a_findings_line_without_printing_the_same_line_twice(
    env: Env,
) -> None:
    lines: list[str] = []
    env.run(max_tier=1, announce=lines.append)
    starts = [i for i, line in enumerate(lines) if line.startswith("Vetting stage")]
    assert len(starts) == 2
    bounds = [*starts, len(lines)]
    for begin, end in pairwise(bounds):
        block = [line for line in lines[begin:end] if line.startswith("So far:")]
        assert block
        assert all(a != b for a, b in pairwise(block))


def write_star_fits(
    path: Path, t0: float, *, bkg_rise: float, dip: float = 60.0, duration_h: float = 3.0
) -> None:
    from astropy.io import fits

    time = np.arange(BASE, 1352.0, 2.0 / 1440.0)
    rng = np.random.default_rng(int(t0))
    inside = (np.abs(time - t0) <= duration_h / 48.0).astype(float)
    sap = 20000.0 + rng.normal(0.0, 20.0, time.size) - dip * inside
    bkg = 500.0 + rng.normal(0.0, 5.0, time.size) + bkg_rise * inside
    columns = {
        "TIME": time,
        "SAP_FLUX": sap,
        "PDCSAP_FLUX": sap.copy(),
        "SAP_BKG": bkg,
        "QUALITY": np.zeros(time.size, dtype=np.int32),
    }
    cols = [
        fits.Column(name=name, format="J" if name == "QUALITY" else "D", array=values)
        for name, values in columns.items()
    ]
    table = fits.BinTableHDU.from_columns(cols, name="LIGHTCURVE")
    table.header["CROWDSAP"] = 1.0
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)


@pytest.fixture
def real_background(env: Env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[int, Path]:
    from solo.stages.s4_vetting import background

    monkeypatch.setattr(vet, "background_rows", background.background_rows)
    rises = {101: 66.0, 103: 0.0, 104: 0.0}
    paths: dict[int, Path] = {}
    for tic, rise in rises.items():
        path = tmp_path / f"star_{tic}_lc.fits"
        write_star_fits(path, env.events[tic][0].t0, bkg_rise=rise)
        paths[tic] = path
    monkeypatch.setattr(vet, "_star_file", lambda item, cfg: paths[item.tic_id])
    return paths


def test_a_light_curve_whose_dip_mirrors_the_sky_background_is_rejected_in_the_first_stage(
    env: Env, real_background: dict[int, Path]
) -> None:
    counts = env.run(max_tier=1)
    table = env.table()
    artifact = table[("101-S002-01", "bkg_excursion")]
    assert artifact.status == "fail" and artifact.metrics["reason"] == "bkg_mirror"
    assert "background" in artifact.note
    assert table[("101-S002-01", "sap_concordance")].status == "pass"
    assert table[("101-S002-01", "variability")].status == "pass"
    for tic in (103, 104):
        assert table[(f"{tic}-S002-01", "bkg_excursion")].status == "pass"
        assert table[(f"{tic}-S002-01", "sap_concordance")].status == "pass"
    verdicts = {v.event_id: v for v in read_verdicts(env.run_dir.verdicts_path)}
    assert verdicts["101-S002-01"].verdict == "rejected"
    assert verdicts["101-S002-01"].stopped_at == "bkg_excursion"
    skipped = table[("101-S002-01", "known_object")]
    assert skipped.status == "not_run" and "cascade stopped at bkg_excursion" in skipped.note
    assert counts["n_rejected"] == 2
    assert len(env.gaia.calls) == 2


def test_the_background_rows_are_written_with_their_metrics_and_versions(
    env: Env, real_background: dict[int, Path]
) -> None:
    env.run(max_tier=0)
    table = env.table()
    row = table[("104-S002-01", "bkg_excursion")]
    assert row.tier == 0 and row.test_version == "1"
    assert {"dFLUX", "dBKG", "zBKG"} <= set(row.metrics)
    concordance = table[("104-S002-01", "sap_concordance")]
    assert concordance.metrics["depth_pdcsap_ppm"] is not None


def test_a_crashing_background_check_is_recorded_as_not_run_and_the_event_carries_on(
    env: Env,
) -> None:
    env.background.error = RuntimeError("fits exploded")
    counts = env.run(max_tier=1)
    table = env.table()
    for tic in (101, 103, 104):
        for test in ("bkg_excursion", "sap_concordance"):
            row = table[(f"{tic}-S002-01", test)]
            assert row.status == "not_run" and "fits exploded" in row.note
            assert row.test_version == "1"
        assert table[(f"{tic}-S002-01", "variability")].status == "pass"
    assert counts["not_run"]["bkg_excursion"] == 3 and counts["not_run"]["sap_concordance"] == 3
    assert counts["n_rejected"] == 1


def test_the_background_check_reads_each_star_once_for_all_of_its_events(env: Env) -> None:
    env.run(max_tier=0)
    assert sorted(env.background.calls) == [["101-S002-01"], ["103-S002-01"], ["104-S002-01"]]


def test_an_uncertain_background_check_keeps_the_event_standing(env: Env) -> None:
    env.background.statuses[("101-S002-01", "bkg_excursion")] = "uncertain"
    env.run(max_tier=1)
    assert env.verdicts()["101-S002-01"] == "survivor"
    assert env.table()[("101-S002-01", "bkg_excursion")].status == "uncertain"


def test_a_failed_concordance_check_rejects_like_a_variability_failure(env: Env) -> None:
    env.background.statuses[("104-S002-01", "sap_concordance")] = "fail"
    env.run(max_tier=1)
    verdicts = {v.event_id: v for v in read_verdicts(env.run_dir.verdicts_path)}
    assert verdicts["104-S002-01"].verdict == "rejected"
    assert verdicts["104-S002-01"].stopped_at == "sap_concordance"
    assert env.table()[("104-S002-01", "neighbours")].status == "not_run"


def test_background_rows_missing_after_a_cap_say_so(env: Env) -> None:
    env.cfg.vetting.caps.max_tier1_events = 2
    env.run(max_tier=1)
    capped = env.table()[("104-S002-01", "bkg_excursion")]
    assert capped.status == "not_run" and capped.note == vet.CAP_NOTE
    assert env.table()[("104-S002-01", "sap_concordance")].note == vet.CAP_NOTE


def test_the_run_records_the_rule_version(env: Env) -> None:
    env.run(max_tier=0)
    state = json.loads((env.run_dir.root / vet.VET_STATE_NAME).read_text(encoding="utf-8"))
    assert state["rules_version"] == vet.VET_RULES_VERSION


def forget_the_rule_version(env: Env) -> None:
    path = env.run_dir.root / vet.VET_STATE_NAME
    state = json.loads(path.read_text(encoding="utf-8"))
    state.pop("rules_version")
    path.write_text(json.dumps(state), encoding="utf-8")


def test_resuming_a_run_vetted_with_older_checks_is_refused_and_changes_nothing(
    env: Env,
) -> None:
    env.run(max_tier=1)
    forget_the_rule_version(env)
    before = env.run_dir.vetting_path.read_bytes()
    calls = len(env.gaia.calls)
    with pytest.raises(vet.VetRulesChanged) as raised:
        env.run(max_tier=1, resume=True)
    message = str(raised.value)
    assert "older set of checks" in message and "--restart" in message
    assert "--run-id vetrun" in message and not message.endswith("--resume")
    assert isinstance(raised.value, vet.VetProgressExists)
    assert env.run_dir.vetting_path.read_bytes() == before
    assert len(env.gaia.calls) == calls


def test_resuming_with_an_older_rule_version_number_is_refused(env: Env) -> None:
    env.run(max_tier=1)
    path = env.run_dir.root / vet.VET_STATE_NAME
    state = json.loads(path.read_text(encoding="utf-8"))
    state["rules_version"] = vet.VET_RULES_VERSION - 1
    path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(vet.VetRulesChanged):
        env.run(max_tier=1, resume=True)


def test_a_plain_second_start_on_older_progress_says_only_to_restart(env: Env) -> None:
    env.run(max_tier=1)
    forget_the_rule_version(env)
    with pytest.raises(vet.VetRulesChanged) as raised:
        env.run(max_tier=1, restart=False)
    assert "--restart" in str(raised.value) and "continue it" not in str(raised.value)


def test_restarting_a_run_vetted_with_older_checks_rebuilds_every_table(env: Env) -> None:
    env.run(max_tier=1)
    forget_the_rule_version(env)
    counts = env.run(max_tier=1, restart=True)
    assert counts["n_events"] == 4
    state = json.loads((env.run_dir.root / vet.VET_STATE_NAME).read_text(encoding="utf-8"))
    assert state["rules_version"] == vet.VET_RULES_VERSION
    assert env.table()[("101-S002-01", "bkg_excursion")].status == "pass"
    resumed = env.run(max_tier=1, resume=True)
    assert resumed["n_events"] == 4


def test_resuming_a_run_that_never_did_any_vetting_work_is_allowed(env: Env) -> None:
    counts = env.run(max_tier=0, resume=True)
    assert counts["n_events"] == 4
