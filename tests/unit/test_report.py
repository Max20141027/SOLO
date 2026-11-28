from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from solo import report
from solo.config import SoloConfig
from solo.data import guard
from solo.data.guard import DriveNotConnected, DriveStatus
from solo.io import (
    RunDir,
    read_vetting,
    write_events,
    write_flags,
    write_verdicts,
    write_vetting,
)
from solo.jobs import JobItem, JobRunner
from solo.models import (
    DetrendRecord,
    EventRecord,
    LightCurveRecord,
    PipelineFlags,
    TargetRecord,
    VettingResult,
)
from solo.sector import StarProducts
from solo.stages.s4_vetting.cascade import TEST_SPECS, decide

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

SECTOR = 2
RUN_ID = "reportrun"
BASE = 1325.0
TIERS = {spec.name: spec.tier for spec in TEST_SPECS}


def make_event(
    tic: int, t0: float, snr: float, *, above: bool = True, rank: int = 1
) -> EventRecord:
    return EventRecord(
        event_id=f"{tic}-S{SECTOR:03d}-{rank:02d}",
        tic_id=tic,
        sector=SECTOR,
        run_id=RUN_ID,
        t0=t0,
        duration_h=3.0,
        depth_ppm=1500.0,
        depth_err_ppm=100.0,
        snr_white=snr + 1.0,
        snr_emp=snr,
        dlogl=40.0,
        template_family="trapezoid",
        ingress_frac=0.25,
        coverage_frac=1.0,
        rank_in_star=rank,
        scale_band_h=(0.5, 4.0),
        above_threshold=above,
        level1_shape={
            "dbic_u_v": 1.5,
            "trap_ingress_frac": 0.25,
            "trap_depth_ppm": 1480.0,
            "sigma_ppm": 210.0,
        },
        level2_evidence={"lnbf_transit_flat": 9.5, "lnbf_transit_v": 2.5, "k_median": 0.05},
        periodic={"would_detect": False, "reason": "tls sde below threshold", "tls_sde": 6.2},
    )


def result(event: EventRecord, test: str, status: str, note: str = "") -> VettingResult:
    return VettingResult(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        tier=TIERS[test],
        test=test,
        status=status,  # type: ignore[arg-type]
        note=note,
    )


EVENTS = {
    "A": make_event(101, 1330.0, 14.0),
    "B": make_event(102, 1335.0, 12.0),
    "C": make_event(103, 1340.0, 10.0),
    "D": make_event(104, 1345.0, 9.0),
    "E": make_event(105, 1346.0, 8.0),
}
BELOW = make_event(104, 1333.0, 5.5, above=False, rank=2)
FAILURES = {"B": "shape", "E": "centroid"}
KNOWN = {"C": "known_object"}


def build_run(cfg: SoloConfig, *, vetted: bool = True) -> RunDir:
    run_dir = RunDir.create(cfg.data.root, RUN_ID)
    above = list(EVENTS.values())
    write_events([*above, BELOW], run_dir.events_path, run_id=RUN_ID)
    stars = pd.DataFrame(
        {
            "tic_id": [101, 102, 103, 104, 105, 106, 107],
            "sector": SECTOR,
            "tmag": [8.0, 9.0, 10.0, 11.0, 12.0, 12.5, 13.0],
            "camera": 1,
            "ccd": 1,
            "ra_deg": 80.0,
            "dec_deg": -30.0,
            "teff_k": 5600.0,
            "radius_rsun": 1.0,
            "crowdsap": 0.99,
            "status": ["ok", "ok", "ok", "ok", "ok", "failed", "no_data"],
            "file_name": [f"tess-s0002-{tic:016d}-0121-s_lc.fits" for tic in range(101, 108)],
        }
    )
    stars.to_parquet(run_dir.stars_path, index=False)
    run_dir.sector_path.write_text(
        json.dumps({"sector": SECTOR, "n_items": 7, "run_id": RUN_ID}), encoding="utf-8"
    )
    run_dir.provenance_path.write_text(json.dumps({"config_hash": "abc123"}), encoding="utf-8")
    run_dir.config_path.write_text(cfg.to_yaml(), encoding="utf-8")
    if not vetted:
        return run_dir
    rows: list[VettingResult] = []
    for key, event in EVENTS.items():
        for spec in TEST_SPECS:
            if spec.tier == 3 and key != "A":
                continue
            status = "pass"
            if FAILURES.get(key) == spec.name:
                status = "fail"
            elif KNOWN.get(key) == spec.name:
                status = "known"
            elif spec.name == "sector_coincidence":
                status = "uncertain"
            if key == "B" and spec.tier > 0:
                rows.append(result(event, spec.name, "not_run", "cascade stopped at shape"))
                continue
            if key == "E" and spec.tier > 2:
                rows.append(result(event, spec.name, "not_run", "cascade stopped at centroid"))
                continue
            rows.append(result(event, spec.name, status))
    write_vetting(rows, run_dir.vetting_path)
    verdicts = [
        decide(event, [r for r in rows if r.event_id == event.event_id])
        for event in EVENTS.values()
    ]
    write_verdicts(verdicts, run_dir.verdicts_path)
    write_events(above, run_dir.enriched_events_path, run_id=RUN_ID)
    flags = [
        PipelineFlags(
            event_id=event.event_id,
            tic_id=event.tic_id,
            sector=SECTOR,
            spoc_tce=key == "D",
            spoc_tce_planet=1 if key == "D" else None,
            spoc_tce_dt_d=0.01 if key == "D" else None,
            toi_at_time=key == "C",
            toi_id=103.01 if key == "C" else None,
            toi_disposition="PC" if key == "C" else "",
            qlp_public=None,
        )
        for key, event in EVENTS.items()
    ]
    write_flags(flags, run_dir.flags_path)
    state = {
        "run_id": RUN_ID,
        "max_tier": 3,
        "vet_all": False,
        "reached_tier": 3,
        "paused": False,
        "caps": {
            "vet_t1": {"cap": 2000, "eligible": 4, "dropped": 0},
            "vet_t2": {"cap": 1, "eligible": 3, "dropped": 2},
        },
        "completed_stages": ["vet_var", "vet_t1", "vet_l2", "vet_t2", "vet_t3"],
        "missing_tables": ["tce"],
    }
    (run_dir.root / "vet_run.json").write_text(json.dumps(state), encoding="utf-8")
    return run_dir


@pytest.fixture
def run_dir(cfg: SoloConfig) -> RunDir:
    return build_run(cfg)


def add_jobs(run_dir: RunDir) -> None:
    items = [JobItem(tic, SECTOR, {}) for tic in (1, 2, 3)]
    with JobRunner(run_dir.jobs_path, workers=1) as runner:
        runner.submit("sector", items, "jobs_workers:nothing", {}, job_id="sector")
        runner.run("sector")
        runner.submit("vet_var", items, "jobs_workers:nothing", {}, job_id="vet_var")
        runner.run("vet_var")
        runner.submit("vet_t1", items[:2], "jobs_workers:nothing", {}, job_id="vet_t1")
        runner.run("vet_t1")


def test_summary_counts_and_kill_fractions(cfg: SoloConfig, run_dir: RunDir) -> None:
    summary = report.build_summary(run_dir, cfg)
    assert summary["run_id"] == RUN_ID and summary["sector"] == SECTOR
    assert summary["n_targets"] == 7 and summary["n_processed"] == 5
    assert summary["n_failed"] == 1 and summary["n_no_data"] == 1
    assert summary["config_hash"] == "abc123"
    assert summary["snr_threshold"] == cfg.search.snr_threshold
    assert summary["n_raw_events"] == 5
    assert summary["n_rejected"] == 2 and summary["n_known"] == 1 and summary["n_survivors"] == 2
    assert summary["n_rejected_by_test"] == {"shape": 1, "centroid": 1}
    assert summary["kill_fraction"] == pytest.approx(0.4)
    assert summary["kill_fraction_incl_known"] == pytest.approx(0.6)
    assert summary["vetted"] is True


def test_summary_per_tier_survivors_are_cumulative(cfg: SoloConfig, run_dir: RunDir) -> None:
    summary = report.build_summary(run_dir, cfg)
    assert summary["tier_survivors"] == {"0": 4, "1": 4, "2": 3, "3": 3}
    counts = summary["test_status_counts"]
    assert counts["shape"] == {"fail": 1, "pass": 4}
    assert counts["centroid"]["fail"] == 1 and counts["multi_sector"] == {"pass": 1}


def test_summary_flags_and_novel_survivors(cfg: SoloConfig, run_dir: RunDir) -> None:
    summary = report.build_summary(run_dir, cfg)
    assert summary["n_spoc_tce_flagged"] == 1
    assert summary["n_toi_at_time"] == 1
    assert summary["n_novel_survivors"] == 1


def test_summary_caps_and_vetting_state(cfg: SoloConfig, run_dir: RunDir) -> None:
    summary = report.build_summary(run_dir, cfg)
    assert summary["caps_hit"] == {"vet_t2": {"cap": 1, "eligible": 3, "dropped": 2}}
    assert summary["vetting_run"]["reached_tier"] == 3
    assert "rules_version" in summary["vetting_run"]
    assert summary["vetting_run"]["missing_tables"] == ["tce"]
    assert summary["known_tables"] is None


def test_summary_includes_calibration_recovery_and_stage_clock(
    cfg: SoloConfig, run_dir: RunDir
) -> None:
    run_dir.calibration_dir.mkdir(parents=True)
    (run_dir.calibration_dir / "calibration.json").write_text(
        json.dumps(
            {
                "n_stars": 5,
                "current_threshold": 7.0,
                "recommended_threshold": 7.5,
                "fa_at_current": 0.002,
                "curve": [{"threshold": 7.0}],
                "files": {"png": "x"},
            }
        ),
        encoding="utf-8",
    )
    run_dir.recovery_dir.mkdir(parents=True)
    (run_dir.recovery_dir / "toi_recovery.json").write_text(
        json.dumps(
            {
                "n_tois_in_sector": 12,
                "n_transits": 20,
                "n_recovered": 15,
                "recovered_fraction": 0.75,
                "misses_by_reason": {"depth_below_noise": 3},
                "files": {"csv": "y"},
            }
        ),
        encoding="utf-8",
    )
    add_jobs(run_dir)
    summary = report.build_summary(run_dir, cfg)
    assert summary["calibration"] == {
        "n_stars": 5,
        "current_threshold": 7.0,
        "recommended_threshold": 7.5,
        "fa_at_current": 0.002,
    }
    assert summary["recovery"]["recovered_fraction"] == 0.75
    assert summary["recovery"]["misses_by_reason"] == {"depth_below_noise": 3}
    assert "files" not in summary["recovery"]
    clock = summary["stage_wall_clock"]
    assert set(clock) == {"sector", "vet_var", "vet_t1"}
    assert clock["sector"]["done"] == 3 and clock["vet_t1"]["total"] == 2
    assert clock["vet_var"]["total"] == 3 and clock["vet_var"]["done"] == 3
    assert clock["sector"]["wall_s"] >= 0.0


def test_summary_without_vetting_reports_the_raw_search_only(cfg: SoloConfig) -> None:
    run = build_run(cfg, vetted=False)
    summary = report.build_summary(run, cfg)
    assert summary["vetted"] is False
    assert summary["n_raw_events"] == 5
    assert summary["n_survivors"] == 0 and summary["n_rejected"] == 0
    assert summary["tier_survivors"] == {} and summary["vetting_run"] is None
    assert summary["calibration"] is None and summary["recovery"] is None
    assert summary["stage_wall_clock"] == {}


def test_summary_without_events_is_a_clear_error(cfg: SoloConfig) -> None:
    empty = RunDir.create(cfg.data.root, "nothing")
    with pytest.raises(FileNotFoundError, match=r"s3_events\.parquet"):
        report.build_summary(empty, cfg)


def test_summary_with_no_above_threshold_events_has_null_fractions(cfg: SoloConfig) -> None:
    run = RunDir.create(cfg.data.root, "quiet")
    write_events([make_event(1, 1330.0, 5.0, above=False)], run.events_path, run_id="quiet")
    summary = report.build_summary(run, cfg)
    assert summary["n_raw_events"] == 0
    assert summary["kill_fraction"] is None and summary["kill_fraction_incl_known"] is None


def test_write_report_files_and_columns(cfg: SoloConfig, run_dir: RunDir) -> None:
    paths = report.write_report(run_dir, cfg, figures=False)
    assert set(paths) == {
        "summary",
        "events_table",
        "survivors",
        "promising",
        "figures",
        "run_record",
    }
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["n_survivors"] == 2 and summary["n_figures"] == 0
    assert summary["n_promising"] == len(pd.read_csv(paths["promising"]))
    assert isinstance(summary["promising"], list)
    table = pd.read_csv(paths["events_table"])
    assert list(table["event_id"]) == [e.event_id for e in EVENTS.values()]
    assert list(table["snr_emp"]) == sorted(table["snr_emp"], reverse=True)
    by_id = table.set_index("event_id")
    assert by_id.loc["102-S002-01", "verdict"] == "rejected"
    assert by_id.loc["102-S002-01", "stopped_at"] == "shape"
    assert by_id.loc["102-S002-01", "status_shape"] == "fail"
    assert by_id.loc["105-S002-01", "stopped_at"] == "centroid"
    assert bool(by_id.loc["104-S002-01", "spoc_tce"])
    assert by_id.loc["104-S002-01", "spoc_tce_planet"] == 1
    assert not bool(by_id.loc["101-S002-01", "spoc_tce"])
    assert by_id.loc["103-S002-01", "toi_id"] == pytest.approx(103.01)
    assert by_id.loc["101-S002-01", "l2_lnbf_transit_flat"] == pytest.approx(9.5)
    assert by_id.loc["101-S002-01", "l1_dbic_u_v"] == pytest.approx(1.5)
    assert by_id.loc["101-S002-01", "periodic_reason"] == "tls sde below threshold"
    assert by_id.loc["101-S002-01", "tmag"] == 8.0
    assert by_id.loc["101-S002-01", "scale_band_lo_h"] == 0.5
    assert "status_multi_sector" in table.columns


def test_survivors_csv_lists_survivors_and_known_ranked_by_snr(
    cfg: SoloConfig, run_dir: RunDir
) -> None:
    paths = report.write_report(run_dir, cfg, figures=False)
    survivors = pd.read_csv(paths["survivors"], keep_default_na=False)
    assert list(survivors["event_id"]) == ["101-S002-01", "103-S002-01", "104-S002-01"]
    assert list(survivors["rank"]) == [1, 2, 3]
    assert list(survivors["verdict"]) == ["survivor", "known", "survivor"]


def test_report_files_are_written_with_unix_newlines_and_no_nan_json(
    cfg: SoloConfig, run_dir: RunDir
) -> None:
    paths = report.write_report(run_dir, cfg, figures=False)
    for key in ("events_table", "survivors", "summary"):
        assert b"\r" not in paths[key].read_bytes()
    json.loads(paths["summary"].read_text(encoding="utf-8"), parse_constant=_reject)


def _reject(token: str) -> None:
    raise AssertionError(f"non-finite constant {token} in summary.json")


def fake_products(tic: int) -> StarProducts:
    time = np.arange(BASE, 1352.0, 10.0 / 1440.0)
    n = time.size
    rng = np.random.default_rng(tic)
    flux = 1.0 + rng.normal(0.0, 1e-4, n)
    lc = LightCurveRecord(
        tic_id=tic,
        sector=SECTOR,
        author="SPOC",
        cadence_s=600.0,
        flux_column="pdcsap_flux",
        time=time,
        flux=flux,
        flux_err=np.full(n, 1e-4),
        quality=np.zeros(n, dtype=np.int32),
        usable=np.ones(n, dtype=bool),
    )
    det = DetrendRecord(
        tic_id=tic,
        sector=SECTOR,
        method="biweight",
        scale_band_h=(0.5, 4.0),
        trend=np.ones(n),
        flux_flat=flux,
        usable=np.ones(n, dtype=bool),
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=100.0,
    )
    return StarProducts(lc, [det], [], TargetRecord(tic_id=tic), 1, True, {})


def test_figures_for_the_top_survivors_only(
    cfg: SoloConfig, run_dir: RunDir, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []
    fits_file = tmp_path / "star_lc.fits"
    fits_file.write_bytes(b"x")

    def star_file(rd: RunDir, c: SoloConfig, tic: int, sector: int) -> Path | None:
        seen.append(fits_file)
        return None if tic == 104 else fits_file

    monkeypatch.setattr(report, "_star_file", star_file)
    monkeypatch.setattr(
        "solo.sector.analyze_star",
        lambda path, c, run_id="", level1=True: fake_products(101),
    )
    paths = report.write_report(run_dir, cfg, figures=True, max_figures=5)
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["n_figures"] == 1
    assert run_dir.figure_path("101-S002-01").is_file()
    assert not run_dir.figure_path("103-S002-01").exists()
    assert not run_dir.figure_path("104-S002-01").exists()
    assert run_dir.figure_path("101-S002-01").stat().st_size > 1000


def test_figure_limit_caps_the_number_of_rebuilds(
    cfg: SoloConfig, run_dir: RunDir, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits_file = tmp_path / "star_lc.fits"
    fits_file.write_bytes(b"x")
    rebuilt: list[int] = []

    def analyze(path: Path, c: SoloConfig, run_id: str = "", level1: bool = True) -> StarProducts:
        rebuilt.append(1)
        return fake_products(101)

    monkeypatch.setattr(report, "_star_file", lambda *a, **k: fits_file)
    monkeypatch.setattr("solo.sector.analyze_star", analyze)
    report.write_report(run_dir, cfg, figures=True, max_figures=1)
    assert len(rebuilt) == 1


def test_figure_failures_do_not_fail_the_report(
    cfg: SoloConfig, run_dir: RunDir, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: Any, **k: Any) -> StarProducts:
        raise RuntimeError("rebuild exploded")

    monkeypatch.setattr(report, "_star_file", lambda *a, **k: Path(__file__))
    monkeypatch.setattr("solo.sector.analyze_star", boom)
    paths = report.write_report(run_dir, cfg, figures=True)
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["n_figures"] == 0 and summary["n_survivors"] == 2


def test_drive_loss_during_the_figures_still_writes_the_tables_then_raises(
    cfg: SoloConfig, run_dir: RunDir, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(*a: Any, **k: Any) -> StarProducts:
        raise FileNotFoundError("the light-curve file vanished")

    lost = DriveStatus(
        False, cfg.data.root, "Elements", None, None, "the data drive D: is not connected"
    )
    monkeypatch.setattr(report, "_star_file", lambda *a, **k: Path(__file__))
    monkeypatch.setattr("solo.sector.analyze_star", gone)
    monkeypatch.setattr(guard, "drive_status", lambda c: lost)
    with pytest.raises(DriveNotConnected, match="Elements"):
        report.write_report(run_dir, cfg, figures=True)
    summary = json.loads(run_dir.summary_path.read_text(encoding="utf-8"))
    assert summary["n_figures"] == 0 and "Elements" in summary["figures_stopped"]
    assert (run_dir.root / "events_table.csv").is_file()
    assert (run_dir.root / "survivors.csv").is_file()


def test_star_file_prefers_the_manifest_subset_then_the_bulk_directory(
    cfg: SoloConfig, run_dir: RunDir, tmp_path: Path
) -> None:
    assert report._star_file(run_dir, cfg, 101, SECTOR) is None
    bulk = cfg.data.root / "cache" / "bulk" / "s0002"
    bulk.mkdir(parents=True)
    on_disk = bulk / "tess-s0002-0000000000000101-0121-s_lc.fits"
    on_disk.write_bytes(b"x")
    assert report._star_file(run_dir, cfg, 101, SECTOR) == on_disk
    elsewhere = tmp_path / "elsewhere.fits"
    elsewhere.write_bytes(b"x")
    pd.DataFrame({"path": [str(elsewhere)], "tic_id": [101], "sector": [SECTOR]}).to_parquet(
        run_dir.manifest_subset_path, index=False
    )
    assert report._star_file(run_dir, cfg, 101, SECTOR) == elsewhere


def test_report_on_a_run_without_vetting_still_writes_the_event_table(cfg: SoloConfig) -> None:
    run = build_run(cfg, vetted=False)
    paths = report.write_report(run, cfg, figures=False)
    table = pd.read_csv(paths["events_table"], keep_default_na=False)
    assert len(table) == 5 and set(table["verdict"]) == {""}
    survivors = pd.read_csv(paths["survivors"], keep_default_na=False)
    assert len(survivors) == 0


LIGHT_CURVE_METRICS = {
    "variability": {"ratio": 0.2, "global_ratio": 0.4, "event_rank": 0.55},
    "bkg_excursion": {"dFLUX": -1500.0, "dBKG": 3.0, "zBKG": 0.4, "r": 0.01, "reason": "clean"},
    "sap_concordance": {
        "depth_sap_ppm": 1450.0,
        "depth_pdcsap_ppm": 1500.0,
        "ratio": 0.97,
        "reason": "concordant",
    },
    "dump_jitter": {"n_dumps_near": 0, "jitter_ratio": 1.0},
    "codip": {"frac_pdc_abs": 0.004, "reason": "clean"},
    "flux_recovery": {"pdcsap_fraction": 0.02, "sap_fraction": -0.01, "reason": "recovered"},
}


def add_light_curve_rows(
    run_dir: RunDir,
    *,
    psf: float | None = None,
    centroid: str | None = None,
    bkg: str = "pass",
    asteroid_metrics: dict[str, float] | None = None,
) -> None:
    rows = list(read_vetting(run_dir.vetting_path))
    for event in EVENTS.values():
        for test, metrics in LIGHT_CURVE_METRICS.items():
            status = bkg if test == "bkg_excursion" and event.tic_id == 101 else "pass"
            rows.append(
                VettingResult(
                    event_id=event.event_id,
                    tic_id=event.tic_id,
                    sector=SECTOR,
                    tier=0,
                    test=test,
                    status=status,  # type: ignore[arg-type]
                    metrics=metrics,
                )
            )
    adjusted = []
    for row in rows:
        if row.event_id == "101-S002-01" and row.test == "neighbours" and psf is not None:
            row = row.model_copy(update={"metrics": {"psf_min_required_depth": psf}})
        if row.event_id == "101-S002-01" and row.test == "centroid" and centroid is not None:
            row = row.model_copy(update={"status": centroid})
        if row.event_id == "101-S002-01" and row.test == "asteroid" and asteroid_metrics:
            row = row.model_copy(update={"metrics": asteroid_metrics})
        adjusted.append(row)
    write_vetting(adjusted, run_dir.vetting_path)
    verdicts = [
        decide(event, [r for r in adjusted if r.event_id == event.event_id])
        for event in EVENTS.values()
    ]
    write_verdicts(verdicts, run_dir.verdicts_path)


def test_the_events_table_carries_the_light_curve_statuses_and_their_key_metrics(
    cfg: SoloConfig, run_dir: RunDir
) -> None:
    add_light_curve_rows(run_dir, psf=0.8, asteroid_metrics={"nearest_background_sep_arcsec": 90.0})
    paths = report.write_report(run_dir, cfg, figures=False)
    table = pd.read_csv(paths["events_table"])
    assert {"status_variability", "status_bkg_excursion", "status_sap_concordance"} <= set(
        table.columns
    )
    by_id = table.set_index("event_id")
    first = by_id.loc["101-S002-01"]
    assert first["status_bkg_excursion"] == "pass" and first["status_sap_concordance"] == "pass"
    assert first["bkg_dflux"] == pytest.approx(-1500.0)
    assert first["bkg_dbkg"] == pytest.approx(3.0)
    assert first["bkg_zbkg"] == pytest.approx(0.4)
    assert first["bkg_reason"] == "clean"
    assert first["sap_depth_ppm"] == pytest.approx(1450.0)
    assert first["pdcsap_depth_ppm"] == pytest.approx(1500.0)
    assert first["sap_pdcsap_ratio"] == pytest.approx(0.97)
    assert first["sap_reason"] == "concordant"
    assert first["variability_global_ratio"] == pytest.approx(0.4)
    assert first["psf_min_required_depth"] == pytest.approx(0.8)
    assert first["asteroid_background_sep_arcsec"] == pytest.approx(90.0)
    assert first["l1_trap_ingress_frac"] == pytest.approx(0.25)


def test_the_events_table_keeps_the_metric_columns_even_without_the_new_tests(
    cfg: SoloConfig, run_dir: RunDir
) -> None:
    paths = report.write_report(run_dir, cfg, figures=False)
    table = pd.read_csv(paths["events_table"])
    for column in report.METRIC_COLUMNS:
        assert column in table.columns, column
    assert table["bkg_dflux"].isna().all()


def test_a_lead_needs_the_new_checks_and_shows_its_grade_in_promising_csv(
    cfg: SoloConfig, run_dir: RunDir
) -> None:
    assert report.promising_for_run(run_dir, cfg).empty
    add_light_curve_rows(run_dir)
    promising = report.promising_for_run(run_dir, cfg)
    assert list(promising["event_id"]) == ["101-S002-01"]
    assert list(promising["grade"]) == ["A"]
    row = promising.iloc[0]
    assert row["trap_ingress_frac"] == pytest.approx(0.25)
    assert row["dbic_u_v"] == pytest.approx(1.5)
    assert "Grade A" in row["description"]
    paths = report.write_report(run_dir, cfg, figures=False)
    saved = pd.read_csv(paths["promising"])
    assert list(saved["grade"]) == ["A"] and list(saved["event_id"]) == ["101-S002-01"]
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["n_promising"] == 1 and summary["promising"][0]["grade"] == "A"


@pytest.mark.parametrize(
    ("psf", "grade"),
    [(0.8, "A"), (0.5, "B"), (0.2, "B"), (None, "B")],
)
def test_without_a_passed_pixel_check_the_grade_follows_the_neighbour_geometry(
    cfg: SoloConfig, run_dir: RunDir, psf: float | None, grade: str
) -> None:
    add_light_curve_rows(run_dir, psf=psf, centroid="not_run")
    promising = report.promising_for_run(run_dir, cfg)
    assert list(promising["grade"]) == [grade]
    assert "pixel check was not run" in promising.iloc[0]["caveats"]


@pytest.mark.parametrize("bkg", ["uncertain", "not_run"])
def test_a_background_check_that_is_not_a_pass_removes_the_lead(
    cfg: SoloConfig, run_dir: RunDir, bkg: str
) -> None:
    add_light_curve_rows(run_dir, bkg=bkg)
    assert report.promising_for_run(run_dir, cfg).empty


def test_a_background_failure_rejects_the_event_in_the_report(
    cfg: SoloConfig, run_dir: RunDir
) -> None:
    add_light_curve_rows(run_dir, bkg="fail")
    paths = report.write_report(run_dir, cfg, figures=False)
    table = pd.read_csv(paths["events_table"]).set_index("event_id")
    assert table.loc["101-S002-01", "verdict"] == "rejected"
    assert table.loc["101-S002-01", "stopped_at"] == "bkg_excursion"
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["n_rejected_by_test"]["bkg_excursion"] == 1
    assert "bkg_excursion" in summary["test_status_counts"]
    assert summary["test_status_counts"]["bkg_excursion"]["fail"] == 1
    assert report.promising_for_run(run_dir, cfg).empty
