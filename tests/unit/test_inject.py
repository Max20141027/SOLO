from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from solo.config import SoloConfig
from solo.inject.hosts import ensemble_subset, select_hosts
from solo.inject.model import (
    REARTH_PER_RSUN,
    TransitShape,
    inject_file,
    patch_ensemble,
    scaled_axis,
    transit_model,
)
from solo.inject.plan import GridSpec, build_plan, cells
from solo.inject.run import (
    RESULTS_NAME,
    InjectionStateMismatch,
    prepare_injection,
    read_state,
    run_injection,
)
from solo.io import RunDir
from solo.stages.s4_vetting.ensemble import (
    ENSEMBLE_NAME,
    StarFile,
    build_ensemble,
    write_ensemble,
)

CADENCE_S = 120.0
T_START = 1325.0
N_DAYS = 8.0
SIGMA = 200e-6
HOST = 800001
BUSY = 800002
KNOWN = 800003
FLAT_U = (0.0, 0.0)


def _limb(_: float | None) -> tuple[float, float, str]:
    return 0.4, 0.25, "test"


def write_star(path: Path, tic: int, *, crowd: float = 0.9, dip: float = 0.0) -> Path:
    rng = np.random.default_rng(tic)
    n = round(N_DAYS * 86400.0 / CADENCE_S)
    time_d = T_START + np.arange(n) * CADENCE_S / 86400.0
    rel = 1.0 + rng.normal(0.0, SIGMA, n)
    if dip:
        rel -= np.where(np.abs(time_d - 1328.0) < 2.0 / 24.0, dip, 0.0)
    flux = 1000.0 * rel
    err = np.full(n, 1000.0 * SIGMA)
    columns = [
        fits.Column("TIME", "D", array=time_d),
        fits.Column("SAP_FLUX", "E", array=flux * 1.1),
        fits.Column("SAP_FLUX_ERR", "E", array=err),
        fits.Column("SAP_BKG", "E", array=np.full(n, 50.0) + rng.normal(0.0, 0.5, n)),
        fits.Column("PDCSAP_FLUX", "E", array=flux),
        fits.Column("PDCSAP_FLUX_ERR", "E", array=err),
        fits.Column("QUALITY", "J", array=np.zeros(n, dtype=np.int32)),
        fits.Column("POS_CORR1", "E", array=rng.normal(0.0, 0.001, n)),
        fits.Column("POS_CORR2", "E", array=rng.normal(0.0, 0.001, n)),
    ]
    primary = fits.PrimaryHDU()
    head = primary.header
    head["TELESCOP"] = "TESS"
    head["CREATOR"] = "LightCurveExporterPipelineModule"
    head["ORIGIN"] = "NASA/Ames"
    head["TICID"] = tic
    head["SECTOR"] = 2
    head["CAMERA"] = 1
    head["CCD"] = 2
    head["TESSMAG"] = 9.0
    head["TEFF"] = 5800.0
    head["RADIUS"] = 1.0
    head["LOGG"] = 4.4
    head["RA_OBJ"] = 84.0 + 0.01 * (tic % 7)
    head["DEC_OBJ"] = -80.0
    table = fits.BinTableHDU.from_columns(columns, name="LIGHTCURVE")
    table.header["BJDREFI"] = 2457000
    table.header["BJDREFF"] = 0.0
    table.header["TIMEUNIT"] = "d"
    table.header["EXPOSURE"] = 0.0264
    table.header["TIMEDEL"] = CADENCE_S / 86400.0
    table.header["CROWDSAP"] = crowd
    table.header["FLFRCSAP"] = 0.9
    fits.HDUList([primary, table]).writeto(path, overwrite=True)
    return path


def _star_row(tic: int, n_above: int, path: Path, tmag: float = 9.0) -> dict[str, object]:
    return {
        "tic_id": tic,
        "sector": 2,
        "tmag": tmag,
        "camera": 1,
        "ccd": 2,
        "ra_deg": 84.0,
        "dec_deg": -80.0,
        "teff_k": 5800.0,
        "radius_rsun": 1.0,
        "crowdsap": 0.9,
        "cdpp_1h_ppm": 300.0,
        "status": "ok",
        "n_above": n_above,
        "t_start": T_START,
        "t_end": T_START + N_DAYS,
        "file_name": path.name,
    }


def make_source_run(root: Path, run_id: str = "src") -> RunDir:
    run = RunDir.create(root, run_id)
    bulk = root / "cache" / "bulk" / "s0002"
    bulk.mkdir(parents=True, exist_ok=True)
    files = {
        HOST: write_star(bulk / f"h{HOST}.fits", HOST),
        BUSY: write_star(bulk / f"h{BUSY}.fits", BUSY, dip=0.01),
        KNOWN: write_star(bulk / f"h{KNOWN}.fits", KNOWN),
    }
    for extra in range(800010, 800016):
        files[extra] = write_star(bulk / f"h{extra}.fits", extra)
    rows = [_star_row(tic, 1 if tic == BUSY else 0, path) for tic, path in files.items()]
    for row, tmag in zip(rows[3:], (7.0, 11.0, 13.0, 7.5, 11.5, 13.5), strict=True):
        row["tmag"] = tmag
    pd.DataFrame(rows).to_parquet(run.stars_path, index=False)
    pd.DataFrame(
        [{"tic_id": tic, "sector": 2, "path": str(path)} for tic, path in files.items()]
    ).to_parquet(run.manifest_subset_path, index=False)
    known = run.root / "vet_known"
    known.mkdir()
    for name in ("toi", "ctoi", "nea", "eb", "tce"):
        tics = [KNOWN] if name == "toi" else []
        pd.DataFrame({"tic_id": pd.Series(tics, dtype="int64")}).to_parquet(
            known / f"{name}.parquet", index=False
        )
    from solo.io import write_events

    write_events([], run.events_path, run_id=run_id)
    stars = [StarFile(tic, 1, 2, path, 9.0, 84.0, -80.0) for tic, path in files.items()]
    ensemble = build_ensemble(2, stars, 0, time_range=(T_START, T_START + N_DAYS), threads=1)
    write_ensemble(ensemble, run.root / ENSEMBLE_NAME)
    return run


def test_scaled_axis_reproduces_duration() -> None:
    shape = TransitShape(t0=0.0, k=0.1, b=0.5, t14_h=6.0, u1=0.0, u2=0.0)
    t = np.linspace(-0.5, 0.5, 200001)
    model = transit_model(t, shape)
    inside = t[model < 1.0]
    assert inside.max() - inside.min() == pytest.approx(6.0 / 24.0, rel=2e-3)


def test_central_depth_is_k_squared_without_limb_darkening() -> None:
    shape = TransitShape(t0=1.0, k=0.05, b=0.0, t14_h=4.0, u1=FLAT_U[0], u2=FLAT_U[1])
    model = transit_model(np.array([1.0, 3.0]), shape)
    assert 1.0 - model[0] == pytest.approx(0.0025, rel=1e-3)
    assert model[1] == 1.0


def test_impossible_geometry_gives_no_dip() -> None:
    assert scaled_axis(0.1, 1.2, 0.2, 1000.0) is None
    shape = TransitShape(t0=0.0, k=0.1, b=1.2, t14_h=4.0, u1=0.4, u2=0.2)
    assert np.all(transit_model(np.linspace(-1, 1, 101), shape) == 1.0)


def test_inject_file_dims_pdcsap_and_the_target_share_of_sap(tmp_path: Path) -> None:
    src = write_star(tmp_path / "src.fits", HOST, crowd=0.8)
    shape = TransitShape(t0=1328.0, k=0.1, b=0.0, t14_h=4.0, u1=0.4, u2=0.25)
    info = inject_file(src, tmp_path / "out.fits", shape, 0)
    with fits.open(src) as a, fits.open(tmp_path / "out.fits") as b:
        time = np.asarray(a[1].data["TIME"], dtype=float)
        model = transit_model(time, shape)
        pdc0 = np.asarray(a[1].data["PDCSAP_FLUX"], dtype=float)
        pdc1 = np.asarray(b[1].data["PDCSAP_FLUX"], dtype=float)
        sap0 = np.asarray(a[1].data["SAP_FLUX"], dtype=float)
        sap1 = np.asarray(b[1].data["SAP_FLUX"], dtype=float)
    np.testing.assert_allclose(pdc1, pdc0 * model, rtol=1e-6)
    np.testing.assert_allclose(sap0 - sap1, (1.0 - model) * 0.8 * np.nanmedian(sap0), atol=1e-3)
    assert info.depth_max == pytest.approx(1.0 - model.min())
    assert info.n_in_transit == int((model < 1.0).sum())
    assert info.crowdsap == pytest.approx(0.8)


def test_patch_ensemble_changes_only_the_host_row(tmp_path: Path) -> None:
    run = make_source_run(tmp_path / "data")
    from solo.stages.s4_vetting.ensemble import read_ensemble

    ensemble = ensemble_subset(read_ensemble(run.root / ENSEMBLE_NAME), 1, 2)
    src = tmp_path / "data" / "cache" / "bulk" / "s0002" / f"h{HOST}.fits"
    shape = TransitShape(t0=1328.0, k=0.1, b=0.0, t14_h=4.0, u1=0.4, u2=0.25)
    inject_file(src, tmp_path / "inj.fits", shape, 0)
    patched = patch_ensemble(ensemble, HOST, tmp_path / "inj.fits")
    own = ensemble.index_of(HOST)
    assert own is not None
    others = np.arange(ensemble.n_stars) != own
    np.testing.assert_array_equal(patched.pdc[others], ensemble.pdc[others])
    near = np.abs(ensemble.time - 1328.0) < 1.0 / 24.0
    assert np.nanmean(patched.pdc[own][near]) < np.nanmean(ensemble.pdc[own][near]) - 0.005
    assert patch_ensemble(ensemble, 1, tmp_path / "inj.fits") is ensemble


def _hosts(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tic_id": np.arange(n) + 1,
            "sector": 2,
            "source_run": "src",
            "tmag": np.linspace(6.5, 13.5, n),
            "tmag_bin": ["6-8", "8-10", "10-12", "12-14"] * (n // 4),
            "radius_rsun": 1.0,
            "teff_k": 5000.0,
            "camera": 1,
            "ccd": 1,
            "crowdsap": 1.0,
            "cdpp_1h_ppm": 100.0,
            "t_start": 1325.0,
            "t_end": 1350.0,
            "file": "x.fits",
        }
    )


def test_build_plan_fills_every_cell_and_repeats_with_the_seed() -> None:
    spec = GridSpec(radii_rearth=(1.0, 4.0), durations_h=(2.0,), impacts=(0.0, 0.5), per_cell=3)
    plan = build_plan(_hosts(40), spec, _limb)
    assert len(cells(spec)) == spec.n_cells == 16
    assert len(plan) == spec.n_injections == 48
    assert plan.groupby("cell_id").size().eq(3).all()
    assert plan["t0"].between(1325.0, 1350.0).all()
    row = plan.iloc[0]
    assert row["k"] == pytest.approx(row["rp_rearth"] * REARTH_PER_RSUN / row["radius_rsun"])
    pd.testing.assert_frame_equal(plan, build_plan(_hosts(40), spec, _limb))
    other = build_plan(_hosts(40), replace(spec, seed=1), _limb)
    assert not np.allclose(other["t0"], plan["t0"])


def test_build_plan_refuses_an_empty_brightness_bin() -> None:
    hosts = _hosts(8)
    hosts = hosts[hosts["tmag_bin"] != "6-8"]
    with pytest.raises(ValueError, match="6-8"):
        build_plan(hosts, GridSpec(per_cell=1), _limb)


def test_select_hosts_leaves_out_busy_and_known_stars(tmp_path: Path) -> None:
    root = tmp_path / "data"
    run = make_source_run(root)
    pool = select_hosts([run], root)
    chosen = set(pool.hosts["tic_id"])
    assert HOST in chosen
    assert BUSY not in chosen
    assert KNOWN not in chosen
    counts = pool.excluded["src"]
    assert counts["event_above_threshold"] == 1
    assert counts["known_planet_candidate_or_binary_host"] == 1
    assert counts["hosts"] == len(chosen)


def test_prepare_and_run_recovers_a_deep_fake_planet(tmp_path: Path, cfg: SoloConfig) -> None:
    root = tmp_path / "data"
    cfg.data.data_dir = root
    make_source_run(root)
    spec = GridSpec(
        radii_rearth=(25.0,),
        durations_h=(4.0,),
        tmag_bins=((8.0, 10.0),),
        impacts=(0.0,),
        per_cell=2,
        seed=3,
        edge_margin_d=1.5,
    )
    out = tmp_path / "inj"
    state = prepare_injection(out, ["src"], cfg, spec, limb=_limb)
    assert state["rules_version"] >= 4
    assert state["n_injections"] == 2
    assert read_state(out)["fingerprint"] == state["fingerprint"]
    with pytest.raises(InjectionStateMismatch):
        prepare_injection(out, ["src"], cfg, GridSpec(per_cell=5), limb=_limb)
    summary = run_injection(out, workers=1)
    assert summary.failed == 0
    frame = pd.read_parquet(out / RESULTS_NAME)
    assert len(frame) == 2
    assert frame["recovered"].all()
    assert (frame["error"].fillna("") == "").all()
    assert frame["coverage"].gt(0.9).all()
    assert set(frame["rules_version"]) == {state["rules_version"]}
    for test in ("variability", "codip", "flux_recovery", "sector_coincidence", "shape"):
        assert frame[f"status_{test}"].isin(["pass", "uncertain", "fail", "not_run"]).all()
    assert math.isclose(
        float(frame["depth_injected_ppm"].iloc[0]), (25.0 * REARTH_PER_RSUN) ** 2 * 1e6, rel_tol=0.3
    )


def test_select_hosts_splits_quiet_and_noisy_and_skips_listed_stars(tmp_path: Path) -> None:
    from solo.inject.hosts import NOISY, QUIET

    root = tmp_path / "data"
    run = make_source_run(root)
    pool = select_hosts([run], root, kinds=(QUIET, NOISY), skip_tics={800010})
    kinds = dict(zip(pool.hosts["tic_id"], pool.hosts["host_kind"], strict=True))
    assert kinds[HOST] == QUIET
    assert kinds[BUSY] == NOISY
    assert KNOWN not in kinds
    assert 800010 not in kinds
    assert pool.excluded["src"]["left_out_by_hand"] == 1
    assert pool.excluded["src:noisy"]["hosts"] == 1


def test_run_saves_full_rows_in_the_real_run_layout(tmp_path: Path, cfg: SoloConfig) -> None:
    from solo.inject.run import FAKE_EVENTS_NAME, FAKE_VERDICTS_NAME, FAKE_VETTING_NAME
    from solo.io.records import events_table, read_events
    from solo.io.vetting import verdicts_table, vetting_table
    from solo.stages.s4_vetting.cascade import TEST_SPECS
    from solo.vet import STAGE_VAR_TESTS, VET_RULES_TAG

    root = tmp_path / "data"
    cfg.data.data_dir = root
    make_source_run(root)
    spec = GridSpec(
        radii_rearth=(8.0,),
        durations_h=(4.0,),
        tmag_bins=((8.0, 10.0),),
        impacts=(0.0,),
        per_cell=1,
        seed=3,
        edge_margin_d=1.5,
        host_kinds=("quiet", "noisy"),
    )
    out = tmp_path / "inj"
    prepare_injection(out, ["src"], cfg, spec, limb=_limb)
    assert run_injection(out, workers=1).failed == 0
    frame = pd.read_parquet(out / RESULTS_NAME)
    assert sorted(frame["host_kind"]) == ["noisy", "quiet"]
    assert frame["detected"].all()
    assert "full" not in frame.columns
    events = pd.read_parquet(out / FAKE_EVENTS_NAME)
    vetting = pd.read_parquet(out / FAKE_VETTING_NAME)
    verdicts = pd.read_parquet(out / FAKE_VERDICTS_NAME)
    assert list(events.columns) == [*events_table([]).schema.names, "injection_id"]
    assert list(vetting.columns) == [*vetting_table([]).schema.names, "injection_id"]
    assert list(verdicts.columns) == [*verdicts_table([]).schema.names, "injection_id"]
    assert sorted(events["injection_id"]) == sorted(frame["injection_id"])
    assert len(read_events(out / FAKE_EVENTS_NAME)) == 2
    wanted = {s.name for s in TEST_SPECS if s.tier <= 2} | STAGE_VAR_TESTS
    for _, part in vetting.groupby("injection_id"):
        assert wanted <= set(part["test"])
        assert part["test"].is_unique
    assert set(vetting["rules_tag"]) == {VET_RULES_TAG}
    assert set(vetting.loc[vetting["tier"] == 2, "status"]) == {"not_run"}
    by_id = verdicts.set_index("injection_id")["verdict"]
    for _, row in frame.iterrows():
        assert by_id[row["injection_id"]] == row["verdict"]
    reached = frame.set_index("injection_id")["stages_reached"]
    assert reached.str.contains("vet_t1").any()
    neighbours = vetting[vetting["test"] == "neighbours"]
    for _, row in neighbours.iterrows():
        if "vet_t1" in reached[row["injection_id"]]:
            assert row["status"] == "not_run"
            assert "offline" in row["note"]
        else:
            assert row["note"].startswith("cascade stopped at ")


def test_cli_prepare_only_plans_the_default_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from solo import cli
    from solo.inject import run as inject_run
    from typer.testing import CliRunner

    root = tmp_path / "data"
    make_source_run(root)
    monkeypatch.setattr(inject_run, "_default_limb", lambda cfg: _limb)
    result = CliRunner().invoke(
        cli.app,
        [
            "inject",
            "--name",
            "trial",
            "--sources",
            "src",
            "--per-cell",
            "1",
            "--prepare-only",
            "--data-dir",
            str(root),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "648 fake planets" in result.output
    assert (root / "injections" / "trial" / "plan.parquet").is_file()


def test_wilson_interval_matches_known_values() -> None:
    from solo.inject.completeness import wilson_interval

    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3)
    assert high == pytest.approx(0.5962, abs=1e-3)
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0
    assert all(math.isnan(v) for v in wilson_interval(0, 0))


def test_completeness_table_counts_each_level() -> None:
    from solo.inject.completeness import completeness_table, observed

    frame = pd.DataFrame(
        {
            "rp_rearth": [1.0, 1.0, 4.0, 4.0],
            "recovered": [False, True, True, True],
            "survives_lc_vetting": [False, False, True, True],
            "lc_lead": [False, False, True, None],
            "coverage": [1.0, 1.0, 0.2, 1.0],
            "error": ["", "", "", ""],
        }
    )
    table = completeness_table(frame, ("rp_rearth",)).set_index("rp_rearth")
    assert table.loc[1.0, "n"] == 2
    assert table.loc[1.0, "c_recovered"] == 0.5
    assert table.loc[4.0, "k_lc_lead"] == 1
    assert len(observed(frame)) == 3


def test_inject_tpf_dims_only_the_aperture_by_the_target_share() -> None:
    from astropy.wcs import WCS
    from solo.data.tpf import TpfData
    from solo.inject.pixels import inject_tpf

    n = 50
    flux = np.full((n, 3, 3), 100.0)
    aperture = np.zeros((3, 3), dtype=bool)
    aperture[1, 1] = True
    tpf = TpfData(
        tic_id=1,
        sector=2,
        camera=1,
        ccd=1,
        time=np.arange(n, dtype=float),
        flux=flux,
        flux_err=np.ones_like(flux),
        quality=np.zeros(n, dtype=np.int32),
        aperture=aperture,
        wcs=WCS(naxis=2),
        ra_deg=0.0,
        dec_deg=0.0,
    )
    model = np.ones(n)
    model[10:20] = 0.99
    fake = inject_tpf(tpf, model, 0.5, profile="aperture")
    assert fake.flux[15, 1, 1] == pytest.approx(100.0 - 0.01 * 0.5 * 100.0)
    assert fake.flux[15, 0, 0] == 100.0
    assert fake.flux[5, 1, 1] == 100.0
    assert tpf.flux[15, 1, 1] == 100.0


def test_pick_time_keeps_away_from_the_star_s_own_dips() -> None:
    from solo.inject.pixels import pick_time

    rng = np.random.default_rng(1)
    times = [pick_time(rng, 0.0, 20.0, [5.0, 12.0]) for _ in range(200)]
    assert all(t is not None and 1.0 <= t <= 19.0 for t in times)
    assert all(abs(t - 5.0) >= 2.0 and abs(t - 12.0) >= 2.0 for t in times if t is not None)
    assert pick_time(rng, 0.0, 1.5, []) is None


def test_gaussian_injection_keeps_the_aperture_total_and_dims_the_wings() -> None:
    from solo.inject import pixels

    n = 20
    flux = np.full((n, 5, 5), 100.0)
    aperture = np.zeros((5, 5), dtype=bool)
    aperture[2, 2] = True
    tpf = pixels.TpfData(
        tic_id=1,
        sector=2,
        camera=1,
        ccd=1,
        time=np.arange(n, dtype=float),
        flux=flux,
        flux_err=np.ones_like(flux),
        quality=np.zeros(n, dtype=np.int32),
        aperture=aperture,
        wcs=__import__("astropy.wcs", fromlist=["WCS"]).WCS(naxis=2),
        ra_deg=3.0,
        dec_deg=3.0,
    )
    model = np.ones(n)
    model[5:10] = 0.98
    fake = pixels.inject_tpf(tpf, model, 1.0, sigma_px=1.0)
    drop = flux[7] - fake.flux[7]
    assert drop[2, 2] == pytest.approx(0.02 * 100.0)
    assert 0.0 < drop[1, 2] < drop[2, 2]
    assert drop[0, 0] < drop[1, 2]


def test_ensemble_reports_progress_as_it_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    # Files are read in chunks of 64, so "every 1,000" used to fire first at 8,000:
    # a sector of 11,053 stars stayed silent for over an hour.
    from solo.stages.s4_vetting import ensemble as ens

    monkeypatch.setattr(ens, "PROGRESS_EVERY", 100)
    monkeypatch.setattr(ens, "_read_file", lambda _star, _mask: None)
    stars = [StarFile(i, 1, 2, Path(f"{i}.fits"), 9.0, 84.0, -80.0) for i in range(300)]
    seen: list[int] = []
    with pytest.raises(ValueError, match="no readable"):
        build_ensemble(
            2,
            stars,
            0,
            time_range=(T_START, T_START + N_DAYS),
            threads=1,
            progress=lambda done, _n: seen.append(done),
        )
    assert seen == [128, 256, 300]
