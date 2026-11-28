from __future__ import annotations

import gzip
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from solo.config import SoloConfig
from solo.data.asteroids_local import (
    FRAME_COLUMNS,
    LocalAsteroidClient,
    hg_magnitude,
    latest_mpcorb,
    orbit_class,
    read_mpcorb,
    unpack_epoch,
)
from solo.data.clients import ClientError

CERES = (
    "00001    3.34  0.15 K2669 274.41935   73.29420   80.24863   10.58803  0.0796923  0.21430445"
    "   2.7655526  0 E2026-SD4  7376 127 1801-2026 0.82 M-v 30k MPCORBFIT  4000      (1) Ceres"
    "              20260922"
)
PALLAS = (
    "00002    4.12  0.15 K2669 254.24963  310.96993  172.88661   34.93279  0.2307001  0.21383960"
    "   2.7695590  0 E2026-U44  9075 124 1804-2026 0.77 M-c 28k MPCORBFIT  4000      (2) Pallas"
    "             20261017"
)


def write_mpcorb(path: Path) -> Path:
    text = "MINOR PLANET CENTER ORBIT DATABASE\nheader text\n" + "-" * 160 + "\n"
    text += CERES + "\n\n" + PALLAS + "\n"
    with gzip.open(path, "wt") as handle:
        handle.write(text)
    return path


def test_unpack_epoch_reads_the_packed_date() -> None:
    assert unpack_epoch("K2669") == 2461200.5
    assert unpack_epoch("K261V") == 2461071.5
    assert unpack_epoch("K2611") == 2461041.5


def test_read_mpcorb_parses_names_numbers_and_elements(tmp_path: Path) -> None:
    orbits = read_mpcorb(write_mpcorb(tmp_path / "MPCORB_20261023.DAT.gz"))
    assert [o.name for o in orbits] == ["(1) Ceres", "(2) Pallas"]
    assert [o.number for o in orbits] == [1, 2]
    ceres = orbits[0]
    assert ceres.h == pytest.approx(3.34)
    assert ceres.epoch_jd == 2461200.5
    assert ceres.eccentricity == pytest.approx(0.0796923)
    assert ceres.semi_major == pytest.approx(2.7655526)
    assert len(read_mpcorb(tmp_path / "MPCORB_20261023.DAT.gz", limit=1)) == 1


def test_latest_mpcorb_picks_the_newest_file(tmp_path: Path) -> None:
    folder = tmp_path / "cache" / "tables" / "mpcorb"
    folder.mkdir(parents=True)
    (folder / "MPCORB_20261001.DAT.gz").write_bytes(b"")
    (folder / "MPCORB_20261023.DAT.gz").write_bytes(b"")
    assert latest_mpcorb(tmp_path).name == "MPCORB_20261023.DAT.gz"
    with pytest.raises(FileNotFoundError):
        latest_mpcorb(tmp_path / "empty")


def test_orbit_class_and_hg_magnitude() -> None:
    assert orbit_class(1.2, 0.3) == "NEA"
    assert orbit_class(2.7, 0.08) == "MB"
    assert orbit_class(5.2, 0.05) == "Outer MB / Trojan"
    assert hg_magnitude(10.0, 0.15, 1.0, 1.0, 0.0) == pytest.approx(10.0)
    assert hg_magnitude(10.0, 0.15, 2.0, 1.0, 0.0) == pytest.approx(10.0 + 5 * math.log10(2.0))
    assert math.isnan(hg_magnitude(math.nan, 0.15, 2.0, 1.0, 0.0))


def _client() -> LocalAsteroidClient:
    cones = pd.DataFrame(
        {
            "cone": [0, 1],
            "ra": [10.0, 50.0],
            "dec": [-20.0, 5.0],
            "epoch_jd": [2461000.25, 2461000.5],
            "radius_arcsec": [200.0, 200.0],
        }
    )
    hits = pd.DataFrame(
        [
            {
                "cone": 0,
                "number": 7,
                "name": "(7) Iris",
                "ra": 10.01,
                "dec": -20.0,
                "class_name": "MB",
                "v_mag": 12.0,
                "dist_arcsec": 34.0,
                "d_ra_arcsec_h": 30.0,
                "d_dec_arcsec_h": -5.0,
                "epoch_offset_d": 0.0,
            },
            {
                "cone": 0,
                "number": None,
                "name": "2005 XY",
                "ra": 10.05,
                "dec": -20.0,
                "class_name": "MB",
                "v_mag": 19.0,
                "dist_arcsec": 170.0,
                "d_ra_arcsec_h": 20.0,
                "d_dec_arcsec_h": 1.0,
                "epoch_offset_d": 0.0,
            },
        ]
    )
    return LocalAsteroidClient(cones, hits)


def test_local_client_returns_precomputed_cones() -> None:
    client = _client()
    frame = client.conesearch(10.0, -20.0, 2461000.25, 200.0)
    assert list(frame.columns) == list(FRAME_COLUMNS)
    assert list(frame["name"]) == ["(7) Iris", "2005 XY"]
    narrow = client.conesearch(10.0, -20.0, 2461000.25, 100.0)
    assert list(narrow["name"]) == ["(7) Iris"]
    nearby = client.conesearch(10.0 + 0.5 / 3600.0, -20.0, 2461000.25, 200.0)
    assert len(nearby) == 2
    empty = client.conesearch(50.0, 5.0, 2461000.5, 200.0)
    assert empty.empty and list(empty.columns) == list(FRAME_COLUMNS)
    assert client.total_attempts == 4


def test_local_client_refuses_cones_it_never_computed() -> None:
    client = _client()
    with pytest.raises(ClientError, match="no precomputed cone"):
        client.conesearch(10.0, -20.0, 2461001.0, 200.0)
    with pytest.raises(ClientError):
        client.conesearch(10.1, -20.0, 2461000.25, 200.0)
    with pytest.raises(ClientError):
        client.conesearch(10.0, -20.0, 2461000.25, 300.0)


def test_local_client_reads_a_run_folder(tmp_path: Path) -> None:
    client = _client()
    client._cones.to_parquet(tmp_path / "asteroids_local_cones.parquet", index=False)
    rows = pd.concat([part.assign(cone=k) for k, part in client._hits.items()])
    rows.to_parquet(tmp_path / "asteroids_local_hits.parquet", index=False)
    again = LocalAsteroidClient.from_run(tmp_path)
    assert len(again.conesearch(10.0, -20.0, 2461000.25, 200.0)) == 2


def test_plan_cones_follows_the_tier1_events(tmp_path: Path, cfg: SoloConfig) -> None:
    from solo.asteroids import plan_cones
    from solo.io import RunDir
    from solo.stages.s4_vetting.tier1 import _asteroid_epochs

    run = RunDir.create(tmp_path / "data", "r1")
    event = {
        "event_id": "1-S093-01",
        "tic_id": 1,
        "sector": 93,
        "t0": 3800.0,
        "duration_h": 4.0,
        "depth_ppm": 900.0,
        "depth_err_ppm": 50.0,
        "snr_white": 12.0,
        "snr_emp": 12.0,
        "dlogl": 72.0,
        "template_family": "box",
        "ingress_frac": 0.0,
        "coverage_frac": 1.0,
        "rank_in_star": 1,
    }
    other = {**event, "event_id": "1-S093-02", "t0": 3805.0}
    payload = {
        "event_ids": ["1-S093-01"],
        "events": [event, other],
        "star": {"ra_deg": 12.5, "dec_deg": -40.0},
    }
    connection = sqlite3.connect(run.jobs_path)
    connection.execute(
        "CREATE TABLE items (job_id TEXT, tic_id INT, sector INT, payload_json TEXT)"
    )
    connection.execute(
        "INSERT INTO items VALUES (?, ?, ?, ?)", ("vet_t1", 1, 93, json.dumps(payload))
    )
    connection.commit()
    connection.close()
    cones = plan_cones(run, cfg)
    offsets, _ = _asteroid_epochs(4.0, cfg.vetting.asteroid.n_epochs)
    assert len(cones) == len(offsets)
    assert {c.ra for c in cones} == {12.5}
    assert cones[0].radius_arcsec == cfg.vetting.asteroid.radius_arcsec
    expected = 3800.0 + float(offsets[0]) / 24.0 + 2457000.0
    assert cones[0].epoch_jd == pytest.approx(expected)


def test_compute_cones_finds_ceres_where_it_is() -> None:
    pytest.importorskip("kete")
    from solo.data.asteroids_local import Cone, compute_cones

    orbits = read_mpcorb_lines([CERES])
    ephemeris = np.array(
        [
            [2461199.5, 1.0, 0.0, 0.0, 0.0, 0.0172, 0.0],
            [2461201.5, 1.0, 0.0344, 0.0, 0.0, 0.0172, 0.0],
        ]
    )
    cones, hits = compute_cones([Cone(0.0, 0.0, 2461200.5, 3600.0 * 180.0)], orbits, ephemeris)
    assert len(cones) == 1
    assert list(hits["name"]) == ["(1) Ceres"]


def read_mpcorb_lines(lines: list[str]):  # type: ignore[no-untyped-def]
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "MPCORB.DAT"
        path.write_text("x\n" + "-" * 160 + "\n" + "\n".join(lines) + "\n")
        return read_mpcorb(path)


def test_observer_interpolation_follows_a_curved_path() -> None:
    from solo.data.asteroids_local import _observer

    times = np.arange(0.0, 1.01, 1.0 / 48.0)
    w = 2 * math.pi / 13.7
    table = np.column_stack(
        [
            times,
            np.cos(w * times),
            np.sin(w * times),
            np.zeros_like(times),
            -w * np.sin(w * times),
            w * np.cos(w * times),
            np.zeros_like(times),
        ]
    )
    pos, vel = _observer(table, 0.31)
    assert pos[0] == pytest.approx(math.cos(w * 0.31), abs=1e-10)
    assert pos[1] == pytest.approx(math.sin(w * 0.31), abs=1e-10)
    assert vel[1] == pytest.approx(w * math.cos(w * 0.31), abs=1e-8)


def test_vet_works_out_local_asteroids_once(
    tmp_path: Path, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import solo.vet as vet

    calls: list[object] = []
    said: list[str] = []
    summary = {"n_cones": 3, "n_orbits": 10, "n_hits": 1, "seconds": 2.0}
    monkeypatch.setattr(vet, "precompute_asteroids", lambda run, c: calls.append(run) or summary)
    run = SimpleNamespace(root=tmp_path)
    fake = SimpleNamespace(cfg=cfg, run_dir=run, _say=said.append)
    vet._Run._prepare_local_asteroids(fake)  # type: ignore[arg-type]
    assert calls == []
    cfg.vetting.asteroid.provider = "local"
    vet._Run._prepare_local_asteroids(fake)  # type: ignore[arg-type]
    assert calls == [run] and "3 sky checks" in said[-1]
    (tmp_path / "asteroids_local_cones.parquet").write_bytes(b"")
    vet._Run._prepare_local_asteroids(fake)  # type: ignore[arg-type]
    assert len(calls) == 1
