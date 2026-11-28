from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from astropy.io import fits
from solo import sector
from solo.config import SoloConfig, load_config
from solo.data import bulk, guard
from solo.data.cache import DataRootUnavailable, Manifest
from solo.data.guard import DownloadBlocked, DriveNotConnected
from solo.io import RunDir, read_events, read_vetting
from solo.jobs import ItemOutcome, JobItem, JobRunner, JobSummary
from solo.models import EventRecord, VettingResult
from solo.notify import Notification, read_notifications
from solo.provenance import read_provenance
from solo.sector import DownloadPaused

SECTOR = 2
CADENCE_S = 120.0
T_START = 1325.0
SIGMA = 200e-6
DIP_T0 = 1329.0
DIP_HOURS = 3.0
DIP_PPM = 1200.0
TIC_DIP = 700001
TIC_BUMP = 700002
TIC_FLAT = 700003
TIC_EMPTY = 700004
TIC_BROKEN = 700005


def box(time_d: np.ndarray, t0: float, hours: float, ppm: float) -> np.ndarray:
    return np.where(np.abs(time_d - t0) < 0.5 * hours / 24.0, ppm * 1e-6, 0.0)


def write_star(
    path: Path,
    tic: int,
    kind: str,
    *,
    tmag: float = 9.0,
    n_days: float = 8.0,
    sector_no: int = SECTOR,
) -> Path:
    rng = np.random.default_rng(tic)
    n = round(n_days * 86400.0 / CADENCE_S)
    time_d = T_START + np.arange(n) * CADENCE_S / 86400.0
    rel = 1.0 + rng.normal(0.0, SIGMA, n)
    if kind == "dip":
        rel -= box(time_d, DIP_T0, DIP_HOURS, DIP_PPM)
    elif kind == "bump":
        rel += box(time_d, DIP_T0, DIP_HOURS, DIP_PPM)
    flux = 1000.0 * rel
    if kind == "empty":
        flux[:] = np.nan
    err = np.full(n, 1000.0 * SIGMA)
    columns = [
        fits.Column("TIME", "D", array=time_d, unit="BJD - 2457000, days"),
        fits.Column("SAP_FLUX", "E", array=flux * 1.05, unit="e-/s"),
        fits.Column("SAP_FLUX_ERR", "E", array=err, unit="e-/s"),
        fits.Column("PDCSAP_FLUX", "E", array=flux, unit="e-/s"),
        fits.Column("PDCSAP_FLUX_ERR", "E", array=err, unit="e-/s"),
        fits.Column("QUALITY", "J", array=np.zeros(n, dtype=np.int32)),
    ]
    primary = fits.PrimaryHDU()
    head = primary.header
    head["TELESCOP"] = "TESS"
    head["CREATOR"] = "LightCurveExporterPipelineModule"
    head["ORIGIN"] = "NASA/Ames"
    if kind != "broken":
        head["TICID"] = tic
        head["SECTOR"] = sector_no
        head["CAMERA"] = 1
        head["CCD"] = 2
        head["TESSMAG"] = tmag
        head["TEFF"] = 5800.0
        head["RADIUS"] = 1.0
        head["LOGG"] = 4.4
        head["RA_OBJ"] = 84.0
        head["DEC_OBJ"] = -80.0
    else:
        columns = [fits.Column("X", "D", array=np.arange(n, dtype=np.float64))]
    table = fits.BinTableHDU.from_columns(columns, name="LIGHTCURVE")
    table.header["BJDREFI"] = 2457000
    table.header["BJDREFF"] = 0.0
    table.header["TIMEUNIT"] = "d"
    table.header["EXPOSURE"] = 0.0264
    table.header["TIMEDEL"] = CADENCE_S / 86400.0
    table.header["CROWDSAP"] = 0.99
    table.header["FLFRCSAP"] = 0.9
    fits.HDUList([primary, table]).writeto(path, overwrite=True)
    return path


@cache
def star_bytes(tic: int, kind: str, tmag: float = 9.0) -> bytes:
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        path = write_star(Path(scratch) / "star.fits", tic, kind, tmag=tmag)
        return path.read_bytes()


def file_name(tic: int, sector_no: int = SECTOR) -> str:
    return f"tess2018234235059-s{sector_no:04d}-{tic:016d}-0121-s_lc.fits"


class Handler(BaseHTTPRequestHandler):
    routes: ClassVar[dict[str, bytes]] = {}
    hits: ClassVar[dict[str, int]] = {}
    lock: ClassVar[threading.Lock] = threading.Lock()

    def log_message(self, *args: object) -> None:
        return

    def do_GET(self) -> None:
        with Handler.lock:
            Handler.hits[self.path] = Handler.hits.get(self.path, 0) + 1
        body = Handler.routes.get(self.path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server() -> Iterator[ThreadingHTTPServer]:
    Handler.routes = {}
    Handler.hits = {}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def total_hits() -> int:
    return sum(Handler.hits.values())


@pytest.fixture(autouse=True)
def isolated_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("SOLO_NOTIFY_PATH", str(tmp_path / "env_notes.jsonl"))
    monkeypatch.setenv("SOLO_NOTIFY_DESKTOP", "0")
    monkeypatch.setattr(sector, "_FILE_LISTS", {})
    monkeypatch.setattr(sector, "_CONFIGS", {})
    monkeypatch.setattr(sector, "_HINTS", {})
    monkeypatch.setattr(sector, "_SESSIONS", {})
    guard.reset_implicit_sessions()
    yield
    sector.close_download_sessions()
    guard.reset_implicit_sessions()


@pytest.fixture
def scfg(cfg: SoloConfig, tmp_path: Path) -> SoloConfig:
    return load_config(
        overrides={
            "detrend": {"multiscale": False, "iterate_max": 1},
            "data": {"disk_floor_gb": 0.0, "retry_max": 1, "retry_base_s": 0.01},
            "notify": {"desktop": False, "path": str(tmp_path / "notes.jsonl")},
        }
    )


def notes(cfg: SoloConfig, kind: str | None = None) -> list[Notification]:
    found = read_notifications(cfg)
    return [n for n in found if kind is None or n.kind == kind]


@dataclass
class Env:
    cfg: SoloConfig
    httpd: ThreadingHTTPServer
    stars: dict[int, tuple[str, float]]

    @property
    def directory(self) -> Path:
        return bulk.bulk_dir(self.cfg, SECTOR)

    def path(self, tic: int) -> Path:
        return self.directory / file_name(tic)

    def url(self, tic: int) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/files/{file_name(tic)}"


def build_env(
    cfg: SoloConfig,
    httpd: ThreadingHTTPServer,
    stars: dict[int, tuple[str, float]],
    *,
    on_disk: Iterable[int] = (),
    registered: Iterable[int] = (),
) -> Env:
    env = Env(cfg, httpd, stars)
    lines = ["#!/bin/sh"]
    rows = ["# comment", "TICID,Camera,CCD,Tmag,RA,Dec"]
    for tic, (kind, tmag) in stars.items():
        Handler.routes[f"/files/{file_name(tic)}"] = star_bytes(tic, kind, tmag)
        lines.append(f"curl -C - -L -o {file_name(tic)} {env.url(tic)}")
        rows.append(f"{tic},1,2,{tmag},84.0,-80.0")
    tables = bulk.tables_dir(cfg)
    (tables / f"tesscurl_s{SECTOR:04d}_lc.sh").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tables / f"mit_targets_s{SECTOR:04d}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    for tic in [*on_disk, *registered]:
        env.path(tic).write_bytes(Handler.routes[f"/files/{file_name(tic)}"])
    with Manifest(cfg.data.root) as manifest:
        for tic in registered:
            manifest.register(
                env.path(tic),
                source="MAST",
                tic_id=tic,
                sector=SECTOR,
                author="SPOC",
                cadence_s=120.0,
                product="lc",
            )
    return env


STARS = {
    TIC_DIP: ("dip", 8.0),
    TIC_BUMP: ("bump", 9.0),
    TIC_FLAT: ("flat", 10.0),
}


def read_stars(run_dir: RunDir) -> pd.DataFrame:
    return pd.read_parquet(run_dir.stars_path).set_index("tic_id")


def sector_json(run_dir: RunDir) -> dict[str, Any]:
    return json.loads(run_dir.sector_path.read_text(encoding="utf-8"))


def item_states(run_dir: RunDir) -> dict[int, tuple[str, int]]:
    conn = sqlite3.connect(run_dir.jobs_path)
    try:
        rows = conn.execute("SELECT tic_id, state, attempts FROM items").fetchall()
    finally:
        conn.close()
    return {int(r[0]): (str(r[1]), int(r[2])) for r in rows}


def near(events: list[EventRecord], t0: float, *, above: bool = True) -> list[EventRecord]:
    return [e for e in events if abs(e.t0 - t0) < 0.25 and (e.above_threshold or not above)]


def test_analyze_star_finds_the_injected_transit_and_attaches_level1(
    scfg: SoloConfig, tmp_path: Path
) -> None:
    path = write_star(tmp_path / "dip.fits", TIC_DIP, "dip")
    products = sector.analyze_star(path, scfg, run_id="r1")
    assert products.lc.tic_id == TIC_DIP and products.lc.sector == SECTOR
    assert products.target.tic_id == TIC_DIP and products.target.teff_k == pytest.approx(5800.0)
    found = near(products.events, DIP_T0)
    assert found and found[0].snr_emp > 20.0
    assert found[0].run_id == "r1"
    shape = found[0].level1_shape
    assert shape and "failed" not in shape and "dbic_v_trap" in shape
    assert all(not e.level1_shape for e in products.events if not e.above_threshold)
    assert products.n_iterations == 1
    assert {"ingest", "header", "search", "level1"} <= set(products.timings)
    assert products.detrends and products.detrends[0].usable.sum() == products.lc.n_usable


def test_analyze_star_is_deterministic(scfg: SoloConfig, tmp_path: Path) -> None:
    path = write_star(tmp_path / "dip.fits", TIC_DIP, "dip")
    first = sector.analyze_star(path, scfg)
    second = sector.analyze_star(path, scfg)
    assert [e.model_dump() for e in first.events] == [e.model_dump() for e in second.events]


def test_analyze_star_can_skip_level1(scfg: SoloConfig, tmp_path: Path) -> None:
    path = write_star(tmp_path / "dip.fits", TIC_DIP, "dip")
    products = sector.analyze_star(path, scfg, level1=False)
    assert products.events and all(not e.level1_shape for e in products.events)
    assert "level1" not in products.timings


def test_analyze_star_with_no_usable_cadences_returns_an_empty_result(
    scfg: SoloConfig, tmp_path: Path
) -> None:
    path = write_star(tmp_path / "empty.fits", TIC_EMPTY, "empty")
    products = sector.analyze_star(path, scfg)
    assert products.lc.n_usable == 0
    assert products.events == [] and products.detrends == []
    assert products.n_iterations == 0 and products.converged is False


def test_analyze_star_default_multiscale_config_uses_all_bands(
    cfg: SoloConfig, tmp_path: Path
) -> None:
    path = write_star(tmp_path / "dip.fits", TIC_DIP, "dip")
    products = sector.analyze_star(path, cfg)
    assert len(products.detrends) == len(cfg.detrend.scale_bands_h)
    assert near(products.events, DIP_T0)
    assert all(e.scale_band_h is not None for e in products.events)
    inverted = sector.inverted_events(products.lc, products.detrends, cfg)
    assert all(e.event_id.startswith("inv-") and e.scale_band_h is not None for e in inverted)
    assert not near(inverted, DIP_T0)


def test_inverted_search_does_not_see_a_dip_but_sees_a_bump(
    scfg: SoloConfig, tmp_path: Path
) -> None:
    dip = sector.analyze_star(write_star(tmp_path / "dip.fits", TIC_DIP, "dip"), scfg)
    bump = sector.analyze_star(write_star(tmp_path / "bump.fits", TIC_BUMP, "bump"), scfg)
    inverted_dip = sector.inverted_events(dip.lc, dip.detrends, scfg, run_id="r1")
    inverted_bump = sector.inverted_events(bump.lc, bump.detrends, scfg, run_id="r1")
    assert near(dip.events, DIP_T0)
    assert not near(inverted_dip, DIP_T0)
    assert not near(bump.events, DIP_T0)
    found = near(inverted_bump, DIP_T0)
    assert found and found[0].snr_emp > 20.0
    assert all(e.event_id.startswith("inv-") and e.run_id == "r1" for e in inverted_bump)
    assert [e.rank_in_star for e in inverted_bump] == list(range(1, len(inverted_bump) + 1))
    assert inverted_bump[0].event_id == f"inv-{TIC_BUMP}-S{SECTOR:03d}-01"
    assert inverted_bump[0].detrend_iteration == bump.detrends[0].iteration


def test_inverted_search_leaves_the_detrend_records_untouched(
    scfg: SoloConfig, tmp_path: Path
) -> None:
    products = sector.analyze_star(write_star(tmp_path / "dip.fits", TIC_DIP, "dip"), scfg)
    before = [d.flux_flat.copy() for d in products.detrends]
    sector.inverted_events(products.lc, products.detrends, scfg)
    for original, det in zip(before, products.detrends, strict=True):
        assert np.array_equal(original, det.flux_flat, equal_nan=True)


def test_inverted_search_without_detrends_is_empty(scfg: SoloConfig, tmp_path: Path) -> None:
    products = sector.analyze_star(write_star(tmp_path / "dip.fits", TIC_DIP, "dip"), scfg)
    assert sector.inverted_events(products.lc, [], scfg) == []


def test_merge_and_rerank_orders_by_significance(scfg: SoloConfig, tmp_path: Path) -> None:
    products = sector.analyze_star(write_star(tmp_path / "dip.fits", TIC_DIP, "dip"), scfg)
    shuffled = list(reversed(products.events))
    merged = sector.merge_and_rerank(shuffled)
    snr = [e.snr_emp for e in merged]
    assert snr == sorted(snr, reverse=True)
    assert [e.rank_in_star for e in merged] == list(range(1, len(merged) + 1))


def test_ensure_star_file_returns_a_manifest_hit_without_touching_the_guard_or_network(
    scfg: SoloConfig, server: ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = build_env(scfg, server, STARS, registered=[TIC_DIP])

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the guard must not be consulted for a manifest hit")

    monkeypatch.setattr(sector, "require_drive", refuse)
    monkeypatch.setattr(sector, "_download_session", refuse)
    with Manifest(scfg.data.root) as manifest:
        found = sector.ensure_star_file(TIC_DIP, SECTOR, scfg, manifest)
    assert found == env.path(TIC_DIP).resolve()
    assert total_hits() == 0


def test_ensure_star_file_adopts_an_unregistered_file_on_disk(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    env = build_env(scfg, server, STARS, on_disk=[TIC_DIP])
    with Manifest(scfg.data.root) as manifest:
        found = sector.ensure_star_file(
            TIC_DIP, SECTOR, scfg, manifest, file_name=file_name(TIC_DIP)
        )
        entry = manifest.lookup(
            tic_id=TIC_DIP, sector=SECTOR, author="SPOC", cadence_s=120.0, product="lc"
        )
    assert found == env.path(TIC_DIP)
    assert entry is not None and entry.meta == {"adopted": True}
    assert total_hits() == 0
    assert notes(scfg) == []


def test_ensure_star_file_downloads_a_missing_file_registers_it_and_tells_the_owner(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    env = build_env(scfg, server, STARS)
    with Manifest(scfg.data.root) as manifest:
        found = sector.ensure_star_file(
            TIC_DIP, SECTOR, scfg, manifest, file_name=file_name(TIC_DIP), url=env.url(TIC_DIP)
        )
        entry = manifest.lookup(
            tic_id=TIC_DIP, sector=SECTOR, author="SPOC", cadence_s=120.0, product="lc"
        )
    assert found == env.path(TIC_DIP)
    assert found.read_bytes() == star_bytes(TIC_DIP, "dip", 8.0)
    assert entry is not None and entry.meta == {"on_demand": True} and entry.url == env.url(TIC_DIP)
    assert total_hits() == 1
    started = notes(scfg, "download_started")
    assert len(started) == 1 and "Sector 2 light curves" in started[0].title
    sector.close_download_sessions()
    finished = notes(scfg, "download_finished")
    assert len(finished) == 1 and finished[0].payload["files"] == 1
    leftovers = [p.name for p in env.directory.iterdir() if ".part" in p.name or p.suffix == ".tmp"]
    assert leftovers == []


def test_ensure_star_file_takes_the_url_from_the_sector_file_list(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    env = build_env(scfg, server, STARS)
    found = sector.ensure_star_file(TIC_FLAT, SECTOR, scfg)
    assert found == env.path(TIC_FLAT) and found.is_file()
    assert Handler.hits[f"/files/{file_name(TIC_FLAT)}"] == 1


def test_ensure_star_file_with_an_unlisted_tic_raises_lookup_error(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    build_env(scfg, server, STARS)
    with pytest.raises(LookupError, match="not listed"):
        sector.ensure_star_file(999999, SECTOR, scfg)


def test_ensure_star_file_refuses_to_download_when_fetching_is_switched_off(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    env = build_env(scfg, server, STARS)
    scfg.data.fetch_missing = False
    with pytest.raises(FileNotFoundError, match="fetch_missing"):
        sector.ensure_star_file(
            TIC_DIP, SECTOR, scfg, file_name=file_name(TIC_DIP), url=env.url(TIC_DIP)
        )
    assert total_hits() == 0 and not env.path(TIC_DIP).exists()


def test_ensure_star_file_stops_at_the_automatic_download_ceiling(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    env = build_env(scfg, server, STARS)
    scfg.data.max_auto_download_gb = 0.005
    first = sector.ensure_star_file(
        TIC_DIP, SECTOR, scfg, file_name=file_name(TIC_DIP), url=env.url(TIC_DIP)
    )
    assert first.is_file()
    sector._download_session(scfg, SECTOR).record(10**10)
    with pytest.raises(DownloadBlocked) as caught:
        sector.ensure_star_file(
            TIC_BUMP, SECTOR, scfg, file_name=file_name(TIC_BUMP), url=env.url(TIC_BUMP)
        )
    assert caught.value.reason == "ceiling"
    assert not env.path(TIC_BUMP).exists()
    assert total_hits() == 1
    blocked = notes(scfg, "download_blocked")
    assert len(blocked) == 1 and blocked[0].level == "action_needed"


def test_ensure_star_file_honours_the_disk_floor(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    env = build_env(scfg, server, STARS)
    scfg.data.disk_floor_gb = 1.0e9
    with pytest.raises(DownloadBlocked) as caught:
        sector.ensure_star_file(
            TIC_DIP, SECTOR, scfg, file_name=file_name(TIC_DIP), url=env.url(TIC_DIP)
        )
    assert caught.value.reason == "disk_floor"
    assert total_hits() == 0 and not env.path(TIC_DIP).exists()
    assert len(notes(scfg, "disk_low")) == 1


def test_ensure_star_file_without_the_drive_raises_and_notifies_once(
    scfg: SoloConfig, server: ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = build_env(scfg, server, STARS)
    monkeypatch.setattr(guard, "_is_mounted", lambda anchor: False)
    for _ in range(2):
        with pytest.raises(DriveNotConnected) as caught:
            sector.ensure_star_file(
                TIC_DIP, SECTOR, scfg, file_name=file_name(TIC_DIP), url=env.url(TIC_DIP)
            )
    assert caught.value.resume_hint == "uv run solo sector --sector 2"
    assert total_hits() == 0 and not env.path(TIC_DIP).exists()
    required = notes(scfg, "drive_required")
    assert len(required) == 1 and required[0].level == "action_needed"
    assert "uv run solo sector --sector 2" in required[0].message


def test_ensure_star_file_uses_the_registered_resume_hint(
    scfg: SoloConfig, server: ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = build_env(scfg, server, STARS)
    monkeypatch.setattr(guard, "_is_mounted", lambda anchor: False)
    sector._HINTS[SECTOR] = "uv run solo sector --sector 2 --run-id abc --resume"
    with pytest.raises(DriveNotConnected, match="--run-id abc --resume"):
        sector.ensure_star_file(
            TIC_DIP, SECTOR, scfg, file_name=file_name(TIC_DIP), url=env.url(TIC_DIP)
        )


def touch(path: Path, size: int, age_s: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    stamp = time.time() - age_s
    os.utime(path, (stamp, stamp))
    return path


def test_evict_after_use_removes_only_the_processed_file(scfg: SoloConfig) -> None:
    scfg.data.evict_after_use = True
    directory = scfg.data.root / "cache" / "bulk" / "s0002"
    used = touch(directory / "a_lc.fits", 100, 10)
    other = touch(directory / "b_lc.fits", 100, 10)
    removed = sector.evict_files(scfg, used=used, trim=False)
    assert removed == [used] and not used.exists() and other.exists()


def test_evict_after_use_is_off_by_default_and_respects_protected_files(
    scfg: SoloConfig,
) -> None:
    directory = scfg.data.root / "cache" / "bulk" / "s0002"
    used = touch(directory / "a_lc.fits", 100, 10)
    assert sector.evict_files(scfg, used=used, trim=False) == []
    assert used.exists()
    scfg.data.evict_after_use = True
    assert sector.evict_files(scfg, used=used, protect=[used], trim=False) == []
    assert used.exists()


def test_cache_limit_evicts_least_recently_used_files_first(scfg: SoloConfig) -> None:
    scfg.data.max_cache_gb = 2.5e-6
    bulk_files = scfg.data.root / "cache" / "bulk" / "s0002"
    tpf_files = scfg.data.root / "cache" / "tpf" / "s0002"
    oldest = touch(bulk_files / "old_lc.fits", 1000, 500)
    middle = touch(tpf_files / "mid_tp.fits", 1000, 300)
    newest = touch(bulk_files / "new_lc.fits", 1000, 100)
    touch(bulk_files / "notes.txt", 5000, 900)
    removed = sector.evict_files(scfg)
    assert removed == [oldest]
    assert not oldest.exists() and middle.exists() and newest.exists()
    assert (bulk_files / "notes.txt").exists()


def test_cache_limit_never_evicts_protected_files(scfg: SoloConfig) -> None:
    scfg.data.max_cache_gb = 1.0e-6
    directory = scfg.data.root / "cache" / "bulk" / "s0002"
    oldest = touch(directory / "old_lc.fits", 1000, 500)
    newest = touch(directory / "new_lc.fits", 1000, 100)
    removed = sector.evict_files(scfg, protect=[oldest])
    assert removed == [newest]
    assert oldest.exists() and not newest.exists()


def test_cache_limit_without_a_setting_evicts_nothing(scfg: SoloConfig) -> None:
    directory = scfg.data.root / "cache" / "bulk" / "s0002"
    kept = touch(directory / "old_lc.fits", 1000, 500)
    assert sector.evict_files(scfg) == [] and kept.exists()


def test_prepare_sector_run_builds_the_run_directory(
    scfg: SoloConfig, server: ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = build_env(scfg, server, STARS, registered=[TIC_DIP, TIC_BUMP], on_disk=[TIC_FLAT])
    calls: list[Path] = []
    real = sector.looks_like_fits

    def counting(path: Path) -> bool:
        calls.append(path)
        return real(path)

    monkeypatch.setattr(sector, "looks_like_fits", counting)
    run_dir, job_id, n_items = sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_t1")
    assert (job_id, n_items) == ("sector", 3)
    assert run_dir.root == scfg.data.root / "runs" / "smoke_t1"
    assert calls == [env.path(TIC_FLAT)]
    for path in (run_dir.config_path, run_dir.provenance_path, run_dir.manifest_subset_path):
        assert path.is_file()
    assert run_dir.jobs_path.is_file() and run_dir.sector_path.is_file()
    subset = pd.read_parquet(run_dir.manifest_subset_path)
    assert sorted(subset["tic_id"].tolist()) == sorted(STARS)
    assert subset["sha256"].str.len().eq(64).all()
    info = sector_json(run_dir)
    assert info["sector"] == SECTOR and info["n_items"] == 3
    assert (info["n_on_disk"], info["n_adopted"], info["n_to_fetch"]) == (2, 1, 0)
    assert info["started_at"].endswith("+00:00") and info["finished_at"] is None
    assert info["limit"] is None and info["tmag_max"] is None
    with JobRunner(run_dir.jobs_path) as runner:
        status = runner.status("sector")
    assert (status.total, status.pending) == (3, 3)
    assert read_provenance(run_dir).run_id == "smoke_t1"


def test_prepare_sector_run_orders_items_brightest_first_and_applies_the_filters(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    build_env(scfg, server, STARS, registered=list(STARS))
    first, _, _ = sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_all")
    conn = sqlite3.connect(first.jobs_path)
    try:
        order = [r[0] for r in conn.execute("SELECT tic_id FROM items ORDER BY rowid")]
    finally:
        conn.close()
    assert order == [TIC_DIP, TIC_BUMP, TIC_FLAT]
    _, _, n_limit = sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_lim", limit=2)
    _, _, n_tmag = sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_mag", tmag_max=9.5)
    _, _, n_tics = sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_tic", tics=[TIC_FLAT, 123])
    _, _, n_zero = sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_zero", limit=0)
    assert (n_limit, n_tmag, n_tics, n_zero) == (2, 2, 1, 0)


def test_prepare_sector_run_rejects_a_negative_limit_and_an_existing_run(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    build_env(scfg, server, STARS, registered=list(STARS))
    with pytest.raises(ValueError, match="non-negative"):
        sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_neg", limit=-1)
    sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_dup")
    with pytest.raises(FileExistsError):
        sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_dup")
    with pytest.raises(ValueError):
        sector.prepare_sector_run(SECTOR, scfg, run_id="bad/id")


def test_prepare_sector_run_leaves_out_missing_files_when_fetching_is_off(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    build_env(scfg, server, STARS, registered=[TIC_DIP])
    scfg.data.fetch_missing = False
    run_dir, _, n_items = sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_off")
    assert n_items == 1
    info = sector_json(run_dir)
    assert info["n_unavailable"] == 2 and info["n_to_fetch"] == 0


def test_prepare_sector_run_plans_on_demand_downloads_within_the_ceiling(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    build_env(scfg, server, STARS, registered=[TIC_DIP])
    scfg.data.max_auto_download_gb = 0.0025
    run_dir, _, n_items = sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_cap")
    info = sector_json(run_dir)
    assert n_items == 2
    assert (info["n_to_fetch"], info["n_over_ceiling"]) == (1, 1)
    assert info["fetch_estimate_mb"] == pytest.approx(2.0)
    blocked = notes(scfg, "download_blocked")
    assert len(blocked) == 1 and blocked[0].level == "action_needed"
    assert "solo fetch --sector 2" in blocked[0].message


def test_prepare_sector_run_plans_every_missing_file_under_a_generous_ceiling(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    env = build_env(scfg, server, STARS, registered=[TIC_DIP])
    run_dir, _, n_items = sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_gen")
    info = sector_json(run_dir)
    assert n_items == 3 and (info["n_to_fetch"], info["n_over_ceiling"]) == (2, 0)
    assert not env.path(TIC_BUMP).exists()
    assert total_hits() == 0
    assert notes(scfg) == []


def test_prepare_sector_run_without_the_drive_writes_nothing(
    scfg: SoloConfig, server: ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_env(scfg, server, STARS, registered=list(STARS))
    monkeypatch.setattr(guard, "_is_mounted", lambda anchor: False)
    with pytest.raises(DriveNotConnected):
        sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_gone")
    assert not (scfg.data.root / "runs" / "smoke_gone").exists()
    assert len(notes(scfg, "drive_required")) == 1


def write_config(cfg: SoloConfig, tmp_path: Path) -> dict[str, Any]:
    path = tmp_path / "run_config.yaml"
    path.write_text(cfg.to_yaml(), encoding="utf-8")
    return {"run_root": str(tmp_path), "config_path": str(path), "run_id": "r9"}


def item_for(env: Env, tic: int, *, on_disk: bool = True) -> JobItem:
    return JobItem(
        tic,
        SECTOR,
        {
            "file": str(env.path(tic)) if on_disk else "",
            "file_name": file_name(tic),
            "url": env.url(tic),
            "tmag": env.stars[tic][1],
            "camera": 1,
            "ccd": 2,
        },
    )


def test_process_star_returns_the_json_shape(
    scfg: SoloConfig, server: ThreadingHTTPServer, tmp_path: Path
) -> None:
    env = build_env(scfg, server, STARS, registered=list(STARS))
    params = write_config(scfg, tmp_path)
    outcome = sector.process_star(item_for(env, TIC_DIP), params)
    assert isinstance(outcome, ItemOutcome) and outcome.status == "done"
    result = outcome.result
    assert set(result) == {"star", "events", "inverted", "tier0", "timings"}
    json.dumps(result, allow_nan=False)
    star = result["star"]
    assert set(star) == set(sector.STAR_SCHEMA.names)
    assert star["tic_id"] == TIC_DIP and star["status"] == "ok" and star["error"] == ""
    assert star["tmag"] == 8.0 and star["camera"] == 1 and star["ccd"] == 2
    assert 5000 < star["n_usable"] <= star["n_cadences"]
    assert star["n_above"] >= 1 and star["n_events"] >= star["n_above"]
    assert star["baseline_d"] == pytest.approx(star["t_end"] - star["t_start"])
    assert star["crowdsap"] == pytest.approx(0.99) and star["teff_k"] == pytest.approx(5800.0)
    assert star["cdpp_1h_ppm"] > 0 and star["downloaded_bytes"] == 0
    events = [EventRecord.model_validate(e) for e in result["events"]]
    floor = min(scfg.calibration.snr_grid)
    assert all(e.above_threshold or e.snr_emp >= floor for e in events)
    assert sum(e.above_threshold for e in events) == star["n_above"]
    assert any(abs(e.t0 - DIP_T0) < 0.25 and e.above_threshold for e in events)
    inverted = [EventRecord.model_validate(e) for e in result["inverted"]]
    assert all(e.event_id.startswith("inv-") for e in inverted)
    assert star["n_inverted"] == len(inverted)
    tier0 = [VettingResult.model_validate(r) for r in result["tier0"]]
    above_ids = {e.event_id for e in events if e.above_threshold}
    assert tier0 and {r.event_id for r in tier0} == above_ids
    assert {r.tier for r in tier0} == {0}
    assert "sector_coincidence" not in {r.test for r in tier0}
    assert {"locate", "ingest", "search", "level1", "inverted", "tier0", "total"} <= set(
        result["timings"]
    )


def test_process_star_reports_a_star_without_usable_cadences_as_no_data(
    scfg: SoloConfig, server: ThreadingHTTPServer, tmp_path: Path
) -> None:
    stars = {TIC_EMPTY: ("empty", 9.0)}
    env = build_env(scfg, server, stars, registered=[TIC_EMPTY])
    outcome = sector.process_star(item_for(env, TIC_EMPTY), write_config(scfg, tmp_path))
    assert outcome.status == "done"
    assert outcome.result["star"]["status"] == "no_data"
    assert outcome.result["events"] == [] and outcome.result["tier0"] == []
    assert outcome.result["star"]["n_usable"] == 0


def test_process_star_records_a_corrupt_file_as_a_failure_instead_of_raising(
    scfg: SoloConfig, server: ThreadingHTTPServer, tmp_path: Path
) -> None:
    stars = {TIC_BROKEN: ("broken", 9.0)}
    env = build_env(scfg, server, stars, registered=[TIC_BROKEN])
    outcome = sector.process_star(item_for(env, TIC_BROKEN), write_config(scfg, tmp_path))
    assert outcome.status == "failed"
    assert "Traceback" in outcome.error and outcome.result == {}


def test_process_star_downloads_a_missing_file_on_demand(
    scfg: SoloConfig, server: ThreadingHTTPServer, tmp_path: Path
) -> None:
    env = build_env(scfg, server, STARS)
    outcome = sector.process_star(
        item_for(env, TIC_FLAT, on_disk=False), write_config(scfg, tmp_path)
    )
    assert outcome.status == "done"
    assert outcome.result["star"]["downloaded_bytes"] == len(star_bytes(TIC_FLAT, "flat", 10.0))
    assert env.path(TIC_FLAT).is_file()
    with Manifest(scfg.data.root) as manifest:
        assert manifest.lookup(
            tic_id=TIC_FLAT, sector=SECTOR, author="SPOC", cadence_s=120.0, product="lc"
        )
    assert len(notes(scfg, "download_started")) == 1


def test_process_star_with_fetching_off_fails_the_item_with_a_clear_message(
    scfg: SoloConfig, server: ThreadingHTTPServer, tmp_path: Path
) -> None:
    env = build_env(scfg, server, STARS)
    scfg.data.fetch_missing = False
    outcome = sector.process_star(
        item_for(env, TIC_FLAT, on_disk=False), write_config(scfg, tmp_path)
    )
    assert outcome.status == "failed" and "fetch_missing" in outcome.error
    assert total_hits() == 0


def test_process_star_lets_a_missing_drive_pause_the_job(
    scfg: SoloConfig,
    server: ThreadingHTTPServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = build_env(scfg, server, STARS, registered=[TIC_DIP])
    params = write_config(scfg, tmp_path)
    monkeypatch.setattr(guard, "_is_mounted", lambda anchor: False)
    with pytest.raises(DriveNotConnected) as caught:
        sector.process_star(item_for(env, TIC_BUMP, on_disk=False), params)
    assert "--run-id r9 --resume" in caught.value.resume_hint


def test_process_star_turns_a_blocked_download_into_a_pause(
    scfg: SoloConfig,
    server: ThreadingHTTPServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = build_env(scfg, server, STARS)
    monkeypatch.delenv("SOLO_DISK_FLOOR_GB", raising=False)  # the floor comes from the file here
    scfg.data.disk_floor_gb = 1.0e9
    params = write_config(scfg, tmp_path)
    with pytest.raises(DownloadPaused, match="disk_floor_gb") as caught:
        sector.process_star(item_for(env, TIC_BUMP, on_disk=False), params)
    assert isinstance(caught.value, DataRootUnavailable)
    assert total_hits() == 0 and not env.path(TIC_BUMP).exists()


def test_process_star_treats_a_read_error_with_the_drive_gone_as_a_pause(
    scfg: SoloConfig,
    server: ThreadingHTTPServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = build_env(scfg, server, STARS, registered=[TIC_DIP])
    params = write_config(scfg, tmp_path)

    def vanish(*args: object, **kwargs: object) -> None:
        monkeypatch.setattr(guard, "_is_mounted", lambda anchor: False)
        raise OSError("the drive went away")

    monkeypatch.setattr(sector, "analyze_star", vanish)
    with pytest.raises(DriveNotConnected):
        sector.process_star(item_for(env, TIC_DIP), params)


def test_process_star_evicts_the_file_when_streaming(
    scfg: SoloConfig, server: ThreadingHTTPServer, tmp_path: Path
) -> None:
    scfg.data.evict_after_use = True
    env = build_env(scfg, server, STARS, registered=[TIC_FLAT])
    outcome = sector.process_star(item_for(env, TIC_FLAT), write_config(scfg, tmp_path))
    assert outcome.status == "done"
    assert not env.path(TIC_FLAT).exists()


def test_process_star_reloads_a_changed_config_file(scfg: SoloConfig, tmp_path: Path) -> None:
    params = write_config(scfg, tmp_path)
    first = sector._config_for(params)
    assert sector._config_for(params) is first
    scfg.search.snr_threshold = 50.0
    stat = Path(params["config_path"]).stat()
    Path(params["config_path"]).write_text(scfg.to_yaml(), encoding="utf-8")
    os.utime(params["config_path"], ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    assert sector._config_for(params).search.snr_threshold == 50.0


def run_default_sector(cfg: SoloConfig, run_id: str, **kwargs: Any) -> RunDir:
    kwargs.setdefault("item_timeout_s", None)
    kwargs.setdefault("workers", 1)
    return sector.run_sector(SECTOR, cfg, run_id=run_id, **kwargs)


def test_run_sector_end_to_end_with_one_worker(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    stars = {**STARS, TIC_EMPTY: ("empty", 11.0)}
    build_env(scfg, server, stars, registered=list(stars))
    run_dir = run_default_sector(scfg, "smoke_e2e")
    for path in (
        run_dir.events_path,
        run_dir.events_inverted_path,
        run_dir.stars_path,
        run_dir.tier0_path,
        run_dir.sector_path,
    ):
        assert path.is_file(), path.name
    star_table = read_stars(run_dir)
    assert sorted(star_table.index) == sorted(stars)
    assert star_table.loc[TIC_EMPTY, "status"] == "no_data"
    assert all(star_table.loc[t, "status"] == "ok" for t in (TIC_DIP, TIC_BUMP, TIC_FLAT))
    events = read_events(run_dir.events_path)
    inverted = read_events(run_dir.events_inverted_path)
    assert near(events, DIP_T0) and {e.tic_id for e in near(events, DIP_T0)} == {TIC_DIP}
    assert {e.tic_id for e in near(inverted, DIP_T0)} == {TIC_BUMP}
    assert all(e.event_id.startswith("inv-") for e in inverted)
    assert all(e.run_id == "smoke_e2e" for e in events)
    tier0 = read_vetting(run_dir.tier0_path)
    above_ids = {e.event_id for e in events if e.above_threshold}
    assert tier0 and {r.event_id for r in tier0} == above_ids
    info = sector_json(run_dir)
    counts = info["counts"]
    assert counts["n_items"] == 4 and counts["n_done"] == 4 and counts["n_failed"] == 0
    assert (counts["n_ok"], counts["n_no_data"], counts["n_pending"]) == (3, 1, 0)
    assert counts["n_stars"] == 4 and counts["n_bad_rows"] == 0
    assert counts["n_events"] == len(events) and counts["n_inverted"] == len(inverted)
    assert counts["n_above"] == len(above_ids)
    assert counts["n_tier0"] == len(tier0)
    assert info["finished_at"] and info["wall_s"] > 0 and info["paused"] is False
    assert {"ingest", "search", "inverted", "tier0"} <= set(info["stage_seconds"])
    assert int(star_table["n_events"].sum()) == len(events)
    assert int(star_table["n_above"].sum()) == counts["n_above"]
    assert int(star_table["n_inverted_above"].sum()) == counts["n_inverted_above"]
    record = read_provenance(run_dir)
    assert record.status == "done" and record.stages[-1].stage == "sector"
    assert pq.read_schema(str(run_dir.events_path)).metadata[b"run_id"] == b"smoke_e2e"


def test_run_sector_resume_skips_done_items(
    scfg: SoloConfig, server: ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_env(scfg, server, STARS, registered=list(STARS))
    run_dir, job_id, _ = sector.prepare_sector_run(SECTOR, scfg, run_id="smoke_resume")
    with JobRunner(run_dir.jobs_path, item_timeout_s=None, workers=1) as runner:
        runner.run(job_id, limit=1)
    assert sorted(v[0] for v in item_states(run_dir).values()) == ["done", "pending", "pending"]
    seen: list[int] = []
    real = sector.process_star

    def counting(item: JobItem, params: dict[str, Any]) -> ItemOutcome:
        seen.append(item.tic_id)
        return real(item, params)

    monkeypatch.setattr(sector, "process_star", counting)
    sector.run_sector(
        SECTOR, scfg, run_id="smoke_resume", workers=1, resume=True, item_timeout_s=None
    )
    assert sorted(seen) == [TIC_BUMP, TIC_FLAT]
    assert all(v[0] == "done" for v in item_states(run_dir).values())
    assert len(read_stars(run_dir)) == 3
    again = seen.copy()
    sector.run_sector(
        SECTOR, scfg, run_id="smoke_resume", workers=1, resume=True, item_timeout_s=None
    )
    assert seen == again
    info = sector_json(run_dir)
    assert info["counts"]["n_done"] == 3
    assert [c["n_processed"] for c in info["calls"]] == [2, 0]
    assert all(c["resume"] for c in info["calls"])
    assert info["items_per_min"] == info["calls"][0]["items_per_min"]


def test_run_sector_resume_requires_a_run_id_and_the_matching_sector(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    build_env(scfg, server, STARS, registered=list(STARS))
    with pytest.raises(ValueError, match="run id"):
        sector.run_sector(SECTOR, scfg, resume=True, workers=1, item_timeout_s=None)
    run_default_sector(scfg, "smoke_sec", limit=1)
    with pytest.raises(ValueError, match="belongs to Sector 2"):
        sector.run_sector(5, scfg, run_id="smoke_sec", resume=True, workers=1, item_timeout_s=None)
    with pytest.raises(FileNotFoundError):
        sector.run_sector(
            SECTOR, scfg, run_id="smoke_none", resume=True, workers=1, item_timeout_s=None
        )


def test_run_sector_records_a_broken_file_and_finishes_the_rest(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    stars = {TIC_DIP: ("dip", 8.0), TIC_BROKEN: ("broken", 9.0), TIC_FLAT: ("flat", 10.0)}
    build_env(scfg, server, stars, registered=list(stars))
    run_dir = run_default_sector(scfg, "smoke_broken")
    table = read_stars(run_dir)
    assert table.loc[TIC_BROKEN, "status"] == "failed" and table.loc[TIC_BROKEN, "error"]
    assert table.loc[TIC_DIP, "status"] == "ok" and table.loc[TIC_FLAT, "status"] == "ok"
    counts = sector_json(run_dir)["counts"]
    assert counts["n_failed"] == 1 and counts["n_ok"] == 2 and counts["n_pending"] == 0
    assert item_states(run_dir)[TIC_BROKEN] == ("failed", 2)
    assert read_provenance(run_dir).status == "done"


def test_run_sector_pauses_when_the_drive_goes_away_and_resumes_afterwards(
    scfg: SoloConfig, server: ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_env(scfg, server, STARS, registered=list(STARS))
    real = sector.process_star
    calls: list[int] = []

    def flaky(item: JobItem, params: dict[str, Any]) -> ItemOutcome:
        calls.append(item.tic_id)
        if len(calls) == 2:
            raise DriveNotConnected("the drive is gone", label="Elements", root=Path("D:/x"))
        return real(item, params)

    monkeypatch.setattr(sector, "process_star", flaky)
    run_dir = run_default_sector(scfg, "smoke_pause")
    info = sector_json(run_dir)
    assert info["paused"] is True and "the drive is gone" in info["pause_reason"]
    assert info["finished_at"] is None and info["counts"]["n_pending"] == 2
    assert info["counts"]["n_done"] == 1 and info["counts"]["n_failed"] == 0
    states = item_states(run_dir)
    assert sorted(v[0] for v in states.values()) == ["done", "pending", "pending"]
    assert all(v[1] == 0 for v in states.values())
    paused = notes(scfg, "job_paused")
    assert len(paused) == 1 and paused[0].level == "action_needed"
    assert "--run-id smoke_pause --resume" in paused[0].message
    assert read_provenance(run_dir).status == "running"
    monkeypatch.setattr(sector, "process_star", real)
    sector.run_sector(
        SECTOR, scfg, run_id="smoke_pause", workers=1, resume=True, item_timeout_s=None
    )
    info = sector_json(run_dir)
    assert info["paused"] is False and info["counts"]["n_done"] == 3
    assert info["finished_at"] and len(read_stars(run_dir)) == 3


def test_run_sector_pauses_at_the_disk_floor_without_failing_items_and_resumes(
    scfg: SoloConfig, server: ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = build_env(scfg, server, STARS, registered=[TIC_DIP])
    monkeypatch.delenv("SOLO_DISK_FLOOR_GB", raising=False)  # the floor comes from the file here
    scfg.data.disk_floor_gb = 1.0e9
    run_dir = run_default_sector(scfg, "smoke_floor")
    info = sector_json(run_dir)
    assert info["paused"] is True and "disk_floor_gb" in info["pause_reason"]
    assert info["counts"]["n_done"] == 1 and info["counts"]["n_failed"] == 0
    assert info["counts"]["n_pending"] == 2 and info["finished_at"] is None
    assert all(v[1] == 0 for v in item_states(run_dir).values())
    assert total_hits() == 0 and not env.path(TIC_BUMP).exists()
    assert len(notes(scfg, "disk_low")) == 1
    paused = notes(scfg, "job_paused")
    assert len(paused) == 1 and "--run-id smoke_floor --resume" in paused[0].message
    scfg.data.disk_floor_gb = 0.0
    stamp = run_dir.config_path.stat().st_mtime_ns
    run_dir.config_path.write_text(scfg.to_yaml(), encoding="utf-8")
    os.utime(run_dir.config_path, ns=(stamp + 5_000_000_000, stamp + 5_000_000_000))
    sector.run_sector(
        SECTOR, scfg, run_id="smoke_floor", workers=1, resume=True, item_timeout_s=None
    )
    info = sector_json(run_dir)
    assert info["paused"] is False and info["counts"]["n_done"] == 3
    assert env.path(TIC_BUMP).is_file() and env.path(TIC_FLAT).is_file()
    assert len(read_stars(run_dir)) == 3


def test_run_sector_fetches_missing_stars_on_demand_and_updates_the_manifest_subset(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    env = build_env(scfg, server, STARS, registered=[TIC_DIP])
    run_dir = run_default_sector(scfg, "smoke_fetch")
    table = read_stars(run_dir)
    assert table.loc[TIC_DIP, "downloaded_bytes"] == 0
    assert (
        table.loc[TIC_BUMP, "downloaded_bytes"] > 0 and table.loc[TIC_FLAT, "downloaded_bytes"] > 0
    )
    assert sector_json(run_dir)["counts"]["n_downloaded"] == 2
    assert env.path(TIC_BUMP).is_file() and env.path(TIC_FLAT).is_file()
    subset = pd.read_parquet(run_dir.manifest_subset_path)
    assert sorted(subset["tic_id"].tolist()) == sorted(STARS)
    assert total_hits() == 2
    assert len(notes(scfg, "download_started")) == 1
    assert len(notes(scfg, "download_finished")) == 1


def test_run_sector_streaming_evicts_every_processed_file(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    scfg.data.evict_after_use = True
    env = build_env(scfg, server, STARS, registered=list(STARS))
    run_default_sector(scfg, "smoke_stream")
    assert not any(env.path(t).exists() for t in STARS)


def test_run_sector_with_a_cache_limit_keeps_the_files_of_failed_stars(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    scfg.data.max_cache_gb = 1.0e-6
    stars = {TIC_DIP: ("dip", 8.0), TIC_BROKEN: ("broken", 9.0)}
    env = build_env(scfg, server, stars, registered=list(stars))
    run_default_sector(scfg, "smoke_cache")
    assert env.path(TIC_BROKEN).exists()
    assert not env.path(TIC_DIP).exists()


def test_run_sector_runs_in_worker_processes(scfg: SoloConfig, server: ThreadingHTTPServer) -> None:
    stars = {TIC_DIP: ("dip", 8.0), TIC_FLAT: ("flat", 10.0)}
    build_env(scfg, server, stars, registered=list(stars))
    run_dir = sector.run_sector(SECTOR, scfg, run_id="smoke_pool", workers=2)
    table = read_stars(run_dir)
    assert sorted(table.index) == sorted(stars) and set(table["status"]) == {"ok"}
    info = sector_json(run_dir)
    assert info["workers"] == 2 and info["counts"]["n_done"] == 2
    assert near(read_events(run_dir.events_path), DIP_T0)


def seed_results(run_dir: RunDir, n: int) -> None:
    star: dict[str, Any] = dict.fromkeys(sector.STAR_SCHEMA.names)
    star.update(sector=SECTOR, status="ok", error="", n_events=0, n_above=0)
    with JobRunner(run_dir.jobs_path) as runner:
        runner.submit(
            "sector",
            [JobItem(1000 + i, SECTOR, {}) for i in range(n)],
            "solo.sector:process_star",
            {"run_root": "", "config_path": "", "run_id": ""},
            job_id="sector",
        )
    conn = sqlite3.connect(run_dir.jobs_path)
    try:
        for i in range(n):
            result = {
                "star": {**star, "tic_id": 1000 + i, "file_name": f"f{i}.fits"},
                "events": [],
                "inverted": [],
                "tier0": [],
                "timings": {"search": 1.0},
            }
            conn.execute(
                "UPDATE items SET state = 'done', result_json = ? WHERE tic_id = ?",
                (json.dumps(result), 1000 + i),
            )
        conn.commit()
    finally:
        conn.close()


def test_collect_sector_streams_many_results_in_chunks(
    scfg: SoloConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sector, "ROW_CHUNK", 7)
    run_dir = RunDir.create(scfg.data.root, "smoke_many")
    seed_results(run_dir, 60)
    counts = sector.collect_sector(run_dir, scfg)
    assert counts["n_stars"] == 60 and counts["n_done"] == 60 and counts["n_ok"] == 60
    table = pq.ParquetFile(str(run_dir.stars_path))
    assert table.metadata.num_rows == 60 and table.metadata.num_row_groups >= 8
    assert pq.ParquetFile(str(run_dir.events_path)).metadata.num_rows == 0
    assert read_events(run_dir.events_path) == []
    assert sector_json(run_dir)["stage_seconds"]["search"] == pytest.approx(60.0)
    leftovers = [p.name for p in run_dir.root.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_collect_sector_counts_a_malformed_event_instead_of_crashing(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    stars = {TIC_DIP: ("dip", 8.0), TIC_FLAT: ("flat", 10.0)}
    build_env(scfg, server, stars, registered=list(stars))
    run_dir = run_default_sector(scfg, "smoke_bad")
    good = len(read_events(run_dir.events_path))
    assert good >= 1
    conn = sqlite3.connect(run_dir.jobs_path)
    try:
        raw = json.loads(
            conn.execute("SELECT result_json FROM items WHERE tic_id = ?", (TIC_DIP,)).fetchone()[0]
        )
        raw["events"][0]["depth_err_ppm"] = None
        conn.execute(
            "UPDATE items SET result_json = ? WHERE tic_id = ?", (json.dumps(raw), TIC_DIP)
        )
        conn.commit()
    finally:
        conn.close()
    counts = sector.collect_sector(run_dir, scfg)
    assert counts["n_bad_rows"] == 1
    assert len(read_events(run_dir.events_path)) == good - 1


def test_collect_sector_includes_failed_items_with_their_error(
    scfg: SoloConfig, server: ThreadingHTTPServer
) -> None:
    stars = {TIC_BROKEN: ("broken", 9.0)}
    build_env(scfg, server, stars, registered=[TIC_BROKEN])
    run_dir = run_default_sector(scfg, "smoke_failed")
    table = read_stars(run_dir)
    assert list(table.index) == [TIC_BROKEN]
    assert table.loc[TIC_BROKEN, "status"] == "failed"
    assert pd.isna(table.loc[TIC_BROKEN, "n_usable"])


def test_star_directory_matches_the_bulk_layout(scfg: SoloConfig) -> None:
    assert sector.star_directory(scfg, 2) == scfg.data.root / "cache" / "bulk" / "s0002"
    assert sector.star_directory(scfg, 2) == bulk.bulk_dir(scfg, 2)


def test_worker_path_is_importable_by_the_job_runner() -> None:
    from solo.jobs import resolve_worker

    assert resolve_worker(sector.WORKER) is sector.process_star
    assert sector.JOB_ID == "sector"


def test_progress_reporter_logs_throughput_and_eta(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        sector, "log", SimpleNamespace(info=lambda event, **kw: captured.append((event, kw)))
    )
    report = sector._progress_reporter(2, 0, time.monotonic() - 60.0)
    report(JobSummary("sector", "sector", 10, 4, 0, 0, 6, 0, 60.0))
    event, fields = captured[0]
    assert event == "sector.progress"
    assert fields["done"] == 4 and fields["pending"] == 6
    assert fields["items_per_min"] == pytest.approx(4.0, rel=0.05)
    assert fields["eta_min"] == pytest.approx(1.5, rel=0.05)
