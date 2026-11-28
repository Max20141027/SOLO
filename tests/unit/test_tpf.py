from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import requests
from astropy.io import fits
from solo.config import SoloConfig
from solo.data import bulk, guard, tpf
from solo.data.cache import Manifest
from solo.data.guard import DownloadBlocked, DownloadSession, DriveNotConnected, DriveStatus
from solo.notify import read_notifications

RA_OBJ = 80.1059539782895
DEC_OBJ = -59.8953809994244
PIXEL_SCALE = 21.0
FULL_COLUMNS = (
    "TIME",
    "TIMECORR",
    "CADENCENO",
    "RAW_CNTS",
    "FLUX",
    "FLUX_ERR",
    "FLUX_BKG",
    "FLUX_BKG_ERR",
    "QUALITY",
    "POS_CORR1",
    "POS_CORR2",
)
SHORT_COLUMNS = ("TIME", "FLUX", "FLUX_ERR", "QUALITY")


def tpf_file_name(tic: int, sector: int = 2) -> str:
    return f"tess2018234235059-s{sector:04d}-{tic:016d}-0121-s_tp.fits"


def build_tpf_file(
    path: Path,
    *,
    tic: int = 309792357,
    sector: int = 2,
    n: int = 24,
    ny: int = 7,
    nx: int = 6,
    columns: tuple[str, ...] = FULL_COLUMNS,
    pc: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
    with_wcs: bool = True,
    pixels_position: bool = True,
    crpix: tuple[float, float] = (3.4, 4.1),
) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    time = 1354.0 + 2.0 / 1440.0 * np.arange(n)
    flux = rng.normal(100.0, 5.0, (n, ny, nx)).astype(np.float32)
    flux_err = np.full((n, ny, nx), 5.0, dtype=np.float32)
    quality = np.zeros(n, dtype=np.int32)
    flux[3, 2, 2] = np.nan
    flux[10] = np.nan
    time[5] = np.nan
    quality[7] = 128
    quality[8] = 4096
    arrays: dict[str, Any] = {
        "TIME": ("D", None, time),
        "TIMECORR": ("E", None, np.zeros(n, dtype=np.float32)),
        "CADENCENO": ("J", None, np.arange(n, dtype=np.int32)),
        "RAW_CNTS": ("J", (nx, ny), np.zeros((n, ny, nx), dtype=np.int32)),
        "FLUX": ("E", (nx, ny), flux),
        "FLUX_ERR": ("E", (nx, ny), flux_err),
        "FLUX_BKG": ("E", (nx, ny), np.zeros((n, ny, nx), dtype=np.float32)),
        "FLUX_BKG_ERR": ("E", (nx, ny), np.ones((n, ny, nx), dtype=np.float32)),
        "QUALITY": ("J", None, quality),
        "POS_CORR1": ("E", None, np.zeros(n, dtype=np.float32)),
        "POS_CORR2": ("E", None, np.zeros(n, dtype=np.float32)),
    }
    cols = []
    for name in columns:
        code, dims, data = arrays[name]
        if dims is None:
            cols.append(fits.Column(name=name, format=code, array=data))
        else:
            cols.append(
                fits.Column(
                    name=name, format=f"{nx * ny}{code}", dim=f"({dims[0]},{dims[1]})", array=data
                )
            )
    pixels = fits.BinTableHDU.from_columns(cols, name="PIXELS")
    number = columns.index("FLUX") + 1
    header = pixels.header
    header["1CRV" + f"{number}P"] = 868
    header["2CRV" + f"{number}P"] = 1582
    if pixels_position:
        header["RA_OBJ"] = RA_OBJ
        header["DEC_OBJ"] = DEC_OBJ
    if with_wcs:
        cdelt = PIXEL_SCALE / 3600.0
        header[f"1CTYP{number}"] = "RA---TAN"
        header[f"2CTYP{number}"] = "DEC--TAN"
        header[f"1CRPX{number}"] = crpix[0]
        header[f"2CRPX{number}"] = crpix[1]
        header[f"1CRVL{number}"] = RA_OBJ
        header[f"2CRVL{number}"] = DEC_OBJ
        header[f"1CUNI{number}"] = "deg"
        header[f"2CUNI{number}"] = "deg"
        header[f"1CDLT{number}"] = -cdelt
        header[f"2CDLT{number}"] = cdelt
        header[f"11PC{number}"] = pc[0]
        header[f"12PC{number}"] = pc[1]
        header[f"21PC{number}"] = pc[2]
        header[f"22PC{number}"] = pc[3]
    primary = fits.PrimaryHDU()
    primary.header["TICID"] = tic
    primary.header["SECTOR"] = sector
    primary.header["CAMERA"] = 4
    primary.header["CCD"] = 1
    primary.header["RA_OBJ"] = RA_OBJ - 4.7e-4
    primary.header["DEC_OBJ"] = DEC_OBJ + 1.0e-4
    aperture = np.ones((ny, nx), dtype=np.int32)
    aperture[2:5, 2:4] |= 2
    aperture[0, 0] |= 4 | 8
    aperture_hdu = fits.ImageHDU(aperture, name="APERTURE")
    fits.HDUList([primary, pixels, aperture_hdu]).writeto(path, overwrite=True)
    return {
        "time": time,
        "flux": flux,
        "flux_err": flux_err,
        "quality": quality,
        "aperture": (aperture & 2) > 0,
    }


class Handler(BaseHTTPRequestHandler):
    routes: ClassVar[dict[str, bytes]] = {}
    fail_first: ClassVar[dict[str, int]] = {}
    hits: ClassVar[dict[str, int]] = {}
    lock: ClassVar[threading.Lock] = threading.Lock()

    def log_message(self, *args: object) -> None:
        return

    def do_GET(self) -> None:
        path = self.path
        with self.lock:
            self.hits[path] = self.hits.get(path, 0) + 1
            failing = self.fail_first.get(path, 0) >= self.hits[path]
        if failing:
            self.send_response(503)
            self.end_headers()
            return
        body = self.routes.get(path)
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
    Handler.fail_first = {}
    Handler.hits = {}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def base_url(httpd: ThreadingHTTPServer) -> str:
    return f"http://127.0.0.1:{httpd.server_address[1]}"


def publish(httpd: ThreadingHTTPServer, tics: list[int], tmp_path: Path) -> str:
    root = base_url(httpd)
    lines = ["#!/bin/sh"]
    for tic in tics:
        name = tpf_file_name(tic)
        source = tmp_path / f"served_{tic}.fits"
        build_tpf_file(source, tic=tic)
        Handler.routes[f"/files/{name}"] = source.read_bytes()
        lines.append(f"curl -C - -L -o {name} {root}/files/{name}")
    Handler.routes["/script.sh"] = ("\n".join(lines) + "\n").encode()
    return f"{root}/script.sh"


class ForbiddenSession(requests.Session):
    def request(self, *args: Any, **kwargs: Any) -> requests.Response:
        raise AssertionError("network access is not allowed here")


def text_response(text: str, status: int = 200) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.encoding = "utf-8"
    response._content = text.encode("utf-8")
    return response


class ScriptedSession(requests.Session):
    def __init__(self, steps: list[Callable[[], requests.Response] | Exception]) -> None:
        super().__init__()
        self.steps = steps
        self.calls = 0
        self.close_count = 0

    def get(self, url: str | bytes, **kwargs: Any) -> requests.Response:  # type: ignore[override]
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        return step()

    def close(self) -> None:
        self.close_count += 1
        super().close()


class TrackedSession(requests.Session):
    created: ClassVar[list[TrackedSession]] = []

    def __init__(self) -> None:
        super().__init__()
        self.close_count = 0
        TrackedSession.created.append(self)

    def close(self) -> None:
        self.close_count += 1
        super().close()


def test_read_tpf_returns_detached_float64_arrays(tmp_path: Path) -> None:
    path = tmp_path / "stamp.fits"
    truth = build_tpf_file(path)
    data = tpf.read_tpf(path)
    assert (data.tic_id, data.sector, data.camera, data.ccd) == (309792357, 2, 4, 1)
    assert data.time.dtype == np.float64 and data.flux.dtype == np.float64
    assert data.flux_err.dtype == np.float64
    assert data.flux.shape == (24, 7, 6) and data.flux_err.shape == (24, 7, 6)
    assert data.aperture.shape == (7, 6) and data.aperture.dtype == bool
    np.testing.assert_array_equal(data.time, truth["time"])
    np.testing.assert_allclose(data.flux, truth["flux"].astype(np.float64), equal_nan=True)
    np.testing.assert_allclose(data.flux_err, truth["flux_err"].astype(np.float64))
    np.testing.assert_array_equal(data.quality, truth["quality"])
    for array in (data.time, data.flux, data.flux_err, data.quality, data.aperture):
        assert array.flags.writeable and not isinstance(array.base, np.memmap)
    path.unlink()
    assert not path.exists()
    np.testing.assert_allclose(data.flux, truth["flux"].astype(np.float64), equal_nan=True)


def test_read_tpf_keeps_nan_pixels_and_flagged_cadences(tmp_path: Path) -> None:
    path = tmp_path / "stamp.fits"
    build_tpf_file(path)
    data = tpf.read_tpf(path)
    assert np.isnan(data.flux[3, 2, 2])
    assert np.isfinite(data.flux[3]).sum() == 7 * 6 - 1
    assert np.isnan(data.flux[10]).all()
    assert np.isnan(data.time[5])
    assert data.quality[7] == 128 and data.quality[8] == 4096
    assert (data.quality != 0).sum() == 2
    assert data.flux.shape[0] == data.time.size == data.quality.size == 24


def test_aperture_uses_only_the_optimal_aperture_bit(tmp_path: Path) -> None:
    path = tmp_path / "stamp.fits"
    truth = build_tpf_file(path)
    data = tpf.read_tpf(path)
    np.testing.assert_array_equal(data.aperture, truth["aperture"])
    assert int(data.aperture.sum()) == 6
    assert not data.aperture[0, 0]
    assert data.aperture[2:5, 2:4].all()


def test_wcs_and_target_position_come_from_the_pixels_header(tmp_path: Path) -> None:
    path = tmp_path / "stamp.fits"
    build_tpf_file(path, crpix=(3.4, 4.1))
    data = tpf.read_tpf(path)
    assert data.ra_deg == pytest.approx(RA_OBJ, abs=1e-12)
    assert data.dec_deg == pytest.approx(DEC_OBJ, abs=1e-12)
    assert (data.column0, data.row0) == (868, 1582)
    assert data.pixel_scale_arcsec == pytest.approx(PIXEL_SCALE, rel=1e-9)
    sky = data.wcs.wcs_pix2world(np.array([[2.4, 3.1]]), 0)
    assert sky[0, 0] == pytest.approx(RA_OBJ, abs=1e-9)
    assert sky[0, 1] == pytest.approx(DEC_OBJ, abs=1e-9)
    pixel = data.wcs.wcs_world2pix(np.array([[data.ra_deg, data.dec_deg]]), 0)
    np.testing.assert_allclose(pixel, [[2.4, 3.1]], atol=1e-8)


def test_wcs_round_trip_with_rotated_tan_solution(tmp_path: Path) -> None:
    path = tmp_path / "stamp.fits"
    angle = np.radians(30.0)
    pc = (np.cos(angle), -np.sin(angle), np.sin(angle), np.cos(angle))
    build_tpf_file(path, pc=pc)
    data = tpf.read_tpf(path)
    pixels = np.array([[0.0, 0.0], [5.0, 6.0], [2.4, 3.1], [3.0, 1.0]])
    back = data.wcs.wcs_world2pix(data.wcs.wcs_pix2world(pixels, 0), 0)
    np.testing.assert_allclose(back, pixels, atol=1e-8)
    origin = data.wcs.wcs_pix2world(np.array([[2.4, 3.1], [3.4, 3.1], [2.4, 4.1]]), 0)
    dec0 = np.radians(origin[0, 1])
    for k in (1, 2):
        d_ra = (origin[k, 0] - origin[0, 0]) * np.cos(dec0)
        d_dec = origin[k, 1] - origin[0, 1]
        assert np.hypot(d_ra, d_dec) * 3600.0 == pytest.approx(PIXEL_SCALE, rel=1e-4)
    d_ra_col = (origin[1, 0] - origin[0, 0]) * np.cos(dec0)
    d_dec_col = origin[1, 1] - origin[0, 1]
    assert np.degrees(np.arctan2(d_dec_col, -d_ra_col)) == pytest.approx(30.0, abs=0.02)


def test_flux_column_position_is_discovered_from_the_header(tmp_path: Path) -> None:
    path = tmp_path / "short.fits"
    build_tpf_file(path, columns=SHORT_COLUMNS, crpix=(1.5, 2.5))
    data = tpf.read_tpf(path)
    assert data.wcs.wcs.crpix.tolist() == [1.5, 2.5]
    assert (data.column0, data.row0) == (868, 1582)
    assert data.flux.shape == (24, 7, 6)


def test_position_falls_back_to_the_reference_value_not_the_uncorrected_primary(
    tmp_path: Path,
) -> None:
    path = tmp_path / "stamp.fits"
    build_tpf_file(path, pixels_position=False)
    data = tpf.read_tpf(path)
    assert data.ra_deg == pytest.approx(RA_OBJ, abs=1e-12)
    assert data.dec_deg == pytest.approx(DEC_OBJ, abs=1e-12)
    assert abs(data.ra_deg - (RA_OBJ - 4.7e-4)) > 1e-4
    with fits.open(path, mode="update") as hdul:
        for key in ("RA_OBJ", "DEC_OBJ"):
            del hdul[0].header[key]
    data = tpf.read_tpf(path)
    assert data.ra_deg == pytest.approx(RA_OBJ, abs=1e-12)
    assert data.dec_deg == pytest.approx(DEC_OBJ, abs=1e-12)


def test_missing_wcs_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "stamp.fits"
    build_tpf_file(path, with_wcs=False)
    with pytest.raises(ValueError, match="1CTYP5"):
        tpf.read_tpf(path)


def test_parse_script_keeps_only_target_pixel_files() -> None:
    text = (
        "#!/bin/sh\n"
        f"curl -C - -L -o {tpf_file_name(11)} https://example.org/a\n"
        "curl -C - -L -o tess2018234235059-s0002-0000000000000022-0121-s_lc.fits https://example.org/lc\n"
        f"curl -C - -L -o {tpf_file_name(33)} https://example.org/c\n"
        f"curl -C - -L -o {tpf_file_name(33)} https://example.org/c-duplicate\n"
        "curl -C - -L -o strange_tp.fits https://example.org/strange\n"
        "echo done\n"
    )
    frame = tpf.parse_tpf_script(text)
    assert list(frame.columns) == ["tic_id", "sector", "file_name", "url"]
    assert list(frame["tic_id"]) == [11, 33]
    assert list(frame["url"]) == ["https://example.org/a", "https://example.org/c"]
    assert frame["tic_id"].dtype == np.int64 and frame["sector"].dtype == np.int64
    assert tpf.parse_tpf_script("nothing here").empty


def test_index_is_parsed_cached_and_refreshable(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11, 22], tmp_path)
    frame = tpf.tpf_file_index(2, cfg, script_url=url)
    assert list(frame["tic_id"]) == [11, 22]
    assert set(frame["sector"]) == {2}
    assert (bulk.tables_dir(cfg) / "tesscurl_s0002_tp.sh").is_file()
    assert Handler.hits["/script.sh"] == 1
    again = tpf.tpf_file_index(2, cfg, session=ForbiddenSession(), script_url=url)
    assert again.equals(frame)
    tpf.tpf_file_index(2, cfg, script_url=url, refresh=True)
    assert Handler.hits["/script.sh"] == 2
    assert not list(bulk.tables_dir(cfg).glob("*.part"))
    assert not list(bulk.tables_dir(cfg).glob("*.tmp"))


def test_index_ignores_other_sectors_and_does_not_cache_empty_scripts(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    root = base_url(server)
    other = tpf_file_name(5, sector=3)
    Handler.routes["/mixed.sh"] = f"curl -o {other} {root}/x\n".encode()
    Handler.routes["/header_only.sh"] = b"#!/bin/sh\n"
    mixed = tpf.tpf_file_index(2, cfg, script_url=f"{root}/mixed.sh")
    assert mixed.empty
    empty = tpf.tpf_file_index(4, cfg, script_url=f"{root}/header_only.sh")
    assert empty.empty
    assert not (bulk.tables_dir(cfg) / "tesscurl_s0004_tp.sh").exists()


def test_index_retries_with_backoff_then_gives_up(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11], tmp_path)
    Handler.fail_first["/script.sh"] = 2
    delays: list[float] = []
    frame = tpf.tpf_file_index(2, cfg, script_url=url, sleep=delays.append)
    assert list(frame["tic_id"]) == [11]
    assert delays == [cfg.data.retry_base_s, cfg.data.retry_base_s * 2]
    Handler.fail_first["/script.sh"] = 1000
    delays.clear()
    with pytest.raises(bulk.BulkDownloadError):
        tpf.tpf_file_index(2, cfg, script_url=url, refresh=True, sleep=delays.append)
    assert len(delays) == cfg.data.retry_max


def test_fetch_downloads_registers_and_then_skips_the_network(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11, 22], tmp_path)
    index = tpf.tpf_file_index(2, cfg, script_url=url)
    with Manifest(cfg.data.root) as manifest:
        path = tpf.fetch_tpf(22, 2, cfg, manifest, index=index)
        assert path.parent == tpf.tpf_dir(cfg, 2)
        assert path.name == tpf_file_name(22)
        assert bulk.looks_like_fits(path)
        entry = manifest.lookup(tic_id=22, sector=2, author="SPOC", cadence_s=120.0, product="tp")
        assert entry is not None and Path(entry.path) == path.resolve()
        assert entry.source == "MAST"
        hits = dict(Handler.hits)
        again = tpf.fetch_tpf(22, 2, cfg, manifest, session=ForbiddenSession())
        assert again == path.resolve()
        assert Handler.hits == hits
        assert tpf.read_tpf(path).tic_id == 22
    assert not list(tpf.tpf_dir(cfg, 2).glob("*.part"))


def test_fetch_adopts_an_existing_file_without_downloading(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11], tmp_path)
    index = tpf.tpf_file_index(2, cfg, script_url=url)
    build_tpf_file(tpf.tpf_dir(cfg, 2) / tpf_file_name(11), tic=11)
    with Manifest(cfg.data.root) as manifest:
        path = tpf.fetch_tpf(11, 2, cfg, manifest, index=index, session=ForbiddenSession())
        assert (
            manifest.lookup(tic_id=11, sector=2, author="SPOC", cadence_s=120.0, product="tp")
            is not None
        )
    assert path.is_file()
    assert Handler.hits.get(f"/files/{tpf_file_name(11)}", 0) == 0


def test_fetch_unknown_tic_raises_lookup_error(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11], tmp_path)
    index = tpf.tpf_file_index(2, cfg, script_url=url)
    with Manifest(cfg.data.root) as manifest:
        with pytest.raises(LookupError):
            tpf.fetch_tpf(999, 2, cfg, manifest, index=index)
        with pytest.raises(LookupError):
            tpf.fetch_tpf(11, 3, cfg, manifest, index=index)


def test_fetch_retries_transient_errors_and_rejects_non_fits(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11, 22], tmp_path)
    index = tpf.tpf_file_index(2, cfg, script_url=url)
    Handler.fail_first[f"/files/{tpf_file_name(11)}"] = 2
    Handler.routes[f"/files/{tpf_file_name(22)}"] = b"<html>busy</html>".ljust(2880 * 4, b" ")
    delays: list[float] = []
    with Manifest(cfg.data.root) as manifest:
        path = tpf.fetch_tpf(11, 2, cfg, manifest, index=index, sleep=delays.append)
        assert bulk.looks_like_fits(path)
        assert delays == [cfg.data.retry_base_s, cfg.data.retry_base_s * 2]
        with pytest.raises(bulk.BulkDownloadError):
            tpf.fetch_tpf(22, 2, cfg, manifest, index=index, sleep=lambda _: None)
        assert (
            manifest.lookup(tic_id=22, sector=2, author="SPOC", cadence_s=120.0, product="tp")
            is None
        )
    assert not (tpf.tpf_dir(cfg, 2) / tpf_file_name(22)).exists()
    assert not list(tpf.tpf_dir(cfg, 2).glob("*.part"))


def test_a_maintenance_page_is_a_retriable_failure_not_a_missing_file(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    root = base_url(server)
    Handler.routes["/page.sh"] = b"<html><body>The archive is down for maintenance</body></html>"
    delays: list[float] = []
    with pytest.raises(bulk.BulkDownloadError, match="not a download script"):
        tpf.tpf_file_index(4, cfg, script_url=f"{root}/page.sh", sleep=delays.append)
    assert Handler.hits["/page.sh"] == cfg.data.retry_max + 1
    assert len(delays) == cfg.data.retry_max
    assert not (bulk.tables_dir(cfg) / "tesscurl_s0004_tp.sh").exists()
    fetch_delays: list[float] = []
    with Manifest(cfg.data.root) as manifest:
        with pytest.raises(bulk.BulkDownloadError):
            tpf.fetch_tpf(
                11,
                4,
                cfg,
                manifest,
                session=ScriptedSession([lambda: text_response("<html>busy</html>")]),
                sleep=fetch_delays.append,
            )
    assert len(fetch_delays) == cfg.data.retry_max


def test_a_maintenance_page_that_clears_up_is_retried_until_the_script_arrives(
    cfg: SoloConfig, tmp_path: Path
) -> None:
    script = f"#!/bin/sh\ncurl -C - -L -o {tpf_file_name(11)} https://example.org/a\n"
    session = ScriptedSession(
        [
            lambda: text_response("<!DOCTYPE html><title>503</title>"),
            lambda: text_response(""),
            lambda: text_response(script),
        ]
    )
    delays: list[float] = []
    frame = tpf.tpf_file_index(2, cfg, session=session, sleep=delays.append)
    assert list(frame["tic_id"]) == [11] and session.calls == 3
    assert delays == [cfg.data.retry_base_s, cfg.data.retry_base_s * 2]
    assert session.close_count == 0


def test_a_missing_tic_in_a_valid_script_is_still_a_lookup_error(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11], tmp_path)
    index = tpf.tpf_file_index(2, cfg, script_url=url)
    with Manifest(cfg.data.root) as manifest:
        with pytest.raises(LookupError):
            tpf.fetch_tpf(999, 2, cfg, manifest, index=index)


@pytest.mark.parametrize(
    "error",
    [
        requests.exceptions.ChunkedEncodingError("Connection broken: IncompleteRead(10 bytes)"),
        requests.exceptions.ContentDecodingError("bad gzip stream"),
        requests.ConnectionError("reset"),
        requests.Timeout("slow"),
    ],
)
def test_a_connection_dropped_mid_body_is_retried_on_the_index(
    cfg: SoloConfig, error: Exception
) -> None:
    script = f"#!/bin/sh\ncurl -C - -L -o {tpf_file_name(11)} https://example.org/a\n"
    session = ScriptedSession([error, error, lambda: text_response(script)])
    delays: list[float] = []
    frame = tpf.tpf_file_index(2, cfg, session=session, sleep=delays.append)
    assert list(frame["tic_id"]) == [11] and session.calls == 3
    assert delays == [cfg.data.retry_base_s, cfg.data.retry_base_s * 2]


def test_a_persistent_mid_body_failure_ends_in_a_download_error(cfg: SoloConfig) -> None:
    error = requests.exceptions.ChunkedEncodingError("Connection broken")
    session = ScriptedSession([error])
    with pytest.raises(bulk.BulkDownloadError, match="ChunkedEncodingError"):
        tpf.tpf_file_index(2, cfg, session=session, sleep=lambda _: None)
    assert session.calls == cfg.data.retry_max + 1


def big_script(root: str, lines: int) -> bytes:
    rows = ["#!/bin/sh"]
    for tic in range(1, lines + 1):
        rows.append(f"curl -C - -L -o {tpf_file_name(tic)} {root}/files/{tpf_file_name(tic)}")
    return ("\n".join(rows) + "\n").encode()


def test_two_concurrent_first_time_index_builds_do_not_collide(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    Handler.routes["/big.sh"] = big_script(base_url(server), 8000)
    url = f"{base_url(server)}/big.sh"
    cache_path = bulk.tables_dir(cfg) / "tesscurl_s0002_tp.sh"
    workers = 3
    failures: list[BaseException] = []
    sizes: list[int] = []
    for _ in range(6):
        cache_path.unlink(missing_ok=True)
        barrier = threading.Barrier(workers)

        def build(barrier: threading.Barrier = barrier) -> None:
            barrier.wait()
            try:
                sizes.append(len(tpf.tpf_file_index(2, cfg, script_url=url)))
            except BaseException as exc:
                failures.append(exc)

        threads = [threading.Thread(target=build) for _ in range(workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert failures == []
    assert sizes == [8000] * (6 * workers)
    assert cache_path.is_file() and len(tpf.parse_tpf_script(cache_path.read_text())) == 8000
    assert not list(bulk.tables_dir(cfg).glob("*.part"))
    assert not list(bulk.tables_dir(cfg).glob("*.tmp"))


def test_an_index_write_while_another_writer_holds_the_shared_partial_file_open(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11, 22], tmp_path)
    cache_path = bulk.tables_dir(cfg) / "tesscurl_s0002_tp.sh"
    with open(cache_path.with_name(cache_path.name + ".part"), "wb") as other_writer:
        other_writer.write(b"half a script")
        frame = tpf.tpf_file_index(2, cfg, script_url=url)
    assert list(frame["tic_id"]) == [11, 22]
    assert cache_path.is_file() and len(tpf.parse_tpf_script(cache_path.read_text())) == 2


def test_a_failed_index_cache_write_does_not_fail_the_lookup(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = publish(server, [11, 22], tmp_path)

    def refuse(path: Path, text: str) -> None:
        raise PermissionError("[WinError 32] The process cannot access the file")

    monkeypatch.setattr(tpf, "atomic_write_text", refuse)
    frame = tpf.tpf_file_index(2, cfg, script_url=url)
    assert list(frame["tic_id"]) == [11, 22]
    assert not (bulk.tables_dir(cfg) / "tesscurl_s0002_tp.sh").exists()


def test_sessions_created_by_the_module_are_closed_and_supplied_ones_are_not(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = publish(server, [11], tmp_path)
    TrackedSession.created.clear()
    monkeypatch.setattr(bulk, "new_session", TrackedSession)
    tpf.tpf_file_index(2, cfg, script_url=url)
    assert len(TrackedSession.created) == 1 and TrackedSession.created[0].close_count == 1
    index = tpf.tpf_file_index(2, cfg, script_url=url, refresh=True)
    assert all(session.close_count == 1 for session in TrackedSession.created)
    TrackedSession.created.clear()
    with Manifest(cfg.data.root) as manifest:
        with pytest.raises(LookupError):
            tpf.fetch_tpf(999, 2, cfg, manifest, index=index)
        assert len(TrackedSession.created) == 1 and TrackedSession.created[0].close_count == 1
        TrackedSession.created.clear()
        supplied = ScriptedSession([lambda: text_response("")])
        with pytest.raises(LookupError):
            tpf.fetch_tpf(999, 2, cfg, manifest, index=index, session=supplied)
        assert supplied.close_count == 0 and TrackedSession.created == []


def test_a_truncated_block_aligned_file_is_not_adopted(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11], tmp_path)
    index = tpf.tpf_file_index(2, cfg, script_url=url)
    destination = tpf.tpf_dir(cfg, 2) / tpf_file_name(11)
    full = (tmp_path / "served_11.fits").read_bytes()
    destination.write_bytes(full[: len(full) - 2880 * 3])
    assert destination.stat().st_size % 2880 == 0 and destination.read_bytes()[:6] == b"SIMPLE"
    with Manifest(cfg.data.root) as manifest:
        path = tpf.fetch_tpf(11, 2, cfg, manifest, index=index)
        assert path.read_bytes() == full
        assert tpf.read_tpf(path).tic_id == 11
        entry = manifest.lookup(tic_id=11, sector=2, author="SPOC", cadence_s=120.0, product="tp")
        assert entry is not None and entry.size == len(full)
    assert Handler.hits[f"/files/{tpf_file_name(11)}"] == 1


@pytest.fixture(autouse=True)
def _quiet_notifications(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("SOLO_NOTIFY_PATH", str(tmp_path / "notifications.jsonl"))
    monkeypatch.setenv("SOLO_NOTIFY_DESKTOP", "0")
    guard.reset_implicit_sessions()
    yield
    guard.reset_implicit_sessions()


def drive_gone(cfg: SoloConfig) -> DriveStatus:
    return DriveStatus(
        False, Path(cfg.data.root), "Elements", None, None, "the data drive is not connected"
    )


def refuse_allow(self: DownloadSession, *args: object, **kwargs: object) -> None:
    raise AssertionError("the guard must not be consulted here")


def test_fetch_goes_through_the_guard_and_records_the_bytes(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11], tmp_path)
    session = DownloadSession(cfg, "target pixel files", explicit=True)
    index = tpf.tpf_file_index(2, cfg, script_url=url, guard=session)
    assert session.files_recorded == 1
    with Manifest(cfg.data.root) as manifest:
        path = tpf.fetch_tpf(11, 2, cfg, manifest, index=index, guard=session)
    assert session.files_recorded == 2
    assert session.bytes_recorded >= path.stat().st_size
    assert [n.kind for n in read_notifications(cfg)].count("download_started") == 1


def test_manifest_hit_and_adopted_file_never_touch_the_guard(
    server: ThreadingHTTPServer,
    cfg: SoloConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = publish(server, [11, 22], tmp_path)
    index = tpf.tpf_file_index(2, cfg, script_url=url)
    build_tpf_file(tpf.tpf_dir(cfg, 2) / tpf_file_name(22), tic=22)
    with Manifest(cfg.data.root) as manifest:
        first = tpf.fetch_tpf(11, 2, cfg, manifest, index=index)
        monkeypatch.setattr(DownloadSession, "allow", refuse_allow)
        assert tpf.fetch_tpf(11, 2, cfg, manifest, session=ForbiddenSession()) == first
        adopted = tpf.fetch_tpf(22, 2, cfg, manifest, index=index, session=ForbiddenSession())
    assert adopted.is_file()


def test_cached_index_never_touches_the_guard(
    server: ThreadingHTTPServer,
    cfg: SoloConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = publish(server, [11], tmp_path)
    tpf.tpf_file_index(2, cfg, script_url=url)
    monkeypatch.setattr(DownloadSession, "allow", refuse_allow)
    assert len(tpf.tpf_file_index(2, cfg, session=ForbiddenSession())) == 1


def test_automatic_ceiling_refuses_a_target_pixel_file_before_the_network(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11], tmp_path)
    index = tpf.tpf_file_index(2, cfg, script_url=url)
    cfg.data.max_auto_download_gb = 0.001
    with Manifest(cfg.data.root) as manifest:
        with pytest.raises(DownloadBlocked) as caught:
            tpf.fetch_tpf(11, 2, cfg, manifest, index=index)
        assert caught.value.reason == "ceiling"
        assert manifest.entries() == []
    assert Handler.hits.get(f"/files/{tpf_file_name(11)}", 0) == 0
    assert not (cfg.data.root / "cache" / "tpf").exists()
    assert "download_blocked" in [n.kind for n in read_notifications(cfg)]


def test_the_ceiling_is_checked_against_a_bright_stars_real_file_size(
    server: ThreadingHTTPServer,
    cfg: SoloConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = publish(server, [11], tmp_path)
    index = tpf.tpf_file_index(2, cfg, script_url=url)
    # More than the typical 50 MB, less than the 1.2 GB this star's file really is.
    cfg.data.max_auto_download_gb = 1.0
    monkeypatch.setattr(tpf, "remote_bytes", lambda session, url: 1_275_439_680)
    with Manifest(cfg.data.root) as manifest:
        with pytest.raises(DownloadBlocked) as caught:
            tpf.fetch_tpf(11, 2, cfg, manifest, index=index)
        assert caught.value.reason == "ceiling"
    assert Handler.hits.get(f"/files/{tpf_file_name(11)}", 0) == 0


def test_remote_bytes_reads_the_reported_size_or_gives_none() -> None:
    class Head(requests.Session):
        def __init__(self, status: int, headers: dict[str, str]) -> None:
            super().__init__()
            self.status, self.reply = status, headers

        def head(self, url, **kwargs):  # type: ignore[override]
            response = requests.Response()
            response.status_code = self.status
            response.headers.update(self.reply)
            return response

    assert tpf.remote_bytes(Head(200, {"Content-Length": "641030400"}), "u") == 641030400
    assert tpf.remote_bytes(Head(501, {}), "u") is None
    assert tpf.remote_bytes(Head(200, {}), "u") is None
    assert tpf.remote_bytes(ForbiddenSession(), "u") is None


def test_explicit_session_may_fetch_beyond_the_automatic_ceiling(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11], tmp_path)
    index = tpf.tpf_file_index(2, cfg, script_url=url)
    cfg.data.max_auto_download_gb = 0.001
    session = DownloadSession(cfg, "target pixel files", explicit=True)
    with Manifest(cfg.data.root) as manifest:
        path = tpf.fetch_tpf(11, 2, cfg, manifest, index=index, guard=session)
    assert path.is_file()


def test_disk_floor_refuses_a_target_pixel_file(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path
) -> None:
    url = publish(server, [11], tmp_path)
    index = tpf.tpf_file_index(2, cfg, script_url=url)
    cfg.data.disk_floor_gb = 1.0e9
    with Manifest(cfg.data.root) as manifest:
        with pytest.raises(DownloadBlocked) as caught:
            tpf.fetch_tpf(11, 2, cfg, manifest, index=index)
    assert caught.value.reason == "disk_floor"
    assert Handler.hits.get(f"/files/{tpf_file_name(11)}", 0) == 0
    assert "disk_low" in [n.kind for n in read_notifications(cfg)]


def test_missing_drive_refuses_before_any_network_access_or_write(
    server: ThreadingHTTPServer,
    cfg: SoloConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = publish(server, [11], tmp_path)
    index = tpf.tpf_file_index(2, cfg, script_url=url)
    monkeypatch.setattr(guard, "drive_status", drive_gone)
    with Manifest(cfg.data.root) as manifest:
        with pytest.raises(DriveNotConnected) as caught:
            tpf.fetch_tpf(11, 2, cfg, manifest, index=index, session=ForbiddenSession())
    assert "Connect the drive" in str(caught.value) or "data drive" in str(caught.value)
    assert Handler.hits.get(f"/files/{tpf_file_name(11)}", 0) == 0
    assert not (cfg.data.root / "cache" / "tpf").exists()


def test_index_download_is_refused_without_the_drive(
    server: ThreadingHTTPServer, cfg: SoloConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = publish(server, [11], tmp_path)
    monkeypatch.setattr(guard, "drive_status", drive_gone)
    with pytest.raises(DriveNotConnected):
        tpf.tpf_file_index(2, cfg, script_url=url)
    assert Handler.hits.get("/script.sh", 0) == 0
