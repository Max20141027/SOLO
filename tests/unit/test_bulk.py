from __future__ import annotations

import contextlib
import gzip
import io
import json
import logging
import os
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import requests
from astropy.io import fits
from solo.config import SoloConfig
from solo.data import bulk, cache, guard
from solo.data.cache import Manifest
from solo.data.guard import DownloadBlocked, DownloadSession, DriveNotConnected, DriveStatus
from solo.notify import read_notifications


def make_fits_bytes(n_rows: int = 40) -> bytes:
    columns = [
        fits.Column(name="TIME", format="D", array=np.arange(n_rows, dtype=np.float64)),
        fits.Column(name="FLUX", format="E", array=np.ones(n_rows, dtype=np.float32)),
    ]
    hdul = fits.HDUList(
        [fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns, name="LIGHTCURVE")]
    )
    buffer = io.BytesIO()
    hdul.writeto(buffer)
    return buffer.getvalue()


FITS_BYTES = make_fits_bytes()
BIG_FITS_BYTES = make_fits_bytes(2000)


def file_name(tic: int, sector: int = 2) -> str:
    return f"tess2018234235059-s{sector:04d}-{tic:016d}-0121-s_lc.fits"


def route(tic: int) -> str:
    return f"/files/{file_name(tic)}"


class Handler(BaseHTTPRequestHandler):
    routes: ClassVar[dict[str, bytes]] = {}
    fail_first: ClassVar[dict[str, int]] = {}
    hits: ClassVar[dict[str, int]] = {}
    truncate: ClassVar[set[str]] = set()
    no_length: ClassVar[set[str]] = set()
    retry_after: ClassVar[dict[str, str]] = {}
    gzip_paths: ClassVar[set[str]] = set()
    force_gzip: ClassVar[set[str]] = set()
    encodings: ClassVar[list[str]] = []
    gate: ClassVar[threading.Barrier | None] = None
    hold: ClassVar[threading.Event | None] = None
    inflight: ClassVar[int] = 0
    peak: ClassVar[int] = 0
    slow_s: ClassVar[float] = 0.0
    lock: ClassVar[threading.Lock] = threading.Lock()

    def log_message(self, *args: object) -> None:
        return

    def do_GET(self) -> None:
        path = self.path
        is_file = path.startswith("/files/")
        with Handler.lock:
            Handler.hits[path] = Handler.hits.get(path, 0) + 1
            hits = Handler.hits[path]
            failing = Handler.fail_first.get(path, 0) >= hits
            if is_file:
                Handler.encodings.append(self.headers.get("Accept-Encoding", ""))
                Handler.inflight += 1
                Handler.peak = max(Handler.peak, Handler.inflight)
        try:
            if is_file:
                self.wait_for_gates()
            self.respond(path, failing)
        finally:
            if is_file:
                with Handler.lock:
                    Handler.inflight -= 1

    def wait_for_gates(self) -> None:
        gate, hold = Handler.gate, Handler.hold
        if gate is not None:
            with contextlib.suppress(threading.BrokenBarrierError):
                gate.wait(timeout=10.0)
        if hold is not None:
            hold.wait(timeout=20.0)

    def respond(self, path: str, failing: bool) -> None:
        if failing:
            self.send_response(503)
            if path in self.retry_after:
                self.send_header("Retry-After", self.retry_after[path])
            self.end_headers()
            return
        body = self.routes.get(path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        accepts_gzip = "gzip" in self.headers.get("Accept-Encoding", "")
        if path in self.force_gzip or (path in self.gzip_paths and accepts_gzip):
            body = gzip.compress(body)
            self.send_header("Content-Encoding", "gzip")
        if path not in self.no_length:
            self.send_header(
                "Content-Length", str(len(body) + (500 if path in self.truncate else 0))
            )
        self.end_headers()
        if Handler.slow_s <= 0.0:
            self.wfile.write(body)
            return
        step = max(1, len(body) // 8)
        for start in range(0, len(body), step):
            self.wfile.write(body[start : start + step])
            self.wfile.flush()
            time.sleep(Handler.slow_s)


@pytest.fixture
def server() -> Iterator[ThreadingHTTPServer]:
    Handler.routes = {}
    Handler.fail_first = {}
    Handler.hits = {}
    Handler.truncate = set()
    Handler.no_length = set()
    Handler.retry_after = {}
    Handler.gzip_paths = set()
    Handler.force_gzip = set()
    Handler.encodings = []
    Handler.gate = None
    Handler.hold = None
    Handler.inflight = 0
    Handler.peak = 0
    Handler.slow_s = 0.0
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    if Handler.hold is not None:
        Handler.hold.set()
    httpd.shutdown()
    httpd.server_close()


def base_url(httpd: ThreadingHTTPServer) -> str:
    return f"http://127.0.0.1:{httpd.server_address[1]}"


def script_text(httpd: ThreadingHTTPServer, tics: list[int]) -> str:
    root = base_url(httpd)
    lines = [f"curl -C - -L -o {file_name(t)} {root}/files/{file_name(t)}" for t in tics]
    return "#!/bin/sh\n" + "\n".join(lines) + "\n"


def targets_text(tics: list[int], tmags: list[float]) -> str:
    rows = "\n".join(f"{t},1,1,{m},10.0,-5.0" for t, m in zip(tics, tmags, strict=True))
    return "# comment line\n# another\nTICID,Camera,CCD,Tmag,RA,Dec\n" + rows + "\n"


def publish_sector(
    httpd: ThreadingHTTPServer, tics: list[int], tmags: list[float]
) -> tuple[str, str]:
    root = base_url(httpd)
    Handler.routes["/script.sh"] = script_text(httpd, tics).encode()
    Handler.routes["/targets.csv"] = targets_text(tics, tmags).encode()
    for t in tics:
        Handler.routes[route(t)] = FITS_BYTES
    return f"{root}/script.sh", f"{root}/targets.csv"


def file_list(cfg: SoloConfig, script_url: str, targets_url: str) -> pd.DataFrame:
    return bulk.sector_file_list(2, cfg, script_url=script_url, target_list_url=targets_url)


def leftovers(directory: Path) -> list[str]:
    return sorted(
        p.name for p in directory.iterdir() if ".part" in p.name or p.name.endswith(".tmp")
    )


def table_cache(cfg: SoloConfig, name: str) -> Path:
    return bulk.tables_dir(cfg) / name


def run_sector(cfg: SoloConfig, frame: pd.DataFrame, **kwargs: object) -> bulk.DownloadSummary:
    kwargs.setdefault("progress_every", 0)
    kwargs.setdefault("sleep", lambda _: None)
    with Manifest(cfg.data.root) as manifest:
        return bulk.download_sector(2, cfg, manifest, files=frame, **kwargs)  # type: ignore[arg-type]


def test_parse_bulk_script_extracts_files_and_tics() -> None:
    text = (
        "#!/bin/sh\n"
        f"curl -C - -L -o {file_name(270622780)} https://example.org/a\n"
        f"curl -C - -L -o {file_name(5)} https://example.org/b\n"
        "echo done\n"
    )
    frame = bulk.parse_bulk_script(text)
    assert list(frame["tic_id"]) == [270622780, 5]
    assert list(frame["sector"]) == [2, 2]
    assert list(frame["url"]) == ["https://example.org/a", "https://example.org/b"]


def test_file_list_is_sorted_brightest_first_with_unknown_tmag_last(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22, 33], [12.5, 8.0, 10.0])
    Handler.routes["/script.sh"] += f"curl -o {file_name(44)} {base_url(server)}/files/x\n".encode()
    frame = file_list(cfg, script_url, targets_url)
    assert list(frame["tic_id"]) == [22, 33, 11, 44]
    assert frame["tmag"].isna().tolist() == [False, False, False, True]


def test_tables_are_cached_on_disk(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    file_list(cfg, script_url, targets_url)
    first_hits = dict(Handler.hits)
    file_list(cfg, script_url, targets_url)
    assert Handler.hits == first_hits


def test_html_script_response_is_rejected_and_not_cached(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    Handler.routes["/script.sh"] = b"<html><body>Archive maintenance</body></html>"
    with pytest.raises(bulk.BulkDownloadError):
        file_list(cfg, script_url, targets_url)
    assert not table_cache(cfg, "tesscurl_s0002_lc.sh").exists()
    Handler.routes["/script.sh"] = script_text(server, [11]).encode()
    assert len(file_list(cfg, script_url, targets_url)) == 1


def test_html_target_list_is_rejected_and_not_cached(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    Handler.routes["/targets.csv"] = b"<html>oops</html>"
    with pytest.raises(bulk.BulkDownloadError):
        file_list(cfg, script_url, targets_url)
    assert not table_cache(cfg, "mit_targets_s0002.csv").exists()
    Handler.routes["/targets.csv"] = targets_text([11], [9.0]).encode()
    assert list(file_list(cfg, script_url, targets_url)["tmag"]) == [9.0]


@pytest.mark.parametrize("damage", ["html", "empty", "half"])
def test_damaged_cached_tables_are_refetched(
    server: ThreadingHTTPServer, cfg: SoloConfig, damage: str
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22, 33, 44], [9.0, 8.0, 10.0, 11.0])
    file_list(cfg, script_url, targets_url)
    for name in ("tesscurl_s0002_lc.sh", "mit_targets_s0002.csv"):
        path = table_cache(cfg, name)
        content = path.read_bytes()
        if damage == "html":
            path.write_bytes(b"<html><body>Archive maintenance</body></html>")
        elif damage == "empty":
            path.write_bytes(b"")
        else:
            path.write_bytes(content[: len(content) // 2 - 7])
    frame = file_list(cfg, script_url, targets_url)
    assert sorted(frame["tic_id"]) == [11, 22, 33, 44]
    assert Handler.hits["/script.sh"] == 2 and Handler.hits["/targets.csv"] == 2


def test_table_cache_is_written_atomically(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])

    def crash(src: object, dst: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", crash)
        with pytest.raises(KeyboardInterrupt):
            file_list(cfg, script_url, targets_url)
    tables = bulk.tables_dir(cfg)
    assert not (tables / "tesscurl_s0002_lc.sh").exists()
    assert not list(tables.glob("*.tmp"))
    assert len(file_list(cfg, script_url, targets_url)) == 1
    assert not list(tables.glob("*.tmp"))


def test_empty_file_list_raises_instead_of_reporting_zero_files(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    Handler.routes["/script.sh"] = script_text(server, [11]).replace("-s0002-", "-s0003-").encode()
    with pytest.raises(bulk.BulkDownloadError, match="sector 2"):
        file_list(cfg, script_url, targets_url)


def test_download_sector_refresh_refetches_the_tables(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    monkeypatch.setattr(bulk, "BULK_SCRIPT_URL", script_url)
    monkeypatch.setattr(bulk, "TARGET_LIST_URL", targets_url)
    with Manifest(cfg.data.root) as manifest:
        bulk.download_sector(2, cfg, manifest, progress_every=0)
        assert Handler.hits["/script.sh"] == 1
        bulk.download_sector(2, cfg, manifest, progress_every=0)
        assert Handler.hits["/script.sh"] == 1
        bulk.download_sector(2, cfg, manifest, progress_every=0, refresh=True)
        assert Handler.hits["/script.sh"] == 2 and Handler.hits["/targets.csv"] == 2


def test_file_list_reports_reconciliation_counts(
    server: ThreadingHTTPServer, cfg: SoloConfig, caplog: pytest.LogCaptureFixture
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [9.0, 8.0])
    Handler.routes["/script.sh"] += f"curl -o {file_name(44)} {base_url(server)}/files/x\n".encode()
    Handler.routes["/targets.csv"] += b"55,1,1,7.0,10.0,-5.0\n"
    with caplog.at_level(logging.INFO):
        file_list(cfg, script_url, targets_url)
    assert "bulk.file_list" in caplog.text
    assert "without_target=1" in caplog.text
    assert "targets_without_file=1" in caplog.text


def test_download_registers_files_and_resumes(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    script_url, targets_url = publish_sector(server, [11, 22, 33], [9.0, 8.0, 10.0])
    frame = file_list(cfg, script_url, targets_url)
    with Manifest(cfg.data.root) as manifest:
        first = bulk.download_sector(2, cfg, manifest, files=frame, progress_every=0)
        assert (first.downloaded, first.skipped, first.failed) == (3, 0, 0)
        assert first.bytes_downloaded == 3 * len(FITS_BYTES)
        for tic in (11, 22, 33):
            entry = manifest.lookup(tic_id=tic, sector=2, author="SPOC", cadence_s=120.0)
            assert entry is not None and Path(entry.path).read_bytes() == FITS_BYTES
        hits_before = sum(Handler.hits.get(route(t), 0) for t in (11, 22, 33))
        second = bulk.download_sector(2, cfg, manifest, files=frame, progress_every=0)
        assert (second.downloaded, second.skipped) == (0, 3)
        hits_after = sum(Handler.hits.get(route(t), 0) for t in (11, 22, 33))
        assert hits_after == hits_before


def test_existing_file_without_manifest_entry_is_adopted(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    frame = file_list(cfg, script_url, targets_url)
    (bulk.bulk_dir(cfg, 2) / file_name(11)).write_bytes(FITS_BYTES)
    with Manifest(cfg.data.root) as manifest:
        summary = bulk.download_sector(2, cfg, manifest, files=frame, progress_every=0)
        assert (summary.downloaded, summary.skipped) == (0, 1)
        assert manifest.lookup(tic_id=11, sector=2, author="SPOC", cadence_s=120.0) is not None
    assert Handler.hits.get(route(11), 0) == 0


def test_retries_with_exponential_backoff_on_503(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    Handler.fail_first[route(11)] = 2
    frame = file_list(cfg, script_url, targets_url)
    delays: list[float] = []
    with Manifest(cfg.data.root) as manifest:
        summary = bulk.download_sector(
            2, cfg, manifest, files=frame, sleep=delays.append, progress_every=0
        )
    assert summary.downloaded == 1
    assert delays == [cfg.data.retry_base_s, cfg.data.retry_base_s * 2]


def test_retry_after_header_lengthens_the_backoff(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    Handler.fail_first[route(11)] = 2
    Handler.retry_after[route(11)] = "30"
    frame = file_list(cfg, script_url, targets_url)
    delays: list[float] = []
    summary = run_sector(cfg, frame, sleep=delays.append)
    assert summary.downloaded == 1
    assert delays == [30.0, 30.0]


def test_gives_up_after_retry_budget_and_records_failure(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [9.0, 10.0])
    Handler.fail_first[route(11)] = 1000
    frame = file_list(cfg, script_url, targets_url)
    with Manifest(cfg.data.root) as manifest:
        summary = bulk.download_sector(
            2, cfg, manifest, files=frame, sleep=lambda _: None, progress_every=0
        )
    assert (summary.downloaded, summary.failed) == (1, 1)
    assert summary.failures[0][0] == file_name(11)
    assert (bulk.bulk_dir(cfg, 2) / "failures.json").is_file()
    assert summary.failures_path == bulk.bulk_dir(cfg, 2) / "failures.json"
    assert leftovers(bulk.bulk_dir(cfg, 2)) == []


def test_not_found_is_not_retried(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    del Handler.routes[route(11)]
    frame = file_list(cfg, script_url, targets_url)
    delays: list[float] = []
    with Manifest(cfg.data.root) as manifest:
        summary = bulk.download_sector(
            2, cfg, manifest, files=frame, sleep=delays.append, progress_every=0
        )
    assert summary.failed == 1
    assert delays == []
    assert Handler.hits[route(11)] == 1


def test_truncated_download_is_rejected_and_leaves_no_file(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    Handler.truncate.add(route(11))
    frame = file_list(cfg, script_url, targets_url)
    summary = run_sector(cfg, frame)
    assert summary.failed == 1
    assert not (bulk.bulk_dir(cfg, 2) / file_name(11)).exists()
    assert leftovers(bulk.bulk_dir(cfg, 2)) == []


def test_block_aligned_truncation_without_content_length_is_rejected(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [9.0, 10.0])
    Handler.routes[route(11)] = BIG_FITS_BYTES[: -bulk.FITS_BLOCK_BYTES]
    Handler.no_length.update({route(11), route(22)})
    Handler.routes[route(22)] = BIG_FITS_BYTES
    frame = file_list(cfg, script_url, targets_url)
    summary = run_sector(cfg, frame)
    assert (summary.downloaded, summary.failed) == (1, 1)
    assert summary.failures[0][0] == file_name(11)
    assert not (bulk.bulk_dir(cfg, 2) / file_name(11)).exists()
    assert (bulk.bulk_dir(cfg, 2) / file_name(22)).read_bytes() == BIG_FITS_BYTES


def test_block_aligned_truncation_of_an_existing_file_is_not_adopted(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    Handler.routes[route(11)] = BIG_FITS_BYTES
    frame = file_list(cfg, script_url, targets_url)
    (bulk.bulk_dir(cfg, 2) / file_name(11)).write_bytes(BIG_FITS_BYTES[: -bulk.FITS_BLOCK_BYTES])
    summary = run_sector(cfg, frame)
    assert (summary.downloaded, summary.skipped) == (1, 0)
    assert (bulk.bulk_dir(cfg, 2) / file_name(11)).read_bytes() == BIG_FITS_BYTES


def test_requests_ask_for_identity_encoding(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    Handler.gzip_paths.add(route(11))
    frame = file_list(cfg, script_url, targets_url)
    summary = run_sector(cfg, frame)
    assert (summary.downloaded, summary.failed) == (1, 0)
    assert set(Handler.encodings) == {"identity"}


def test_body_that_differs_from_the_declared_length_is_rejected(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    Handler.force_gzip.add(route(11))
    frame = file_list(cfg, script_url, targets_url)
    summary = run_sector(cfg, frame)
    assert summary.failed == 1
    assert "size mismatch" in summary.failures[0][1]
    assert not (bulk.bulk_dir(cfg, 2) / file_name(11)).exists()


def test_html_error_page_is_not_accepted_as_fits(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    Handler.routes[route(11)] = b"<html>maintenance</html>".ljust(2880 * 4, b" ")
    frame = file_list(cfg, script_url, targets_url)
    summary = run_sector(cfg, frame)
    assert summary.failed == 1


def test_limit_and_tmag_cut_take_the_brightest_targets(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22, 33, 44], [12.0, 8.0, 10.0, 9.0])
    frame = file_list(cfg, script_url, targets_url)
    with Manifest(cfg.data.root) as manifest:
        summary = bulk.download_sector(2, cfg, manifest, files=frame, limit=2, progress_every=0)
        assert summary.total == 2
        assert manifest.lookup(tic_id=22, sector=2, author="SPOC", cadence_s=120.0) is not None
        assert manifest.lookup(tic_id=44, sector=2, author="SPOC", cadence_s=120.0) is not None
        assert manifest.lookup(tic_id=11, sector=2, author="SPOC", cadence_s=120.0) is None
        cut = bulk.download_sector(2, cfg, manifest, files=frame, tmag_max=10.0, progress_every=0)
        assert cut.total == 3


def test_negative_limit_is_rejected(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [9.0, 8.0])
    frame = file_list(cfg, script_url, targets_url)
    with Manifest(cfg.data.root) as manifest:
        with pytest.raises(ValueError, match="limit"):
            bulk.download_sector(2, cfg, manifest, files=frame, limit=-1, progress_every=0)
    assert Handler.hits.get(route(11), 0) == 0


def test_tmag_cut_reports_files_without_a_known_tmag(
    server: ThreadingHTTPServer, cfg: SoloConfig, caplog: pytest.LogCaptureFixture
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [9.0, 8.0])
    Handler.routes["/script.sh"] += (
        f"curl -o {file_name(44)} {base_url(server)}/files/{file_name(44)}\n".encode()
    )
    Handler.routes[route(44)] = FITS_BYTES
    frame = file_list(cfg, script_url, targets_url)
    with caplog.at_level(logging.WARNING):
        summary = run_sector(cfg, frame, tmag_max=10.0)
    assert summary.total == 2
    assert summary.unknown_tmag_dropped == 1
    assert "bulk.tmag_unknown_dropped" in caplog.text
    assert Handler.hits.get(route(44), 0) == 0
    free = run_sector(cfg, frame)
    assert free.unknown_tmag_dropped == 0


def test_worker_count_equals_the_configured_cap_when_more_are_requested(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, list(range(1, 13)), [9.0] * 12)
    frame = file_list(cfg, script_url, targets_url)
    cfg.data.max_concurrent_downloads = 2
    Handler.gate = threading.Barrier(2)
    summary = run_sector(cfg, frame, workers=8)
    assert summary.downloaded == 12
    assert Handler.peak == 2


def test_worker_count_follows_the_request_when_below_the_cap(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, list(range(1, 13)), [9.0] * 12)
    frame = file_list(cfg, script_url, targets_url)
    cfg.data.max_concurrent_downloads = 8
    Handler.gate = threading.Barrier(3)
    summary = run_sector(cfg, frame, workers=3)
    assert summary.downloaded == 12
    assert Handler.peak == 3


def test_looks_like_fits_checks_size_and_structure(tmp_path: Path) -> None:
    good = tmp_path / "good.fits"
    good.write_bytes(FITS_BYTES)
    short = tmp_path / "short.fits"
    short.write_bytes(FITS_BYTES[:100])
    odd = tmp_path / "odd.fits"
    odd.write_bytes(FITS_BYTES + b"x")
    html = tmp_path / "html.fits"
    html.write_bytes(b"<html>".ljust(2880 * 4, b" "))
    cut = tmp_path / "cut.fits"
    cut.write_bytes(BIG_FITS_BYTES[: -2 * bulk.FITS_BLOCK_BYTES])
    padded = tmp_path / "padded.fits"
    padded.write_bytes(BIG_FITS_BYTES + bytes(bulk.FITS_BLOCK_BYTES))
    header_only = tmp_path / "header_only.fits"
    header_only.write_bytes(BIG_FITS_BYTES[: 3 * bulk.FITS_BLOCK_BYTES])
    fake = tmp_path / "fake.fits"
    fake.write_bytes(b"SIMPLE  =                    T".ljust(2880 * 4, b" "))
    assert bulk.looks_like_fits(good)
    assert bulk.looks_like_fits(tmp_path / "good.fits")
    assert not bulk.looks_like_fits(short)
    assert not bulk.looks_like_fits(odd)
    assert not bulk.looks_like_fits(html)
    assert not bulk.looks_like_fits(cut)
    assert not bulk.looks_like_fits(padded)
    assert not bulk.looks_like_fits(header_only)
    assert not bulk.looks_like_fits(fake)
    assert not bulk.looks_like_fits(tmp_path / "missing.fits")


@pytest.mark.parametrize("keyword", [b"PCOUNT", b"GCOUNT"])
def test_looks_like_fits_rejects_negative_counts_without_hanging(
    tmp_path: Path, keyword: bytes
) -> None:
    columns = [fits.Column(name="X", format="J", array=np.arange(500, dtype=np.int32))]
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns, name="A")])
    path = tmp_path / "negative.fits"
    hdul.writeto(path)
    raw = bytearray(path.read_bytes())
    prefix = keyword.ljust(8) + b"= "
    start = raw.index(prefix)
    raw[start : start + 30] = prefix + str(-5760).rjust(20).encode()
    path.write_bytes(bytes(raw))
    result: list[bool] = []
    worker = threading.Thread(target=lambda: result.append(bulk.looks_like_fits(path)), daemon=True)
    worker.start()
    worker.join(10.0)
    assert not worker.is_alive()
    assert result == [False]


def test_looks_like_fits_accepts_files_written_by_astropy_with_several_extensions(
    tmp_path: Path,
) -> None:
    columns = [fits.Column(name="X", format="J", array=np.arange(500, dtype=np.int32))]
    hdul = fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.BinTableHDU.from_columns(columns, name="A"),
            fits.ImageHDU(np.zeros((7, 9), dtype=np.int32), name="B"),
        ]
    )
    path = tmp_path / "three.fits"
    hdul.writeto(path)
    assert bulk.looks_like_fits(path)


def test_download_replaces_a_stale_non_fits_destination(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    frame = file_list(cfg, script_url, targets_url)
    destination = bulk.bulk_dir(cfg, 2) / file_name(11)
    destination.write_bytes(b"half a download")
    summary = run_sector(cfg, frame)
    assert (summary.downloaded, summary.failed) == (1, 0)
    assert destination.read_bytes() == FITS_BYTES


def test_duplicate_rows_are_collapsed_in_the_file_list(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [9.0, 8.0])
    Handler.routes["/targets.csv"] += b"11,1,1,9.0,10.0,-5.0\n"
    Handler.routes["/script.sh"] += script_text(server, [22]).split("\n", 1)[1].encode()
    frame = file_list(cfg, script_url, targets_url)
    assert sorted(frame["file_name"]) == [file_name(11), file_name(22)]


def test_duplicate_rows_in_a_frame_are_downloaded_once(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, list(range(1, 9)), [9.0] * 8)
    frame = file_list(cfg, script_url, targets_url)
    doubled = pd.concat([frame, frame], ignore_index=True)
    summary = run_sector(cfg, doubled)
    assert (summary.total, summary.downloaded, summary.failed) == (8, 8, 0)
    assert sum(Handler.hits.get(route(t), 0) for t in range(1, 9)) == 8


def test_concurrent_downloads_of_one_destination_do_not_collide(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    publish_sector(server, [11], [9.0])
    Handler.routes[route(11)] = BIG_FITS_BYTES
    Handler.gate = threading.Barrier(2)
    Handler.slow_s = 0.05
    destination = bulk.bulk_dir(cfg, 2) / file_name(11)
    url = f"{base_url(server)}{route(11)}"
    outcomes: list[object] = []

    def work() -> None:
        session = bulk.new_session()
        try:
            outcomes.append(
                bulk.download_file(session, url, destination, retry_max=0, retry_base_s=0.01)
            )
        except Exception as exc:
            outcomes.append(exc)

    threads = [threading.Thread(target=work) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes == [len(BIG_FITS_BYTES)] * 2
    assert destination.read_bytes() == BIG_FITS_BYTES
    assert leftovers(destination.parent) == []


def wait_for(predicate: object, timeout_s: float = 10.0) -> None:
    assert callable(predicate)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached")


def test_second_run_on_the_same_sector_is_refused(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [9.0, 8.0])
    frame = file_list(cfg, script_url, targets_url)
    Handler.hold = threading.Event()
    results: list[bulk.DownloadSummary] = []
    errors: list[BaseException] = []

    def first() -> None:
        try:
            results.append(run_sector(cfg, frame))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=first)
    thread.start()
    try:
        wait_for(lambda: Handler.inflight >= 1 or bool(errors), timeout_s=60.0)
        assert errors == []
        with Manifest(cfg.data.root) as manifest:
            with pytest.raises(bulk.BulkDownloadError, match="already running"):
                bulk.download_sector(2, cfg, manifest, files=frame, progress_every=0)
    finally:
        Handler.hold.set()
        thread.join()
    assert (results[0].downloaded, results[0].failed) == (2, 0)
    other = run_sector(cfg, frame)
    assert (other.downloaded, other.skipped) == (0, 2)


def test_old_partial_files_are_swept_and_recent_ones_are_kept(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    frame = file_list(cfg, script_url, targets_url)
    directory = bulk.bulk_dir(cfg, 2)
    old = [directory / f"{file_name(5)}.part", directory / f"{file_name(5)}.part.1.deadbeef.tmp"]
    recent = directory / f"{file_name(6)}.part.2.cafebabe.tmp"
    for path in (*old, recent):
        path.write_bytes(b"x" * 100)
    aged = time.time() - 7200
    for path in old:
        os.utime(path, (aged, aged))
    summary = run_sector(cfg, frame)
    assert summary.downloaded == 1
    assert not any(path.exists() for path in old)
    assert recent.exists()


def test_failures_json_is_merged_across_runs(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    script_url, targets_url = publish_sector(server, [11, 22, 33], [8.0, 9.0, 10.0])
    bad = Handler.routes.pop(route(33))
    frame = file_list(cfg, script_url, targets_url)
    path = bulk.bulk_dir(cfg, 2) / "failures.json"
    full = run_sector(cfg, frame)
    assert (full.downloaded, full.failed) == (2, 1)
    assert [name for name, _ in json.loads(path.read_text(encoding="utf-8"))] == [file_name(33)]
    subset = run_sector(cfg, frame, limit=2)
    assert (subset.skipped, subset.failed) == (2, 0)
    assert [name for name, _ in json.loads(path.read_text(encoding="utf-8"))] == [file_name(33)]
    Handler.routes[route(33)] = bad
    healed = run_sector(cfg, frame)
    assert (healed.downloaded, healed.failed) == (1, 0)
    assert not path.exists()


def test_failures_json_keeps_unprocessed_failures_and_adds_new_ones(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22, 33], [8.0, 9.0, 10.0])
    del Handler.routes[route(22)]
    del Handler.routes[route(33)]
    frame = file_list(cfg, script_url, targets_url)
    path = bulk.bulk_dir(cfg, 2) / "failures.json"
    run_sector(cfg, frame, limit=2)
    assert [name for name, _ in json.loads(path.read_text(encoding="utf-8"))] == [file_name(22)]
    run_sector(cfg, frame)
    names = sorted(name for name, _ in json.loads(path.read_text(encoding="utf-8")))
    assert names == sorted([file_name(22), file_name(33)])
    assert leftovers(path.parent) == []


def test_corrupt_failures_json_is_replaced(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [8.0, 9.0])
    del Handler.routes[route(22)]
    frame = file_list(cfg, script_url, targets_url)
    path = bulk.bulk_dir(cfg, 2) / "failures.json"
    path.write_text("{not json", encoding="utf-8")
    run_sector(cfg, frame)
    assert [name for name, _ in json.loads(path.read_text(encoding="utf-8"))] == [file_name(22)]


def test_failures_are_recorded_when_the_run_is_interrupted(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22, 33], [8.0, 9.0, 10.0])
    frame = file_list(cfg, script_url, targets_url)

    def fake_download(
        session: requests.Session, url: str, destination: Path, **kwargs: object
    ) -> int:
        if destination.name == file_name(11):
            raise bulk.BulkDownloadError(destination.name, "HTTP error: 404")
        time.sleep(1.0)
        raise KeyboardInterrupt

    monkeypatch.setattr(bulk, "download_file", fake_download)
    with pytest.raises(KeyboardInterrupt):
        run_sector(cfg, frame, workers=1)
    path = bulk.bulk_dir(cfg, 2) / "failures.json"
    assert [name for name, _ in json.loads(path.read_text(encoding="utf-8"))] == [file_name(11)]


def test_keyboard_interrupt_does_not_wait_for_a_backoff_sleep(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    Handler.fail_first[route(11)] = 1000
    frame = file_list(cfg, script_url, targets_url)
    cfg.data.retry_base_s = 20.0
    real_wait = bulk.wait

    def interrupting_wait(*args: object, **kwargs: object) -> object:
        if Handler.hits.get(route(11), 0) >= 1:
            time.sleep(0.2)
            raise KeyboardInterrupt
        return real_wait(*args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(bulk, "wait", interrupting_wait)
    started = time.monotonic()
    with Manifest(cfg.data.root) as manifest:
        with pytest.raises(KeyboardInterrupt):
            bulk.download_sector(2, cfg, manifest, files=frame, progress_every=0, sleep=time.sleep)
    assert time.monotonic() - started < 8.0


def test_sustained_outage_trips_the_circuit_breaker(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    tics = list(range(1, 13))
    script_url, targets_url = publish_sector(server, tics, [9.0] * 12)
    for tic in tics:
        Handler.fail_first[route(tic)] = 10_000
    frame = file_list(cfg, script_url, targets_url)
    summary = run_sector(cfg, frame, workers=1, max_consecutive_failures=3)
    assert summary.aborted is not None and "consecutive" in summary.aborted
    assert 3 <= summary.failed < 12
    assert summary.downloaded == 0
    hits = sum(Handler.hits.get(route(t), 0) for t in tics)
    assert hits < 12 * (cfg.data.retry_max + 1)
    path = bulk.bulk_dir(cfg, 2) / "failures.json"
    assert len(json.loads(path.read_text(encoding="utf-8"))) == summary.failed


def test_not_found_responses_do_not_trip_the_circuit_breaker(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    tics = list(range(1, 9))
    script_url, targets_url = publish_sector(server, tics, [9.0] * 8)
    for tic in tics:
        del Handler.routes[route(tic)]
    frame = file_list(cfg, script_url, targets_url)
    summary = run_sector(cfg, frame, workers=1, max_consecutive_failures=3)
    assert summary.aborted is None
    assert summary.failed == 8


def test_a_success_resets_the_consecutive_failure_count(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    tics = list(range(1, 9))
    script_url, targets_url = publish_sector(server, tics, [float(t) for t in tics])
    for tic in (1, 2, 4, 5, 7, 8):
        Handler.fail_first[route(tic)] = 10_000
    frame = file_list(cfg, script_url, targets_url)
    summary = run_sector(cfg, frame, workers=1, max_consecutive_failures=3)
    assert summary.aborted is None
    assert (summary.downloaded, summary.failed) == (2, 6)


def test_registration_failure_after_download_is_not_a_failed_download(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [8.0, 9.0])
    frame = file_list(cfg, script_url, targets_url)
    with Manifest(cfg.data.root) as manifest:
        real = manifest.register

        def locked(path: Path, **kwargs: object) -> object:
            if path.name == file_name(11):
                raise cache.sqlite3.OperationalError("database is locked")
            return real(path, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(manifest, "register", locked)
        summary = bulk.download_sector(2, cfg, manifest, files=frame, progress_every=0)
    assert (summary.downloaded, summary.failed, summary.unregistered) == (2, 0, 1)
    assert (bulk.bulk_dir(cfg, 2) / file_name(11)).read_bytes() == FITS_BYTES
    again = run_sector(cfg, frame)
    assert (again.downloaded, again.skipped, again.unregistered) == (0, 2, 0)


def test_unavailable_data_root_aborts_the_run_instead_of_failing_every_file(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22, 33], [8.0, 9.0, 10.0])
    frame = file_list(cfg, script_url, targets_url)
    with Manifest(cfg.data.root) as manifest:

        def gone(**kwargs: object) -> object:
            raise cache.DataRootUnavailable("drive disconnected")

        monkeypatch.setattr(manifest, "lookup", gone)
        with pytest.raises(cache.DataRootUnavailable):
            bulk.download_sector(2, cfg, manifest, files=frame, progress_every=0)
    assert sum(Handler.hits.get(route(t), 0) for t in (11, 22, 33)) == 0


def test_replace_is_retried_on_a_transient_sharing_violation(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    frame = file_list(cfg, script_url, targets_url)
    real = os.replace
    attempts = {"n": 0}

    def flaky(src: object, dst: object) -> None:
        if str(dst).endswith("_lc.fits"):
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise PermissionError(13, "sharing violation")
        real(src, dst)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "replace", flaky)
    summary = run_sector(cfg, frame)
    assert (summary.downloaded, summary.failed) == (1, 0)
    assert attempts["n"] == 3
    assert (bulk.bulk_dir(cfg, 2) / file_name(11)).read_bytes() == FITS_BYTES


def test_partial_file_is_flushed_to_disk_before_it_is_renamed(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11], [9.0])
    frame = file_list(cfg, script_url, targets_url)
    order: list[str] = []
    real_replace, real_fsync = os.replace, os.fsync

    def replace(src: object, dst: object) -> None:
        if str(dst).endswith("_lc.fits"):
            order.append("replace")
        real_replace(src, dst)  # type: ignore[arg-type]

    def fsync(fd: int) -> None:
        order.append("fsync")
        real_fsync(fd)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(os, "fsync", fsync)
    run_sector(cfg, frame)
    assert order.index("fsync") < order.index("replace")


def test_failed_cleanup_does_not_mask_the_download_error(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_sector(server, [11], [9.0])
    Handler.routes[route(11)] = b"<html>busy</html>".ljust(2880 * 4, b" ")
    real_unlink = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if ".part" in self.name:
            raise PermissionError(13, "in use")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    session = bulk.new_session()
    destination = bulk.bulk_dir(cfg, 2) / file_name(11)
    with pytest.raises(bulk.BulkDownloadError, match="gave up"):
        bulk.download_file(
            session,
            f"{base_url(server)}{route(11)}",
            destination,
            retry_max=1,
            retry_base_s=0.01,
            sleep=lambda _: None,
        )


def test_rate_window_follows_the_recent_rate_not_the_cumulative_average() -> None:
    window = bulk.RateWindow(window_s=300.0, idle_gap_s=300.0)
    clock, done, nbytes = 0.0, 0, 0
    window.add(clock, done, nbytes)
    for _ in range(200):
        clock, done, nbytes = clock + 1.0, done + 1, nbytes + 2_000_000
        window.add(clock, done, nbytes)
    rates = window.rates()
    assert rates is not None
    assert rates[0] == pytest.approx(1.0) and rates[1] == pytest.approx(2e6)
    clock += 3600.0
    done, nbytes = done + 1, nbytes + 2_000_000
    window.add(clock, done, nbytes)
    assert window.rates() is None
    for _ in range(50):
        clock, done, nbytes = clock + 1.0, done + 1, nbytes + 2_000_000
        window.add(clock, done, nbytes)
    rates = window.rates()
    assert rates is not None
    assert rates[0] == pytest.approx(1.0) and rates[1] == pytest.approx(2e6)
    cumulative = done / clock
    assert cumulative < 0.1


def test_rate_window_forgets_samples_older_than_the_window() -> None:
    window = bulk.RateWindow(window_s=100.0, idle_gap_s=1000.0)
    window.add(0.0, 0, 0)
    for step in range(1, 101):
        window.add(float(step), step * 10, step * 100)
    for step in range(101, 301):
        window.add(float(step), 1000 + (step - 100), 10_000 + (step - 100))
    rates = window.rates()
    assert rates is not None
    assert rates[0] == pytest.approx(1.0, rel=0.02)


def test_progress_reports_a_recent_rate_and_eta(
    server: ThreadingHTTPServer, cfg: SoloConfig, caplog: pytest.LogCaptureFixture
) -> None:
    tics = list(range(1, 9))
    script_url, targets_url = publish_sector(server, tics, [9.0] * 8)
    frame = file_list(cfg, script_url, targets_url)
    ticks = iter(range(0, 10_000))
    with caplog.at_level(logging.INFO):
        run_sector(cfg, frame, workers=1, progress_every=2, clock=lambda: float(next(ticks)))
    assert caplog.text.count("bulk.progress") == 4
    assert "eta_h=" in caplog.text


HINT = "uv run solo fetch --sector 2"


@pytest.fixture(autouse=True)
def _quiet_notifications(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("SOLO_NOTIFY_PATH", str(tmp_path / "notifications.jsonl"))
    monkeypatch.setenv("SOLO_NOTIFY_DESKTOP", "0")
    guard.reset_implicit_sessions()
    yield
    guard.reset_implicit_sessions()


class DriveSwitch:
    def __init__(self, connected_calls: int | None = None) -> None:
        self.calls = 0
        self.limit = connected_calls
        self.lock = threading.Lock()

    def __call__(self, cfg: SoloConfig) -> DriveStatus:
        with self.lock:
            self.calls += 1
            connected = self.limit is None or self.calls <= self.limit
        root = Path(cfg.data.root)
        if connected:
            return DriveStatus(True, root, "Elements", "Elements", 900.0, "")
        return DriveStatus(False, root, "Elements", None, None, "the data drive is not connected")


def note_kinds(cfg: SoloConfig) -> list[str]:
    return [n.kind for n in read_notifications(cfg)]


def fits_on_disk(cfg: SoloConfig) -> list[Path]:
    return sorted(bulk.bulk_dir(cfg, 2).glob("*_lc.fits"))


def test_download_refuses_without_the_drive_and_writes_nothing(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [8.0, 9.0])
    frame = file_list(cfg, script_url, targets_url)
    before = len(read_notifications(cfg))
    monkeypatch.setattr(guard, "drive_status", DriveSwitch(connected_calls=0))
    with Manifest(cfg.data.root) as manifest:
        with pytest.raises(DriveNotConnected) as caught:
            bulk.download_sector(
                2, cfg, manifest, files=frame, progress_every=0, resume_hint="uv run solo fetch"
            )
    assert "Connect the drive 'Elements'" in str(caught.value)
    assert "uv run solo fetch" in str(caught.value)
    assert not (cfg.data.root / "cache" / "bulk").exists()
    assert sum(Handler.hits.get(route(t), 0) for t in (11, 22)) == 0
    assert note_kinds(cfg)[before:] == ["drive_required"]


def test_default_resume_hint_names_the_fetch_command(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11], [8.0])
    frame = file_list(cfg, script_url, targets_url)
    monkeypatch.setattr(guard, "drive_status", DriveSwitch(connected_calls=0))
    with Manifest(cfg.data.root) as manifest, pytest.raises(DriveNotConnected) as caught:
        bulk.download_sector(2, cfg, manifest, files=frame, progress_every=0)
    assert caught.value.resume_hint == HINT


def test_drive_vanishing_mid_run_stops_cleanly_with_one_worker(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    tics = [11, 22, 33, 44, 55]
    script_url, targets_url = publish_sector(server, tics, [8.0, 9.0, 10.0, 11.0, 12.0])
    frame = file_list(cfg, script_url, targets_url)
    before = len(read_notifications(cfg))
    switch = DriveSwitch(connected_calls=3)
    monkeypatch.setattr(guard, "drive_status", switch)
    with Manifest(cfg.data.root) as manifest:
        summary = bulk.download_sector(
            2, cfg, manifest, files=frame, workers=1, progress_every=0, resume_hint=HINT
        )
        entries = manifest.entries()
    assert summary.downloaded == 2 and summary.failed == 0
    assert summary.aborted is not None and "Connect the drive 'Elements'" in summary.aborted
    assert HINT in summary.aborted
    assert isinstance(summary.drive_error, DriveNotConnected) and summary.blocked is None
    assert sum(Handler.hits.get(route(t), 0) for t in tics) == 2
    assert [p.name for p in fits_on_disk(cfg)] == [file_name(11), file_name(22)]
    assert leftovers(bulk.bulk_dir(cfg, 2)) == []
    assert len(entries) == 2
    kinds = note_kinds(cfg)[before:]
    assert kinds.count("drive_required") == 1
    assert kinds.count("download_started") == 1 and kinds.count("download_finished") == 1
    finished = next(n for n in read_notifications(cfg) if n.kind == "download_finished")
    assert finished.title.startswith("Stopped") and finished.payload["files"] == 2


def test_drive_vanishing_with_several_workers_lets_in_flight_files_finish(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    tics = list(range(100, 124))
    script_url, targets_url = publish_sector(server, tics, [8.0 + i * 0.1 for i in range(24)])
    frame = file_list(cfg, script_url, targets_url)
    Handler.slow_s = 0.01
    monkeypatch.setattr(guard, "drive_status", DriveSwitch(connected_calls=7))
    with Manifest(cfg.data.root) as manifest:
        summary = bulk.download_sector(
            2, cfg, manifest, files=frame, workers=4, progress_every=0, resume_hint=HINT
        )
        registered = len(manifest.entries())
    on_disk = fits_on_disk(cfg)
    assert isinstance(summary.drive_error, DriveNotConnected)
    assert 1 <= summary.downloaded < len(tics)
    assert summary.failed == 0
    assert len(on_disk) == summary.downloaded == registered
    assert all(bulk.looks_like_fits(p) for p in on_disk)
    assert leftovers(bulk.bulk_dir(cfg, 2)) == []
    assert note_kinds(cfg).count("drive_required") == 1


def test_plain_data_root_error_is_converted_when_the_drive_is_gone(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [8.0, 9.0])
    frame = file_list(cfg, script_url, targets_url)
    monkeypatch.setattr(guard, "drive_status", DriveSwitch(connected_calls=1))
    with Manifest(cfg.data.root) as manifest:

        def gone(**kwargs: object) -> object:
            raise cache.DataRootUnavailable("disk I/O error")

        monkeypatch.setattr(manifest, "lookup", gone)
        summary = bulk.download_sector(
            2, cfg, manifest, files=frame, workers=1, progress_every=0, resume_hint=HINT
        )
    assert isinstance(summary.drive_error, DriveNotConnected)
    assert summary.aborted is not None and HINT in summary.aborted
    assert note_kinds(cfg).count("drive_required") == 1


def test_explicit_downloads_ignore_the_automatic_ceiling(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22, 33], [8.0, 9.0, 10.0])
    frame = file_list(cfg, script_url, targets_url)
    cfg.data.max_auto_download_gb = 0.0
    before = len(read_notifications(cfg))
    summary = run_sector(cfg, frame)
    assert (summary.downloaded, summary.blocked, summary.aborted) == (3, None, None)
    kinds = note_kinds(cfg)[before:]
    assert "download_blocked" not in kinds
    assert kinds.count("download_started") == 1 and kinds.count("download_finished") == 1


def test_download_notifications_carry_counts_and_destination(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22, 33], [8.0, 9.0, 10.0])
    frame = file_list(cfg, script_url, targets_url)
    run_sector(cfg, frame)
    by_kind = {n.kind: n for n in read_notifications(cfg)}
    started, finished = by_kind["download_started"], by_kind["download_finished"]
    assert started.title == "Downloading Sector 2 light curves"
    assert started.message.startswith("3 files, about 6 MB, to ")
    assert str(cfg.data.root) in started.message
    assert finished.title == "Finished downloading Sector 2 light curves"
    assert finished.message.startswith("3 files, ")
    assert finished.payload["bytes"] == 3 * len(FITS_BYTES)


def test_files_already_present_trigger_no_notification_and_no_guard_call(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [8.0, 9.0])
    frame = file_list(cfg, script_url, targets_url)
    run_sector(cfg, frame)
    before = len(read_notifications(cfg))

    def refuse(self: DownloadSession, *args: object, **kwargs: object) -> None:
        raise AssertionError("the guard must not be consulted for files that are present")

    monkeypatch.setattr(DownloadSession, "allow", refuse)
    again = run_sector(cfg, frame)
    assert (again.downloaded, again.skipped) == (0, 2)
    assert len(read_notifications(cfg)) == before


def test_cached_tables_do_not_consult_the_guard(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_url, targets_url = publish_sector(server, [11], [8.0])
    file_list(cfg, script_url, targets_url)
    calls: list[int] = []

    def refuse(self: DownloadSession, *args: object, **kwargs: object) -> None:
        calls.append(1)
        raise AssertionError("cached tables must not need a download")

    monkeypatch.setattr(DownloadSession, "allow", refuse)
    assert len(file_list(cfg, script_url, targets_url)) == 1
    assert calls == []


def test_table_downloads_go_through_the_guard_and_respect_the_ceiling(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11], [8.0])
    cfg.data.max_auto_download_gb = 0.0
    with pytest.raises(DownloadBlocked) as caught:
        file_list(cfg, script_url, targets_url)
    assert caught.value.reason == "ceiling"
    assert not table_cache(cfg, "tesscurl_s0002_lc.sh").exists()
    assert Handler.hits.get("/script.sh", 0) == 0
    explicit = DownloadSession(cfg, "Sector 2 light curves", explicit=True)
    frame = bulk.sector_file_list(
        2, cfg, script_url=script_url, target_list_url=targets_url, guard=explicit
    )
    assert len(frame) == 1
    assert explicit.files_recorded == 2 and explicit.bytes_recorded > 0


def test_disk_floor_stops_an_explicit_download_before_any_file_is_fetched(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [8.0, 9.0])
    frame = file_list(cfg, script_url, targets_url)
    cfg.data.disk_floor_gb = 1.0e9
    summary = run_sector(cfg, frame)
    assert summary.downloaded == 0 and summary.blocked == "disk_floor"
    assert summary.aborted is not None and "floor" in summary.aborted
    assert summary.drive_error is None
    assert sum(Handler.hits.get(route(t), 0) for t in (11, 22)) == 0
    assert "disk_low" in note_kinds(cfg)


def test_a_passed_session_is_used_and_left_open(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [8.0, 9.0])
    frame = file_list(cfg, script_url, targets_url)
    session = DownloadSession(cfg, "Sector 2 light curves", explicit=True)
    with Manifest(cfg.data.root) as manifest:
        summary = bulk.download_sector(
            2, cfg, manifest, files=frame, guard=session, progress_every=0
        )
    assert summary.downloaded == 2
    assert session.files_recorded == 2
    assert "download_finished" not in note_kinds(cfg)
    session.close()
    assert "download_finished" in note_kinds(cfg)


def test_a_passed_implicit_session_enforces_its_ceiling(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script_url, targets_url = publish_sector(server, [11, 22], [8.0, 9.0])
    frame = file_list(cfg, script_url, targets_url)
    cfg.data.max_auto_download_gb = 0.001
    session = DownloadSession(cfg, "Sector 2 light curves", explicit=False)
    with Manifest(cfg.data.root) as manifest:
        summary = bulk.download_sector(
            2, cfg, manifest, files=frame, guard=session, progress_every=0
        )
    assert summary.downloaded == 0 and summary.blocked == "ceiling"
    assert "download_blocked" in note_kinds(cfg)


def test_missing_drive_turns_directory_creation_errors_into_a_clear_error(
    cfg: SoloConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("x", encoding="utf-8")
    cfg.data.data_dir = blocker / "solo_data"
    monkeypatch.setattr(guard, "drive_status", DriveSwitch(connected_calls=0))
    with pytest.raises(DriveNotConnected):
        bulk.tables_dir(cfg)
    with pytest.raises(DriveNotConnected):
        bulk.bulk_dir(cfg, 2)
    monkeypatch.setattr(guard, "drive_status", DriveSwitch())
    with pytest.raises(OSError, match=r"."):
        bulk.bulk_dir(cfg, 2)


def test_a_sector_not_yet_on_mast_says_so_in_plain_words(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    _, targets_url = publish_sector(server, [11], [9.0])
    cfg.data.disk_floor_gb = 0.0
    missing = f"{base_url(server)}/no_such_script.sh"
    with pytest.raises(bulk.SectorNotReleased, match="isn't released yet") as caught:
        file_list(cfg, missing, targets_url)
    assert caught.value.sector == 2
    assert isinstance(caught.value, bulk.BulkDownloadError)
