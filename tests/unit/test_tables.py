from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import pytest
import requests
from solo.config import SoloConfig
from solo.data import guard, tables
from solo.data.bulk import tables_dir
from solo.data.guard import DownloadBlocked, DownloadSession, DriveNotConnected, DriveStatus
from solo.data.tables import (
    CTOI_SCHEMA,
    EB_SCHEMA,
    NEA_SCHEMA,
    TCE_SCHEMA,
    TOI_SCHEMA,
    KnownSources,
    TableError,
    btjd_from_bjd,
    fetch_text,
    known_sources,
    normalize_ctoi,
    normalize_nea,
    normalize_spoc_tce,
    normalize_tess_eb,
    normalize_toi,
    read_csv_text,
    spoc_tce_file_name,
)
from solo.io import atomic
from solo.notify import read_notifications

TOI_CSV = (
    "TIC ID,TOI,TFOPWG Disposition,Source,Detection,Epoch (BJD),Period (days),"
    "Duration (hours),Depth (ppm),Sectors,Date TOI Alerted (UTC),Date TOI Updated (UTC),"
    "Comments,Planet Name\n"
    '231663901,101.01,KP,spoc-s01,SPOC,2458326.009117,1.43037,1.6166,18960.7,"1,27,67",'
    '2018-09-05,2024-09-06,"WASP-46 b, note",x\n'
    "1,102.01,,qlp,FAINT,2458400.5,0,,,,2019-05-07,2019-06-01 12:30:00,,y\n"
)
CTOI_CSV = (
    "TIC ID,CTOI,Promoted to TOI,Discovery Data Source,User Disposition,TFOPWG Disposition,"
    "Transit Epoch (BJD),Period (days),Depth ppm,Duration (hrs),CTOI lastmod,User,Notes\n"
    "17361,17361.01,3127.01,TESS,PC,,2458596.9598,3.60677,10036,0.089,2020-08-10 07:20:18,m,n\n"
    "160363,160363.01,,TESS,PC,FP,2459605.0,,2923.33,3.144,2021-02-11 04:13:20,s,\n"
)
NEA_CSV = (
    "pl_name,hostname,tic_id,pl_orbper,pl_tranmid,pl_trandur,pl_trandep,discoverymethod\n"
    '"HAT-P-8 b","HAT-P-8","TIC 188876052",3.07634,2456052.75596,3.9016058,0.83,"Transit"\n'
    '"X b","X",,10.0,,,,"Radial Velocity"\n'
    '"Y b","Y","TIC 5",0,2458000.0,2.0,,"Transit"\n'
)
EB_CSV = (
    "tess_id,signal_id,bjd0,period,morph_coeff,prim_width_pf,prim_depth_pf,sec_width_pf,"
    "sec_depth_pf,prim_width_2g,prim_depth_2g,sec_width_2g,sec_depth_2g\n"
    "185259483,1,1544.16,0.31056,0.8366,0.1266,0.098,,,0.32,0.21,,\n"
    "307990280,1,1546.11,2.3159,0.9324,,,0.51,0.026,0.30,0.27,0.4,0.01\n"
    "5,1,1500.0,1.0,-1.0,,,,,,,,\n"
)
TCE_CSV = (
    "#Select Statistics Per TCE From the Data Validation XML Files      \n"
    "#Sectors = s0002-s0002                                             \n"
    "tceid,ticid,tce_plnt_num,sectors,tce_period,tce_time0bt,tce_duration,tce_depth,"
    "tce_model_snr,tce_max_mult_ev,tce_max_sngle_ev\n"
    "00002760710-01,2760710,1,s0002,11.9816,1364.08,2.90362,16617.6,7.87,7.67,6.85\n"
    "00005656273-02,5656273,2,s0002,0.431419,1354.44,0.947406,931.532,-1.0,9.71,9.95\n"
)
TCE_INDEX_MIXED = (
    "<html><body>"
    '<a href="/missions/tess/catalogs/tce/tess2018206190142-s0001-s0002_dvr-tcestats.csv">a</a>'
    '<a href="/missions/tess/catalogs/tce/tess2018235142541-s0002-s0002_dvr-tcestats.csv">b</a>'
    '<a href="/missions/tess/catalogs/tce/tess2018235142541-s0002-s0072_dvr-tcestats.csv">c</a>'
    '<a href="/missions/tess/catalogs/tce/tess2018206190142-s0001-s0001_dvr-tcestats.csv">d</a>'
    "</body></html>"
)
TCE_INDEX = (
    "<html><body>"
    '<a href="/missions/tess/catalogs/tce/tess2018235142541-s0002-s0002_dvr-tcestats.csv">b</a>'
    '<a href="/missions/tess/catalogs/tce/tess2018206190142-s0001-s0001_dvr-tcestats.csv">d</a>'
    '<a href="/missions/tess/catalogs/tce/tess2018290000000-s0004-s0009_dvr-tcestats.csv">e</a>'
    "</body></html>"
)
TCE_FILE = "/tce/tess2018235142541-s0002-s0002_dvr-tcestats.csv"


class Handler(BaseHTTPRequestHandler):
    routes: ClassVar[dict[str, bytes]] = {}
    fail_first: ClassVar[dict[str, int]] = {}
    forced_status: ClassVar[dict[str, int]] = {}
    hits: ClassVar[dict[str, int]] = {}
    lock: ClassVar[threading.Lock] = threading.Lock()

    def log_message(self, *args: object) -> None:
        return

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        with self.lock:
            self.hits[path] = self.hits.get(path, 0) + 1
            hits = self.hits[path]
            failing = self.fail_first.get(path, 0) >= hits
            forced = self.forced_status.get(path)
        if failing:
            self.send_response(503)
            self.end_headers()
            return
        if forced is not None:
            self.send_response(forced)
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
    Handler.forced_status = {}
    Handler.hits = {}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def fast_cfg(cfg: SoloConfig) -> SoloConfig:
    cfg.data.retry_max = 2
    cfg.data.retry_base_s = 0.001
    return cfg


def base(httpd: ThreadingHTTPServer) -> str:
    return f"http://127.0.0.1:{httpd.server_address[1]}"


@pytest.fixture
def published(server: ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch) -> ThreadingHTTPServer:
    root = base(server)
    Handler.routes.update(
        {
            "/toi": TOI_CSV.encode(),
            "/ctoi": CTOI_CSV.encode(),
            "/nea": NEA_CSV.encode(),
            "/eb": EB_CSV.encode(),
            "/tce_index": TCE_INDEX.encode(),
            TCE_FILE: TCE_CSV.encode(),
        }
    )
    monkeypatch.setattr(tables, "TOI_URL", f"{root}/toi")
    monkeypatch.setattr(tables, "CTOI_URL", f"{root}/ctoi")
    monkeypatch.setattr(tables, "NEA_URL", f"{root}/nea")
    monkeypatch.setattr(tables, "TESS_EB_URL", f"{root}/eb")
    monkeypatch.setattr(tables, "TCE_INDEX_URL", f"{root}/tce_index")
    monkeypatch.setattr(tables, "TCE_CATALOG_URL", f"{root}/tce/")
    return server


def raw(text: str) -> pd.DataFrame:
    return read_csv_text(text)


def assert_schema(frame: pd.DataFrame, schema: dict[str, str]) -> None:
    assert list(frame.columns) == list(schema)
    for name, kind in schema.items():
        expected = "object" if kind == "str" else kind
        assert str(frame[name].dtype) == expected, name


def test_btjd_from_bjd_scalar_and_array() -> None:
    assert btjd_from_bjd(2458326.5) == pytest.approx(1326.5)
    out = btjd_from_bjd(np.array([2457000.0, 2458000.0]))
    assert out.tolist() == [0.0, 1000.0]


def test_normalize_toi_maps_units_and_missing_values() -> None:
    frame = normalize_toi(raw(TOI_CSV))
    assert_schema(frame, TOI_SCHEMA)
    first, second = frame.iloc[0], frame.iloc[1]
    assert first["tic_id"] == 231663901
    assert first["toi"] == pytest.approx(101.01)
    assert first["tfopwg_disposition"] == "KP"
    assert first["epoch_btjd"] == pytest.approx(1326.009117)
    assert first["sectors"] == "1,27,67"
    assert first["alerted_utc"] == "2018-09-05T00:00:00Z"
    assert first["comments"] == "WASP-46 b, note"
    assert second["tfopwg_disposition"] == ""
    assert np.isnan(second["period_d"])
    assert np.isnan(second["duration_h"])
    assert np.isnan(second["depth_ppm"])
    assert second["sectors"] == ""
    assert second["updated_utc"] == "2019-06-01T12:30:00Z"
    assert "Planet Name" not in frame.columns


def test_text_columns_survive_parsing_verbatim() -> None:
    text = "TIC ID,TOI,Comments,Sectors,TFOPWG Disposition\n5,1.01,1e5,007,NA\n6,2.01,,8,\n"
    frame = normalize_toi(read_csv_text(text))
    assert frame["comments"].tolist() == ["1e5", ""]
    assert frame["sectors"].tolist() == ["007", "8"]
    assert frame["tfopwg_disposition"].tolist() == ["NA", ""]
    assert frame["tic_id"].tolist() == [5, 6]


def test_normalize_toi_rejects_a_foreign_table() -> None:
    with pytest.raises(TableError):
        normalize_toi(pd.DataFrame({"a": [1]}))


def test_normalize_toi_drops_rows_without_a_tic_and_handles_single_rows() -> None:
    frame = normalize_toi(
        pd.DataFrame({"TIC ID": [7, None], "TOI": [1.01, 2.01], "Sectors": [5, 6]})
    )
    assert frame["tic_id"].tolist() == [7]
    assert frame["sectors"].tolist() == ["5"]
    assert_schema(frame, TOI_SCHEMA)


def test_normalize_ctoi_prefers_the_tfopwg_disposition_and_keeps_only_real_dates() -> None:
    frame = normalize_ctoi(raw(CTOI_CSV))
    assert_schema(frame, CTOI_SCHEMA)
    assert frame["disposition"].tolist() == ["PC", "FP"]
    assert frame["source"].tolist() == ["TESS", "TESS"]
    assert frame["alerted_utc"].tolist() == ["", ""]
    assert frame["updated_utc"].tolist() == ["2020-08-10T07:20:18Z", "2021-02-11T04:13:20Z"]
    assert frame["sectors"].tolist() == ["", ""]
    assert frame["epoch_btjd"].iloc[0] == pytest.approx(1596.9598)
    assert np.isnan(frame["period_d"].iloc[1])
    assert frame["duration_h"].iloc[0] == pytest.approx(0.089)


def test_normalize_nea_parses_tic_strings_and_drops_rows_without_one() -> None:
    frame = normalize_nea(raw(NEA_CSV))
    assert_schema(frame, NEA_SCHEMA)
    assert frame["tic_id"].tolist() == [188876052, 5]
    assert frame["pl_name"].tolist() == ["HAT-P-8 b", "Y b"]
    assert frame["epoch_btjd"].iloc[0] == pytest.approx(-947.24404)
    assert frame["duration_h"].iloc[0] == pytest.approx(3.9016058)
    assert np.isnan(frame["period_d"].iloc[1])
    assert frame["discovery_method"].tolist() == ["Transit", "Transit"]


def test_normalize_tess_eb_falls_back_to_the_gaussian_fit_and_flags_bad_morphology() -> None:
    frame = normalize_tess_eb(raw(EB_CSV))
    assert_schema(frame, EB_SCHEMA)
    assert frame["tic_id"].tolist() == [185259483, 307990280, 5]
    assert frame["epoch_btjd"].tolist() == [1544.16, 1546.11, 1500.0]
    assert frame["depth_pri"].iloc[0] == pytest.approx(0.098)
    assert frame["depth_pri"].iloc[1] == pytest.approx(0.27)
    assert frame["width_pri"].iloc[1] == pytest.approx(0.30)
    assert frame["depth_sec"].iloc[1] == pytest.approx(0.026)
    assert np.isnan(frame["depth_sec"].iloc[0])
    assert frame["morphology"].iloc[0] == pytest.approx(0.8366)
    assert np.isnan(frame["morphology"].iloc[2])
    assert frame["depth_pri_ppm"].iloc[0] == pytest.approx(0.098e6)
    assert frame["depth_sec_ppm"].iloc[1] == pytest.approx(0.026e6)
    assert np.isnan(frame["depth_sec_ppm"].iloc[0])
    assert frame["width_pri_h"].iloc[0] == pytest.approx(0.1266 * 0.31056 * 24.0)
    assert frame["width_pri_h"].iloc[1] == pytest.approx(0.30 * 2.3159 * 24.0)
    assert np.isnan(frame["sec_phase"]).all()


def test_read_csv_text_skips_leading_comment_lines_only() -> None:
    frame = read_csv_text("#a\n# b\nx,y\n1,#2\n")
    assert list(frame.columns) == ["x", "y"]
    assert frame["y"].tolist() == ["#2"]
    with pytest.raises(TableError):
        read_csv_text("#only comments\n")


def test_normalize_spoc_tce_maps_statistics_and_sentinels() -> None:
    frame = normalize_spoc_tce(raw(TCE_CSV), 2)
    assert_schema(frame, TCE_SCHEMA)
    assert frame["tic_id"].tolist() == [2760710, 5656273]
    assert frame["planet_number"].tolist() == [1, 2]
    assert frame["epoch_btjd"].tolist() == [1364.08, 1354.44]
    assert frame["duration_h"].iloc[0] == pytest.approx(2.90362)
    assert frame["max_mes"].tolist() == [7.67, 9.71]
    assert frame["model_snr"].iloc[0] == pytest.approx(7.87)
    assert np.isnan(frame["model_snr"].iloc[1])
    assert frame["sector"].tolist() == [2, 2]


def test_spoc_tce_file_name_matches_only_the_single_sector_file() -> None:
    assert (
        spoc_tce_file_name(TCE_INDEX_MIXED, 2) == "tess2018235142541-s0002-s0002_dvr-tcestats.csv"
    )
    assert (
        spoc_tce_file_name(TCE_INDEX_MIXED, 1) == "tess2018206190142-s0001-s0001_dvr-tcestats.csv"
    )
    newer = TCE_INDEX_MIXED + "tess2019000000000-s0002-s0002_dvr-tcestats.csv"
    assert spoc_tce_file_name(newer, 2) == "tess2019000000000-s0002-s0002_dvr-tcestats.csv"
    with pytest.raises(TableError):
        spoc_tce_file_name(TCE_INDEX_MIXED, 3)


def test_toi_table_is_cached_with_a_sidecar_and_not_refetched(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    first = tables.toi_table(fast_cfg)
    second = tables.toi_table(fast_cfg)
    assert Handler.hits["/toi"] == 1
    pd.testing.assert_frame_equal(first, second)
    directory = tables_dir(fast_cfg)
    text = (directory / "toi.csv").read_text(encoding="utf-8")
    assert text == TOI_CSV
    meta = json.loads((directory / "toi.json").read_text(encoding="utf-8"))
    assert set(meta) >= {"fetched_at", "url", "n_rows", "sha256"}
    assert meta["n_rows"] == 2
    assert meta["url"].endswith("/toi")
    assert meta["sha256"] == hashlib.sha256(TOI_CSV.encode("utf-8")).hexdigest()
    assert not list(directory.glob("*.tmp"))


def test_refresh_and_expiry_force_a_new_fetch(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    tables.toi_table(fast_cfg)
    tables.toi_table(fast_cfg, refresh=True)
    assert Handler.hits["/toi"] == 2
    tables.toi_table(fast_cfg, max_age_days=7.0)
    assert Handler.hits["/toi"] == 2
    later = datetime.now(UTC) + timedelta(days=8)
    monkeypatch.setattr(tables, "_utcnow", lambda: later)
    tables.toi_table(fast_cfg)
    assert Handler.hits["/toi"] == 3
    tables.toi_table(fast_cfg, max_age_days=30.0)
    assert Handler.hits["/toi"] == 3


def test_stale_cache_is_used_with_a_warning_when_the_fetch_fails(
    published: ThreadingHTTPServer,
    fast_cfg: SoloConfig,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    good = tables.toi_table(fast_cfg)
    Handler.fail_first["/toi"] = 1000
    monkeypatch.setattr(tables, "_utcnow", lambda: datetime.now(UTC) + timedelta(days=30))
    with caplog.at_level(logging.WARNING):
        stale = tables.toi_table(fast_cfg)
    pd.testing.assert_frame_equal(good, stale)
    assert "tables.stale_cache" in caplog.text
    assert Handler.hits["/toi"] == 1 + fast_cfg.data.retry_max + 1


def test_missing_cache_and_failed_fetch_raise_table_error(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    Handler.routes.pop("/ctoi")
    with pytest.raises(TableError):
        tables.ctoi_table(fast_cfg)
    assert not (tables_dir(fast_cfg) / "ctoi.csv").exists()


def test_html_error_page_is_rejected_and_never_cached(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    Handler.routes["/nea"] = b"<html><body>maintenance window</body></html>"
    with pytest.raises(TableError):
        tables.nea_table(fast_cfg)
    assert not (tables_dir(fast_cfg) / "nea.csv").exists()
    Handler.routes["/nea"] = NEA_CSV.encode()
    assert len(tables.nea_table(fast_cfg)) == 2
    Handler.routes["/nea"] = b"<html><body>maintenance window</body></html>"
    assert len(tables.nea_table(fast_cfg, refresh=True)) == 2


def test_corrupted_cache_is_refetched(published: ThreadingHTTPServer, fast_cfg: SoloConfig) -> None:
    tables.tess_eb_table(fast_cfg)
    path = tables_dir(fast_cfg) / "tess_eb.csv"
    path.write_text("garbage\n", encoding="utf-8")
    frame = tables.tess_eb_table(fast_cfg)
    assert len(frame) == 3
    assert Handler.hits["/eb"] == 2
    assert path.read_text(encoding="utf-8") == EB_CSV


def test_each_public_table_returns_its_normalized_schema(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    assert_schema(tables.toi_table(fast_cfg), TOI_SCHEMA)
    assert_schema(tables.ctoi_table(fast_cfg), CTOI_SCHEMA)
    assert_schema(tables.nea_table(fast_cfg), NEA_SCHEMA)
    assert_schema(tables.tess_eb_table(fast_cfg), EB_SCHEMA)
    assert_schema(tables.spoc_tce_table(2, fast_cfg), TCE_SCHEMA)


def test_nea_query_parameters_are_sent(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    seen: list[str] = []

    class Spy(requests.Session):
        def get(self, url, **kwargs):
            seen.append(
                requests.Request("GET", url, params=kwargs.get("params")).prepare().url or ""
            )
            return super().get(url, **kwargs)

    tables.nea_table(fast_cfg, session=Spy())
    assert len(seen) == 1
    assert "pscomppars" in seen[0] and "format=csv" in seen[0]
    meta = json.loads((tables_dir(fast_cfg) / "nea.json").read_text(encoding="utf-8"))
    assert "pscomppars" in meta["url"]


def test_spoc_tce_discovers_the_dated_file_and_caches_per_sector(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    frame = tables.spoc_tce_table(2, fast_cfg)
    assert len(frame) == 2
    assert Handler.hits["/tce_index"] == 1 and Handler.hits[TCE_FILE] == 1
    tables.spoc_tce_table(2, fast_cfg)
    assert Handler.hits["/tce_index"] == 1 and Handler.hits[TCE_FILE] == 1
    directory = tables_dir(fast_cfg)
    meta = json.loads((directory / "spoc_tce_s0002.json").read_text(encoding="utf-8"))
    assert meta["url"].endswith(TCE_FILE)
    assert meta["n_rows"] == 2 and meta["sector"] == 2
    with pytest.raises(TableError):
        tables.spoc_tce_table(3, fast_cfg)
    Handler.routes["/tce/tess2018206190142-s0001-s0001_dvr-tcestats.csv"] = TCE_CSV.encode()
    other = tables.spoc_tce_table(1, fast_cfg)
    assert other["sector"].unique().tolist() == [1]
    assert (directory / "spoc_tce_s0001.csv").is_file()


def test_spoc_tce_default_expiry_is_a_year(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    tables.spoc_tce_table(2, fast_cfg)
    monkeypatch.setattr(tables, "_utcnow", lambda: datetime.now(UTC) + timedelta(days=300))
    tables.spoc_tce_table(2, fast_cfg)
    assert Handler.hits[TCE_FILE] == 1
    monkeypatch.setattr(tables, "_utcnow", lambda: datetime.now(UTC) + timedelta(days=400))
    tables.spoc_tce_table(2, fast_cfg)
    assert Handler.hits[TCE_FILE] == 2


def test_fetch_text_backs_off_exponentially_on_503(
    server: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    Handler.routes["/x"] = b"a,b\n1,2\n"
    Handler.fail_first["/x"] = 2
    delays: list[float] = []
    text, url = fetch_text(requests.Session(), base(server) + "/x", fast_cfg, sleep=delays.append)
    assert text == "a,b\n1,2\n"
    assert url.endswith("/x")
    assert delays == [fast_cfg.data.retry_base_s, fast_cfg.data.retry_base_s * 2]


def test_fetch_text_gives_up_after_the_retry_budget(
    server: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    Handler.fail_first["/x"] = 1000
    with pytest.raises(TableError, match="gave up"):
        fetch_text(requests.Session(), base(server) + "/x", fast_cfg, sleep=lambda _: None)
    assert Handler.hits["/x"] == fast_cfg.data.retry_max + 1


def test_fetch_text_does_not_retry_not_found_but_retries_rate_limits(
    server: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    delays: list[float] = []
    with pytest.raises(TableError, match="HTTP 404"):
        fetch_text(requests.Session(), base(server) + "/missing", fast_cfg, sleep=delays.append)
    assert delays == [] and Handler.hits["/missing"] == 1
    Handler.forced_status["/limited"] = 429
    with pytest.raises(TableError, match="gave up"):
        fetch_text(requests.Session(), base(server) + "/limited", fast_cfg, sleep=delays.append)
    assert len(delays) == fast_cfg.data.retry_max


def test_fetch_text_retries_connection_errors_and_timeouts(fast_cfg: SoloConfig) -> None:
    errors: list[Exception] = [requests.ConnectionError("down"), requests.Timeout("slow")]

    class Flaky(requests.Session):
        def get(self, url, **kwargs):
            if errors:
                raise errors.pop(0)
            response = requests.Response()
            response.status_code = 200
            response._content = b"a\n1\n"
            response.url = url
            return response

    delays: list[float] = []
    text, _ = fetch_text(Flaky(), "http://example.invalid/x", fast_cfg, sleep=delays.append)
    assert text == "a\n1\n"
    assert len(delays) == 2

    class Down(requests.Session):
        def get(self, url, **kwargs):
            raise requests.ConnectionError("down")

    delays.clear()
    with pytest.raises(TableError, match="gave up"):
        fetch_text(Down(), "http://example.invalid/x", fast_cfg, sleep=delays.append)
    assert len(delays) == fast_cfg.data.retry_max


def test_injected_session_is_used_for_every_request(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    calls: list[str] = []

    class Spy(requests.Session):
        def get(self, url, **kwargs):
            calls.append(url)
            return super().get(url, **kwargs)

    tables.spoc_tce_table(2, fast_cfg, session=Spy())
    assert len(calls) == 2


def test_known_sources_loads_all_tables_and_looks_up_by_tic(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    known = known_sources(fast_cfg, 2)
    assert isinstance(known, KnownSources)
    assert known.sector == 2
    assert known.toi_for(231663901)["toi"].tolist() == [pytest.approx(101.01)]
    assert known.toi_for(np.int64(231663901)).shape[0] == 1
    assert known.ctoi_for(17361)["ctoi"].tolist() == [pytest.approx(17361.01)]
    assert known.nea_for(188876052)["pl_name"].tolist() == ["HAT-P-8 b"]
    assert known.eb_for(185259483)["period_d"].tolist() == [pytest.approx(0.31056)]
    assert known.tces_for(5656273)["planet_number"].tolist() == [2]
    for lookup in (known.toi_for, known.ctoi_for, known.nea_for, known.eb_for, known.tces_for):
        empty = lookup(999)
        assert len(empty) == 0
    assert list(known.tces_for(999).columns) == list(TCE_SCHEMA)
    assert list(known.toi_for(999).columns) == list(TOI_SCHEMA)


def test_known_sources_include_limits_the_fetches(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    known = known_sources(fast_cfg, 2, include=("toi", "tce"))
    assert len(known.toi) == 2 and len(known.tce) == 2
    assert len(known.ctoi) == 0 and len(known.nea) == 0 and len(known.eb) == 0
    assert list(known.eb.columns) == list(EB_SCHEMA)
    assert list(known.nea.columns) == list(NEA_SCHEMA)
    assert "/ctoi" not in Handler.hits and "/nea" not in Handler.hits and "/eb" not in Handler.hits
    with pytest.raises(ValueError):
        known_sources(fast_cfg, 2, include=("toi", "bogus"))


def test_known_sources_defaults_to_empty_frames() -> None:
    known = KnownSources()
    assert len(known.toi_for(1)) == 0
    assert list(known.ctoi_for(1).columns) == list(CTOI_SCHEMA)
    assert len(known.tces_for(1)) == 0


def tce_frame(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "tic_id": rng.integers(1, 5_000, n).astype("int64"),
            "planet_number": np.ones(n, dtype="int64"),
            "epoch_btjd": np.zeros(n),
            "period_d": np.ones(n),
            "duration_h": np.ones(n),
            "depth_ppm": np.ones(n),
            "model_snr": np.ones(n),
            "max_mes": np.ones(n),
            "sector": np.full(n, 2, dtype="int64"),
        }
    )


def count_frame_scans(monkeypatch: pytest.MonkeyPatch, lookups: Callable[[], int]) -> int:
    scans: list[object] = []
    original = pd.DataFrame.__getitem__

    def counting(self: pd.DataFrame, key: object) -> object:
        scans.append(key)
        return original(self, key)

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "__getitem__", counting)
        lookups()
    return len(scans)


def test_known_sources_lookup_is_indexed_not_scanned(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = tce_frame(50_000)
    known = KnownSources(tce=frame)
    assert set(known._indices["tce"]) == set(frame["tic_id"].tolist())
    expected = int(frame["tic_id"].between(1, 500).sum())
    totals: list[int] = []

    def lookups() -> int:
        totals.append(sum(len(known.tces_for(tic)) for tic in range(1, 501)))
        return totals[-1]

    assert count_frame_scans(monkeypatch, lookups) == 0
    assert totals == [expected]
    rows = known.tces_for(int(frame["tic_id"].iloc[123]))
    assert (rows["tic_id"] == frame["tic_id"].iloc[123]).all()


def test_the_scan_counter_detects_a_naive_per_call_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = tce_frame(2_000)
    known = KnownSources(tce=frame)

    def naive(self: KnownSources, name: str, tic_id: int) -> pd.DataFrame:
        rows: pd.DataFrame = getattr(self, name)
        return rows[rows["tic_id"] == int(tic_id)]

    monkeypatch.setattr(KnownSources, "_rows", naive)
    scans = count_frame_scans(monkeypatch, lambda: len(known.tces_for(7)))
    assert scans >= 2


CTOI_GARBAGE_CSV = (
    "TIC ID,CTOI,Promoted to TOI,Discovery Data Source,User Disposition,TFOPWG Disposition,"
    "Transit Epoch (BJD),Period (days),Depth ppm,Duration (hrs),CTOI lastmod,User,Notes\n"
    "1,1.01,,TESS,PC,,2515862.81,4.5,1000,2.0,2020-08-10 07:20:18,conzo,n\n"
    "2,2.01,,TESS,PC,,24571336.68,4.5,1000,2.0,2020-08-10 07:20:18,pluda,n\n"
    "3,3.01,,TESS,PC,,2827349,4.5,1000,2.0,2020-08-10 07:20:18,nunes,n\n"
    "4,4.01,,TESS,PC,,2457000,4.5,1000,2.0,2020-08-10 07:20:18,deen,n\n"
    "5,5.01,,TESS,PC,,2457000.6558,4.5,1000,2.0,2020-08-10 07:20:18,roche,n\n"
    "6,6.01,,TESS,PC,,2458596.9598,2459516.534,1000,2.0,2020-08-10 07:20:18,x,n\n"
    "7,7.01,,TESS,PC,,2458596.9598,3.6,0.00077,2.0,2020-08-10 07:20:18,x,n\n"
    "8,8.01,,TESS,PC,,2458596.9598,3.6,1000,0.089,2020-08-10 07:20:18,montalto,n\n"
    "9,9.01,,TESS,PC,,2458596.9598,3.6,1000,2.5,2020-08-10 07:20:18,montalto,n\n"
    "10,10.01,,TESS,PC,,2458596.9598,3.6,1000,0.089,2020-08-10 07:20:18,loftus,n\n"
    "11,11.01,,TESS,PC,,2458596.9598,3.6,1000,2.0,2020-08-10 07:20:18,x,n\n"
    "12,12.01,,TESS,PC,,2458596.9598,0.05,1000,2.0,2020-08-10 07:20:18,x,n\n"
)


def test_normalize_ctoi_blanks_impossible_values_and_records_why(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        frame = normalize_ctoi(raw(CTOI_GARBAGE_CSV))
    assert_schema(frame, CTOI_SCHEMA)
    assert len(frame) == 12
    bad_epochs = frame.iloc[:5]
    assert bad_epochs["epoch_btjd"].isna().all()
    assert (bad_epochs["quality_note"] == "epoch_out_of_range").all()
    assert bad_epochs["period_d"].tolist() == [4.5] * 5
    assert frame["epoch_btjd"].iloc[5:].tolist() == [pytest.approx(1596.9598)] * 7
    assert np.isnan(frame["period_d"].iloc[5])
    assert frame["quality_note"].iloc[5] == "period_out_of_range"
    assert np.isnan(frame["depth_ppm"].iloc[6])
    assert frame["quality_note"].iloc[6] == "depth_below_1ppm"
    assert frame["duration_h"].iloc[7] == pytest.approx(0.089 * 24.0)
    assert frame["quality_note"].iloc[7] == "duration_days_to_hours"
    assert frame["duration_h"].iloc[8] == pytest.approx(2.5)
    assert frame["duration_h"].iloc[9] == pytest.approx(0.089)
    assert frame["quality_note"].iloc[8:11].tolist() == ["", "", ""]
    assert np.isnan(frame["period_d"].iloc[11])
    assert frame["quality_note"].iloc[11] == "period_out_of_range"
    assert "tables.ctoi_invalid_values" in caplog.text


def test_normalize_ctoi_keeps_every_plausible_row_untouched() -> None:
    frame = normalize_ctoi(raw(CTOI_CSV))
    assert frame["quality_note"].tolist() == ["", ""]
    assert frame["epoch_btjd"].iloc[1] == pytest.approx(2459605.0 - tables.BJD_OFFSET)


def test_normalize_ctoi_notes_accumulate_per_row() -> None:
    text = (
        "TIC ID,CTOI,Transit Epoch (BJD),Period (days),Depth ppm,Duration (hrs),User\n"
        "1,1.01,2515862.81,6000,0.5,0.1,montalto\n"
    )
    frame = normalize_ctoi(raw(text))
    assert frame["quality_note"].iloc[0].split(",") == [
        "epoch_out_of_range",
        "period_out_of_range",
        "depth_below_1ppm",
        "duration_days_to_hours",
    ]


TOI_HEADER = TOI_CSV.split("\n", 1)[0] + "\n"


def toi_csv(n: int, *, finite_epochs: int | None = None) -> str:
    finite = n if finite_epochs is None else finite_epochs
    lines = [TOI_HEADER]
    for i in range(n):
        epoch = f"{2458326.0 + i:.4f}" if i < finite else ""
        period = f"{2.0 + i / 10.0:.3f}" if i < finite else ""
        lines.append(
            f"{1000 + i},{i + 1}.01,PC,spoc,SPOC,{epoch},{period},2.5,500,1,"
            "2018-09-05,2024-09-06,,x\n"
        )
    return "".join(lines)


def disk_state(cfg: SoloConfig, stem: str) -> tuple[bytes, dict[str, object]]:
    directory = tables_dir(cfg)
    meta = json.loads((directory / f"{stem}.json").read_text(encoding="utf-8"))
    core = {key: meta[key] for key in ("fetched_at", "sha256", "n_rows", "url")}
    return (directory / f"{stem}.csv").read_bytes(), core


def renamed_columns() -> str:
    return toi_csv(20).replace("Epoch (BJD)", "Transit Epoch").replace("Period (days)", "Orbit")


REJECTED_FETCHES: dict[str, Callable[[], str]] = {
    "renamed_columns": renamed_columns,
    "header_only": lambda: TOI_HEADER,
    "truncated": lambda: toi_csv(5),
    "all_nan_epoch": lambda: toi_csv(20, finite_epochs=0),
    "epoch_mostly_missing": lambda: toi_csv(20, finite_epochs=10),
}


@pytest.mark.parametrize("case", list(REJECTED_FETCHES))
def test_a_degraded_fetch_never_replaces_a_good_cache(
    published: ThreadingHTTPServer,
    fast_cfg: SoloConfig,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    Handler.routes["/toi"] = toi_csv(20).encode()
    good = tables.toi_table(fast_cfg)
    before = disk_state(fast_cfg, "toi")
    Handler.routes["/toi"] = REJECTED_FETCHES[case]().encode()
    with caplog.at_level(logging.WARNING):
        again = tables.toi_table(fast_cfg, refresh=True)
    pd.testing.assert_frame_equal(good, again)
    assert disk_state(fast_cfg, "toi") == before
    assert Handler.hits["/toi"] == 2
    assert "tables.fetch_rejected" in caplog.text
    assert not list(tables_dir(fast_cfg).glob("*.tmp"))


def test_a_rejected_first_fetch_raises_and_writes_nothing(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    Handler.routes["/toi"] = renamed_columns().encode()
    with pytest.raises(TableError):
        tables.toi_table(fast_cfg)
    assert not (tables_dir(fast_cfg) / "toi.csv").exists()
    assert not (tables_dir(fast_cfg) / "toi.json").exists()


@pytest.mark.parametrize(
    ("stem", "route", "good", "bad", "call"),
    [
        (
            "nea",
            "/nea",
            NEA_CSV,
            NEA_CSV.replace("pl_orbper", "orbital_period").replace("pl_tranmid", "mid_time"),
            tables.nea_table,
        ),
        (
            "tess_eb",
            "/eb",
            EB_CSV,
            EB_CSV.replace("bjd0", "t0").replace(",period,", ",orbit,"),
            tables.tess_eb_table,
        ),
        (
            "ctoi",
            "/ctoi",
            CTOI_CSV,
            CTOI_CSV.replace("Transit Epoch (BJD)", "Epoch").replace("Period (days)", "Orbit"),
            tables.ctoi_table,
        ),
    ],
)
def test_renamed_ephemeris_columns_are_rejected_for_every_table(
    published: ThreadingHTTPServer,
    fast_cfg: SoloConfig,
    stem: str,
    route: str,
    good: str,
    bad: str,
    call: Callable[..., pd.DataFrame],
) -> None:
    Handler.routes[route] = good.encode()
    first = call(fast_cfg)
    before = disk_state(fast_cfg, stem)
    Handler.routes[route] = bad.encode()
    again = call(fast_cfg, refresh=True)
    pd.testing.assert_frame_equal(first, again)
    assert disk_state(fast_cfg, stem) == before


def test_spoc_tce_renamed_columns_are_rejected(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    first = tables.spoc_tce_table(2, fast_cfg)
    before = disk_state(fast_cfg, "spoc_tce_s0002")
    Handler.routes[TCE_FILE] = TCE_CSV.replace("tce_time0bt", "t0").encode()
    again = tables.spoc_tce_table(2, fast_cfg, refresh=True)
    pd.testing.assert_frame_equal(first, again)
    assert disk_state(fast_cfg, "spoc_tce_s0002") == before


def test_a_damaged_cache_on_disk_is_refetched(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig, caplog: pytest.LogCaptureFixture
) -> None:
    Handler.routes["/toi"] = toi_csv(20).encode()
    good = tables.toi_table(fast_cfg)
    damaged = renamed_columns()
    directory = tables_dir(fast_cfg)
    atomic.atomic_write_text(directory / "toi.csv", damaged)
    meta = json.loads((directory / "toi.json").read_text(encoding="utf-8"))
    meta["sha256"] = hashlib.sha256(damaged.encode("utf-8")).hexdigest()
    atomic.atomic_write_text(directory / "toi.json", json.dumps(meta))
    with caplog.at_level(logging.WARNING):
        healed = tables.toi_table(fast_cfg)
    pd.testing.assert_frame_equal(good, healed)
    assert Handler.hits["/toi"] == 2
    assert "tables.cache_invalid" in caplog.text
    assert (directory / "toi.csv").read_text(encoding="utf-8") == toi_csv(20)


def test_a_legitimate_shrink_needs_the_explicit_override(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    Handler.routes["/toi"] = toi_csv(20).encode()
    tables.toi_table(fast_cfg)
    Handler.routes["/toi"] = toi_csv(12).encode()
    assert len(tables.toi_table(fast_cfg, refresh=True)) == 20
    assert len(tables.toi_table(fast_cfg, refresh=True, accept_shrink=True)) == 12
    assert len(tables.toi_table(fast_cfg)) == 12
    assert disk_state(fast_cfg, "toi")[1]["n_rows"] == 12


def test_the_spoc_tce_table_is_exempt_from_the_shrink_guard(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    assert len(tables.spoc_tce_table(2, fast_cfg)) == 2
    one_row = "".join(TCE_CSV.splitlines(keepends=True)[:-1])
    Handler.routes[TCE_FILE] = one_row.encode()
    assert len(tables.spoc_tce_table(2, fast_cfg, refresh=True)) == 1


def test_a_rejected_refresh_backs_off_instead_of_downloading_on_every_call(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    Handler.routes["/toi"] = toi_csv(20).encode()
    good = tables.toi_table(fast_cfg)
    start = datetime.now(UTC) + timedelta(days=8)
    monkeypatch.setattr(tables, "_utcnow", lambda: start)
    Handler.routes["/toi"] = toi_csv(5).encode()
    assert len(tables.toi_table(fast_cfg)) == 20
    assert Handler.hits["/toi"] == 2
    pd.testing.assert_frame_equal(tables.toi_table(fast_cfg), good)
    pd.testing.assert_frame_equal(tables.toi_table(fast_cfg), good)
    assert Handler.hits["/toi"] == 2
    monkeypatch.setattr(tables, "_utcnow", lambda: start + timedelta(hours=7))
    tables.toi_table(fast_cfg)
    assert Handler.hits["/toi"] == 3
    assert len(tables.toi_table(fast_cfg, refresh=True)) == 20
    assert Handler.hits["/toi"] == 4


def test_a_lone_carriage_return_does_not_defeat_the_checksum(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    Handler.routes["/toi"] = TOI_CSV.replace("note", "no\rte").encode()
    first = tables.toi_table(fast_cfg)
    second = tables.toi_table(fast_cfg)
    assert Handler.hits["/toi"] == 1
    pd.testing.assert_frame_equal(first, second)
    assert b"\r" not in (tables_dir(fast_cfg) / "toi.csv").read_bytes()
    assert first["comments"].iloc[0] == "WASP-46 b, no\nte"


def test_a_cache_holding_a_carriage_return_is_hashed_byte_for_byte(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    text = TOI_CSV.replace("note", "no\rte")
    directory = tables_dir(fast_cfg)
    (directory / "toi.csv").write_bytes(text.encode("utf-8"))
    meta = {
        "fetched_at": datetime.now(UTC).isoformat(),
        "url": "http://x/toi",
        "n_rows": 2,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    (directory / "toi.json").write_text(json.dumps(meta), encoding="utf-8")
    assert len(tables.toi_table(fast_cfg)) == 2
    assert "/toi" not in Handler.hits


def flaky_replace(monkeypatch: pytest.MonkeyPatch, failures: int | None) -> dict[str, int]:
    original = os.replace
    state = {"left": 10**9 if failures is None else failures, "calls": 0}

    def replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        state["calls"] += 1
        if state["left"] > 0:
            state["left"] -= 1
            raise PermissionError(5, "Access is denied")
        original(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setitem(atomic.replace_with_retry.__kwdefaults__, "base_delay_s", 0.0)
    return state


def test_store_survives_transient_permission_errors(
    fast_cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = flaky_replace(monkeypatch, 3)
    csv_path, meta_path = tables._paths(fast_cfg, "toi")
    tables._store(csv_path, meta_path, TOI_CSV, "http://x/toi", 2, {})
    assert csv_path.read_text(encoding="utf-8") == TOI_CSV
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["sha256"] == hashlib.sha256(TOI_CSV.encode("utf-8")).hexdigest()
    assert state["calls"] == 5
    assert not list(csv_path.parent.glob("*.tmp"))


def test_a_failed_cache_write_does_not_discard_the_fetched_table(
    published: ThreadingHTTPServer,
    fast_cfg: SoloConfig,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    flaky_replace(monkeypatch, None)
    with caplog.at_level(logging.WARNING):
        frame = tables.toi_table(fast_cfg)
    assert len(frame) == 2
    assert "tables.cache_write_failed" in caplog.text
    directory = tables_dir(fast_cfg)
    assert not list(directory.glob("*.tmp"))
    assert not (directory / "toi.csv").exists()


def test_concurrent_stores_to_one_table_never_raise(fast_cfg: SoloConfig) -> None:
    csv_path, meta_path = tables._paths(fast_cfg, "toi")
    texts = [f"a,b\n{i},1\n" for i in range(4)]
    errors: list[BaseException] = []
    barrier = threading.Barrier(len(texts))

    def work(text: str) -> None:
        barrier.wait()
        for _ in range(10):
            try:
                tables._store(csv_path, meta_path, text, "http://x", 1, {})
            except BaseException as exc:
                errors.append(exc)

    threads = [threading.Thread(target=work, args=(text,)) for text in texts]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert csv_path.read_text(encoding="utf-8") in texts
    assert not list(csv_path.parent.glob("*.tmp"))


def test_known_sources_records_a_snapshot_for_every_table(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    known = known_sources(fast_cfg, 2)
    assert set(known.snapshots) == {"toi", "ctoi", "nea", "eb", "tce"}
    stems = {
        "toi": "toi",
        "ctoi": "ctoi",
        "nea": "nea",
        "eb": "tess_eb",
        "tce": "spoc_tce_s0002",
    }
    directory = tables_dir(fast_cfg)
    for name, stem in stems.items():
        snapshot = known.snapshots[name]
        digest = hashlib.sha256((directory / f"{stem}.csv").read_bytes()).hexdigest()
        assert snapshot.sha256 == digest
        assert snapshot.table == stem
        assert snapshot.stale is False and snapshot.stale_reason == ""
        assert snapshot.n_rows == len(
            read_csv_text((directory / f"{stem}.csv").read_text(encoding="utf-8"))
        )
        assert snapshot.fetched_at.endswith("+00:00")
        assert snapshot.age_days is not None and snapshot.age_days < 1.0
    assert known.snapshots["tce"].url.endswith(TCE_FILE)
    provenance = json.loads(json.dumps(known.provenance(), allow_nan=False))
    assert provenance["toi"]["sha256"] == known.snapshots["toi"].sha256
    assert set(provenance["eb"]) == {
        "table",
        "url",
        "fetched_at",
        "sha256",
        "n_rows",
        "age_days",
        "stale",
        "stale_reason",
    }


def test_known_sources_snapshot_exposes_a_stale_fallback(
    published: ThreadingHTTPServer,
    fast_cfg: SoloConfig,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    known_sources(fast_cfg, 2, include=("toi", "tce"))
    Handler.fail_first["/toi"] = 1000
    monkeypatch.setattr(tables, "_utcnow", lambda: datetime.now(UTC) + timedelta(days=30))
    with caplog.at_level(logging.WARNING):
        known = known_sources(fast_cfg, 2, include=("toi", "tce"))
    assert len(known.toi) == 2
    toi = known.snapshots["toi"]
    assert toi.stale is True
    assert toi.age_days is not None and toi.age_days > 29.0
    assert "fetch" in toi.stale_reason
    assert known.snapshots["tce"].stale is False
    assert known.provenance()["toi"]["stale"] is True
    assert "tables.snapshot_stale" in caplog.text


def test_known_sources_snapshot_exposes_a_schema_break(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    known_sources(fast_cfg, 2, include=("toi",))
    Handler.routes["/toi"] = TOI_CSV.replace("Epoch (BJD)", "Epoch").encode()
    monkeypatch.setattr(tables, "_utcnow", lambda: datetime.now(UTC) + timedelta(days=10))
    known = known_sources(fast_cfg, 2, include=("toi",))
    assert known.snapshots["toi"].stale is True
    assert "rejected" in known.snapshots["toi"].stale_reason
    assert "Epoch (BJD)" in known.snapshots["toi"].stale_reason


def test_known_sources_stale_ceiling_is_opt_in(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    known_sources(fast_cfg, 2, include=("toi",))
    Handler.fail_first["/toi"] = 1000
    monkeypatch.setattr(tables, "_utcnow", lambda: datetime.now(UTC) + timedelta(days=40))
    assert known_sources(fast_cfg, 2, include=("toi",)).snapshots["toi"].stale is True
    assert known_sources(fast_cfg, 2, include=("toi",), max_stale_days=60.0).snapshots["toi"].stale
    with pytest.raises(TableError, match="stale"):
        known_sources(fast_cfg, 2, include=("toi",), max_stale_days=30.0)


def test_known_sources_without_a_load_has_no_snapshots() -> None:
    known = KnownSources()
    assert known.snapshots == {}
    assert known.provenance() == {}


def test_table_snapshot_of_a_missing_or_foreign_cache(fast_cfg: SoloConfig) -> None:
    assert tables.table_snapshot(fast_cfg, "toi") is None
    directory = tables_dir(fast_cfg)
    (directory / "toi.csv").write_bytes(TOI_CSV.encode("utf-8"))
    snapshot = tables.table_snapshot(fast_cfg, "toi")
    assert snapshot is not None
    assert snapshot.stale is True and snapshot.fetched_at == ""
    assert snapshot.n_rows == 2
    assert snapshot.sha256 == hashlib.sha256(TOI_CSV.encode("utf-8")).hexdigest()


REAL_EB_HEADER = (
    "tess_id,signal_id,date_added,date_modified,source,ra,dec,pmra,pmdec,Tmag,bjd0,bjd0_uncert,"
    "period,period_uncert,morph_coeff,prim_width_pf,prim_depth_pf,prim_pos_pf,sec_width_pf,"
    "sec_depth_pf,sec_pos_pf,prim_width_2g,prim_depth_2g,prim_pos_2g,sec_width_2g,sec_depth_2g,"
    "sec_pos_2g,sectors\n"
)
REAL_EB_ROW_TIC_309792357 = (
    "309792357,1,2020-07-28 21:18:11.340822,2021-09-16 17:41:10.652967,Light Curve File (LCF),"
    "80.1054811875788,-59.8956843110695,45.702,58.4546,10.0391,1675.63540658457,"
    "0.0013841147967923,314.616737202224,0.0007904691275371,0.19863103,0.0007607052066039999,"
    "0.006751842189260001,1.0001267130027591,,,,0.0013436714230475,0.012770526461393998,"
    "0.0001212433784139,0.0012325760846089,0.0121048699729352,0.3334153954139499,"
    '"1,2,3,4,5,6,7,8,9,10,11,12,13,27,29,30,31,32,33,34,35,36,37"\n'
)


def test_real_eb_row_exposes_ephemeris_units_and_secondary_phase() -> None:
    frame = normalize_tess_eb(raw(REAL_EB_HEADER + REAL_EB_ROW_TIC_309792357))
    assert_schema(frame, EB_SCHEMA)
    row = frame.iloc[0]
    assert row["tic_id"] == 309792357
    assert row["period_d"] == pytest.approx(314.616737202224)
    assert row["epoch_btjd"] == pytest.approx(1675.63540658457)
    assert row["morphology"] == pytest.approx(0.19863103)
    assert row["depth_pri"] == pytest.approx(0.006751842189260001)
    assert row["depth_pri_ppm"] == pytest.approx(6751.842189260001)
    assert row["depth_sec_ppm"] == pytest.approx(12104.8733)
    assert row["width_pri_h"] == pytest.approx(0.0007607052066039999 * 314.616737202224 * 24.0)
    assert row["width_sec_h"] == pytest.approx(0.0012325760846089 * 314.616737202224 * 24.0)
    assert row["sec_phase"] == pytest.approx(0.3334153954139499 - 0.0001212433784139)
    projected = row["epoch_btjd"] - row["period_d"]
    assert projected == pytest.approx(1361.0187, abs=1e-3)


def test_eb_secondary_phase_prefers_the_polyfit_pair_and_wraps() -> None:
    text = (
        "tess_id,bjd0,period,prim_pos_pf,sec_pos_pf,prim_pos_2g,sec_pos_2g,prim_depth_pf\n"
        "1,1500.0,2.0,0.9990,0.4985,0.0,0.7,0.2\n"
        "2,1500.0,2.0,,,0.9998,0.5002,1.5\n"
        "3,1500.0,0.0,,,,,0.1\n"
    )
    frame = normalize_tess_eb(raw(text))
    assert frame["sec_phase"].iloc[0] == pytest.approx(0.4995)
    assert frame["sec_phase"].iloc[1] == pytest.approx(0.5004)
    assert np.isnan(frame["sec_phase"].iloc[2])
    assert frame["depth_pri_ppm"].iloc[0] == pytest.approx(200000.0)
    assert np.isnan(frame["depth_pri_ppm"].iloc[1])
    assert np.isnan(frame["width_pri_h"]).all()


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
    raise AssertionError("the guard must not be consulted for a cached table")


def test_table_fetch_goes_through_the_guard_and_records_the_bytes(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    session = DownloadSession(fast_cfg, "catalogue tables", explicit=False)
    tables.toi_table(fast_cfg, guard=session)
    assert session.files_recorded == 1
    assert session.bytes_recorded == len(TOI_CSV.encode("utf-8"))
    started = [n for n in read_notifications(fast_cfg) if n.kind == "download_started"]
    assert len(started) == 1 and started[0].message.startswith("toi: ")


def test_fresh_cache_never_touches_the_guard(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    tables.toi_table(fast_cfg)
    monkeypatch.setattr(DownloadSession, "allow", refuse_allow)
    monkeypatch.setattr(
        guard, "drive_status", lambda cfg: (_ for _ in ()).throw(AssertionError("no drive check"))
    )
    tables.toi_table(fast_cfg)
    assert Handler.hits["/toi"] == 1


def test_known_sources_share_one_guard_across_all_tables(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    session = DownloadSession(fast_cfg, "catalogue tables", explicit=False)
    sources = tables.known_sources(fast_cfg, 2, guard=session)
    assert session.files_recorded == 6
    assert len(sources.toi) == 2
    kinds = [n.kind for n in read_notifications(fast_cfg)]
    assert kinds.count("download_started") == 1


def test_blocked_download_without_a_cache_is_a_table_error_and_fetches_nothing(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    fast_cfg.data.max_auto_download_gb = 0.0
    with pytest.raises(TableError, match="no cache is available") as caught:
        tables.toi_table(fast_cfg)
    assert isinstance(caught.value.__cause__, DownloadBlocked)
    assert caught.value.__cause__.reason == "ceiling"
    assert Handler.hits.get("/toi", 0) == 0
    assert "download_blocked" in [n.kind for n in read_notifications(fast_cfg)]


def test_blocked_refresh_serves_the_stale_cache_and_records_the_failure(
    published: ThreadingHTTPServer,
    fast_cfg: SoloConfig,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    good = tables.toi_table(fast_cfg)
    fast_cfg.data.max_auto_download_gb = 0.0
    monkeypatch.setattr(tables, "_utcnow", lambda: datetime.now(UTC) + timedelta(days=30))
    with caplog.at_level(logging.WARNING):
        again = tables.toi_table(fast_cfg)
    pd.testing.assert_frame_equal(good, again)
    assert Handler.hits["/toi"] == 1
    assert "tables.stale_cache" in caplog.text
    meta = json.loads((tables_dir(fast_cfg) / "toi.json").read_text(encoding="utf-8"))
    assert meta["last_failure"]["kind"] == "blocked"


def test_disk_floor_blocks_table_downloads(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig
) -> None:
    fast_cfg.data.disk_floor_gb = 1.0e9
    with pytest.raises(TableError) as caught:
        tables.nea_table(fast_cfg)
    assert isinstance(caught.value.__cause__, DownloadBlocked)
    assert caught.value.__cause__.reason == "disk_floor"
    assert Handler.hits.get("/nea", 0) == 0


def test_missing_drive_is_not_hidden_behind_a_table_error(
    published: ThreadingHTTPServer, fast_cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guard, "drive_status", drive_gone)
    with pytest.raises(DriveNotConnected):
        tables.toi_table(fast_cfg)
    with pytest.raises(DriveNotConnected):
        tables.known_sources(fast_cfg, 2)
    assert Handler.hits.get("/toi", 0) == 0


def test_unreachable_data_directory_reports_the_drive(
    published: ThreadingHTTPServer,
    fast_cfg: SoloConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocker = tmp_path / "plain_file"
    blocker.write_text("x", encoding="utf-8")
    fast_cfg.data.data_dir = blocker / "solo_data"
    monkeypatch.setattr(guard, "drive_status", drive_gone)
    with pytest.raises(DriveNotConnected):
        tables.toi_table(fast_cfg)


CTOI_DEPTH_HEADER = (
    "TIC ID,CTOI,Transit Epoch (BJD),Period (days),Depth ppm,Duration (hrs),User,"
    "Rad_p/Rad_s,Planet Radius (R_Earth),Stellar Radius (R_Sun)\n"
)


def ctoi_depth_frame(*rows: str) -> pd.DataFrame:
    return normalize_ctoi(raw(CTOI_DEPTH_HEADER + "\n".join(rows) + "\n"))


def test_normalize_ctoi_converts_ppt_reporters_to_ppm() -> None:
    frame = ctoi_depth_frame(
        "218977148,218977148.01,2458355.471,,5.2705,8.13,hawthorn,,,",
        "1,1.01,2458355.471,,5200,8.13,hawthorn,,,",
        "2,2.01,2458355.471,,5.2705,8.13,someone,,,",
    )
    assert frame["depth_ppm"].iloc[0] == pytest.approx(5270.5)
    assert frame["quality_note"].iloc[0] == "depth_ppt_to_ppm"
    assert frame["depth_ppm"].iloc[1] == pytest.approx(5200.0)
    assert frame["quality_note"].iloc[1] == ""
    assert frame["depth_ppm"].iloc[2] == pytest.approx(5.2705)
    assert np.isnan(frame["period_d"].iloc[0])
    assert frame["epoch_btjd"].iloc[0] == pytest.approx(1355.471)


def test_normalize_ctoi_rescales_depth_units_that_contradict_the_radius_ratio() -> None:
    frame = ctoi_depth_frame(
        "1,1.01,2458355.471,3.0,0.0046,3.5,lynch,0.067,,",
        "2,2.01,2458355.471,3.0,9.3,4.2,conzo,,10.0,1.0",
        "3,3.01,2458355.471,3.0,4500,3.0,anyone,0.067,,",
        "4,4.01,2458355.471,3.0,79,3.0,montalto,0.008,,",
        "5,5.01,2458355.471,3.0,50,3.0,anyone,0.07,,",
    )
    assert frame["depth_ppm"].iloc[0] == pytest.approx(4600.0)
    assert frame["quality_note"].iloc[0] == "depth_unit_from_radius_ratio"
    assert frame["depth_ppm"].iloc[1] == pytest.approx(9300.0)
    assert frame["quality_note"].iloc[1] == "depth_unit_from_radius_ratio"
    assert frame["depth_ppm"].iloc[2] == pytest.approx(4500.0)
    assert frame["depth_ppm"].iloc[3] == pytest.approx(79.0)
    assert frame["depth_ppm"].iloc[4] == pytest.approx(50.0)
    assert frame["quality_note"].iloc[2:].tolist() == [
        "",
        "depth_unit_uncertain",
        "depth_unit_uncertain",
    ]


def test_normalize_ctoi_depth_below_one_ppm_is_still_blanked_without_a_reference() -> None:
    frame = ctoi_depth_frame("1,1.01,2458355.471,3.0,0.00077,3.5,x,,,")
    assert np.isnan(frame["depth_ppm"].iloc[0])
    assert frame["quality_note"].iloc[0] == "depth_below_1ppm"


def test_normalize_nea_reads_the_transit_depth_in_percent_as_ppm() -> None:
    text = (
        "pl_name,hostname,tic_id,pl_orbper,pl_tranmid,pl_trandur,pl_trandep,discoverymethod\n"
        '"HAT-P-8 b","HAT-P-8","TIC 188876052",3.07634,2456052.75596,3.9016058,0.83,"Transit"\n'
        '"Y b","","TIC 5",5.0,2458000.0,2.0,0,"Transit"\n'
        '"Z b","Z","TIC 6",5.0,2458000.0,2.0,,"Transit"\n'
    )
    frame = normalize_nea(raw(text))
    assert_schema(frame, NEA_SCHEMA)
    assert frame["depth_ppm"].iloc[0] == pytest.approx(8300.0)
    assert np.isnan(frame["depth_ppm"].iloc[1])
    assert np.isnan(frame["depth_ppm"].iloc[2])
    assert frame["host_name"].tolist() == ["HAT-P-8", "TIC 5", "Z"]
    assert frame["hostname"].tolist() == ["HAT-P-8", "", "Z"]
    assert "pl_trandep" in tables.NEA_QUERY


def test_normalized_tables_share_the_ephemeris_and_host_columns() -> None:
    frames = {
        "toi": normalize_toi(raw(TOI_CSV)),
        "ctoi": normalize_ctoi(raw(CTOI_CSV)),
        "nea": normalize_nea(raw(NEA_CSV)),
        "tce": normalize_spoc_tce(raw(TCE_CSV), 2),
    }
    for name, frame in frames.items():
        for column in ("period_d", "epoch_btjd", "duration_h", "depth_ppm"):
            assert str(frame[column].dtype) == "float64", (name, column)
        assert str(frame["host_name"].dtype) == "object", name
        assert (frame["host_name"] != "").all(), name
    assert frames["toi"]["host_name"].tolist() == ["TOI-101", "TOI-102"]
    assert frames["ctoi"]["host_name"].tolist() == ["TIC 17361", "TIC 160363"]
    assert frames["tce"]["host_name"].tolist() == ["TIC 2760710", "TIC 5656273"]


def test_missing_optional_columns_become_nan_in_every_ephemeris_column() -> None:
    toi = normalize_toi(raw("TIC ID,TOI\n7,7.01\n"))
    ctoi = normalize_ctoi(raw("TIC ID,CTOI\n7,7.01\n"))
    nea = normalize_nea(raw("tic_id,pl_name\nTIC 7,X b\n"))
    tce = normalize_spoc_tce(raw("ticid,tce_plnt_num\n7,1\n"), 2)
    for frame in (toi, ctoi, nea, tce):
        for column in ("period_d", "epoch_btjd", "duration_h", "depth_ppm"):
            assert frame[column].isna().all(), column
    assert toi["host_name"].tolist() == ["TOI-7"]
    assert nea["host_name"].tolist() == ["TIC 7"]


def test_toi_without_a_number_falls_back_to_the_tic_host() -> None:
    frame = normalize_toi(raw("TIC ID,TOI\n7,\n"))
    assert frame["host_name"].tolist() == ["TIC 7"]
