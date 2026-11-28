from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import pytest
import requests
from solo.config import SoloConfig
from solo.data import clients, guard
from solo.data.clients import (
    GAIA_MIRROR_URL,
    SIMBAD_MIRROR_URL,
    ClientError,
    GaiaClient,
    SimbadClient,
    SkybotClient,
    SkybotEpochError,
    SkybotTransientError,
    gaia_adql,
    gaia_g_to_tmag,
    separation_arcsec,
    simbad_adql,
)
from solo.data.guard import DriveNotConnected, DriveStatus
from solo.io import atomic
from solo.notify import notifications_path

Reply = tuple[int, bytes, dict[str, str]]

GAIA_HEADER = (
    "source_id,ra,dec,pmra,pmdec,parallax,phot_g_mean_mag,phot_bp_mean_mag,"
    "phot_rp_mean_mag,ruwe,eb_source_id\n"
)
GAIA_BODY = (
    GAIA_HEADER
    + "2432710987313959680,10.0020,20.0000,1.0,-2.0,1.37,15.468225,16.013464,14.71347,1.12,\n"
    + "2432711021673697920,10.0000,20.0001,-49.4,-94.5,10.12,5.453194,5.9807444,4.774033,1.08,\n"
    + "6914000000000000001,10.0001,20.0030,,,,18.5,,,,6914000000000000001\n"
)
SIMBAD_BODY = (
    'main_id,otype,ra,dec\n"HD 223170","HB*",10.0003,20.0001\n"V* AB Cet","EB*",10.0000,20.0010\n'
)
SKYBOT_ROWS: list[dict[str, Any]] = [
    {
        "Num": 414210,
        "Name": "2008 EN16",
        "RA (hms)": "23 46 58.9401",
        "DEC (dms)": "-11 54 41.920",
        "Class": "MB>Middle",
        "VMag (mag)": 20.6,
        "Err (arcsec)": 0.007,
        "d (arcsec)": 249.105,
        "dRA (arcsec/h)": -46.2725,
        "dDEC (arcsec/h)": -1.7321,
        "dg (ua)": 1.67,
        "dh (ua)": 2.66,
        "ssodnet": {"quaero": "x"},
    },
    {
        "Name": "2014 TQ23",
        "RA (hms)": "00 02 03.6000",
        "DEC (dms)": "-00 30 00.000",
        "Class": "MB>Outer",
        "VMag (mag)": 22.1,
        "Err (arcsec)": 0.1,
        "d (arcsec)": 12.5,
        "dRA (arcsec/h)": 30.0,
        "dDEC (arcsec/h)": 5.5,
        "dg (ua)": 3.0,
        "dh (ua)": 3.1,
        "ssodnet": {"quaero": "y"},
    },
]
EPOCH_ERROR = {
    "flag": -1,
    "ticket": 1,
    "status": 200,
    "message": "SkyBoT asteroid conesearch -> Bad request: Epoch 2458368.5 not spanned by SkyBoT database",
}


class Handler(BaseHTTPRequestHandler):
    queues: ClassVar[dict[str, list[Reply]]] = {}
    seen: ClassVar[list[dict[str, Any]]] = []
    lock: ClassVar[threading.Lock] = threading.Lock()

    def log_message(self, *args: object) -> None:
        return

    def _serve(self, method: str, params: dict[str, str]) -> None:
        path = urlsplit(self.path).path
        with self.lock:
            self.seen.append({"method": method, "path": path, "params": params})
            queue = self.queues.get(path)
            if queue is None:
                reply: Reply = (404, b"", {})
            else:
                reply = queue.pop(0) if len(queue) > 1 else queue[0]
        status, body, headers = reply
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        params = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}
        self._serve("GET", params)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        params = {k: v[0] for k, v in parse_qs(self.rfile.read(length).decode("utf-8")).items()}
        self._serve("POST", params)


@pytest.fixture
def server() -> Iterator[ThreadingHTTPServer]:
    Handler.queues = {}
    Handler.seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def url(httpd: ThreadingHTTPServer, path: str) -> str:
    return f"http://127.0.0.1:{httpd.server_address[1]}{path}"


def script(path: str, *replies: Reply) -> None:
    Handler.queues[path] = list(replies)


def hits(path: str) -> int:
    return sum(1 for entry in Handler.seen if entry["path"] == path)


def json_reply(payload: Any, status: int = 200) -> Reply:
    return status, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"}


def test_gaia_g_to_tmag_applies_the_tic8_polynomial() -> None:
    assert gaia_g_to_tmag(10.0, 0.0) == pytest.approx(10.0324473)
    assert gaia_g_to_tmag(10.0, 1.0) == pytest.approx(
        10.0 - 0.00522555 + 0.0891337 - 0.633923 + 0.0324473
    )
    assert gaia_g_to_tmag(5.453194, 5.9807444 - 4.774033) == pytest.approx(4.8414, abs=2e-4)


def test_gaia_g_to_tmag_is_vectorized_and_nan_without_a_colour() -> None:
    g = np.array([10.0, 12.0, 14.0])
    colour = np.array([0.5, np.nan, 2.0])
    out = gaia_g_to_tmag(g, colour)
    assert out.shape == (3,)
    assert np.isnan(out[1])
    assert out[0] < 10.0 and out[2] < 14.0
    grid = gaia_g_to_tmag(g[:, None], np.array([0.5, 1.0])[None, :])
    assert grid.shape == (3, 2)
    assert gaia_g_to_tmag(g, 1.0)[1] == pytest.approx(gaia_g_to_tmag(12.0, 1.0))


def test_separation_is_exact_on_simple_geometry() -> None:
    assert separation_arcsec([10.0], [20.0], 10.0, 20.0)[0] == pytest.approx(0.0, abs=1e-9)
    assert separation_arcsec([10.0], [20.001], 10.0, 20.0)[0] == pytest.approx(3.6, rel=1e-6)
    ra_step = 0.001 / math.cos(math.radians(60.0))
    assert separation_arcsec([10.0 + ra_step], [60.0], 10.0, 60.0)[0] == pytest.approx(
        3.6, rel=1e-4
    )
    assert separation_arcsec([359.9999], [0.0], 0.0001, 0.0)[0] == pytest.approx(0.72, rel=1e-6)


def test_adql_strings_contain_the_expected_clauses() -> None:
    text = gaia_adql(10.0, 20.0, 36.0)
    assert "gaiadr3.gaia_source" in text
    assert "LEFT JOIN gaiadr3.vari_eclipsing_binary" in text
    assert "CIRCLE('ICRS', 10.000000, 20.000000, 0.01000000)" in text
    assert "ruwe" in text and "phot_bp_mean_mag" in text
    other = simbad_adql(10.0, 20.0, 10.0)
    assert "FROM basic" in other and "main_id" in other and "0.00277778" in other


def test_gaia_cone_returns_sorted_frame_with_flags_and_tmag(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/gaia", (200, GAIA_BODY.encode(), {}))
    client = GaiaClient(cfg, url=url(server, "/gaia"))
    frame = client.cone(10.0, 20.0, 30.0)
    assert list(frame.columns) == [
        "source_id",
        "ra",
        "dec",
        "pmra",
        "pmdec",
        "parallax",
        "phot_g_mean_mag",
        "phot_bp_mean_mag",
        "phot_rp_mean_mag",
        "ruwe",
        "in_vari_eb",
        "sep_arcsec",
        "tmag",
        "ra_j2000",
        "dec_j2000",
        "sep_j2000_arcsec",
    ]
    assert frame["source_id"].dtype == np.int64
    assert frame["in_vari_eb"].dtype == bool
    assert frame["source_id"].tolist() == [
        2432711021673697920,
        2432710987313959680,
        6914000000000000001,
    ]
    assert frame["sep_arcsec"].is_monotonic_increasing
    assert frame["sep_arcsec"].iloc[0] == pytest.approx(0.36, rel=1e-3)
    assert frame["in_vari_eb"].tolist() == [False, False, True]
    bright = frame.iloc[0]
    assert bright["tmag"] == pytest.approx(4.8414, abs=2e-4)
    no_colour = frame.iloc[2]
    assert np.isnan(no_colour["phot_bp_mean_mag"])
    assert no_colour["tmag"] == pytest.approx(18.5)
    assert frame["tmag"].notna().all()


def test_gaia_request_is_a_tap_sync_post(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    script("/gaia", (200, GAIA_BODY.encode(), {}))
    GaiaClient(cfg, url=url(server, "/gaia")).cone(10.0, 20.0, 30.0)
    (entry,) = Handler.seen
    assert entry["method"] == "POST"
    params = entry["params"]
    assert params["REQUEST"] == "doQuery"
    assert params["LANG"] == "ADQL"
    assert params["FORMAT"] == "csv"
    assert params["QUERY"] == gaia_adql(10.0, 20.0, 30.0)


def test_gaia_cache_hit_makes_no_request_and_uses_the_rounded_key(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/gaia", (200, GAIA_BODY.encode(), {}))
    client = GaiaClient(cfg, url=url(server, "/gaia"))
    first = client.cone(10.0, 20.0, 30.0)
    again = client.cone(10.0, 20.0, 30.0)
    near = client.cone(10.0 + 1e-8, 20.0 - 1e-8, 30.0004)
    assert hits("/gaia") == 1
    pd.testing.assert_frame_equal(first, again)
    assert len(near) == len(first)
    client.cone(10.0, 20.0, 31.0)
    assert hits("/gaia") == 2
    digest = hashlib.sha1(gaia_adql(10.0, 20.0, 30.0).encode("utf-8")).hexdigest()
    path = cfg.data.root / "cache" / "clients" / "gaia" / f"{digest}.json"
    assert path.is_file()
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["client"] == "gaia"
    assert record["query"]["radius_arcsec"] == 30.0
    assert record["payload"] == GAIA_BODY
    assert not list(path.parent.glob("*.tmp"))


def test_cache_survives_a_new_client_and_a_dead_server(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/gaia", (200, GAIA_BODY.encode(), {}))
    GaiaClient(cfg, url=url(server, "/gaia")).cone(10.0, 20.0, 30.0)
    cached = GaiaClient(cfg, url="http://127.0.0.1:1/never").cone(10.0, 20.0, 30.0)
    assert len(cached) == 3


def test_gaia_empty_result_is_an_empty_typed_frame_and_is_cached(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/gaia", (200, GAIA_HEADER.encode(), {}))
    client = GaiaClient(cfg, url=url(server, "/gaia"))
    frame = client.cone(10.0, 20.0, 5.0)
    assert len(frame) == 0
    assert frame["source_id"].dtype == np.int64
    assert frame["in_vari_eb"].dtype == bool
    assert "sep_arcsec" in frame.columns and "tmag" in frame.columns
    client.cone(10.0, 20.0, 5.0)
    assert hits("/gaia") == 1


def test_gaia_corrupt_cache_entry_is_refetched(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/gaia", (200, GAIA_BODY.encode(), {}))
    client = GaiaClient(cfg, url=url(server, "/gaia"))
    client.cone(10.0, 20.0, 30.0)
    (path,) = list((cfg.data.root / "cache" / "clients" / "gaia").glob("*.json"))
    path.write_text("{not json", encoding="utf-8")
    assert len(client.cone(10.0, 20.0, 30.0)) == 3
    assert hits("/gaia") == 2
    path.write_text(json.dumps({"payload": "garbage without columns"}), encoding="utf-8")
    assert len(client.cone(10.0, 20.0, 30.0)) == 3
    assert hits("/gaia") == 3


def test_backoff_doubles_on_503_and_honours_retry_after(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script(
        "/gaia",
        (503, b"", {}),
        (429, b"", {"Retry-After": "7"}),
        (200, GAIA_BODY.encode(), {}),
    )
    delays: list[float] = []
    client = GaiaClient(cfg, url=url(server, "/gaia"), sleep=delays.append)
    assert len(client.cone(10.0, 20.0, 30.0)) == 3
    assert delays == [cfg.data.retry_base_s, max(cfg.data.retry_base_s * 2, 7.0)]


def test_backoff_without_retry_after_is_purely_exponential(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/gaia", (500, b"", {}), (502, b"", {}), (504, b"", {}), (200, GAIA_BODY.encode(), {}))
    delays: list[float] = []
    GaiaClient(cfg, url=url(server, "/gaia"), sleep=delays.append).cone(10.0, 20.0, 30.0)
    base = cfg.data.retry_base_s
    assert delays == [base, 2 * base, 4 * base]


def test_gives_up_after_the_wait_budget_without_caching(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/gaia", (503, b"", {}))
    delays: list[float] = []
    client = GaiaClient(cfg, url=url(server, "/gaia"), sleep=delays.append)
    with pytest.raises(ClientError, match="gave up after 5 attempts"):
        client.cone(10.0, 20.0, 30.0)
    base = cfg.data.retry_base_s
    assert delays == [base, 2 * base, 4 * base, 8 * base]
    assert sum(delays) <= clients.MAX_RETRY_WAIT_S
    assert hits("/gaia") == len(delays) + 1
    assert not (cfg.data.root / "cache" / "clients" / "gaia").exists() or not list(
        (cfg.data.root / "cache" / "clients" / "gaia").glob("*.json")
    )


def test_a_small_retry_max_still_shortens_the_schedule(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/gaia", (503, b"", {}))
    delays: list[float] = []
    short = cfg.model_copy(update={"data": cfg.data.model_copy(update={"retry_max": 2})})
    client = GaiaClient(short, url=url(server, "/gaia"), sleep=delays.append)
    with pytest.raises(ClientError, match="gave up after 3 attempts"):
        client.cone(10.0, 20.0, 30.0)
    assert delays == [cfg.data.retry_base_s, 2 * cfg.data.retry_base_s]
    assert hits("/gaia") == 3


def test_client_error_status_is_not_retried(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    script("/gaia", (400, b"<VOTABLE>bad ADQL</VOTABLE>", {}))
    delays: list[float] = []
    client = GaiaClient(cfg, url=url(server, "/gaia"), sleep=delays.append)
    with pytest.raises(ClientError, match="HTTP 400"):
        client.cone(10.0, 20.0, 30.0)
    assert delays == [] and hits("/gaia") == 1


def test_html_or_empty_body_with_200_is_an_error_and_is_not_cached(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    client = GaiaClient(cfg, url=url(server, "/gaia"))
    script("/gaia", (200, b"<html><body>maintenance</body></html>", {}))
    with pytest.raises(ClientError):
        client.cone(10.0, 20.0, 30.0)
    script("/gaia", (200, b"", {}))
    with pytest.raises(ClientError):
        client.cone(10.0, 20.0, 30.0)
    script("/gaia", (200, GAIA_BODY.encode(), {}))
    assert len(client.cone(10.0, 20.0, 30.0)) == 3


def test_connection_failures_are_retried_then_reported(cfg: SoloConfig) -> None:
    errors: list[Exception] = [requests.ConnectionError("a"), requests.Timeout("b")]

    class Flaky(requests.Session):
        def request(self, method, url, **kwargs):
            if errors:
                raise errors.pop(0)
            response = requests.Response()
            response.status_code = 200
            response._content = GAIA_BODY.encode()
            return response

    delays: list[float] = []
    client = GaiaClient(cfg, Flaky(), mirror=None, sleep=delays.append)
    assert len(client.cone(10.0, 20.0, 30.0)) == 3
    assert len(delays) == 2

    class Broken(requests.Session):
        def request(self, method, url, **kwargs):
            raise requests.exceptions.InvalidURL("nope")

    with pytest.raises(ClientError, match="InvalidURL"):
        GaiaClient(cfg, Broken(), mirror=None, sleep=delays.append).cone(11.0, 20.0, 30.0)


def test_cone_arguments_are_validated(cfg: SoloConfig) -> None:
    client = GaiaClient(cfg, url="http://127.0.0.1:1/x")
    with pytest.raises(ValueError):
        client.cone(10.0, 95.0, 5.0)
    with pytest.raises(ValueError):
        client.cone(10.0, 20.0, 0.0)
    with pytest.raises(ValueError):
        client.cone(float("nan"), 20.0, 5.0)
    with pytest.raises(ValueError):
        SimbadClient(cfg).cone(10.0, 20.0, -1.0)


def test_simbad_cone_returns_sorted_named_objects(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/simbad", (200, SIMBAD_BODY.encode(), {}))
    client = SimbadClient(cfg, url=url(server, "/simbad"))
    frame = client.cone(10.0, 20.0)
    assert list(frame.columns) == ["main_id", "otype", "ra", "dec", "sep_arcsec"]
    assert frame["main_id"].tolist() == ["HD 223170", "V* AB Cet"]
    assert frame["otype"].tolist() == ["HB*", "EB*"]
    assert frame["sep_arcsec"].is_monotonic_increasing
    assert frame["sep_arcsec"].iloc[1] == pytest.approx(3.6, rel=1e-3)
    (entry,) = Handler.seen
    assert entry["params"]["QUERY"] == simbad_adql(10.0, 20.0, 10.0)
    client.cone(10.0, 20.0)
    assert hits("/simbad") == 1
    client.cone(10.0, 20.0, 20.0)
    assert hits("/simbad") == 2
    assert (cfg.data.root / "cache" / "clients" / "simbad").is_dir()


def test_simbad_empty_result(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    script("/simbad", (200, b"main_id,otype,ra,dec\n", {}))
    frame = SimbadClient(cfg, url=url(server, "/simbad")).cone(10.0, 20.0)
    assert len(frame) == 0
    assert list(frame.columns) == ["main_id", "otype", "ra", "dec", "sep_arcsec"]


def test_skybot_conesearch_parses_the_live_json_shape(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/skybot", json_reply(SKYBOT_ROWS))
    client = SkybotClient(cfg, url=url(server, "/skybot"))
    frame = client.conesearch(356.8163, -11.9111, 2458368.5, 600.0)
    assert list(frame.columns) == [
        "number",
        "name",
        "ra",
        "dec",
        "v_mag",
        "class_name",
        "dist_arcsec",
        "d_ra_arcsec_h",
        "d_dec_arcsec_h",
        "epoch_offset_d",
    ]
    assert frame["name"].tolist() == ["2014 TQ23", "2008 EN16"]
    assert frame["dist_arcsec"].tolist() == [12.5, 249.105]
    assert pd.isna(frame["number"].iloc[0]) and frame["number"].iloc[1] == 414210
    second = frame.iloc[1]
    assert second["ra"] == pytest.approx((23 + 46 / 60 + 58.9401 / 3600) * 15.0)
    assert second["dec"] == pytest.approx(-(11 + 54 / 60 + 41.920 / 3600))
    first = frame.iloc[0]
    assert first["ra"] == pytest.approx(0.515)
    assert first["dec"] == pytest.approx(-0.5)
    assert first["class_name"] == "MB>Outer"
    assert first["v_mag"] == 22.1
    assert second["d_ra_arcsec_h"] == pytest.approx(-46.2725)
    assert second["d_dec_arcsec_h"] == pytest.approx(-1.7321)


def test_skybot_request_uses_arcsecond_radius_and_the_observer_code(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/skybot", json_reply(SKYBOT_ROWS))
    client = SkybotClient(cfg, url=url(server, "/skybot"))
    client.conesearch(356.8163, -11.9111, 2458368.504, 90.0)
    (entry,) = Handler.seen
    params = entry["params"]
    assert entry["method"] == "GET"
    assert float(params["-rs"]) == 90.0
    assert "-rm" not in params
    assert float(params["-ep"]) == pytest.approx(2458368.50)
    assert float(params["-ra"]) == pytest.approx(356.8163)
    assert float(params["-dec"]) == pytest.approx(-11.9111)
    assert params["-observer"] == "C57"
    assert params["-mime"] == "json"
    assert params["-output"] == "basic"
    client.conesearch(356.8163, -11.9111, 2458368.5, 90.0, observer="500")
    assert Handler.seen[-1]["params"]["-observer"] == "500"


def test_skybot_cache_key_rounds_the_epoch_to_a_hundredth_of_a_day(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/skybot", json_reply(SKYBOT_ROWS))
    client = SkybotClient(cfg, url=url(server, "/skybot"))
    client.conesearch(10.0, 20.0, 2458368.501, 60.0)
    client.conesearch(10.0, 20.0, 2458368.499, 60.0)
    assert hits("/skybot") == 1
    client.conesearch(10.0, 20.0, 2458368.52, 60.0)
    assert hits("/skybot") == 2
    client.conesearch(10.0, 20.0, 2458368.5, 60.0, observer="500")
    assert hits("/skybot") == 3
    client.conesearch(10.0, 20.0, 2458368.5, 61.0)
    assert hits("/skybot") == 4
    again = client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert hits("/skybot") == 4
    assert len(again) == 2


def test_skybot_no_content_is_an_empty_frame_and_is_cached(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/skybot", (204, b"", {}))
    client = SkybotClient(cfg, url=url(server, "/skybot"))
    frame = client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert len(frame) == 0
    assert list(frame.columns)[:3] == ["number", "name", "ra"]
    assert str(frame["number"].dtype) == "Int64"
    assert frame["dist_arcsec"].dtype == np.float64
    client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert hits("/skybot") == 1
    script("/skybot2", json_reply([]))
    other = SkybotClient(cfg, url=url(server, "/skybot2")).conesearch(11.0, 20.0, 2458368.5, 60.0)
    assert len(other) == 0


def test_skybot_epoch_outside_the_database_raises_after_a_few_retries(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/skybot", json_reply(EPOCH_ERROR))
    delays: list[float] = []
    client = SkybotClient(cfg, url=url(server, "/skybot"), sleep=delays.append, epoch_retries=2)
    with pytest.raises(SkybotEpochError):
        client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    attempts_per_call = 3 + len(clients.SKYBOT_EPOCH_NUDGES_D)
    assert hits("/skybot") == attempts_per_call
    assert delays == [clients.EPOCH_RETRY_BASE_S, clients.EPOCH_RETRY_BASE_S * 2]
    assert issubclass(SkybotEpochError, ClientError)
    with pytest.raises(SkybotEpochError):
        client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert hits("/skybot") == 2 * attempts_per_call


def test_skybot_intermittent_epoch_error_is_retried_to_success(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/skybot", json_reply(EPOCH_ERROR), json_reply(EPOCH_ERROR), json_reply(SKYBOT_ROWS))
    delays: list[float] = []
    client = SkybotClient(cfg, url=url(server, "/skybot"), sleep=delays.append)
    frame = client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert len(frame) == 2
    assert hits("/skybot") == 3 and len(delays) == 2
    client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert hits("/skybot") == 3


TRANSIENT_ERROR = {
    "flag": -1,
    "ticket": 1,
    "status": 200,
    "message": (
        "SkyBoT asteroid conesearch -> numIntAstromJ2000_para[1]: computeEphemeris: "
        "Connection closed by 145.238.80.10 port 22"
    ),
}


def test_skybot_transient_server_error_is_retried_to_success(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script(
        "/skybot", json_reply(TRANSIENT_ERROR), json_reply(TRANSIENT_ERROR), json_reply(SKYBOT_ROWS)
    )
    delays: list[float] = []
    client = SkybotClient(cfg, url=url(server, "/skybot"), sleep=delays.append)
    frame = client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert len(frame) == 2
    assert hits("/skybot") == 3
    assert delays == [clients.SKYBOT_TRANSIENT_BASE_S, clients.SKYBOT_TRANSIENT_BASE_S * 2]


def test_skybot_transient_server_error_gives_up_after_its_retries(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/skybot", json_reply(TRANSIENT_ERROR))
    delays: list[float] = []
    client = SkybotClient(cfg, url=url(server, "/skybot"), sleep=delays.append, transient_retries=6)
    with pytest.raises(SkybotTransientError):
        client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert hits("/skybot") == 7
    assert max(delays) == clients.SKYBOT_TRANSIENT_CAP_S
    assert issubclass(SkybotTransientError, ClientError)
    assert not issubclass(SkybotTransientError, SkybotEpochError)


def test_skybot_other_server_error_is_not_retried(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/skybot", json_reply({"flag": -1, "message": "Bad request: invalid RA"}))
    delays: list[float] = []
    client = SkybotClient(cfg, url=url(server, "/skybot"), sleep=delays.append)
    with pytest.raises(ClientError) as info:
        client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert not isinstance(info.value, SkybotTransientError)
    assert hits("/skybot") == 1 and delays == []


def test_skybot_epoch_retry_delays_are_capped(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    script("/skybot", json_reply(EPOCH_ERROR))
    delays: list[float] = []
    client = SkybotClient(cfg, url=url(server, "/skybot"), sleep=delays.append, epoch_retries=8)
    with pytest.raises(SkybotEpochError):
        client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert max(delays) <= clients.EPOCH_RETRY_DELAY_CAP_S


def test_skybot_other_error_bodies_are_plain_client_errors(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    body = {"flag": -1, "ticket": 2, "status": 200, "message": "SkyBoT -> Bad request: bad ra"}
    script("/skybot", json_reply(body))
    delays: list[float] = []
    client = SkybotClient(cfg, url=url(server, "/skybot"), sleep=delays.append)
    with pytest.raises(ClientError, match="bad ra") as info:
        client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert not isinstance(info.value, SkybotEpochError)
    assert delays == [] and hits("/skybot") == 1
    script("/skybot", (200, b"<html>nope</html>", {}))
    with pytest.raises(ClientError, match="not JSON"):
        client.conesearch(11.0, 20.0, 2458368.5, 60.0)


def test_skybot_retries_server_errors_with_backoff(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/skybot", (503, b"", {}), json_reply(SKYBOT_ROWS))
    delays: list[float] = []
    client = SkybotClient(cfg, url=url(server, "/skybot"), sleep=delays.append)
    assert len(client.conesearch(10.0, 20.0, 2458368.5, 60.0)) == 2
    assert delays == [cfg.data.retry_base_s]


def test_skybot_sexagesimal_helper_handles_signs_and_garbage() -> None:
    assert clients._sexagesimal_deg("-00 30 00", 1.0) == pytest.approx(-0.5)
    assert clients._sexagesimal_deg("+10 15 36", 1.0) == pytest.approx(10.26)
    assert clients._sexagesimal_deg("12 00 00", 15.0) == pytest.approx(180.0)
    assert math.isnan(clients._sexagesimal_deg("", 1.0))
    assert math.isnan(clients._sexagesimal_deg("abc", 1.0))


def test_clients_use_independent_cache_directories(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/gaia", (200, GAIA_BODY.encode(), {}))
    script("/simbad", (200, SIMBAD_BODY.encode(), {}))
    script("/skybot", json_reply(SKYBOT_ROWS))
    GaiaClient(cfg, url=url(server, "/gaia")).cone(10.0, 20.0, 10.0)
    SimbadClient(cfg, url=url(server, "/simbad")).cone(10.0, 20.0, 10.0)
    SkybotClient(cfg, url=url(server, "/skybot")).conesearch(10.0, 20.0, 2458368.5, 10.0)
    root = cfg.data.root / "cache" / "clients"
    assert sorted(p.name for p in root.iterdir()) == ["gaia", "simbad", "skybot"]
    for name in ("gaia", "simbad", "skybot"):
        (file,) = (root / name).glob("*.json")
        assert len(file.stem) == 40


CENTRE_RA = 10.0
CENTRE_DEC = 20.0
PM_MAS_YR = (664.3, 179.1)
EPOCH_GAP_YR = 2016.0 - 2000.0
MAS_PER_ARCSEC = 1000.0
TARGET_ID = 4934923028038871296


def high_proper_motion_body() -> tuple[str, float]:
    shift_ra_arcsec = PM_MAS_YR[0] * EPOCH_GAP_YR / MAS_PER_ARCSEC
    shift_dec_arcsec = PM_MAS_YR[1] * EPOCH_GAP_YR / MAS_PER_ARCSEC
    target_ra = CENTRE_RA + shift_ra_arcsec / 3600.0 / math.cos(math.radians(CENTRE_DEC))
    target_dec = CENTRE_DEC + shift_dec_arcsec / 3600.0
    faint_ra = CENTRE_RA + 5.0 / 3600.0 / math.cos(math.radians(CENTRE_DEC))
    far_dec = CENTRE_DEC + 40.0 / 3600.0
    body = (
        GAIA_HEADER
        + f"{TARGET_ID},{target_ra:.10f},{target_dec:.10f},{PM_MAS_YR[0]},{PM_MAS_YR[1]},"
        "175.0,4.83,5.3,4.3,1.0,\n"
        + f"111,{faint_ra:.10f},{CENTRE_DEC:.10f},0.0,0.0,1.0,20.0,20.5,19.5,1.0,\n"
        + f"222,{CENTRE_RA:.10f},{far_dec:.10f},,,,12.0,12.5,11.5,1.0,\n"
    )
    return body, math.hypot(shift_ra_arcsec, shift_dec_arcsec)


def test_gaia_positions_are_propagated_back_to_the_tic_epoch(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    body, displacement = high_proper_motion_body()
    assert displacement == pytest.approx(11.0089, abs=1e-3)
    script("/gaia", (200, body.encode(), {}))
    frame = GaiaClient(cfg, url=url(server, "/gaia")).cone(CENTRE_RA, CENTRE_DEC, 63.0)
    by_id = frame.set_index("source_id")
    target = by_id.loc[TARGET_ID]
    assert target["sep_arcsec"] == pytest.approx(displacement, abs=1e-3)
    assert target["sep_j2000_arcsec"] == pytest.approx(0.0, abs=1e-3)
    assert target["ra_j2000"] == pytest.approx(CENTRE_RA, abs=1e-6)
    assert target["dec_j2000"] == pytest.approx(CENTRE_DEC, abs=1e-6)
    assert by_id.loc[111, "sep_j2000_arcsec"] == pytest.approx(5.0, abs=1e-3)
    assert by_id.loc[111, "sep_arcsec"] == pytest.approx(5.0, abs=1e-3)
    assert by_id.loc[222, "sep_j2000_arcsec"] == pytest.approx(40.0, abs=1e-3)
    assert frame["source_id"].tolist() == [111, TARGET_ID, 222]
    nearest_by_j2000 = frame.loc[frame["sep_j2000_arcsec"].idxmin(), "source_id"]
    assert nearest_by_j2000 == TARGET_ID
    assert frame["sep_arcsec"].is_monotonic_increasing


def test_a_cached_gaia_response_gains_the_epoch_columns_without_a_request(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    body, _ = high_proper_motion_body()
    script("/gaia", (200, body.encode(), {}))
    client = GaiaClient(cfg, url=url(server, "/gaia"))
    client.cone(CENTRE_RA, CENTRE_DEC, 63.0)
    again = client.cone(CENTRE_RA, CENTRE_DEC, 63.0)
    assert hits("/gaia") == 1
    assert {"ra_j2000", "dec_j2000", "sep_j2000_arcsec"} <= set(again.columns)


def test_propagate_proper_motion_arithmetic_and_edge_cases() -> None:
    ra, dec = clients.propagate_proper_motion([10.0], [20.0], [1000.0], [-500.0], -16.0)
    assert ra[0] == pytest.approx(10.0 - 16.0 / 3600.0 / math.cos(math.radians(20.0)))
    assert dec[0] == pytest.approx(20.0 + 8.0 / 3600.0)
    still_ra, still_dec = clients.propagate_proper_motion([10.0], [20.0], [np.nan], [np.nan], -16.0)
    assert still_ra[0] == 10.0 and still_dec[0] == 20.0
    wrapped_ra, _ = clients.propagate_proper_motion([0.0001], [0.0], [-1.0e6], [0.0], 1.0)
    assert 0.0 <= wrapped_ra[0] < 360.0
    pole_ra, pole_dec = clients.propagate_proper_motion([10.0], [90.0], [1000.0], [1000.0], 16.0)
    assert np.isfinite(pole_ra[0]) and pole_dec[0] <= 90.0
    assert clients.TIC_EPOCH_YEAR - clients.GAIA_EPOCH_YEAR == -EPOCH_GAP_YR


def test_gaia_frame_epoch_columns_for_an_empty_response() -> None:
    frame = GaiaClient._frame(GAIA_HEADER, CENTRE_RA, CENTRE_DEC)
    assert len(frame) == 0
    assert {"ra_j2000", "dec_j2000", "sep_j2000_arcsec"} <= set(frame.columns)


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


def test_cache_write_survives_transient_permission_errors(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script("/gaia", (200, GAIA_BODY.encode(), {}))
    state = flaky_replace(monkeypatch, 3)
    client = GaiaClient(cfg, url=url(server, "/gaia"))
    assert len(client.cone(10.0, 20.0, 30.0)) == 3
    assert state["calls"] == 4
    (path,) = list((cfg.data.root / "cache" / "clients" / "gaia").glob("*.json"))
    assert json.loads(path.read_text(encoding="utf-8"))["payload"] == GAIA_BODY
    assert not list(path.parent.glob("*.tmp"))
    client.cone(10.0, 20.0, 30.0)
    assert hits("/gaia") == 1


def test_a_failed_cache_write_still_returns_the_fetched_frame(
    server: ThreadingHTTPServer,
    cfg: SoloConfig,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    script("/gaia", (200, GAIA_BODY.encode(), {}))
    flaky_replace(monkeypatch, None)
    client = GaiaClient(cfg, url=url(server, "/gaia"))
    with caplog.at_level(logging.WARNING):
        frame = client.cone(10.0, 20.0, 30.0)
    assert len(frame) == 3
    assert "clients.cache_write_failed" in caplog.text
    directory = cfg.data.root / "cache" / "clients" / "gaia"
    assert not list(directory.glob("*.tmp")) and not list(directory.glob("*.json"))


def test_concurrent_cache_writes_to_one_cone_never_raise(cfg: SoloConfig) -> None:
    client = GaiaClient(cfg, url="http://127.0.0.1:1/never")
    path = client.cache_path("one cone")
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def work(index: int) -> None:
        barrier.wait()
        for _ in range(10):
            try:
                client._write_cache(path, {"worker": index}, GAIA_BODY)
            except BaseException as exc:
                errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert json.loads(path.read_text(encoding="utf-8"))["payload"] == GAIA_BODY
    assert not list(path.parent.glob("*.tmp"))


def requested_epochs() -> list[str]:
    return [entry["params"]["-ep"] for entry in Handler.seen if entry["path"] == "/skybot"]


def test_skybot_nudges_the_epoch_after_the_retries_and_reports_the_offset(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    error = json_reply(EPOCH_ERROR)
    script("/skybot", error, error, error, json_reply(SKYBOT_ROWS))
    delays: list[float] = []
    client = SkybotClient(cfg, url=url(server, "/skybot"), sleep=delays.append, epoch_retries=2)
    frame = client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert requested_epochs() == ["2458368.50"] * 3 + ["2458368.51"]
    assert delays == [clients.EPOCH_RETRY_BASE_S, clients.EPOCH_RETRY_BASE_S * 2]
    assert len(frame) == 2
    assert frame["epoch_offset_d"].tolist() == [pytest.approx(0.01)] * 2
    assert frame["epoch_offset_d"].dtype == np.float64
    assert client.last_attempts == 4 and client.total_attempts == 4
    again = client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert hits("/skybot") == 4
    assert again["epoch_offset_d"].tolist() == [pytest.approx(0.01)] * 2
    assert client.last_attempts == 0 and client.total_attempts == 4


def test_skybot_tries_both_directions_and_both_sizes_before_giving_up(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/skybot", json_reply(EPOCH_ERROR))
    delays: list[float] = []
    client = SkybotClient(cfg, url=url(server, "/skybot"), sleep=delays.append, epoch_retries=1)
    with pytest.raises(SkybotEpochError) as info:
        client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert requested_epochs() == [
        "2458368.50",
        "2458368.50",
        "2458368.51",
        "2458368.49",
        "2458368.52",
        "2458368.48",
    ]
    assert info.value.attempts == 6
    assert "6 attempts" in str(info.value)
    assert client.last_attempts == 6
    assert delays == [clients.EPOCH_RETRY_BASE_S]
    assert not list((cfg.data.root / "cache" / "clients" / "skybot").glob("*.json"))


def test_skybot_second_nudge_can_succeed(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    error = json_reply(EPOCH_ERROR)
    script("/skybot", error, error, error, json_reply(SKYBOT_ROWS))
    client = SkybotClient(cfg, url=url(server, "/skybot"), sleep=lambda _: None, epoch_retries=0)
    frame = client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert requested_epochs() == ["2458368.50", "2458368.51", "2458368.49", "2458368.52"]
    assert frame["epoch_offset_d"].iloc[0] == pytest.approx(0.02)
    assert client.last_attempts == 4


def test_skybot_nudges_can_be_disabled(server: ThreadingHTTPServer, cfg: SoloConfig) -> None:
    script("/skybot", json_reply(EPOCH_ERROR))
    client = SkybotClient(
        cfg, url=url(server, "/skybot"), sleep=lambda _: None, epoch_retries=2, epoch_nudges=()
    )
    with pytest.raises(SkybotEpochError) as info:
        client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert hits("/skybot") == 3 and info.value.attempts == 3


def test_skybot_unnudged_answers_have_a_zero_offset_and_old_payloads_still_load(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/skybot", json_reply(SKYBOT_ROWS))
    client = SkybotClient(cfg, url=url(server, "/skybot"))
    frame = client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert frame["epoch_offset_d"].tolist() == [0.0, 0.0]
    assert client.last_attempts == 1
    legacy = SkybotClient._frame(SKYBOT_ROWS)
    assert legacy["epoch_offset_d"].tolist() == [0.0, 0.0]
    nudged = SkybotClient._frame({"epoch_offset_d": -0.02, "rows": SKYBOT_ROWS})
    assert nudged["epoch_offset_d"].tolist() == [-0.02, -0.02]
    empty = SkybotClient._frame([])
    assert len(empty) == 0 and "epoch_offset_d" in empty.columns


def test_skybot_non_epoch_errors_are_not_nudged(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    body = {"flag": -1, "ticket": 2, "status": 200, "message": "SkyBoT -> Bad request: bad ra"}
    script("/skybot", json_reply(body))
    client = SkybotClient(cfg, url=url(server, "/skybot"), sleep=lambda _: None)
    with pytest.raises(ClientError, match="bad ra"):
        client.conesearch(10.0, 20.0, 2458368.5, 60.0)
    assert hits("/skybot") == 1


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


@pytest.mark.parametrize("kind", ["gaia", "simbad", "skybot"])
def test_clients_refuse_quietly_without_the_drive_and_make_no_request(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    script("/gaia", (200, GAIA_BODY.encode(), {}))
    script("/simbad", (200, SIMBAD_BODY.encode(), {}))
    script("/skybot", json_reply(SKYBOT_ROWS))
    monkeypatch.setattr(guard, "drive_status", drive_gone)
    with pytest.raises(DriveNotConnected, match="query"):
        if kind == "gaia":
            GaiaClient(cfg, url=url(server, "/gaia")).cone(10.0, 20.0, 30.0)
        elif kind == "simbad":
            SimbadClient(cfg, url=url(server, "/simbad")).cone(10.0, 20.0)
        else:
            SkybotClient(cfg, url=url(server, "/skybot")).conesearch(10.0, 20.0, 2458368.5)
    assert Handler.seen == []
    assert not notifications_path(cfg).exists()


def test_cache_hits_do_not_check_the_drive(
    server: ThreadingHTTPServer, cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    script("/gaia", (200, GAIA_BODY.encode(), {}))
    client = GaiaClient(cfg, url=url(server, "/gaia"))
    first = client.cone(10.0, 20.0, 30.0)

    def forbidden(cfg: SoloConfig) -> DriveStatus:
        raise AssertionError("a cache hit must not look at the drive")

    monkeypatch.setattr(guard, "drive_status", forbidden)
    again = client.cone(10.0, 20.0, 30.0)
    assert hits("/gaia") == 1
    assert list(again["source_id"]) == list(first["source_id"])


def test_clients_work_normally_while_the_drive_is_present(
    server: ThreadingHTTPServer, cfg: SoloConfig
) -> None:
    script("/simbad", (200, SIMBAD_BODY.encode(), {}))
    frame = SimbadClient(cfg, url=url(server, "/simbad")).cone(10.0, 20.0)
    assert len(frame) == 2
    assert not notifications_path(cfg).exists()


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class ScriptedSession(requests.Session):
    def __init__(self, *steps: int | Exception, retry_after: str | None = None) -> None:
        super().__init__()
        self.steps = list(steps)
        self.retry_after = retry_after
        self.calls = 0

    def request(self, method, url, **kwargs):  # type: ignore[override]
        self.calls += 1
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(step, Exception):
            raise step
        response = requests.Response()
        response.status_code = step
        response._content = GAIA_BODY.encode() if step < 400 else b"bad"
        if self.retry_after is not None:
            response.headers["Retry-After"] = self.retry_after
        return response


def breaker_client(
    cfg: SoloConfig, session: ScriptedSession
) -> tuple[GaiaClient, FakeClock, list[float]]:
    clock = FakeClock()
    delays: list[float] = []
    client = GaiaClient(cfg, session, mirror=None, sleep=delays.append, clock=clock)
    return client, clock, delays


def fail_once(client: GaiaClient, ra: float) -> None:
    with pytest.raises(ClientError, match="gave up"):
        client.cone(ra, 20.0, 30.0)


def trip(client: GaiaClient) -> None:
    for ra in (1.0, 2.0, 3.0):
        fail_once(client, ra)


def test_a_long_retry_after_is_honoured_once_and_then_ends_the_schedule(cfg: SoloConfig) -> None:
    session = ScriptedSession(503, retry_after="50")
    client, _, delays = breaker_client(cfg, session)
    fail_once(client, 10.0)
    assert delays == [50.0]
    assert session.calls == 2


class SlowSession(ScriptedSession):
    def __init__(self, clock: FakeClock, cost: float, *steps: int | Exception) -> None:
        super().__init__(*steps)
        self.clock = clock
        self.cost = cost

    def request(self, method, url, **kwargs):  # type: ignore[override]
        self.clock.now += self.cost
        return super().request(method, url, **kwargs)


def test_time_spent_waiting_on_a_silent_server_counts_against_the_budget(
    cfg: SoloConfig,
) -> None:
    clock = FakeClock()
    session = SlowSession(clock, clients.CLIENT_TIMEOUT_S[1], requests.ReadTimeout("silent"))

    def sleep(seconds: float) -> None:
        clock.now += seconds

    client = GaiaClient(cfg, session, mirror=None, sleep=sleep, clock=clock)
    started = clock.now
    with pytest.raises(ClientError, match="gave up after 2 attempts") as caught:
        client.cone(10.0, 20.0, 30.0)
    assert clock.now - started <= clients.MAX_TOTAL_S + cfg.data.retry_base_s + 1.0
    assert type(caught.value) is ClientError


def test_three_final_failures_open_the_breaker_and_the_next_call_is_skipped(
    cfg: SoloConfig,
) -> None:
    session = ScriptedSession(requests.ConnectionError("down"))
    client, _, delays = breaker_client(cfg, session)
    trip(client)
    calls, slept = session.calls, len(delays)
    with pytest.raises(ClientError, match=r"skipped after repeated failures.*tried again in 300 s"):
        client.cone(4.0, 20.0, 30.0)
    assert session.calls == calls and len(delays) == slept


def test_two_final_failures_do_not_open_the_breaker(cfg: SoloConfig) -> None:
    session = ScriptedSession(503)
    client, _, _ = breaker_client(cfg, session)
    fail_once(client, 1.0)
    fail_once(client, 2.0)
    calls = session.calls
    fail_once(client, 3.0)
    assert session.calls > calls


def test_the_breaker_reports_the_remaining_cooldown(cfg: SoloConfig) -> None:
    session = ScriptedSession(504)
    client, clock, _ = breaker_client(cfg, session)
    trip(client)
    clock.now += 100.0
    with pytest.raises(ClientError, match="tried again in 200 s"):
        client.cone(4.0, 20.0, 30.0)


def test_a_successful_probe_after_the_cooldown_closes_the_breaker(cfg: SoloConfig) -> None:
    session = ScriptedSession(requests.Timeout("slow"))
    client, clock, _ = breaker_client(cfg, session)
    trip(client)
    clock.now += clients.BREAKER_COOLDOWN_S
    session.steps = [200]
    assert len(client.cone(4.0, 20.0, 30.0)) == 3
    session.steps = [503]
    fail_once(client, 5.0)
    fail_once(client, 6.0)
    calls = session.calls
    fail_once(client, 7.0)
    assert session.calls > calls
    with pytest.raises(ClientError, match="skipped"):
        client.cone(8.0, 20.0, 30.0)


def test_a_failed_probe_reopens_the_breaker_at_once(cfg: SoloConfig) -> None:
    session = ScriptedSession(503)
    client, clock, delays = breaker_client(cfg, session)
    trip(client)
    clock.now += clients.BREAKER_COOLDOWN_S + 1.0
    calls, slept = session.calls, len(delays)
    fail_once(client, 4.0)
    assert session.calls > calls and len(delays) > slept
    calls = session.calls
    with pytest.raises(ClientError, match="skipped"):
        client.cone(5.0, 20.0, 30.0)
    assert session.calls == calls
    clock.now += clients.BREAKER_COOLDOWN_S
    session.steps = [200]
    assert len(client.cone(6.0, 20.0, 30.0)) == 3


def test_a_probe_gets_the_normal_retries(cfg: SoloConfig) -> None:
    session = ScriptedSession(503)
    client, clock, delays = breaker_client(cfg, session)
    trip(client)
    clock.now += clients.BREAKER_COOLDOWN_S
    delays.clear()
    session.steps = [503, 503, 200]
    assert len(client.cone(4.0, 20.0, 30.0)) == 3
    assert len(delays) == 2


def test_client_error_answers_never_count_towards_the_breaker(cfg: SoloConfig) -> None:
    session = ScriptedSession(400)
    client, _, delays = breaker_client(cfg, session)
    for ra in (1.0, 2.0, 3.0, 4.0, 5.0):
        with pytest.raises(ClientError, match="HTTP 400"):
            client.cone(ra, 20.0, 30.0)
    assert session.calls == 5 and delays == []


def test_client_error_answers_do_not_reset_the_count_either(cfg: SoloConfig) -> None:
    session = ScriptedSession(503)
    client, _, _ = breaker_client(cfg, session)
    fail_once(client, 1.0)
    fail_once(client, 2.0)
    session.steps = [404]
    with pytest.raises(ClientError, match="HTTP 404"):
        client.cone(3.0, 20.0, 30.0)
    session.steps = [503]
    fail_once(client, 4.0)
    with pytest.raises(ClientError, match="skipped"):
        client.cone(5.0, 20.0, 30.0)


def test_a_success_in_the_middle_resets_the_count(cfg: SoloConfig) -> None:
    session = ScriptedSession(503)
    client, _, _ = breaker_client(cfg, session)
    fail_once(client, 1.0)
    fail_once(client, 2.0)
    session.steps = [200]
    assert len(client.cone(3.0, 20.0, 30.0)) == 3
    session.steps = [503]
    fail_once(client, 4.0)
    fail_once(client, 5.0)
    calls = session.calls
    fail_once(client, 6.0)
    assert session.calls > calls


def test_cached_answers_are_served_while_the_breaker_is_open(cfg: SoloConfig) -> None:
    session = ScriptedSession(200)
    client, _, _ = breaker_client(cfg, session)
    assert len(client.cone(10.0, 20.0, 30.0)) == 3
    session.steps = [503]
    trip(client)
    calls = session.calls
    assert len(client.cone(10.0, 20.0, 30.0)) == 3
    assert session.calls == calls
    with pytest.raises(ClientError, match="skipped"):
        client.cone(11.0, 20.0, 30.0)
    assert session.calls == calls


def test_breakers_are_independent_per_client(cfg: SoloConfig) -> None:
    gaia, clock, _ = breaker_client(cfg, ScriptedSession(503))
    simbad = SimbadClient(cfg, ScriptedSession(200), clock=clock)
    trip(gaia)
    with pytest.raises(ClientError, match="skipped"):
        gaia.cone(4.0, 20.0, 30.0)
    assert simbad._breaker.remaining_s() == 0.0


def test_the_skybot_client_skips_requests_once_its_breaker_is_open(cfg: SoloConfig) -> None:
    session = ScriptedSession(503)
    client = SkybotClient(cfg, session, sleep=lambda _: None, clock=FakeClock())
    for epoch in (2458368.5, 2458369.5, 2458370.5):
        with pytest.raises(ClientError, match="gave up"):
            client.conesearch(10.0, 20.0, epoch, 60.0)
    calls = session.calls
    with pytest.raises(ClientError, match="skipped"):
        client.conesearch(10.0, 20.0, 2458371.5, 60.0)
    assert session.calls == calls


class _MirrorSession(requests.Session):
    def __init__(self) -> None:
        super().__init__()
        self.hosts: list[str] = []

    def request(self, method, url, **kwargs):  # type: ignore[override]
        self.hosts.append(url.split("/")[2])
        if "unistra" in url:
            raise requests.ConnectTimeout("timed out")
        response = requests.Response()
        response.status_code = 200
        response._content = SIMBAD_BODY.encode()
        return response


def test_simbad_switches_to_the_harvard_copy_when_strasbourg_is_unreachable(
    cfg: SoloConfig,
) -> None:
    session = _MirrorSession()
    client = SimbadClient(cfg, session, sleep=lambda _: None, clock=FakeClock())
    first = client.cone(10.0, 20.0, 30.0)
    assert len(first) > 0 and client.url == SIMBAD_MIRROR_URL
    n = len(session.hosts)
    client.cone(11.0, 20.0, 30.0)
    assert session.hosts[n:] == ["simbad.cfa.harvard.edu"]  # stays on the copy


def test_gaia_switches_to_the_heidelberg_copy_when_esa_is_unreachable(cfg: SoloConfig) -> None:
    class Session(requests.Session):
        def request(self, method, url, **kwargs):  # type: ignore[override]
            if "esa.int" in url:
                raise requests.ConnectTimeout("timed out")
            response = requests.Response()
            response.status_code = 200
            response._content = GAIA_BODY.encode()
            return response

    client = GaiaClient(cfg, Session(), sleep=lambda _: None, clock=FakeClock())
    assert len(client.cone(10.0, 20.0, 30.0)) > 0
    assert client.url == GAIA_MIRROR_URL


def test_simbad_switches_to_the_harvard_copy_when_strasbourg_answers_not_found(
    cfg: SoloConfig,
) -> None:
    class Session(requests.Session):
        def __init__(self) -> None:
            super().__init__()
            self.hosts: list[str] = []

        def request(self, method, url, **kwargs):  # type: ignore[override]
            self.hosts.append(url.split("/")[2])
            response = requests.Response()
            if "unistra" in url:
                response.status_code = 404
                response._content = b"<!doctype html><html><title>Not found</title></html>"
                return response
            response.status_code = 200
            response._content = SIMBAD_BODY.encode()
            return response

    session = Session()
    client = SimbadClient(cfg, session, sleep=lambda _: None, clock=FakeClock())
    assert len(client.cone(10.0, 20.0, 30.0)) > 0
    assert client.url == SIMBAD_MIRROR_URL
    assert session.hosts == ["simbad.cds.unistra.fr", "simbad.cfa.harvard.edu"]


def test_gaia_switches_to_the_heidelberg_copy_when_esa_sends_a_web_page(cfg: SoloConfig) -> None:
    class Session(requests.Session):
        def request(self, method, url, **kwargs):  # type: ignore[override]
            response = requests.Response()
            response.status_code = 200
            if "esa.int" in url:
                response._content = b'<!doctype html>\n<html lang="en"><title>Gaia</title></html>'
            else:
                response._content = GAIA_BODY.encode()
            return response

    client = GaiaClient(cfg, Session(), sleep=lambda _: None, clock=FakeClock())
    assert len(client.cone(10.0, 20.0, 30.0)) > 0
    assert client.url == GAIA_MIRROR_URL


def test_a_web_page_from_the_only_server_is_an_error_not_a_table(cfg: SoloConfig) -> None:
    class Session(requests.Session):
        def request(self, method, url, **kwargs):  # type: ignore[override]
            response = requests.Response()
            response.status_code = 200
            response._content = b"<!doctype html><html></html>"
            return response

    client = GaiaClient(cfg, Session(), mirror=None, sleep=lambda _: None, clock=FakeClock())
    with pytest.raises(ClientError, match="web page"):
        client.cone(10.0, 20.0, 30.0)
