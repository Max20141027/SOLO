from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests
from solo.config import SoloConfig
from solo.data import tables
from solo.data.tables import (
    TCE_SCHEMA,
    TableError,
    TceFile,
    dedupe_tces,
    known_sources,
    spoc_tce_files,
    spoc_tce_files_needed,
    spoc_tce_table,
)
from solo.flags import pipeline_flags
from solo.models import EventRecord

ROOT = "https://mast.test"
INDEX_URL = f"{ROOT}/tce_index"
CATALOG_URL = f"{ROOT}/tce/"
NAME_WIDE = "tess2018206190142-s0001-s0046_dvr-tcestats.csv"
NAME_SINGLE = "tess2018235142541-s0002-s0002_dvr-tcestats.csv"
NAME_LONG = "tess2018235142541-s0002-s0072_dvr-tcestats.csv"
NAME_OTHER = "tess2025180180925-s0094-s0094_dvr-tcestats.csv"
HEADER = (
    "tceid,ticid,tce_plnt_num,sectors,tce_period,tce_time0bt,tce_duration,tce_depth,"
    "tce_model_snr,tce_max_mult_ev"
)
STAR = 69818173
DV_EPOCH = 1356.9957
DV_PERIOD = 21.2255
EVENT_T0 = 1378.2181

Row = tuple[int, int, float | None, float, float, float]
FILLER: Row = (8, 1, 2.0, 1330.0, 1.0, 5.0)


def tce_csv(*rows: Row) -> bytes:
    lines = ["#Select Statistics Per TCE From the Data Validation XML Files", HEADER]
    for tic, planet, period, epoch, duration, depth in rows:
        shown = "" if period is None else repr(period)
        lines.append(
            f"{tic:011d}-{planet:02d},{tic},{planet},s0002,{shown},{epoch!r},{duration!r},"
            f"{depth!r},9.5,9.5"
        )
    return ("\n".join(lines) + "\n").encode()


def index_html(*names: str) -> bytes:
    links = "".join(f'<a href="/missions/tess/catalogs/tce/{name}">{name}</a>' for name in names)
    return f"<html><body>{links}</body></html>".encode()


class FakeSession(requests.Session):
    def __init__(self, routes: dict[str, bytes], *, down: Iterable[str] = ()) -> None:
        super().__init__()
        self.routes = dict(routes)
        self.down = set(down)
        self.gets: list[str] = []
        self.heads: list[str] = []

    def reply(self, url: str, *, head: bool) -> requests.Response:
        response = requests.Response()
        response.url = url
        body = self.routes.get(url)
        if url in self.down:
            raise requests.ConnectionError(f"{url} is unreachable")
        if body is None:
            response.status_code = 404
            return response
        response.status_code = 200
        response.headers["Content-Length"] = str(len(body))
        response._content = b"" if head else body
        return response

    def get(self, url: str | bytes, **kwargs: Any) -> requests.Response:
        self.gets.append(str(url))
        return self.reply(str(url), head=False)

    def head(self, url: str | bytes, **kwargs: Any) -> requests.Response:
        self.heads.append(str(url))
        return self.reply(str(url), head=True)


def routes_for(files: dict[str, bytes], *, index: bytes | None = None) -> dict[str, bytes]:
    page = index if index is not None else index_html(*files)
    return {INDEX_URL: page, **{CATALOG_URL + name: body for name, body in files.items()}}


@pytest.fixture(autouse=True)
def _offline_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tables, "TCE_INDEX_URL", INDEX_URL)
    monkeypatch.setattr(tables, "TCE_CATALOG_URL", CATALOG_URL)


@pytest.fixture
def fast_cfg(cfg: SoloConfig) -> SoloConfig:
    cfg.data.retry_max = 1
    cfg.data.retry_base_s = 0.001
    return cfg


def event(t0: float, *, tic_id: int = STAR, duration_h: float = 3.54, sector: int = 2):
    return EventRecord(
        event_id=f"{tic_id}-S{sector:03d}-01",
        tic_id=tic_id,
        sector=sector,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=2000.0,
        depth_err_ppm=100.0,
        snr_white=9.0,
        snr_emp=8.0,
        dlogl=40.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )


def tce_frame(*rows: dict[str, Any]) -> pd.DataFrame:
    base: dict[str, Any] = {
        "tic_id": 1,
        "planet_number": 1,
        "host_name": "TIC 1",
        "epoch_btjd": 1330.0,
        "period_d": 5.0,
        "duration_h": 3.0,
        "depth_ppm": 1000.0,
        "model_snr": 10.0,
        "max_mes": 10.0,
        "sector": 2,
        "sector_start": 2,
        "sector_end": 2,
    }
    frame = pd.DataFrame([{**base, **row} for row in rows])
    for name, kind in TCE_SCHEMA.items():
        frame[name] = frame[name].astype("object" if kind == "str" else kind)
    return frame


def test_files_for_a_sector_lists_every_run_that_contains_it(fast_cfg: SoloConfig) -> None:
    files = {
        NAME_WIDE: tce_csv(FILLER),
        NAME_SINGLE: tce_csv(FILLER),
        NAME_LONG: tce_csv(FILLER),
        NAME_OTHER: tce_csv(FILLER),
    }
    session = FakeSession(routes_for(files))
    found = spoc_tce_files(2, fast_cfg, session=session)
    assert [(f.sector_start, f.sector_end, f.name) for f in found] == [
        (1, 46, NAME_WIDE),
        (2, 2, NAME_SINGLE),
        (2, 72, NAME_LONG),
    ]
    assert [f.stem for f in found] == [
        "spoc_tce_s0001_s0046",
        "spoc_tce_s0002",
        "spoc_tce_s0002_s0072",
    ]
    assert [f.name for f in spoc_tce_files(50, fast_cfg, session=session)] == [NAME_LONG]
    assert [f.name for f in spoc_tce_files(94, fast_cfg, session=session)] == [NAME_OTHER]
    with pytest.raises(TableError, match="sector 100"):
        spoc_tce_files(100, fast_cfg, session=session)
    assert session.gets.count(INDEX_URL) == 1


def test_a_reprocessed_run_replaces_the_older_file_of_the_same_range(
    fast_cfg: SoloConfig,
) -> None:
    newer = "tess2019000000000-s0001-s0046_dvr-tcestats.csv"
    session = FakeSession(routes_for({NAME_WIDE: tce_csv(FILLER), newer: tce_csv(FILLER)}))
    assert [f.name for f in spoc_tce_files(2, fast_cfg, session=session)] == [newer]


def test_the_index_is_cached_and_reused(fast_cfg: SoloConfig) -> None:
    session = FakeSession(routes_for({NAME_SINGLE: tce_csv(FILLER), NAME_WIDE: tce_csv(FILLER)}))
    spoc_tce_files(2, fast_cfg, session=session)
    spoc_tce_files(2, fast_cfg, session=session)
    assert session.gets.count(INDEX_URL) == 1


def test_every_run_is_loaded_and_keeps_its_sector_range(fast_cfg: SoloConfig) -> None:
    files = {
        NAME_SINGLE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0)),
        NAME_WIDE: tce_csv((STAR, 1, DV_PERIOD, DV_EPOCH, 5.15, 724.8)),
        NAME_OTHER: tce_csv((9, 1, 4.0, 3000.0, 2.0, 500.0)),
    }
    session = FakeSession(routes_for(files))
    frame = spoc_tce_table(2, fast_cfg, session=session)
    assert list(frame.columns) == list(TCE_SCHEMA)
    assert sorted(frame["tic_id"].tolist()) == [7, STAR]
    assert (frame["sector"] == 2).all()
    by_tic = frame.set_index("tic_id")
    assert (by_tic.loc[7, "sector_start"], by_tic.loc[7, "sector_end"]) == (2, 2)
    assert (by_tic.loc[STAR, "sector_start"], by_tic.loc[STAR, "sector_end"]) == (1, 46)
    assert by_tic.loc[STAR, "host_name"] == f"TIC {STAR}"
    assert CATALOG_URL + NAME_OTHER not in session.gets


def test_a_second_load_reads_every_run_from_the_cache(fast_cfg: SoloConfig) -> None:
    files = {NAME_SINGLE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0)), NAME_WIDE: tce_csv(FILLER)}
    session = FakeSession(routes_for(files))
    first = spoc_tce_table(2, fast_cfg, session=session)
    fetched = len(session.gets)
    again = spoc_tce_table(2, fast_cfg, session=session)
    assert len(session.gets) == fetched
    assert first.equals(again)


def test_the_widest_run_wins_a_duplicate_signal(fast_cfg: SoloConfig) -> None:
    files = {
        NAME_SINGLE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0)),
        NAME_WIDE: tce_csv((7, 1, 3.0004, 1355.0 + 3 * 3.0004, 2.1, 910.0)),
        NAME_LONG: tce_csv(
            (7, 2, 3.0002, 1355.0 + 9 * 3.0002, 2.0, 905.0), (7, 3, 11.0, 1356.0, 3.0, 400.0)
        ),
    }
    frame = spoc_tce_table(2, fast_cfg, session=FakeSession(routes_for(files)))
    star = frame[frame["tic_id"] == 7].reset_index(drop=True)
    assert len(star) == 2
    assert (star["sector_start"].tolist(), star["sector_end"].tolist()) == ([2, 2], [72, 72])
    assert sorted(star["planet_number"].tolist()) == [2, 3]


def test_a_missing_run_is_an_error_not_a_silent_gap(
    fast_cfg: SoloConfig, caplog: pytest.LogCaptureFixture
) -> None:
    files = {NAME_SINGLE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0)), NAME_WIDE: tce_csv(FILLER)}
    routes = routes_for(files)
    del routes[CATALOG_URL + NAME_WIDE]
    with caplog.at_level(logging.ERROR), pytest.raises(TableError, match="s0001"):
        spoc_tce_table(2, fast_cfg, session=FakeSession(routes))
    assert "tables.tce_file_unavailable" in caplog.text


def test_every_run_missing_is_an_error(fast_cfg: SoloConfig) -> None:
    files = {NAME_SINGLE: tce_csv(FILLER), NAME_WIDE: tce_csv(FILLER)}
    routes = {INDEX_URL: index_html(*files)}
    with pytest.raises(TableError, match="spoc_tce_s0002"):
        spoc_tce_table(2, fast_cfg, session=FakeSession(routes))


def test_a_cached_run_is_used_when_the_index_cannot_be_fetched(fast_cfg: SoloConfig) -> None:
    files = {NAME_SINGLE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0)), NAME_WIDE: tce_csv(FILLER)}
    spoc_tce_table(2, fast_cfg, session=FakeSession(routes_for(files)))
    (tables.tables_dir(fast_cfg) / "spoc_tce_index.csv").unlink()
    (tables.tables_dir(fast_cfg) / "spoc_tce_index.json").unlink()
    offline = FakeSession({}, down=[INDEX_URL])
    frame = spoc_tce_table(2, fast_cfg, session=offline)
    assert frame["tic_id"].tolist() == [7, 8]
    with pytest.raises(TableError):
        spoc_tce_table(100, fast_cfg, session=offline)


def test_a_stale_index_is_served_when_the_archive_is_down(
    fast_cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {NAME_SINGLE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0)), NAME_WIDE: tce_csv(FILLER)}
    spoc_tce_table(2, fast_cfg, session=FakeSession(routes_for(files)))
    later = datetime.now(UTC) + timedelta(days=90)
    monkeypatch.setattr(tables, "_utcnow", lambda: later)
    offline = FakeSession({}, down=[INDEX_URL])
    frame = spoc_tce_table(2, fast_cfg, session=offline)
    assert frame["tic_id"].tolist() == [7, 8]


def test_files_needed_reports_sizes_from_head_requests_without_downloading(
    fast_cfg: SoloConfig,
) -> None:
    files = {
        NAME_SINGLE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0)),
        NAME_WIDE: tce_csv((STAR, 1, DV_PERIOD, DV_EPOCH, 5.15, 724.8)),
    }
    session = FakeSession(routes_for(files))
    infos = spoc_tce_files_needed(2, fast_cfg, session=session)
    assert [i.name for i in infos] == [NAME_WIDE, NAME_SINGLE]
    assert [i.size_bytes for i in infos] == [len(files[NAME_WIDE]), len(files[NAME_SINGLE])]
    assert [i.cached for i in infos] == [False, False]
    assert sum(i.download_bytes for i in infos) == sum(len(b) for b in files.values())
    assert session.heads == [CATALOG_URL + NAME_WIDE, CATALOG_URL + NAME_SINGLE]
    assert all(url == INDEX_URL for url in session.gets)
    assert infos[0].url == CATALOG_URL + NAME_WIDE
    assert (infos[0].sector_start, infos[0].sector_end) == (1, 46)


def test_files_needed_marks_cached_runs_and_counts_only_the_rest(fast_cfg: SoloConfig) -> None:
    files = {NAME_SINGLE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0)), NAME_WIDE: tce_csv(FILLER)}
    session = FakeSession(routes_for(files))
    spoc_tce_table(2, fast_cfg, session=session)
    again = FakeSession(routes_for(files))
    infos = spoc_tce_files_needed(2, fast_cfg, session=again)
    assert all(i.cached for i in infos)
    assert sum(i.download_bytes for i in infos) == 0
    assert again.heads == []
    assert infos[1].size_bytes == len(files[NAME_SINGLE])


def test_files_needed_tolerates_a_failed_head_request(fast_cfg: SoloConfig) -> None:
    session = FakeSession(
        routes_for({NAME_SINGLE: tce_csv(FILLER)}), down=[CATALOG_URL + NAME_SINGLE]
    )
    (info,) = spoc_tce_files_needed(2, fast_cfg, session=session)
    assert info.size_bytes is None and info.cached is False and info.download_bytes == 0


def test_the_guard_is_asked_for_the_size_of_a_multi_sector_run(fast_cfg: SoloConfig) -> None:
    asked: list[tuple[int, str]] = []

    class Recorder:
        def allow(self, n_bytes: int, *, what: str = "") -> None:
            asked.append((n_bytes, what))

        def record(self, n_bytes: int) -> None:
            return None

    files = {NAME_SINGLE: tce_csv(FILLER), NAME_WIDE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0))}
    spoc_tce_table(2, fast_cfg, session=FakeSession(routes_for(files)), guard=Recorder())
    wanted = dict((what, n_bytes) for n_bytes, what in asked)
    assert wanted["spoc_tce_s0001_s0046"] == tables.TCE_BYTES_PER_SECTOR * 46
    assert wanted["spoc_tce_s0002"] == tables.TABLE_BYTES


def test_the_snapshot_covers_every_run(fast_cfg: SoloConfig) -> None:
    files = {
        NAME_SINGLE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0)),
        NAME_WIDE: tce_csv((STAR, 1, DV_PERIOD, DV_EPOCH, 5.15, 724.8), (8, 1, 2.0, 1330.0, 1, 5)),
    }
    session = FakeSession(routes_for(files))
    known = known_sources(fast_cfg, 2, include=("tce",), session=session)
    snapshot = known.snapshots["tce"]
    assert snapshot.table == "spoc_tce_s0002"
    assert snapshot.n_rows == 3
    assert NAME_WIDE in snapshot.url and NAME_SINGLE in snapshot.url
    assert snapshot.stale is False
    assert len(known.tce) == 3


def test_known_sources_refuse_a_run_without_a_cached_copy(fast_cfg: SoloConfig) -> None:
    files = {NAME_SINGLE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0)), NAME_WIDE: tce_csv(FILLER)}
    routes = routes_for(files)
    del routes[CATALOG_URL + NAME_WIDE]
    with pytest.raises(TableError, match="spoc_tce_s0001_s0046"):
        known_sources(fast_cfg, 2, include=("tce",), session=FakeSession(routes))


def test_a_multi_sector_tce_is_found_by_the_flags_through_known_sources(
    fast_cfg: SoloConfig,
) -> None:
    files = {
        NAME_SINGLE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0)),
        NAME_WIDE: tce_csv((STAR, 1, DV_PERIOD, DV_EPOCH, 5.15, 724.8)),
    }
    known = known_sources(fast_cfg, 2, include=("tce",), session=FakeSession(routes_for(files)))
    (flags,) = pipeline_flags([event(EVENT_T0)], known, fast_cfg)
    assert flags.spoc_tce is True
    assert flags.spoc_tce_planet == 1
    assert flags.spoc_tce_dt_d == pytest.approx(-0.0031, abs=1e-4)
    assert flags.spoc_tce_period_d == pytest.approx(DV_PERIOD)
    (elsewhere,) = pipeline_flags([event(EVENT_T0 + 4.0)], known, fast_cfg)
    assert elsewhere.spoc_tce is False


def test_the_single_sector_table_alone_misses_the_multi_sector_tce(fast_cfg: SoloConfig) -> None:
    files = {NAME_SINGLE: tce_csv((7, 1, 3.0, 1355.0, 2.0, 900.0))}
    known = known_sources(fast_cfg, 2, include=("tce",), session=FakeSession(routes_for(files)))
    (flags,) = pipeline_flags([event(EVENT_T0)], known, fast_cfg)
    assert flags.spoc_tce is False


def test_a_multi_sector_tce_without_a_period_matches_only_at_its_epoch(
    fast_cfg: SoloConfig,
) -> None:
    files = {NAME_WIDE: tce_csv((STAR, 1, None, DV_EPOCH, 5.15, 724.8), FILLER)}
    known = known_sources(fast_cfg, 2, include=("tce",), session=FakeSession(routes_for(files)))
    assert np.isnan(known.tces_for(STAR)["period_d"].iloc[0])
    (at_epoch,) = pipeline_flags([event(DV_EPOCH + 0.05)], known, fast_cfg)
    assert at_epoch.spoc_tce is True and at_epoch.spoc_tce_period_d is None
    (later,) = pipeline_flags([event(EVENT_T0)], known, fast_cfg)
    assert later.spoc_tce is False


def test_dedupe_keeps_distinct_planets_of_one_star() -> None:
    frame = tce_frame(
        {"planet_number": 1, "period_d": 5.0, "epoch_btjd": 1330.0},
        {"planet_number": 2, "period_d": 5.2, "epoch_btjd": 1330.0, "sector_end": 46},
        {"planet_number": 3, "period_d": 5.0, "epoch_btjd": 1332.5, "sector_end": 72},
    )
    assert len(dedupe_tces(frame)) == 3


def test_dedupe_merges_the_same_signal_across_cycles_and_prefers_the_widest_run() -> None:
    frame = tce_frame(
        {"planet_number": 1, "period_d": 5.0, "epoch_btjd": 1330.0},
        {"planet_number": 4, "period_d": 5.01, "epoch_btjd": 1330.0 + 40 * 5.01, "sector_end": 46},
        {"planet_number": 2, "period_d": 4.999, "epoch_btjd": 1330.1, "sector_end": 12},
    )
    kept = dedupe_tces(frame)
    assert kept["planet_number"].tolist() == [4]
    assert kept["sector_end"].tolist() == [46]


def test_dedupe_breaks_a_tie_on_the_later_run_and_keeps_siblings_of_one_run() -> None:
    frame = tce_frame(
        {"planet_number": 1, "sector_start": 1, "sector_end": 2},
        {"planet_number": 2, "sector_start": 2, "sector_end": 3},
    )
    assert dedupe_tces(frame)["sector_end"].tolist() == [3]
    same = tce_frame(
        {"planet_number": 3, "sector_start": 1, "sector_end": 2},
        {"planet_number": 1, "sector_start": 1, "sector_end": 2},
    )
    assert dedupe_tces(same)["planet_number"].tolist() == [1, 3]


def test_dedupe_never_merges_different_stars() -> None:
    frame = tce_frame({"tic_id": 1}, {"tic_id": 2, "sector_end": 46})
    assert sorted(dedupe_tces(frame)["tic_id"].tolist()) == [1, 2]


def test_dedupe_without_periods_compares_epochs_only() -> None:
    frame = tce_frame(
        {"planet_number": 1, "period_d": np.nan, "epoch_btjd": 1330.0},
        {"planet_number": 2, "period_d": np.nan, "epoch_btjd": 1330.05, "sector_end": 46},
        {"planet_number": 3, "period_d": np.nan, "epoch_btjd": 1335.0, "sector_end": 12},
    )
    kept = dedupe_tces(frame)
    assert sorted(kept["planet_number"].tolist()) == [2, 3]


def test_dedupe_keeps_both_when_only_one_row_has_a_period() -> None:
    frame = tce_frame(
        {"planet_number": 1, "period_d": 5.0, "epoch_btjd": 1330.0},
        {"planet_number": 2, "period_d": np.nan, "epoch_btjd": 1330.0, "sector_end": 46},
    )
    assert len(dedupe_tces(frame)) == 2


def test_dedupe_keeps_rows_with_a_missing_epoch() -> None:
    frame = tce_frame(
        {"planet_number": 1, "epoch_btjd": np.nan},
        {"planet_number": 2, "epoch_btjd": np.nan, "sector_end": 46},
    )
    assert len(dedupe_tces(frame)) == 2


def test_dedupe_keeps_ultra_short_period_siblings_apart() -> None:
    epochs = [1325.34, 1325.38, 1325.42, 1325.46, 1325.5, 1325.54]
    frame = tce_frame(
        *[
            {"planet_number": i + 1, "period_d": 0.23917, "epoch_btjd": e, "sector_end": 6}
            for i, e in enumerate(epochs)
        ]
    )
    assert len(dedupe_tces(frame)) == 6


def test_dedupe_of_an_empty_or_single_row_frame_is_the_identity() -> None:
    one = tce_frame({"tic_id": 3})
    assert dedupe_tces(one).equals(one)
    empty = tables.empty_table("tce")
    assert list(dedupe_tces(empty).columns) == list(TCE_SCHEMA)


def test_tce_file_properties() -> None:
    single = TceFile(NAME_SINGLE, 2, 2)
    wide = TceFile(NAME_WIDE, 1, 46)
    assert (single.stem, single.n_sectors) == ("spoc_tce_s0002", 1)
    assert (wide.stem, wide.n_sectors) == ("spoc_tce_s0001_s0046", 46)
    assert wide.url == CATALOG_URL + NAME_WIDE
