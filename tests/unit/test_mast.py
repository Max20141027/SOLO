from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import requests
from astropy.table import MaskedColumn, Table
from solo.config import SoloConfig, load_config
from solo.data import guard, mast
from solo.data.cache import Manifest, sha256_file
from solo.data.guard import DownloadBlocked, DownloadSession, DriveNotConnected, DriveStatus
from solo.data.mast import (
    MastDownloadError,
    download_semaphore,
    fetch_lightcurve,
    is_retriable,
    list_lightcurve_products,
    mast_download_dir,
)
from solo.notify import read_notifications

TIC = 261136679
SECTOR = 1
FAKE_FITS = b"SIMPLE  =                    T / fake FITS-like payload for tests\n" * 40


def _product_filename(author: str, sector: int, tic: int = TIC) -> str:
    if author == "SPOC":
        return f"tess2018206045859-s{sector:04d}-{tic:016d}-0120-s_lc.fits"
    return f"hlsp_{author.lower()}_tess_ffi_s{sector:04d}-{tic:016d}_tess_v01_llc.fits"


def _rows(author: str, sectors: list[int], exptime: float = 120.0) -> list[dict[str, Any]]:
    return [
        {
            "sequence_number": s,
            "author": author,
            "exptime": exptime,
            "dataURI": f"mast:TESS/product/{_product_filename(author, s)}",
            "productFilename": _product_filename(author, s),
            "obs_id": _product_filename(author, s)
            .removesuffix("_lc.fits")
            .removesuffix("_llc.fits"),
            "obs_collection": "TESS" if author == "SPOC" else "HLSP",
            "description": "Light curves",
        }
        for s in sectors
    ]


def _table(rows: list[dict[str, Any]]) -> Table:
    names = [
        "sequence_number",
        "author",
        "exptime",
        "dataURI",
        "productFilename",
        "obs_id",
        "obs_collection",
        "description",
    ]
    if not rows:
        return Table(names=names, dtype=[int, str, float, str, str, str, str, str])
    return Table(rows=[[r[n] for n in names] for r in rows], names=names)


class FakeLightCurve:
    def __init__(self, filename: str | None) -> None:
        self.meta: dict[str, Any] = {} if filename is None else {"FILENAME": filename}


@dataclass
class FakeSearchResult:
    table: Table
    downloads: list[dict[str, Any]] = field(default_factory=list)
    include_filename: bool = True
    download_error: BaseException | None = None

    def __len__(self) -> int:
        return len(self.table)

    def download(
        self, quality_bitmask: str = "default", download_dir: str | None = None, **kwargs: Any
    ) -> Any:
        self.downloads.append(
            {"quality_bitmask": quality_bitmask, "download_dir": download_dir, **kwargs}
        )
        if self.download_error is not None:
            raise self.download_error
        if len(self.table) == 0:
            return None
        assert download_dir is not None
        row = self.table[0]
        dest = (
            Path(download_dir)
            / "mastDownload"
            / str(row["obs_collection"])
            / str(row["obs_id"])
            / str(row["productFilename"])
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(FAKE_FITS)
        return FakeLightCurve(str(dest) if self.include_filename else None)


@dataclass
class FakeSearch:
    tables: dict[str | None, list[dict[str, Any]]]
    errors: list[BaseException] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    results: list[FakeSearchResult] = field(default_factory=list)
    include_filename: bool = True

    def __call__(self, target: str, **kwargs: Any) -> FakeSearchResult:
        self.calls.append({"target": target, **kwargs})
        if self.errors:
            raise self.errors.pop(0)
        rows = self.tables.get(kwargs.get("author"), [])
        sector = kwargs.get("sector")
        if sector is not None:
            rows = [r for r in rows if r["sequence_number"] == sector]
        exptime = kwargs.get("exptime")
        if exptime is not None:
            rows = [r for r in rows if r["exptime"] == exptime]
        res = FakeSearchResult(_table(rows), include_filename=self.include_filename)
        self.results.append(res)
        return res


@pytest.fixture
def patch_search(monkeypatch: pytest.MonkeyPatch):
    import lightkurve

    def _install(fake: FakeSearch) -> FakeSearch:
        monkeypatch.setattr(lightkurve, "search_lightcurve", fake)
        return fake

    return _install


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []
    monkeypatch.setattr(mast, "_sleep", lambda s: recorded.append(s))
    return recorded


@pytest.fixture
def manifest(cfg: SoloConfig):
    m = Manifest(cfg.data.root)
    yield m
    m.close()


def _cfg_with(cfg: SoloConfig, **data: Any) -> SoloConfig:
    return load_config(overrides={"data": data})


def _http_error(status: int) -> requests.HTTPError:
    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(f"{status} Server Error", response=resp)


def test_mast_download_dir(cfg: SoloConfig) -> None:
    d = mast_download_dir(cfg)
    assert d == cfg.data.root / "cache" / "mast"
    assert d.is_dir()


def test_download_semaphore_is_keyed_by_size() -> None:
    a = download_semaphore(4)
    b = download_semaphore(4)
    c = download_semaphore(2)
    assert a is b
    assert a is not c
    assert a._initial_value == 4 and c._initial_value == 2  # type: ignore[attr-defined]
    assert download_semaphore(0)._initial_value == 1  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_http_error(429), True),
        (_http_error(503), True),
        (_http_error(502), True),
        (_http_error(404), False),
        (_http_error(401), False),
        (requests.ConnectionError("boom"), True),
        (requests.Timeout("slow"), True),
        (ConnectionResetError(104, "reset"), True),
        (TimeoutError(), True),
        (FileNotFoundError("gone"), False),
        (ValueError("bad value"), False),
        (RuntimeError("HTTP 503 Service Unavailable"), True),
        (RuntimeError("no such thing"), False),
    ],
)
def test_is_retriable(exc: BaseException, expected: bool) -> None:
    assert is_retriable(exc) is expected


def test_is_retriable_library_exceptions() -> None:
    from astroquery.exceptions import RemoteServiceError
    from lightkurve.utils import LightkurveError

    assert is_retriable(RemoteServiceError("MAST hiccup")) is True
    assert is_retriable(LightkurveError("Download of x failed. MAST returns ERROR")) is True


def test_list_lightcurve_products_maps_table(patch_search) -> None:
    fake = patch_search(
        FakeSearch(tables={None: _rows("SPOC", [4, 1]) + _rows("QLP", [1], exptime=1800.0)})
    )
    products = list_lightcurve_products(TIC)
    assert fake.calls == [
        {"target": f"TIC {TIC}", "mission": "TESS", "author": None, "exptime": None}
    ]
    assert [(p.sector, p.author, p.cadence_s) for p in products] == [
        (1, "QLP", 1800.0),
        (1, "SPOC", 120.0),
        (4, "SPOC", 120.0),
    ]
    assert all(p.available for p in products)
    assert products[1].product_uri == f"mast:TESS/product/{_product_filename('SPOC', 1)}"


def test_list_lightcurve_products_passes_authors_and_cadence(patch_search) -> None:
    fake = patch_search(FakeSearch(tables={("SPOC", "QLP"): _rows("SPOC", [1])}))
    products = list_lightcurve_products(TIC, authors=["SPOC", "QLP"], cadence_s=120)
    assert fake.calls[0]["author"] == ("SPOC", "QLP") and fake.calls[0]["exptime"] == 120
    assert len(products) == 1 and products[0].sector == 1


def test_list_lightcurve_products_skips_masked_rows(patch_search) -> None:
    tbl = _table(_rows("SPOC", [1, 2]))
    tbl["exptime"] = MaskedColumn(tbl["exptime"], mask=[False, True])
    import lightkurve

    calls: list[dict[str, Any]] = []

    def search(target: str, **kw: Any) -> FakeSearchResult:
        calls.append(kw)
        return FakeSearchResult(tbl)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lightkurve, "search_lightcurve", search)
        products = list_lightcurve_products(TIC)
    assert [p.sector for p in products] == [1]
    assert len(calls) == 1


def test_list_lightcurve_products_empty(patch_search) -> None:
    patch_search(FakeSearch(tables={}))
    assert list_lightcurve_products(TIC) == []


def test_manifest_hit_makes_no_network_call(
    cfg: SoloConfig, manifest: Manifest, patch_search, tmp_path: Path
) -> None:
    fake = patch_search(FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR])}))
    cached = (
        mast_download_dir(cfg) / "mastDownload" / "TESS" / "obs" / _product_filename("SPOC", SECTOR)
    )
    cached.parent.mkdir(parents=True)
    cached.write_bytes(FAKE_FITS)
    entry = manifest.register(
        cached,
        source="MAST",
        tic_id=TIC,
        sector=SECTOR,
        author="SPOC",
        cadence_s=cfg.data.cadence_s,
        product="lc",
    )

    path, got = fetch_lightcurve(TIC, SECTOR, cfg, manifest)

    assert fake.calls == []
    assert path == Path(entry.path) and path.is_file()
    assert got == entry


def test_manifest_hit_prefers_priority_author(
    cfg: SoloConfig, manifest: Manifest, patch_search
) -> None:
    fake = patch_search(FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR])}))
    d = mast_download_dir(cfg)
    for author in ("QLP", "SPOC"):
        p = d / _product_filename(author, SECTOR)
        p.write_bytes(FAKE_FITS + author.encode())
        manifest.register(
            p, source="MAST", tic_id=TIC, sector=SECTOR, author=author, cadence_s=120, product="lc"
        )
    path, entry = fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert entry.author == "SPOC" and path.name == _product_filename("SPOC", SECTOR)
    assert fake.calls == []
    path, entry = fetch_lightcurve(TIC, SECTOR, cfg, manifest, author="QLP")
    assert entry.author == "QLP"
    assert fake.calls == []


def test_download_registers_then_hits_manifest(
    cfg: SoloConfig, manifest: Manifest, patch_search
) -> None:
    fake = patch_search(FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR, 4])}))

    path, entry = fetch_lightcurve(TIC, SECTOR, cfg, manifest)

    assert len(fake.calls) == 1
    assert fake.calls[0] == {
        "target": f"TIC {TIC}",
        "mission": "TESS",
        "author": "SPOC",
        "sector": SECTOR,
        "exptime": cfg.data.cadence_s,
    }
    assert fake.results[0].downloads == [
        {"quality_bitmask": "none", "download_dir": str(mast_download_dir(cfg))}
    ]
    assert path.is_file() and path.suffix == ".fits"
    assert path.name == _product_filename("SPOC", SECTOR)
    assert mast_download_dir(cfg) in path.parents
    assert entry.path == str(path.resolve())
    assert entry.source == "MAST" and entry.product == "lc" and entry.author == "SPOC"
    assert (
        entry.tic_id == TIC
        and entry.sector == SECTOR
        and entry.cadence_s == float(cfg.data.cadence_s)
    )
    assert entry.sha256 == sha256_file(path) and entry.size == len(FAKE_FITS)
    assert entry.url == f"mast:TESS/product/{_product_filename('SPOC', SECTOR)}"
    assert entry.meta["product_filename"] == _product_filename("SPOC", SECTOR)
    assert entry.meta["n_rows_in_search"] == 1
    assert manifest.get(path) == entry

    path2, entry2 = fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert len(fake.calls) == 1
    assert path2 == path and entry2 == entry


def test_author_fallback_follows_priority(
    cfg: SoloConfig, manifest: Manifest, patch_search
) -> None:
    fake = patch_search(FakeSearch(tables={"QLP": _rows("QLP", [SECTOR])}))
    path, entry = fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert [c["author"] for c in fake.calls] == ["SPOC", "TESS-SPOC", "QLP"]
    assert entry.author == "QLP"
    assert path.name == _product_filename("QLP", SECTOR)
    assert all(c["sector"] == SECTOR and c["exptime"] == cfg.data.cadence_s for c in fake.calls)


def test_explicit_author_only(cfg: SoloConfig, manifest: Manifest, patch_search) -> None:
    fake = patch_search(FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR])}))
    with pytest.raises(MastDownloadError) as info:
        fetch_lightcurve(TIC, SECTOR, cfg, manifest, author="QLP")
    assert [c["author"] for c in fake.calls] == ["QLP"]
    assert "no 120-s light-curve product" in str(info.value) and "QLP" in str(info.value)


def test_no_product_for_any_author_raises(
    cfg: SoloConfig, manifest: Manifest, patch_search, sleeps: list[float]
) -> None:
    fake = patch_search(FakeSearch(tables={}))
    with pytest.raises(MastDownloadError) as info:
        fetch_lightcurve(TIC, 99, cfg, manifest)
    err = info.value
    assert err.tic_id == TIC and err.sector == 99
    assert f"TIC {TIC} sector 99" in str(err)
    assert [c["author"] for c in fake.calls] == list(cfg.data.author_priority)
    assert sleeps == []
    assert manifest.entries() == []


def test_retry_backoff_then_success(
    cfg: SoloConfig, manifest: Manifest, patch_search, sleeps: list[float]
) -> None:
    cfg = _cfg_with(cfg, retry_max=3, retry_base_s=0.5)
    fake = patch_search(
        FakeSearch(
            tables={"SPOC": _rows("SPOC", [SECTOR])},
            errors=[requests.ConnectionError("dns"), _http_error(503)],
        )
    )
    path, entry = fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert len(fake.calls) == 3
    assert sleeps == [0.5, 1.0]
    assert path.is_file() and entry.author == "SPOC"


def test_mast_download_error_after_retries(
    cfg: SoloConfig, manifest: Manifest, patch_search, sleeps: list[float]
) -> None:
    cfg = _cfg_with(cfg, retry_max=2, retry_base_s=2.0)
    fake = patch_search(
        FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR])}, errors=[_http_error(503)] * 5)
    )
    with pytest.raises(MastDownloadError) as info:
        fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    err = info.value
    assert len(fake.calls) == 3
    assert sleeps == [2.0, 4.0]
    assert err.attempts == 3
    assert isinstance(err.last_error, requests.HTTPError) and err.__cause__ is err.last_error
    assert (
        f"TIC {TIC} sector {SECTOR}" in str(err) and "503" in str(err) and "3 attempts" in str(err)
    )
    assert manifest.entries() == []
    assert len(fake.errors) == 2


def test_retry_max_zero_means_single_attempt(
    cfg: SoloConfig, manifest: Manifest, patch_search, sleeps: list[float]
) -> None:
    cfg = _cfg_with(cfg, retry_max=0)
    fake = patch_search(
        FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR])}, errors=[requests.Timeout("t")])
    )
    with pytest.raises(MastDownloadError) as info:
        fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert len(fake.calls) == 1 and sleeps == [] and info.value.attempts == 1


def test_non_retriable_error_fails_fast(
    cfg: SoloConfig, manifest: Manifest, patch_search, sleeps: list[float]
) -> None:
    fake = patch_search(
        FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR])}, errors=[_http_error(404)])
    )
    with pytest.raises(MastDownloadError) as info:
        fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert len(fake.calls) == 1 and sleeps == []
    assert info.value.attempts == 1 and "non-retriable" in str(info.value)


def test_download_failure_is_retried(
    cfg: SoloConfig, manifest: Manifest, patch_search, sleeps: list[float]
) -> None:
    cfg = _cfg_with(cfg, retry_max=1, retry_base_s=1.0)
    import lightkurve

    attempts: list[int] = []

    def search(target: str, **kw: Any) -> FakeSearchResult:
        attempts.append(1)
        res = FakeSearchResult(_table(_rows("SPOC", [SECTOR])))
        if len(attempts) == 1:
            res.download_error = ConnectionResetError(104, "reset by peer")
        return res

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lightkurve, "search_lightcurve", search)
        path, _entry = fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert len(attempts) == 2 and sleeps == [1.0]
    assert path.is_file()


def test_fits_located_when_meta_has_no_filename(
    cfg: SoloConfig, manifest: Manifest, patch_search
) -> None:
    patch_search(FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR])}, include_filename=False))
    path, _entry = fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert path.is_file() and path.name == _product_filename("SPOC", SECTOR)
    assert f"{TIC:016d}" in path.name and f"s{SECTOR:04d}" in path.name


def test_locate_fits_never_returns_a_different_authors_file(
    cfg: SoloConfig,
) -> None:
    d = mast_download_dir(cfg)
    spoc = d / _product_filename("SPOC", SECTOR)
    qlp = d / _product_filename("QLP", SECTOR)
    spoc.write_bytes(b"SPOC-CONTENT")
    qlp.write_bytes(b"QLP-CONTENT")

    os.utime(spoc, (spoc.stat().st_mtime - 100, spoc.stat().st_mtime - 100))
    picked = mast._locate_fits(d, TIC, SECTOR, "QLP")
    assert picked == qlp and picked.read_bytes() == b"QLP-CONTENT"

    os.utime(spoc, None)
    picked_qlp = mast._locate_fits(d, TIC, SECTOR, "QLP")
    picked_spoc = mast._locate_fits(d, TIC, SECTOR, "SPOC")
    assert picked_qlp == qlp and picked_qlp.read_bytes() == b"QLP-CONTENT"
    assert picked_spoc == spoc and picked_spoc.read_bytes() == b"SPOC-CONTENT"


def test_fetch_lightcurve_does_not_mislabel_stale_other_author_file(
    cfg: SoloConfig, manifest: Manifest, patch_search
) -> None:
    d = mast_download_dir(cfg)
    stale_spoc = d / "mastDownload" / "TESS" / "obs" / _product_filename("SPOC", SECTOR)
    stale_spoc.parent.mkdir(parents=True)
    stale_spoc.write_bytes(b"SPOC-CONTENT-OLD")
    manifest.register(
        stale_spoc,
        source="MAST",
        tic_id=TIC,
        sector=SECTOR,
        author="SPOC",
        cadence_s=float(cfg.data.cadence_s),
        product="lc",
    )

    patch_search(FakeSearch(tables={"QLP": _rows("QLP", [SECTOR])}, include_filename=False))
    path, entry = fetch_lightcurve(TIC, SECTOR, cfg, manifest, author="QLP")

    os.utime(stale_spoc, None)
    assert stale_spoc.stat().st_mtime >= path.stat().st_mtime

    assert path.name == _product_filename("QLP", SECTOR)
    assert path.read_bytes() != b"SPOC-CONTENT-OLD"
    assert entry.author == "QLP" and entry.sha256 == sha256_file(path)
    assert manifest.get(stale_spoc).author == "SPOC"

    located_qlp = mast._locate_fits(d, TIC, SECTOR, "QLP")
    located_spoc = mast._locate_fits(d, TIC, SECTOR, "SPOC")
    assert located_qlp == path
    assert located_spoc == stale_spoc


def test_fits_missing_after_download_raises(
    cfg: SoloConfig, manifest: Manifest, patch_search, sleeps: list[float]
) -> None:
    import lightkurve

    def search(target: str, **kw: Any) -> FakeSearchResult:
        res = FakeSearchResult(_table(_rows("SPOC", [SECTOR])), include_filename=False)
        original = res.download

        def download(**kwargs: Any) -> Any:
            lc = original(**kwargs)
            shutil.rmtree(Path(kwargs["download_dir"]) / "mastDownload")
            return lc

        res.download = download  # type: ignore[method-assign]
        return res

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lightkurve, "search_lightcurve", search)
        with pytest.raises(MastDownloadError) as info:
            fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert isinstance(info.value.last_error, FileNotFoundError)
    assert sleeps == []
    assert manifest.entries() == []


def test_semaphore_is_used_during_download(
    cfg: SoloConfig, manifest: Manifest, patch_search
) -> None:
    sem = download_semaphore(cfg.data.max_concurrent_downloads)
    seen: list[int] = []
    import lightkurve

    def search(target: str, **kw: Any) -> FakeSearchResult:
        seen.append(sem._value)  # type: ignore[attr-defined]
        return FakeSearchResult(_table(_rows("SPOC", [SECTOR])))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lightkurve, "search_lightcurve", search)
        fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert seen == [cfg.data.max_concurrent_downloads - 1]
    assert sem._value == cfg.data.max_concurrent_downloads  # type: ignore[attr-defined]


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


def test_download_goes_through_the_guard_and_records_the_bytes(
    cfg: SoloConfig, manifest: Manifest, patch_search
) -> None:
    patch_search(FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR])}))
    session = DownloadSession(cfg, "light curves", explicit=True)
    path, _ = fetch_lightcurve(TIC, SECTOR, cfg, manifest, guard=session)
    assert path.is_file()
    assert session.files_recorded == 1 and session.bytes_recorded == len(FAKE_FITS)
    kinds = [n.kind for n in read_notifications(cfg)]
    assert kinds.count("download_started") == 1


def test_manifest_hit_never_touches_the_guard(
    cfg: SoloConfig, manifest: Manifest, patch_search, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = patch_search(FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR])}))
    cached = mast_download_dir(cfg) / _product_filename("SPOC", SECTOR)
    cached.write_bytes(FAKE_FITS)
    manifest.register(
        cached,
        source="MAST",
        tic_id=TIC,
        sector=SECTOR,
        author="SPOC",
        cadence_s=cfg.data.cadence_s,
        product="lc",
    )

    def refuse(self: DownloadSession, *args: object, **kwargs: object) -> None:
        raise AssertionError("the guard must not be consulted on a manifest hit")

    monkeypatch.setattr(DownloadSession, "allow", refuse)
    monkeypatch.setattr(
        guard, "drive_status", lambda cfg: (_ for _ in ()).throw(AssertionError("no drive check"))
    )
    path, _ = fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert path.is_file() and fake.calls == []


def test_automatic_ceiling_refuses_before_any_search(
    cfg: SoloConfig, manifest: Manifest, patch_search
) -> None:
    fake = patch_search(FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR])}))
    cfg.data.max_auto_download_gb = 0.0
    with pytest.raises(DownloadBlocked) as caught:
        fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert caught.value.reason == "ceiling"
    assert fake.calls == []
    assert manifest.entries() == []
    assert "download_blocked" in [n.kind for n in read_notifications(cfg)]


def test_disk_floor_refuses_before_any_search(
    cfg: SoloConfig, manifest: Manifest, patch_search
) -> None:
    fake = patch_search(FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR])}))
    cfg.data.disk_floor_gb = 1.0e9
    with pytest.raises(DownloadBlocked) as caught:
        fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert caught.value.reason == "disk_floor"
    assert fake.calls == []


def test_missing_drive_refuses_before_any_search_or_write(
    cfg: SoloConfig, manifest: Manifest, patch_search, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = patch_search(FakeSearch(tables={"SPOC": _rows("SPOC", [SECTOR])}))
    monkeypatch.setattr(guard, "drive_status", drive_gone)
    with pytest.raises(DriveNotConnected):
        fetch_lightcurve(TIC, SECTOR, cfg, manifest)
    assert fake.calls == []
    assert not (cfg.data.root / "cache" / "mast").exists()
