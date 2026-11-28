from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.table import MaskedColumn, Table
from solo.data import catalogs
from solo.data.catalogs import CatalogError, tic_cache_path, tic_parameters
from solo.models import TargetRecord

TIC = 261136679

_COLUMNS: dict[str, Any] = {
    "ID": 261136679,
    "ra": 84.291188,
    "dec": -80.469119,
    "Tmag": 5.1054,
    "Teff": 5992.1,
    "e_Teff": 108.6,
    "logg": 4.3589,
    "e_logg": 0.0789,
    "rad": 1.14889,
    "e_rad": 0.0468,
    "mass": 1.094,
    "e_mass": np.nan,
    "rho": 0.7213,
    "e_rho": 0.09,
    "lum": 1.44,
    "contratio": 0.00034,
    "GAIA": "4623036865373793408",
    "plx": 54.705,
    "objType": "STAR",
    "gaiabp": 5.4,
}


def _fake_table(masked: tuple[str, ...] = ("lum", "contratio", "e_rho"), n_rows: int = 1) -> Table:
    tbl = Table()
    for name, value in _COLUMNS.items():
        col = [value] * n_rows
        if name in masked:
            tbl[name] = MaskedColumn(col, mask=[True] * n_rows)
        else:
            tbl[name] = col
    return tbl


class FakeCatalogs:
    def __init__(self, table: Table | None = None, error: BaseException | None = None) -> None:
        self.table = table
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def query_criteria(self, **kwargs: Any) -> Table:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        assert self.table is not None
        return self.table


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch):
    from astroquery.mast import Catalogs

    def _install(**kw: Any) -> FakeCatalogs:
        f = FakeCatalogs(**kw)
        monkeypatch.setattr(Catalogs, "query_criteria", f.query_criteria)
        return f

    return _install


def test_tic_parameters_maps_row_and_masks(fake, tmp_path: Path) -> None:
    f = fake(table=_fake_table())
    rec = tic_parameters(TIC, tmp_path)
    assert isinstance(rec, TargetRecord)
    assert f.calls == [{"catalog": "Tic", "ID": TIC}]
    assert rec.tic_id == TIC
    assert rec.ra_deg == pytest.approx(84.291188) and rec.dec_deg == pytest.approx(-80.469119)
    assert rec.tmag == pytest.approx(5.1054)
    assert rec.teff_k == pytest.approx(5992.1) and rec.teff_err_k == pytest.approx(108.6)
    assert rec.logg == pytest.approx(4.3589) and rec.logg_err == pytest.approx(0.0789)
    assert rec.radius_rsun == pytest.approx(1.14889) and rec.radius_err_rsun == pytest.approx(
        0.0468
    )
    assert rec.mass_msun == pytest.approx(1.094)
    assert rec.mass_err_msun is None
    assert rec.lum_lsun is None and rec.contratio is None and rec.rho_star_err_cgs is None
    assert rec.rho_star_cgs == pytest.approx(0.7213 * 1.40978, rel=1e-4)
    assert rec.gaia_source_id == 4623036865373793408
    assert rec.parallax_mas == pytest.approx(54.705)
    assert rec.stellar_source == "TIC 8.2"
    assert rec.products == [] and rec.needs_ffi_extraction is False
    assert rec.ruwe is None and rec.bp_rp is None


def test_cache_file_is_raw_row_json(fake, tmp_path: Path) -> None:
    fake(table=_fake_table())
    tic_parameters(TIC, tmp_path)
    path = tic_cache_path(tmp_path, TIC)
    assert path == tmp_path / "cache" / "catalogs" / "tic" / f"{TIC}.json"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text
    payload = json.loads(text)
    assert payload["tic_id"] == TIC and payload["catalog"] == "Tic"
    assert "fetched_at" in payload and payload["schema_version"] == 1
    row = payload["row"]
    assert set(row) == set(_COLUMNS)
    assert row["ID"] == TIC and isinstance(row["ID"], int)
    assert row["GAIA"] == "4623036865373793408"
    assert row["lum"] is None and row["contratio"] is None and row["e_rho"] is None
    assert row["e_mass"] is None
    assert row["objType"] == "STAR"
    assert isinstance(row["Teff"], float)


def test_cache_hit_avoids_second_query(fake, tmp_path: Path) -> None:
    f = fake(table=_fake_table())
    first = tic_parameters(TIC, tmp_path)
    assert len(f.calls) == 1
    second = tic_parameters(TIC, tmp_path)
    assert len(f.calls) == 1
    assert second == first
    third = tic_parameters(TIC, tmp_path, refresh=True)
    assert len(f.calls) == 2
    assert third == first


def test_cache_hit_needs_no_astroquery(
    fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake(table=_fake_table())
    tic_parameters(TIC, tmp_path)
    from astroquery.mast import Catalogs

    def boom(**kw: Any) -> Table:
        raise AssertionError("network call on a cache hit")

    monkeypatch.setattr(Catalogs, "query_criteria", boom)
    rec = tic_parameters(TIC, tmp_path)
    assert rec.tic_id == TIC


def test_corrupt_cache_is_requeried(fake, tmp_path: Path) -> None:
    f = fake(table=_fake_table())
    path = tic_cache_path(tmp_path, TIC)
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    rec = tic_parameters(TIC, tmp_path)
    assert len(f.calls) == 1 and rec.teff_k == pytest.approx(5992.1)
    assert json.loads(path.read_text(encoding="utf-8"))["row"]["ID"] == TIC
    path.write_text(json.dumps({"tic_id": TIC}), encoding="utf-8")
    tic_parameters(TIC, tmp_path)
    assert len(f.calls) == 2


def test_schema_version_mismatch_is_requeried(fake, tmp_path: Path) -> None:
    f = fake(table=_fake_table())
    path = tic_cache_path(tmp_path, TIC)
    path.parent.mkdir(parents=True)
    stale_row = dict(_COLUMNS)
    stale_row["Teff"] = 1111.0
    path.write_text(
        json.dumps(
            {
                "schema_version": catalogs.CACHE_SCHEMA_VERSION + 1,
                "catalog": "Tic",
                "tic_id": TIC,
                "fetched_at": "2020-01-01T00:00:00+00:00",
                "astroquery_version": "0.0",
                "row": stale_row,
            }
        ),
        encoding="utf-8",
    )
    rec = tic_parameters(TIC, tmp_path)
    assert len(f.calls) == 1 and rec.teff_k == pytest.approx(5992.1)
    assert (
        json.loads(path.read_text(encoding="utf-8"))["schema_version"]
        == catalogs.CACHE_SCHEMA_VERSION
    )


def test_missing_schema_version_is_requeried(fake, tmp_path: Path) -> None:
    f = fake(table=_fake_table())
    path = tic_cache_path(tmp_path, TIC)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"tic_id": TIC, "row": dict(_COLUMNS)}), encoding="utf-8")
    rec = tic_parameters(TIC, tmp_path)
    assert len(f.calls) == 1 and rec.teff_k == pytest.approx(5992.1)


def test_unknown_tic_raises_catalog_error(fake, tmp_path: Path) -> None:
    fake(
        table=Table(
            names=list(_COLUMNS),
            dtype=[type(v) if not isinstance(v, float) else float for v in _COLUMNS.values()],
        )
    )
    with pytest.raises(CatalogError, match="not found"):
        tic_parameters(1, tmp_path)
    assert not tic_cache_path(tmp_path, 1).exists()


def test_query_failure_raises_catalog_error_with_cause(fake, tmp_path: Path) -> None:
    cause = ConnectionError("MAST unreachable")
    fake(error=cause)
    with pytest.raises(CatalogError, match="MAST unreachable") as info:
        tic_parameters(TIC, tmp_path)
    assert info.value.__cause__ is cause
    assert not tic_cache_path(tmp_path, TIC).exists()


def test_multi_row_result_selects_requested_id(fake, tmp_path: Path) -> None:
    tbl = _fake_table(masked=(), n_rows=2)
    tbl["ID"] = [TIC + 1, TIC]
    tbl["Teff"] = [1.0, 5992.1]
    fake(table=tbl)
    rec = tic_parameters(TIC, tmp_path)
    assert rec.teff_k == pytest.approx(5992.1)


def test_wrong_id_result_raises(fake, tmp_path: Path) -> None:
    tbl = _fake_table(masked=())
    tbl["ID"] = [TIC + 1]
    fake(table=tbl)
    with pytest.raises(CatalogError):
        tic_parameters(TIC, tmp_path)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.float64(1.5), 1.5),
        (np.int32(7), 7),
        (np.str_("x"), "x"),
        (b"bytes", "bytes"),
        (np.ma.masked, None),
        (float("nan"), None),
        (float("inf"), None),
        (np.bool_(True), True),
        (None, None),
    ],
)
def test_to_python(value: Any, expected: Any) -> None:
    assert catalogs._to_python(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("12.5", 12.5),
        ("--", None),
        ("", None),
        (np.ma.masked, None),
        (3, 3.0),
        (True, None),
        ("abc", None),
    ],
)
def test_as_float(value: Any, expected: Any) -> None:
    out = catalogs._as_float(value)
    assert out == expected if expected is not None else out is None
    if out is not None:
        assert math.isfinite(out)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("4623036865373793408", 4623036865373793408),
        (5.0, 5),
        (5.5, None),
        ("--", None),
        (np.int64(3), 3),
        ("", None),
    ],
)
def test_as_int(value: Any, expected: Any) -> None:
    assert catalogs._as_int(value) == expected
