from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits
from astropy.io.fits.card import UNDEFINED
from solo.data import header
from solo.data.header import HEADER_KEYS, read_header_params, target_from_header
from solo.models import TargetRecord

G_CGS = 6.6743e-8
R_SUN_CM = 6.957e10
M_SUN_G = 1.98841e33

PRIMARY: dict[str, Any] = {
    "TICID": 261136679,
    "SECTOR": 1,
    "CAMERA": 4,
    "CCD": 2,
    "RA_OBJ": 84.2911881,
    "DEC_OBJ": -80.4691192,
    "TESSMAG": 5.1054,
    "TEFF": 5992.1,
    "LOGG": 4.3589,
    "MH": 0.0812,
    "RADIUS": 1.14889,
    "PMRA": 311.19,
    "PMDEC": 1048.9,
    "TICVER": "8.2     ",
}


def make_fits(
    path: Path,
    *,
    primary: dict[str, Any] | None = None,
    extension: dict[str, Any] | None = None,
    extname: str | None = "LIGHTCURVE",
    n_rows: int = 500,
    drop_extension: bool = False,
) -> Path:
    cards = {**PRIMARY, **(primary or {})}
    hdu0 = fits.PrimaryHDU()
    for key, value in cards.items():
        if value is not None:
            hdu0.header[key] = value
    hdus: list[Any] = [hdu0]
    if not drop_extension:
        columns = [
            fits.Column(name="TIME", format="D", array=np.linspace(1325.0, 1352.0, n_rows)),
            fits.Column(name="PDCSAP_FLUX", format="E", array=np.ones(n_rows, dtype="f4")),
        ]
        table = fits.BinTableHDU.from_columns(columns, name=extname or "")
        for key, value in {"CROWDSAP": 0.98, "FLFRCSAP": 0.95, **(extension or {})}.items():
            if value is not None:
                table.header[key] = value
        hdus.append(table)
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path


def test_read_header_params_returns_the_documented_keys_and_types(tmp_path: Path) -> None:
    params = read_header_params(make_fits(tmp_path / "a.fits"))
    assert tuple(params) == HEADER_KEYS
    assert params["tic_id"] == 261136679 and isinstance(params["tic_id"], int)
    assert (params["sector"], params["camera"], params["ccd"]) == (1, 4, 2)
    assert all(isinstance(params[k], int) for k in ("sector", "camera", "ccd"))
    assert params["ra_deg"] == pytest.approx(84.2911881)
    assert params["dec_deg"] == pytest.approx(-80.4691192)
    assert params["tmag"] == pytest.approx(5.1054)
    assert params["teff_k"] == pytest.approx(5992.1)
    assert params["logg"] == pytest.approx(4.3589)
    assert params["mh"] == pytest.approx(0.0812)
    assert params["radius_rsun"] == pytest.approx(1.14889)
    assert params["crowdsap"] == pytest.approx(0.98)
    assert params["flfrcsap"] == pytest.approx(0.95)
    assert params["pmra"] == pytest.approx(311.19)
    assert params["pmdec"] == pytest.approx(1048.9)
    assert all(isinstance(params[k], float) for k in HEADER_KEYS[4:])


def test_accepts_str_paths(tmp_path: Path) -> None:
    path = make_fits(tmp_path / "a.fits")
    assert read_header_params(str(path)) == read_header_params(path)
    assert target_from_header(str(path)).tic_id == 261136679


def test_null_and_missing_values_become_none(tmp_path: Path) -> None:
    path = make_fits(
        tmp_path / "a.fits",
        primary={"LOGG": UNDEFINED, "TEFF": UNDEFINED, "MH": None, "PMRA": None},
        extension={"CROWDSAP": None},
    )
    params = read_header_params(path)
    assert params["logg"] is None
    assert params["teff_k"] is None
    assert params["mh"] is None
    assert params["pmra"] is None
    assert params["crowdsap"] is None
    assert params["flfrcsap"] == pytest.approx(0.95)
    assert params["radius_rsun"] == pytest.approx(1.14889)


def test_file_without_a_light_curve_extension_gives_none_for_crowding(tmp_path: Path) -> None:
    params = read_header_params(make_fits(tmp_path / "a.fits", drop_extension=True))
    assert params["crowdsap"] is None and params["flfrcsap"] is None
    assert params["tic_id"] == 261136679


def test_extension_is_found_by_position_when_it_has_another_name(tmp_path: Path) -> None:
    params = read_header_params(make_fits(tmp_path / "a.fits", extname="FLUXES"))
    assert params["crowdsap"] == pytest.approx(0.98)


def test_number_helper_rejects_non_finite_and_non_numeric_values() -> None:
    assert header._number(float("nan")) is None
    assert header._number(float("inf")) is None
    assert header._number("abc") is None
    assert header._number(True) is None
    assert header._number(UNDEFINED) is None
    assert header._number("3.5") == 3.5
    assert header._integer(2.5) is None
    assert header._integer(7.0) == 7


def test_target_from_header_derives_contamination_mass_and_density(tmp_path: Path) -> None:
    record = target_from_header(make_fits(tmp_path / "a.fits"))
    assert isinstance(record, TargetRecord)
    assert record.tic_id == 261136679
    assert record.stellar_source == "SPOC header (TIC 8.2)"
    assert record.ra_deg == pytest.approx(84.2911881)
    assert record.tmag == pytest.approx(5.1054)
    assert record.teff_k == pytest.approx(5992.1)
    assert record.logg == pytest.approx(4.3589)
    assert record.radius_rsun == pytest.approx(1.14889)
    assert record.contratio == pytest.approx(1.0 / 0.98 - 1.0)
    radius_cm = 1.14889 * R_SUN_CM
    mass_g = 10**4.3589 * radius_cm**2 / G_CGS
    assert record.mass_msun == pytest.approx(mass_g / M_SUN_G, rel=1e-3)
    assert record.rho_star_cgs == pytest.approx(
        3.0 * mass_g / (4.0 * math.pi * radius_cm**3), rel=1e-3
    )
    assert record.mass_msun == pytest.approx(1.0, abs=0.5)
    assert record.teff_err_k is None and record.mass_err_msun is None
    assert record.rho_star_err_cgs is None and record.radius_err_rsun is None


def test_solar_values_give_solar_density(tmp_path: Path) -> None:
    path = make_fits(tmp_path / "a.fits", primary={"LOGG": 4.438, "RADIUS": 1.0})
    record = target_from_header(path)
    assert record.mass_msun == pytest.approx(1.0, rel=0.03)
    assert record.rho_star_cgs == pytest.approx(1.41, rel=0.04)


def test_mass_and_density_need_both_logg_and_radius(tmp_path: Path) -> None:
    no_logg = target_from_header(make_fits(tmp_path / "a.fits", primary={"LOGG": UNDEFINED}))
    assert no_logg.mass_msun is None and no_logg.rho_star_cgs is None
    assert no_logg.radius_rsun == pytest.approx(1.14889)
    no_radius = target_from_header(make_fits(tmp_path / "b.fits", primary={"RADIUS": UNDEFINED}))
    assert no_radius.mass_msun is None and no_radius.rho_star_cgs is None
    zero_radius = target_from_header(make_fits(tmp_path / "c.fits", primary={"RADIUS": 0.0}))
    assert zero_radius.mass_msun is None and zero_radius.rho_star_cgs is None


def test_contamination_ratio_edge_cases(tmp_path: Path) -> None:
    pure = target_from_header(make_fits(tmp_path / "a.fits", extension={"CROWDSAP": 1.0}))
    assert pure.contratio == 0.0
    crowded = target_from_header(make_fits(tmp_path / "b.fits", extension={"CROWDSAP": 0.5}))
    assert crowded.contratio == pytest.approx(1.0)
    over = target_from_header(make_fits(tmp_path / "c.fits", extension={"CROWDSAP": 1.01}))
    assert over.contratio == 0.0
    zero = target_from_header(make_fits(tmp_path / "d.fits", extension={"CROWDSAP": 0.0}))
    assert zero.contratio is None
    absent = target_from_header(make_fits(tmp_path / "e.fits", extension={"CROWDSAP": None}))
    assert absent.contratio is None


def test_stellar_source_follows_the_header_tic_version(tmp_path: Path) -> None:
    old = target_from_header(make_fits(tmp_path / "a.fits", primary={"TICVER": "8.1"}))
    assert old.stellar_source == "SPOC header (TIC 8.1)"
    unknown = target_from_header(make_fits(tmp_path / "b.fits", primary={"TICVER": None}))
    assert unknown.stellar_source == "SPOC header (TIC 8.2)"


def test_missing_tic_id_is_an_error_for_a_target_but_not_for_the_parameters(
    tmp_path: Path,
) -> None:
    path = make_fits(tmp_path / "a.fits", primary={"TICID": None})
    assert read_header_params(path)["tic_id"] is None
    with pytest.raises(ValueError, match="TICID"):
        target_from_header(path)


def test_non_fits_file_is_reported(tmp_path: Path) -> None:
    bad = tmp_path / "bad.fits"
    bad.write_bytes(b"not a fits file")
    with pytest.raises(OSError):
        read_header_params(bad)


def test_only_headers_are_read_and_the_file_is_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_fits(tmp_path / "a.fits", n_rows=2000)
    opened: list[fits.HDUList] = []
    real_open = fits.open

    def spy(*args: Any, **kwargs: Any) -> fits.HDUList:
        assert kwargs.get("memmap") is True
        hdul = real_open(*args, **kwargs)
        opened.append(hdul)
        return hdul

    monkeypatch.setattr(header.fits, "open", spy)
    params = read_header_params(path)
    assert params["crowdsap"] == pytest.approx(0.98)
    assert len(opened) == 1
    assert "data" not in opened[0][1].__dict__
    path.unlink()
    assert not path.exists()


def test_many_files_can_be_read_back_to_back(tmp_path: Path) -> None:
    paths = [
        make_fits(tmp_path / f"f{i}.fits", primary={"TICID": 1000 + i}, n_rows=50)
        for i in range(25)
    ]
    ids = [read_header_params(p)["tic_id"] for p in paths]
    assert ids == [1000 + i for i in range(25)]
    assert [target_from_header(p).tic_id for p in paths] == ids
