from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from astropy import constants as const
from astropy.io import fits

from solo.logging import get_logger
from solo.models import TargetRecord

log = get_logger(__name__)

__all__ = ["HEADER_KEYS", "read_header_params", "target_from_header"]

LIGHTCURVE_EXTENSION = "LIGHTCURVE"
DEFAULT_TIC_VERSION = "8.2"
G_CGS = float(const.G.cgs.value)
R_SUN_CM = float(const.R_sun.cgs.value)
M_SUN_G = float(const.M_sun.cgs.value)

PRIMARY_FLOATS: dict[str, str] = {
    "ra_deg": "RA_OBJ",
    "dec_deg": "DEC_OBJ",
    "tmag": "TESSMAG",
    "teff_k": "TEFF",
    "logg": "LOGG",
    "mh": "MH",
    "radius_rsun": "RADIUS",
    "pmra": "PMRA",
    "pmdec": "PMDEC",
}
PRIMARY_INTS: dict[str, str] = {
    "tic_id": "TICID",
    "sector": "SECTOR",
    "camera": "CAMERA",
    "ccd": "CCD",
}
EXTENSION_FLOATS: dict[str, str] = {"crowdsap": "CROWDSAP", "flfrcsap": "FLFRCSAP"}

HEADER_KEYS: tuple[str, ...] = (
    "tic_id",
    "sector",
    "camera",
    "ccd",
    "ra_deg",
    "dec_deg",
    "tmag",
    "teff_k",
    "logg",
    "mh",
    "radius_rsun",
    "crowdsap",
    "flfrcsap",
    "pmra",
    "pmdec",
)


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _integer(value: Any) -> int | None:
    number = _number(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def _extension_header(hdul: fits.HDUList) -> fits.Header | None:
    try:
        return hdul[LIGHTCURVE_EXTENSION].header
    except KeyError:
        pass
    try:
        return hdul[1].header
    except IndexError:
        return None


def _read(path: Path) -> tuple[dict[str, float | int | str | None], str | None]:
    params: dict[str, float | int | str | None] = dict.fromkeys(HEADER_KEYS)
    with fits.open(path, memmap=True) as hdul:
        primary = hdul[0].header
        extension = _extension_header(hdul)
        for key, card in PRIMARY_INTS.items():
            params[key] = _integer(primary.get(card))
        for key, card in PRIMARY_FLOATS.items():
            params[key] = _number(primary.get(card))
        if extension is not None:
            for key, card in EXTENSION_FLOATS.items():
                params[key] = _number(extension.get(card))
        raw_version = primary.get("TICVER")
    version = str(raw_version).strip() if isinstance(raw_version, str) else None
    return params, version or None


def read_header_params(path: Path | str) -> dict[str, float | int | str | None]:
    return _read(Path(path))[0]


def target_from_header(path: Path | str) -> TargetRecord:
    params, version = _read(Path(path))
    tic_id = params["tic_id"]
    if not isinstance(tic_id, int):
        raise ValueError(f"{path}: header carries no TICID")
    radius = params["radius_rsun"]
    logg = params["logg"]
    mass_msun: float | None = None
    rho_cgs: float | None = None
    if isinstance(radius, float) and isinstance(logg, float) and radius > 0.0:
        radius_cm = radius * R_SUN_CM
        mass_g = 10.0**logg * radius_cm**2 / G_CGS
        mass_msun = mass_g / M_SUN_G
        rho_cgs = 3.0 * mass_g / (4.0 * math.pi * radius_cm**3)
    crowdsap = params["crowdsap"]
    contratio: float | None = None
    if isinstance(crowdsap, float) and crowdsap > 0.0:
        contratio = max(0.0, 1.0 / crowdsap - 1.0)
    return TargetRecord(
        tic_id=tic_id,
        ra_deg=_as_float(params["ra_deg"]),
        dec_deg=_as_float(params["dec_deg"]),
        tmag=_as_float(params["tmag"]),
        teff_k=_as_float(params["teff_k"]),
        logg=_as_float(logg),
        radius_rsun=_as_float(radius),
        mass_msun=mass_msun,
        rho_star_cgs=rho_cgs,
        contratio=contratio,
        stellar_source=f"SPOC header (TIC {version or DEFAULT_TIC_VERSION})",
    )


def _as_float(value: float | int | str | None) -> float | None:
    return float(value) if isinstance(value, int | float) else None
