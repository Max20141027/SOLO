from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from solo.data import get_logger
from solo.models import TargetRecord

log = get_logger(__name__)

__all__ = ["TIC_COLUMN_MAP", "CatalogError", "tic_cache_path", "tic_parameters"]

CACHE_SCHEMA_VERSION = 1
CATALOG_NAME = "Tic"
STELLAR_SOURCE = "TIC 8.2"

TIC_COLUMN_MAP: dict[str, str] = {
    "ra": "ra_deg",
    "dec": "dec_deg",
    "Tmag": "tmag",
    "Teff": "teff_k",
    "e_Teff": "teff_err_k",
    "logg": "logg",
    "e_logg": "logg_err",
    "rad": "radius_rsun",
    "e_rad": "radius_err_rsun",
    "mass": "mass_msun",
    "e_mass": "mass_err_msun",
    "rho": "rho_star_cgs",
    "e_rho": "rho_star_err_cgs",
    "lum": "lum_lsun",
    "contratio": "contratio",
    "GAIA": "gaia_source_id",
    "plx": "parallax_mas",
}

_SOLAR_UNIT_DENSITY_FIELDS = frozenset({"rho_star_cgs", "rho_star_err_cgs"})


def _solar_density_cgs() -> float:
    from astropy import constants as const

    return float((3.0 * const.M_sun / (4.0 * math.pi * const.R_sun**3)).cgs.value)


class CatalogError(RuntimeError):
    pass


def tic_cache_path(data_root: Path, tic_id: int) -> Path:
    return Path(data_root) / "cache" / "catalogs" / "tic" / f"{int(tic_id)}.json"


def _to_python(v: Any) -> Any:
    if v is None or v is np.ma.masked:
        return None
    if isinstance(v, np.ma.MaskedArray):
        if v.mask is np.ma.nomask or not np.any(v.mask):
            v = v.data
        else:
            return None
    if isinstance(v, bytes | np.bytes_):
        v = v.decode("utf-8", errors="replace")
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, np.ndarray):
        return [_to_python(x) for x in v.tolist()]
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, int | float | str | bool):
        return v
    return str(v)


def _as_float(v: Any) -> float | None:
    v = _to_python(v)
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int | float):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, str):
        s = v.strip()
        if s in {"", "--", "nan", "NaN", "None"}:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _as_int(v: Any) -> int | None:
    v = _to_python(v)
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if math.isfinite(v) and float(v).is_integer() else None
    if isinstance(v, str):
        s = v.strip()
        if s in {"", "--", "nan", "None"}:
            return None
        try:
            return int(s)
        except ValueError:
            try:
                f = float(s)
            except ValueError:
                return None
            return int(f) if math.isfinite(f) and f.is_integer() else None
    return None


def _row_to_dict(table: Any, idx: int) -> dict[str, Any]:
    return {str(col): _to_python(table[col][idx]) for col in table.colnames}


def _query_tic(tic_id: int) -> dict[str, Any]:
    from astroquery.mast import Catalogs

    try:
        table = Catalogs.query_criteria(catalog=CATALOG_NAME, ID=int(tic_id))
    except Exception as exc:
        raise CatalogError(f"TIC query for {tic_id} failed: {type(exc).__name__}: {exc}") from exc
    if table is None or len(table) == 0:
        raise CatalogError(f"TIC ID {tic_id} not found in the {CATALOG_NAME} catalog")
    idx = 0
    if "ID" in table.colnames and len(table) > 1:
        ids = [_as_int(table["ID"][i]) for i in range(len(table))]
        if int(tic_id) in ids:
            idx = ids.index(int(tic_id))
        else:
            raise CatalogError(f"TIC query for {tic_id} returned rows for other IDs: {ids}")
    row = _row_to_dict(table, idx)
    if "ID" in row and _as_int(row["ID"]) != int(tic_id):
        raise CatalogError(f"TIC query for {tic_id} returned ID {row['ID']!r}")
    return row


def _write_cache(path: Path, tic_id: int, row: dict[str, Any]) -> None:
    try:
        import astroquery

        aq_version: str | None = str(astroquery.__version__)
    except Exception:
        aq_version = None
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "catalog": CATALOG_NAME,
        "tic_id": int(tic_id),
        "fetched_at": datetime.now(UTC).isoformat(),
        "astroquery_version": aq_version,
        "row": row,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_cache(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("tic_cache.unreadable", path=str(path), error=str(exc))
        return None
    if not isinstance(payload, dict):
        log.warning("tic_cache.malformed", path=str(path))
        return None
    version = payload.get("schema_version")
    if version != CACHE_SCHEMA_VERSION:
        log.warning(
            "tic_cache.schema_mismatch",
            path=str(path),
            found=version,
            expected=CACHE_SCHEMA_VERSION,
        )
        return None
    row = payload.get("row")
    if not isinstance(row, dict):
        log.warning("tic_cache.malformed", path=str(path))
        return None
    return row


def _map_row(tic_id: int, row: dict[str, Any]) -> TargetRecord:
    fields: dict[str, Any] = {"tic_id": int(tic_id), "stellar_source": STELLAR_SOURCE}
    rho_sun = _solar_density_cgs()
    for col, field in TIC_COLUMN_MAP.items():
        raw = row.get(col)
        if field == "gaia_source_id":
            fields[field] = _as_int(raw)
            continue
        val = _as_float(raw)
        if val is not None and field in _SOLAR_UNIT_DENSITY_FIELDS:
            val *= rho_sun
        fields[field] = val
    return TargetRecord.model_validate(fields)


def tic_parameters(tic_id: int, data_root: Path, *, refresh: bool = False) -> TargetRecord:
    path = tic_cache_path(data_root, tic_id)
    row = None if refresh else _read_cache(path)
    if row is None:
        log.info("tic_parameters.query", tic_id=tic_id, refresh=refresh)
        row = _query_tic(tic_id)
        _write_cache(path, tic_id, row)
    else:
        log.debug("tic_parameters.cache_hit", tic_id=tic_id, path=str(path))
    return _map_row(tic_id, row)
