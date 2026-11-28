from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

TIC_ID = 261136679
SECTOR = 1
AUTHOR = "SPOC"
EXPTIME_S = 120
DOWNLOAD_DIR = "C:/SOLO_data/cache/mast"

FIXTURE_DIR = Path(__file__).resolve().parent
NPZ_PATH = FIXTURE_DIR / "pimen_s1.npz"
META_PATH = FIXTURE_DIR / "pimen_s1_meta.json"

PRIMARY_KEYS = ("TICID", "SECTOR", "CAMERA", "CCD", "TESSMAG", "TEFF", "RADIUS", "LOGG")
LC_EXT_KEYS = ("CROWDSAP", "FLFRCSAP", "EXPOSURE", "TIMEDEL")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _header_values(fits_path: Path) -> dict[str, float | int | str | None]:
    from astropy.io import fits

    out: dict[str, float | int | str | None] = {}
    with fits.open(fits_path) as hdul:
        primary = hdul[0].header
        lc_hdr = hdul[1].header
        for key in PRIMARY_KEYS:
            v = primary.get(key, lc_hdr.get(key))
            out[key] = None if v is None else (v.item() if isinstance(v, np.generic) else v)
        for key in LC_EXT_KEYS:
            v = lc_hdr.get(key, primary.get(key))
            out[key] = None if v is None else (v.item() if isinstance(v, np.generic) else v)
    return out


def main() -> int:
    warnings.filterwarnings("ignore", message=".*tpfmodel submodule.*")
    import lightkurve as lk

    print(f"Searching MAST: TIC {TIC_ID}, sector {SECTOR}, author {AUTHOR}, exptime {EXPTIME_S} s")
    search = lk.search_lightcurve(
        f"TIC {TIC_ID}", mission="TESS", author=AUTHOR, sector=SECTOR, exptime=EXPTIME_S
    )
    if len(search) == 0:
        print("ERROR: MAST returned no products", file=sys.stderr)
        return 1
    print(
        f"MAST listed {len(search)} product(s); downloading the first with quality_bitmask='none'"
    )
    lc = search.download(download_dir=DOWNLOAD_DIR, quality_bitmask="none")
    fits_path = Path(str(lc.meta["FILENAME"])).resolve()
    print(f"FITS file: {fits_path}")

    time = np.asarray(lc.time.value, dtype=np.float64)
    flux = np.asarray(lc.flux.value, dtype=np.float32)
    flux_err = np.asarray(lc.flux_err.value, dtype=np.float32)
    quality = np.asarray(lc.quality.value, dtype=np.int32)
    n = time.size
    if not (flux.size == flux_err.size == quality.size == n):
        print("ERROR: array length mismatch", file=sys.stderr)
        return 1
    if np.any(~np.isfinite(time)) or np.any(np.diff(time) <= 0):
        print("ERROR: time must be finite and strictly increasing", file=sys.stderr)
        return 1

    np.savez_compressed(NPZ_PATH, time=time, flux=flux, flux_err=flux_err, quality=quality)

    meta = _header_values(fits_path)
    meta.update(
        {
            "source_file": fits_path.name,
            "source_sha256": _sha256(fits_path),
            "data_uri": str(search.table["dataURI"][0]),
            "author": AUTHOR,
            "exptime_s": EXPTIME_S,
            "quality_bitmask": "none",
            "flux_column": "pdcsap_flux",
            "n_cadences": int(n),
            "n_flagged": int(np.count_nonzero(quality)),
            "n_nan_flux": int(np.count_nonzero(~np.isfinite(flux))),
            "time_min_btjd": float(time.min()),
            "time_max_btjd": float(time.max()),
            "lightkurve_version": str(lk.__version__),
            "downloaded_at": datetime.now(UTC).isoformat(),
            "provenance": "NASA TESS SPOC light curve, public domain, retrieved from MAST",
        }
    )
    META_PATH.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    size_kb = NPZ_PATH.stat().st_size / 1024
    print(f"Wrote {NPZ_PATH.name}: {n} cadences, {size_kb:.1f} KB")
    print(f"  quality != 0: {meta['n_flagged']} cadences; NaN flux: {meta['n_nan_flux']} cadences")
    print(f"  BTJD {meta['time_min_btjd']:.3f} .. {meta['time_max_btjd']:.3f}")
    print(f"Wrote {META_PATH.name}")
    if size_kb >= 400:
        print("WARNING: fixture exceeds the 400 KB target", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
