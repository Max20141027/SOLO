from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.network

DOWNLOAD_DIR = "C:/SOLO_data/cache/mast"
PERIOD_D = 6.2679
EPOCH_BTJD = 1325.503
BIN_D = 0.01
IN_TRANSIT_HALFWIDTH_D = 0.03
OUT_OF_TRANSIT_MIN_D = 0.2
DEPTH_MIN_PPM = 150.0
DEPTH_MAX_PPM = 450.0

KNOWN_SECTORS = {
    1,
    4,
    8,
    11,
    12,
    13,
    27,
    28,
    31,
    34,
    38,
    39,
    61,
    62,
    64,
    65,
    66,
    67,
    68,
    88,
    89,
    93,
    94,
    95,
}


@pytest.fixture(scope="module")
def search():
    lk = pytest.importorskip("lightkurve")
    return lk.search_lightcurve("Pi Mensae", mission="TESS", author="SPOC", exptime=120)


def test_search_returns_24_spoc_sectors(search) -> None:
    sectors = [int(s) for s in search.table["sequence_number"]]
    assert set(sectors) >= KNOWN_SECTORS
    assert len(search) == 24, f"MAST now lists {len(search)} SPOC 2-min sectors: {sorted(sectors)}"


def test_first_product_is_sector_1_and_folded_depth(search) -> None:
    lc = search[0].download(download_dir=DOWNLOAD_DIR)
    assert lc is not None
    assert int(lc.meta["SECTOR"]) == 1
    assert int(lc.meta["TICID"]) == 261136679

    folded = (
        lc.remove_nans()
        .normalize()
        .flatten(window_length=901)
        .fold(period=PERIOD_D, epoch_time=EPOCH_BTJD)
    )
    binned = folded.bin(time_bin_size=BIN_D)
    phase = np.asarray(binned.time.value, dtype=float)
    flux = np.asarray(binned.flux.value, dtype=float)
    ok = np.isfinite(flux)
    phase, flux = phase[ok], flux[ok]

    in_tr = np.abs(phase) < IN_TRANSIT_HALFWIDTH_D
    out_tr = np.abs(phase) > OUT_OF_TRANSIT_MIN_D
    assert in_tr.sum() >= 3 and out_tr.sum() >= 50
    depth_ppm = (np.mean(flux[out_tr]) - np.mean(flux[in_tr])) * 1e6
    print(
        f"Pi Men c folded depth (|phase|<{IN_TRANSIT_HALFWIDTH_D} d vs >{OUT_OF_TRANSIT_MIN_D} d): {depth_ppm:.1f} ppm"
    )
    assert DEPTH_MIN_PPM < depth_ppm < DEPTH_MAX_PPM, f"measured {depth_ppm:.1f} ppm"
