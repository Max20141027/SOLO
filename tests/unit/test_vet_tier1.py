from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests
from scipy.stats import ncx2
from solo.config import SoloConfig
from solo.data.clients import ClientError, GaiaClient, SkybotEpochError
from solo.data.tables import (
    CTOI_SCHEMA,
    EB_SCHEMA,
    NEA_SCHEMA,
    TCE_SCHEMA,
    TOI_SCHEMA,
    KnownSources,
    normalize_tess_eb,
    read_csv_text,
)
from solo.models import DetrendRecord, EventRecord, LightCurveRecord, TargetRecord, VettingResult
from solo.stages.s4_vetting import tier1
from solo.stages.s4_vetting.context import VetContext
from solo.stages.s4_vetting.tier1 import (
    PSF_NO_NEIGHBOUR_DEPTH,
    Tier1Services,
    asteroid,
    known_object,
    neighbours,
    run_tier1,
)

RA0 = 80.0
DEC0 = -30.0
T0 = 1340.0
BJD_OFFSET = 2457000.0
TIC = 1
SPAN = (1325.0, 1352.0)
SCHEMAS = {
    "toi": TOI_SCHEMA,
    "ctoi": CTOI_SCHEMA,
    "nea": NEA_SCHEMA,
    "eb": EB_SCHEMA,
    "tce": TCE_SCHEMA,
}
DTYPES = {"int64": "int64", "float64": "float64", "str": "object"}
DEFAULTS: dict[str, Any] = {"int64": 0, "float64": np.nan, "str": ""}


def table(kind: str, *rows: dict[str, Any]) -> pd.DataFrame:
    schema = SCHEMAS[kind]
    data = {
        name: pd.Series([row.get(name, DEFAULTS[dtype]) for row in rows], dtype=DTYPES[dtype])
        for name, dtype in schema.items()
    }
    return pd.DataFrame(data)


def make_ctx(
    cfg: SoloConfig,
    *,
    t0: float = T0,
    duration_h: float = 3.0,
    depth_ppm: float = 2000.0,
    ra: float | None = RA0,
    dec: float | None = DEC0,
    tmag: float | None = 10.0,
    gaia_source_id: int | None = None,
    span: tuple[float, float] = SPAN,
    empty_lc: bool = False,
) -> VetContext:
    time = np.arange(span[0], span[1], 10.0 / 1440.0)
    if empty_lc:
        time = time[:0]
    n = time.size
    lc = LightCurveRecord(
        tic_id=TIC,
        sector=2,
        author="SPOC",
        cadence_s=600.0,
        flux_column="pdcsap_flux",
        dilution_state="crowding_corrected",
        time=time,
        flux=np.ones(n),
        flux_err=np.full(n, 1e-4),
        quality=np.zeros(n, dtype=np.int32),
        usable=np.ones(n, dtype=bool),
    )
    det = DetrendRecord(
        tic_id=TIC,
        sector=2,
        method="biweight",
        trend=np.ones(n),
        flux_flat=np.ones(n),
        usable=np.ones(n, dtype=bool),
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=100.0,
    )
    event = EventRecord(
        event_id=f"{TIC}-S002-01",
        tic_id=TIC,
        sector=2,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=depth_ppm,
        depth_err_ppm=100.0,
        snr_white=10.0,
        snr_emp=9.0,
        dlogl=50.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )
    target = TargetRecord(
        tic_id=TIC, ra_deg=ra, dec_deg=dec, tmag=tmag, gaia_source_id=gaia_source_id
    )
    return VetContext(
        event=event, lc=lc, det=det, target=target, cfg=cfg, star_events=[event], detrends=[det]
    )


class FakeSimbad:
    def __init__(
        self, rows: list[tuple[str, str, float]] | None = None, error: Exception | None = None
    ):
        self.rows = rows or []
        self.error = error
        self.calls: list[tuple[float, float, float]] = []

    def cone(self, ra_deg: float, dec_deg: float, radius_arcsec: float = 10.0) -> pd.DataFrame:
        self.calls.append((ra_deg, dec_deg, radius_arcsec))
        if self.error is not None:
            raise self.error
        return pd.DataFrame(
            {
                "main_id": pd.Series([r[0] for r in self.rows], dtype=object),
                "otype": pd.Series([r[1] for r in self.rows], dtype=object),
                "ra": RA0,
                "dec": DEC0,
                "sep_arcsec": pd.Series([r[2] for r in self.rows], dtype="float64"),
            }
        )


def assert_clean(result: VettingResult) -> None:
    json.dumps(result.metrics, allow_nan=False)
    json.dumps(result.thresholds, allow_nan=False)
    assert result.tier == 1
    assert result.test_version == "1"


def known_for(**tables: pd.DataFrame) -> KnownSources:
    return KnownSources(sector=2, **tables)


def test_known_toi_ephemeris_match(cfg: SoloConfig) -> None:
    toi = table(
        "toi", {"tic_id": TIC, "toi": 199.01, "epoch_btjd": T0 - 15.0 + 0.05, "period_d": 5.0}
    )
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "known"
    assert result.test == "known_object"
    assert result.event_id == f"{TIC}-S002-01"
    assert result.metrics["catalogue"] == "toi"
    assert result.metrics["catalogue_id"] == "TOI-199.01"
    assert result.metrics["matched_epoch_btjd"] == pytest.approx(T0 + 0.05)
    assert result.metrics["dt_d"] == pytest.approx(-0.05)
    assert result.metrics["catalogue_period_d"] == 5.0
    assert "TOI-199.01" in result.note
    assert_clean(result)


@pytest.mark.parametrize("disposition", ["FP", "FA", "fp"])
def test_known_false_positive_toi_match_fails(cfg: SoloConfig, disposition: str) -> None:
    toi = table(
        "toi",
        {
            "tic_id": TIC,
            "toi": 222.01,
            "tfopwg_disposition": disposition,
            "epoch_btjd": T0 - 15.0 + 0.05,
            "period_d": 5.0,
        },
    )
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "fail"
    assert "known false positive" in result.note
    assert "TOI-222.01" in result.note
    assert result.metrics["catalogue_disposition"] == disposition
    assert_clean(result)


@pytest.mark.parametrize("disposition", ["FP", "FA"])
def test_known_false_positive_ctoi_match_fails(cfg: SoloConfig, disposition: str) -> None:
    ctoi = table(
        "ctoi",
        {
            "tic_id": TIC,
            "ctoi": 88.01,
            "disposition": disposition,
            "epoch_btjd": T0 + 0.02,
            "period_d": 4.0,
        },
    )
    result = known_object(make_ctx(cfg), known_for(ctoi=ctoi))
    assert result.status == "fail"
    assert "known false positive" in result.note and "CTOI-88.01" in result.note
    assert result.metrics["catalogue_disposition"] == disposition
    assert_clean(result)


def test_a_ctoi_match_with_another_disposition_stays_known(cfg: SoloConfig) -> None:
    ctoi = table(
        "ctoi",
        {
            "tic_id": TIC,
            "ctoi": 88.01,
            "disposition": "PC",
            "epoch_btjd": T0 + 0.02,
            "period_d": 4.0,
        },
    )
    assert known_object(make_ctx(cfg), known_for(ctoi=ctoi)).status == "known"


def test_known_false_positive_toi_without_time_match_is_only_a_host(cfg: SoloConfig) -> None:
    toi = table(
        "toi",
        {
            "tic_id": TIC,
            "toi": 222.01,
            "tfopwg_disposition": "FP",
            "epoch_btjd": T0 + 3.0,
            "period_d": 50.0,
        },
    )
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "pass"
    assert "host of TOI-222.01" in result.note


def test_known_confirmed_planet_match_is_not_a_false_positive(cfg: SoloConfig) -> None:
    toi = table(
        "toi",
        {
            "tic_id": TIC,
            "toi": 199.01,
            "tfopwg_disposition": "CP",
            "epoch_btjd": T0 - 15.0 + 0.05,
            "period_d": 5.0,
        },
    )
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "known"


def test_known_confirmed_row_outranks_a_closer_unconfirmed_row(cfg: SoloConfig) -> None:
    toi = table(
        "toi",
        {
            "tic_id": TIC,
            "toi": 199.02,
            "tfopwg_disposition": "PC",
            "epoch_btjd": T0 - 15.0 + 0.01,
            "period_d": 5.0,
        },
        {
            "tic_id": TIC,
            "toi": 199.01,
            "tfopwg_disposition": "CP",
            "epoch_btjd": T0 - 15.0 + 0.06,
            "period_d": 5.0,
        },
    )
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "known"
    assert result.metrics["catalogue_id"] == "TOI-199.01"


def test_known_single_epoch_without_period(cfg: SoloConfig) -> None:
    for period in (np.nan, 0.0, -3.0):
        toi = table("toi", {"tic_id": TIC, "toi": 7.01, "epoch_btjd": T0 + 0.1, "period_d": period})
        result = known_object(make_ctx(cfg), known_for(toi=toi))
        assert result.status == "known"
        assert result.metrics["dt_d"] == pytest.approx(-0.1)


def test_known_period_extrapolates_backwards(cfg: SoloConfig) -> None:
    toi = table("toi", {"tic_id": TIC, "toi": 3.01, "epoch_btjd": T0 + 20.0, "period_d": 2.5})
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "known"
    assert abs(float(result.metrics["dt_d"] or 0.0)) < 1e-9


@pytest.mark.parametrize(
    ("duration_h", "offset", "status"),
    [
        (3.0, 0.18, "known"),
        (3.0, 0.20, "uncertain"),
        (1.0, 0.09, "known"),
        (1.0, 0.11, "uncertain"),
        (12.0, 0.74, "known"),
        (12.0, 0.77, "uncertain"),
    ],
)
def test_known_match_tolerance_edges(
    cfg: SoloConfig, duration_h: float, offset: float, status: str
) -> None:
    toi = table("toi", {"tic_id": TIC, "toi": 5.01, "epoch_btjd": T0 - offset, "period_d": np.nan})
    result = known_object(make_ctx(cfg, duration_h=duration_h), known_for(toi=toi))
    assert result.status == status
    expected = max(
        cfg.recovery.min_match_tolerance_d, cfg.recovery.match_tolerance_durations * duration_h / 24
    )
    assert result.thresholds["match_tolerance_d"] == pytest.approx(expected)
    if status == "uncertain":
        assert result.metrics["closest_dt_d"] == pytest.approx(offset)


def test_known_epoch_outside_light_curve_span_is_not_matched(cfg: SoloConfig) -> None:
    toi = table("toi", {"tic_id": TIC, "toi": 5.01, "epoch_btjd": 1400.0, "period_d": np.nan})
    ctx = make_ctx(cfg, t0=1400.0)
    assert known_object(ctx, known_for(toi=toi)).status == "uncertain"
    ctx_empty = make_ctx(cfg, t0=1400.0, empty_lc=True)
    assert known_object(ctx_empty, known_for(toi=toi)).status == "known"


def test_known_ctoi_nea_and_tce_matches(cfg: SoloConfig) -> None:
    ctoi = table("ctoi", {"tic_id": TIC, "ctoi": 88.01, "epoch_btjd": T0 + 0.02, "period_d": 4.0})
    result = known_object(make_ctx(cfg), known_for(ctoi=ctoi))
    assert result.status == "known"
    assert result.metrics["catalogue"] == "ctoi"
    assert result.metrics["catalogue_id"] == "CTOI-88.01"

    nea = table(
        "nea",
        {"tic_id": TIC, "pl_name": "Foo b", "hostname": "Foo", "epoch_btjd": T0, "period_d": 9.0},
    )
    result = known_object(make_ctx(cfg), known_for(nea=nea))
    assert result.status == "known"
    assert result.metrics["catalogue"] == "nea"
    assert result.metrics["catalogue_id"] == "Foo b"

    tce = table(
        "tce",
        {
            "tic_id": TIC,
            "planet_number": 1,
            "epoch_btjd": T0 - 0.03,
            "period_d": 6.0,
            "sector": 2,
        },
    )
    result = known_object(make_ctx(cfg), known_for(tce=tce))
    assert result.status == "known"
    assert result.metrics["catalogue"] == "tce"
    assert result.metrics["catalogue_id"] == "S0002-TCE1"
    assert result.metrics["dt_d"] == pytest.approx(0.03)


def test_known_reports_all_matching_catalogues_in_order(cfg: SoloConfig) -> None:
    tce = table(
        "tce", {"tic_id": TIC, "planet_number": 1, "epoch_btjd": T0, "period_d": 6.0, "sector": 2}
    )
    toi = table("toi", {"tic_id": TIC, "toi": 1.01, "epoch_btjd": T0 + 0.01, "period_d": 6.0})
    result = known_object(make_ctx(cfg), known_for(toi=toi, tce=tce))
    assert result.status == "known"
    assert result.metrics["catalogue"] == "toi"
    assert result.metrics["matched_catalogues"] == "toi,tce"
    assert result.metrics["n_matched"] == 2


def test_known_best_row_is_the_closest_in_time(cfg: SoloConfig) -> None:
    toi = table(
        "toi",
        {"tic_id": TIC, "toi": 1.01, "epoch_btjd": T0 + 0.15, "period_d": np.nan},
        {"tic_id": TIC, "toi": 1.02, "epoch_btjd": T0 - 0.02, "period_d": np.nan},
    )
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.metrics["catalogue_id"] == "TOI-1.02"


def test_known_other_stars_are_ignored(cfg: SoloConfig) -> None:
    toi = table("toi", {"tic_id": 99, "toi": 1.01, "epoch_btjd": T0, "period_d": 5.0})
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "pass"
    assert result.metrics["n_toi"] == 0
    assert "host_ids" not in result.metrics


def test_known_eb_catalogue_fails_and_outranks_a_match(cfg: SoloConfig) -> None:
    eb = table("eb", {"tic_id": TIC, "period_d": 2.3, "epoch_btjd": T0, "morphology": 0.8})
    toi = table("toi", {"tic_id": TIC, "toi": 1.01, "epoch_btjd": T0, "period_d": 5.0})
    simbad = FakeSimbad([("Foo", "Star", 0.2)])
    result = known_object(make_ctx(cfg), known_for(eb=eb, toi=toi), simbad)
    assert result.status == "fail"
    assert result.note == "catalogued eclipsing binary"
    assert result.metrics["eb_source"] == "tess_eb"
    assert result.metrics["eb_period_d"] == pytest.approx(2.3)
    assert simbad.calls == []
    assert_clean(result)


@pytest.mark.parametrize("otype", ["EB*", "EB?", "EB*Algol", "Al*", "bL*", "WU*"])
def test_known_simbad_eclipsing_otypes_fail(cfg: SoloConfig, otype: str) -> None:
    simbad = FakeSimbad([("V* XX Aqr", otype, 0.6)])
    result = known_object(make_ctx(cfg), known_for(), simbad)
    assert result.status == "fail"
    assert result.metrics["eb_source"] == "simbad"
    assert result.metrics["simbad_otype"] == otype
    assert result.metrics["simbad_main_id"] == "V* XX Aqr"
    assert simbad.calls == [(RA0, DEC0, tier1.SIMBAD_RADIUS_ARCSEC)]


@pytest.mark.parametrize("otype", ["Star", "bC*", "PM*", "**", "Pu*", "V*", "EP*", ""])
def test_known_simbad_other_otypes_do_not_fail(cfg: SoloConfig, otype: str) -> None:
    simbad = FakeSimbad([("HD 1", otype, 0.4)])
    result = known_object(make_ctx(cfg), known_for(), simbad)
    assert result.status == "pass"
    assert result.metrics["simbad_checked"] is True
    assert result.metrics["simbad_n_objects"] == 1


def test_known_simbad_eb_outranks_known_match(cfg: SoloConfig) -> None:
    toi = table("toi", {"tic_id": TIC, "toi": 1.01, "epoch_btjd": T0, "period_d": 5.0})
    simbad = FakeSimbad([("Foo", "Star", 0.2), ("Foo B", "EB*", 1.1)])
    result = known_object(make_ctx(cfg), known_for(toi=toi), simbad)
    assert result.status == "fail"
    assert result.metrics["simbad_main_id"] == "Foo B"


def test_known_simbad_empty_cone_passes(cfg: SoloConfig) -> None:
    result = known_object(make_ctx(cfg), known_for(), FakeSimbad([]))
    assert result.status == "pass"
    assert result.metrics["simbad_n_objects"] == 0
    assert "simbad_main_id" not in result.metrics


def test_known_simbad_failure_paths(cfg: SoloConfig) -> None:
    down = FakeSimbad(error=ClientError("simbad: HTTP 503"))
    result = known_object(make_ctx(cfg), known_for(), down)
    assert result.status == "not_run"
    assert "SIMBAD" in result.note
    assert result.metrics["simbad_checked"] is False

    toi_host = table(
        "toi", {"tic_id": TIC, "toi": 1.01, "epoch_btjd": T0 + 9.0, "period_d": np.nan}
    )
    result = known_object(make_ctx(cfg), known_for(toi=toi_host), down)
    assert result.status == "not_run"

    toi_match = table("toi", {"tic_id": TIC, "toi": 1.01, "epoch_btjd": T0, "period_d": np.nan})
    result = known_object(make_ctx(cfg), known_for(toi=toi_match), down)
    assert result.status == "known"
    assert "simbad_error" in result.metrics

    timeout = FakeSimbad(error=requests.Timeout("slow"))
    assert known_object(make_ctx(cfg), known_for(), timeout).status == "not_run"

    eb = table("eb", {"tic_id": TIC, "epoch_btjd": T0})
    assert known_object(make_ctx(cfg), known_for(eb=eb), down).status == "fail"


def test_known_simbad_needs_a_position(cfg: SoloConfig) -> None:
    simbad = FakeSimbad([])
    result = known_object(make_ctx(cfg, ra=None, dec=None), known_for(), simbad)
    assert result.status == "not_run"
    assert simbad.calls == []
    toi = table("toi", {"tic_id": TIC, "toi": 1.01, "epoch_btjd": T0, "period_d": np.nan})
    result = known_object(make_ctx(cfg, ra=None, dec=None), known_for(toi=toi), simbad)
    assert result.status == "known"


def test_known_host_without_time_match_is_uncertain(cfg: SoloConfig) -> None:
    toi = table("toi", {"tic_id": TIC, "toi": 199.01, "epoch_btjd": T0 - 1.0, "period_d": 5.0})
    nea = table(
        "nea", {"tic_id": TIC, "pl_name": "Foo b", "epoch_btjd": T0 + 2.0, "period_d": 50.0}
    )
    result = known_object(make_ctx(cfg), known_for(toi=toi, nea=nea))
    assert result.status == "uncertain"
    assert result.metrics["host_ids"] == "TOI-199.01,Foo b"
    assert result.metrics["host_planet_ids"] == "TOI-199.01,Foo b"
    assert result.metrics["n_host_planets"] == 2
    assert result.metrics["closest_dt_d"] == pytest.approx(1.0)
    assert result.metrics["n_toi"] == 1
    assert result.metrics["n_nea"] == 1
    assert result.note == (
        "the star hosts TOI-199.01,Foo b; this event matches none of its known transits"
    )
    assert_clean(result)


def test_known_candidate_without_ephemeris_is_still_a_host(cfg: SoloConfig) -> None:
    toi = table("toi", {"tic_id": TIC, "toi": 9.01})
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "uncertain"
    assert "closest_dt_d" not in result.metrics


def test_known_nothing_found_passes(cfg: SoloConfig) -> None:
    result = known_object(make_ctx(cfg), KnownSources())
    assert result.status == "pass"
    assert result.metrics["n_eb"] == 0
    assert result.metrics["simbad_checked"] is False
    assert_clean(result)


def test_known_tce_without_time_match_is_not_a_host(cfg: SoloConfig) -> None:
    tce = table(
        "tce", {"tic_id": TIC, "planet_number": 1, "epoch_btjd": T0 + 5.0, "period_d": 40.0}
    )
    result = known_object(make_ctx(cfg), known_for(tce=tce))
    assert result.status == "pass"
    assert result.metrics["n_tce"] == 1
    assert "host_ids" not in result.metrics


def gaia_frame(rows: list[tuple[int, float, float]], in_eb: set[int] | None = None) -> pd.DataFrame:
    flagged = in_eb or set()
    frame = pd.DataFrame(
        {
            "source_id": np.array([r[0] for r in rows], dtype="int64"),
            "ra": RA0,
            "dec": DEC0,
            "pmra": 0.0,
            "pmdec": 0.0,
            "parallax": 1.0,
            "phot_g_mean_mag": [r[2] for r in rows],
            "phot_bp_mean_mag": 0.0,
            "phot_rp_mean_mag": 0.0,
            "ruwe": 1.1,
            "in_vari_eb": [r[0] in flagged for r in rows],
            "sep_arcsec": [r[1] for r in rows],
            "tmag": [r[2] for r in rows],
        }
    )
    return frame.sort_values("sep_arcsec", kind="stable").reset_index(drop=True)


class FakeGaia:
    def __init__(self, frame: pd.DataFrame | None = None, error: Exception | None = None) -> None:
        self.frame = frame
        self.error = error
        self.calls: list[tuple[float, float, float]] = []

    def cone(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> pd.DataFrame:
        self.calls.append((ra_deg, dec_deg, radius_arcsec))
        if self.error is not None:
            raise self.error
        assert self.frame is not None
        return self.frame


TARGET_ROW = (111, 0.4, 10.0)


def test_neighbours_pass_with_faint_neighbour(cfg: SoloConfig) -> None:
    gaia = FakeGaia(gaia_frame([TARGET_ROW, (222, 40.0, 17.0)]))
    result = neighbours(make_ctx(cfg), gaia)
    assert result.status == "pass"
    assert result.tier == 1
    assert result.test == "neighbours"
    assert result.metrics["n_neighbours"] == 1
    assert result.metrics["n_candidates"] == 0
    ratio = 10 ** (-0.4 * 7.0)
    assert result.metrics["target_flux_share"] == pytest.approx(1.0 / (1.0 + ratio))
    assert result.metrics["max_neighbour_flux_share"] == pytest.approx(ratio / (1.0 + ratio))
    assert result.metrics["depth_frac"] == pytest.approx(0.002)
    assert result.thresholds["radius_arcsec"] == pytest.approx(63.0)
    assert gaia.calls == [(RA0, DEC0, pytest.approx(63.0 + tier1.PM_MARGIN_ARCSEC))]
    assert_clean(result)


def test_neighbours_uncertain_when_a_neighbour_could_host_the_event(cfg: SoloConfig) -> None:
    gaia = FakeGaia(
        gaia_frame([TARGET_ROW, (222, 40.0, 11.0), (333, 25.0, 13.0), (444, 50.0, 17.5)])
    )
    result = neighbours(make_ctx(cfg), gaia)
    assert result.status == "uncertain"
    assert result.metrics["n_neighbours"] == 3
    assert result.metrics["n_candidates"] == 2
    assert result.metrics["candidate_brightest_delta_tmag"] == pytest.approx(1.0)
    assert result.metrics["candidate_nearest_sep_arcsec"] == pytest.approx(25.0)
    assert result.metrics["candidate_source_ids"] == "333,222"
    assert result.metrics["brightest_neighbour_delta_tmag"] == pytest.approx(1.0)
    assert "2 neighbour(s)" in result.note
    assert_clean(result)


def test_neighbours_fail_when_the_target_cannot_host_the_depth(cfg: SoloConfig) -> None:
    gaia = FakeGaia(gaia_frame([(111, 0.4, 14.0), (222, 30.0, 10.0)]))
    ctx = make_ctx(cfg, tmag=14.0, depth_ppm=50000.0)
    result = neighbours(ctx, gaia)
    assert result.status == "fail"
    ratio = 10 ** (0.4 * 4.0)
    assert result.metrics["target_flux_share"] == pytest.approx(1.0 / (1.0 + ratio))
    assert "cannot host" in result.note
    assert_clean(result)


def test_neighbours_depth_boundary_is_the_target_flux_share(cfg: SoloConfig) -> None:
    ratio = 10 ** (0.4 * 1.0)
    share = 1.0 / (1.0 + 1.0 / ratio)
    gaia = FakeGaia(gaia_frame([TARGET_ROW, (222, 30.0, 11.0)]))
    below = neighbours(make_ctx(cfg, depth_ppm=share * 1e6 * 0.999), gaia)
    above = neighbours(make_ctx(cfg, depth_ppm=share * 1e6 * 1.001), gaia)
    assert below.status == "pass"
    assert above.status == "fail"


def test_neighbours_ignore_sources_fainter_than_the_limit(cfg: SoloConfig) -> None:
    gaia = FakeGaia(gaia_frame([TARGET_ROW, (222, 30.0, 18.2), (333, 30.0, 17.9)]))
    result = neighbours(make_ctx(cfg), gaia)
    assert result.metrics["n_neighbours"] == 1
    assert result.status == "pass"


def test_neighbours_ignore_sources_outside_the_cone(cfg: SoloConfig) -> None:
    gaia = FakeGaia(gaia_frame([TARGET_ROW, (222, 64.0, 11.0)]))
    result = neighbours(make_ctx(cfg), gaia)
    assert result.status == "pass"
    assert result.metrics["n_neighbours"] == 0
    assert result.metrics["target_flux_share"] == 1.0


def test_neighbours_drop_target_by_source_id_not_by_separation(cfg: SoloConfig) -> None:
    frame = gaia_frame([(222, 5.0, 10.5), (111, 12.0, 10.0)])
    by_position = neighbours(make_ctx(cfg), FakeGaia(frame))
    assert by_position.metrics["target_source_id"] == 222
    assert by_position.metrics["n_neighbours"] == 1
    by_id = neighbours(make_ctx(cfg, gaia_source_id=111), FakeGaia(frame))
    assert by_id.metrics["target_source_id"] == 111
    assert by_id.status == "uncertain"
    assert by_id.metrics["candidate_nearest_sep_arcsec"] == pytest.approx(5.0)


def test_neighbours_target_must_be_close_when_no_source_id(cfg: SoloConfig) -> None:
    result = neighbours(make_ctx(cfg), FakeGaia(gaia_frame([(222, 30.0, 11.0)])))
    assert result.status == "not_run"
    assert "not identified" in result.note
    far_id = neighbours(
        make_ctx(cfg, gaia_source_id=999), FakeGaia(gaia_frame([(222, 30.0, 11.0)]))
    )
    assert far_id.status == "not_run"


def test_neighbours_use_gaia_tmag_when_the_target_tmag_is_missing(cfg: SoloConfig) -> None:
    gaia = FakeGaia(gaia_frame([(111, 0.4, 12.0), (222, 30.0, 12.5)]))
    result = neighbours(make_ctx(cfg, tmag=None), gaia)
    assert result.metrics["target_tmag"] == pytest.approx(12.0)
    assert result.metrics["brightest_neighbour_delta_tmag"] == pytest.approx(0.5)
    nan_frame = gaia_frame([(111, 0.4, float("nan")), (222, 30.0, 12.5)])
    unknown = neighbours(make_ctx(cfg, tmag=None), FakeGaia(nan_frame))
    assert unknown.status == "not_run"
    assert "Tmag" in unknown.note


def test_neighbours_report_gaia_eb_flag_without_deciding(cfg: SoloConfig) -> None:
    gaia = FakeGaia(gaia_frame([TARGET_ROW, (222, 40.0, 17.0)], in_eb={111}))
    result = neighbours(make_ctx(cfg), gaia)
    assert result.status == "pass"
    assert result.metrics["target_in_vari_eb"] is True
    assert result.metrics["target_ruwe"] == pytest.approx(1.1)


def test_neighbours_drop_sources_without_magnitude(cfg: SoloConfig) -> None:
    gaia = FakeGaia(gaia_frame([TARGET_ROW, (222, 30.0, float("nan")), (333, 20.0, 17.0)]))
    result = neighbours(make_ctx(cfg), gaia)
    assert result.metrics["n_neighbours"] == 1
    assert result.metrics["n_no_tmag"] == 1
    assert_clean(result)


def test_neighbours_error_and_data_paths_return_results(cfg: SoloConfig) -> None:
    for error in (ClientError("gaia: HTTP 500"), requests.ConnectionError("down"), TimeoutError()):
        result = neighbours(make_ctx(cfg), FakeGaia(error=error))
        assert result.status == "not_run"
        assert "Gaia query failed" in result.note
    empty = gaia_frame([])
    assert neighbours(make_ctx(cfg), FakeGaia(empty)).status == "not_run"
    no_position = FakeGaia(gaia_frame([TARGET_ROW]))
    assert neighbours(make_ctx(cfg, ra=None), no_position).status == "not_run"
    assert no_position.calls == []
    assert neighbours(make_ctx(cfg, depth_ppm=0.0), no_position).status == "not_run"
    assert neighbours(make_ctx(cfg, depth_ppm=float("nan")), no_position).status == "not_run"
    assert no_position.calls == []


@dataclass
class Body:
    number: int
    name: str
    x0: float
    y0: float
    vx: float
    vy: float
    vmag: float
    window: tuple[float, float] = (-100.0, 100.0)
    report_velocity: bool = True


class FakeSkybot:
    def __init__(
        self,
        bodies: list[Body],
        *,
        center_jd: float = T0 + BJD_OFFSET,
        error: Exception | None = None,
        fail_on_call: int | None = None,
    ) -> None:
        self.bodies = bodies
        self.center_jd = center_jd
        self.error = error
        self.fail_on_call = fail_on_call
        self.calls: list[dict[str, Any]] = []

    def conesearch(
        self,
        ra_deg: float,
        dec_deg: float,
        epoch_jd: float,
        radius_arcsec: float = 60.0,
        observer: str = "C57",
    ) -> pd.DataFrame:
        self.calls.append(
            {
                "ra": ra_deg,
                "dec": dec_deg,
                "epoch_jd": epoch_jd,
                "radius": radius_arcsec,
                "observer": observer,
            }
        )
        if self.error is not None and (
            self.fail_on_call is None or len(self.calls) > self.fail_on_call
        ):
            raise self.error
        hours = (epoch_jd - self.center_jd) * 24.0
        rows = []
        for body in self.bodies:
            if not body.window[0] <= hours <= body.window[1]:
                continue
            x = body.x0 + body.vx * hours
            y = body.y0 + body.vy * hours
            dist = math.hypot(x, y)
            if dist > radius_arcsec:
                continue
            rows.append(
                {
                    "number": body.number,
                    "name": body.name,
                    "ra": RA0 + x / (3600.0 * math.cos(math.radians(DEC0))),
                    "dec": DEC0 + y / 3600.0,
                    "v_mag": body.vmag,
                    "class_name": "MB>Middle",
                    "dist_arcsec": dist,
                    "d_ra_arcsec_h": body.vx if body.report_velocity else np.nan,
                    "d_dec_arcsec_h": body.vy if body.report_velocity else np.nan,
                }
            )
        columns = [
            "number",
            "name",
            "ra",
            "dec",
            "v_mag",
            "class_name",
            "dist_arcsec",
            "d_ra_arcsec_h",
            "d_dec_arcsec_h",
        ]
        frame = pd.DataFrame(rows, columns=columns)
        frame["number"] = pd.to_numeric(frame["number"]).astype("Int64")
        return frame


def with_asteroid(cfg: SoloConfig, **updates: Any) -> SoloConfig:
    asteroid_cfg = cfg.vetting.asteroid.model_copy(update=updates)
    return cfg.model_copy(
        update={"vetting": cfg.vetting.model_copy(update={"asteroid": asteroid_cfg})}
    )


@pytest.fixture(autouse=True)
def _hourly_asteroid_epochs(cfg: SoloConfig) -> None:
    # Most asteroid tests below cover the hourly-epoch mode; the single-request mode
    # (the default) has its own tests at the end of this block.
    cfg.vetting.asteroid.single_query = False


def test_asteroid_single_query_asks_once_with_a_widened_cone(cfg: SoloConfig) -> None:
    sky = FakeSkybot([])
    single = with_asteroid(cfg, single_query=True)
    result = asteroid(make_ctx(single, duration_h=12.0), sky)
    assert len(sky.calls) == 1
    assert sky.calls[0]["epoch_jd"] == pytest.approx(T0 + BJD_OFFSET)
    reach_h = 0.5 * 12.0 + 1.0
    assert sky.calls[0]["radius"] == pytest.approx(200.0 + 120.0 * reach_h)
    assert result.status == "pass"


def test_asteroid_single_query_follows_a_body_across_the_dip(cfg: SoloConfig) -> None:
    # 300 arcsec away at mid-dip, moving 60 arcsec/h toward the star: it crosses 5 h
    # later, still inside a 12 h dip. The hourly mode would see it only from its own
    # nearer samples; the single request must find it from the motion alone.
    sky = FakeSkybot([Body(77, "Fast", -300.0, 0.0, 60.0, 0.0, 17.0)])
    result = asteroid(make_ctx(with_asteroid(cfg, single_query=True), duration_h=12.0), sky)
    assert result.status == "fail"
    assert result.metrics["nearest_approach_arcsec"] == pytest.approx(0.0, abs=1e-6)
    assert result.metrics["n_epochs_queried"] == 1


def test_asteroid_single_query_ignores_a_crossing_outside_the_dip(cfg: SoloConfig) -> None:
    sky = FakeSkybot([Body(78, "Late", -600.0, 0.0, 60.0, 0.0, 17.0)])  # crosses at +10 h
    result = asteroid(make_ctx(with_asteroid(cfg, single_query=True), duration_h=12.0), sky)
    assert result.status != "fail"


def test_asteroid_crossing_fails(cfg: SoloConfig) -> None:
    sky = FakeSkybot([Body(1234, "Foo", -20.0, 0.0, 20.0, 0.0, 17.0)])
    result = asteroid(make_ctx(cfg), sky)
    assert result.status == "fail"
    assert result.test == "asteroid"
    assert result.metrics["nearest_body"] == "1234 Foo"
    assert result.metrics["nearest_approach_arcsec"] == pytest.approx(0.0, abs=1e-6)
    assert result.metrics["n_bodies"] == 1
    assert result.metrics["n_epochs_queried"] == 5
    assert result.thresholds["cross_arcsec"] == pytest.approx(21.0)
    assert "1234 Foo" in result.note
    assert_clean(result)


def test_asteroid_far_body_passes(cfg: SoloConfig) -> None:
    sky = FakeSkybot([Body(55, "Bar", -20.0, 40.0, 10.0, 0.0, 18.8)])
    result = asteroid(make_ctx(cfg), sky)
    assert result.status == "pass"
    assert result.metrics["n_bodies"] == 1
    assert result.metrics["nearest_approach_arcsec"] == pytest.approx(math.hypot(5.0, 40.0))
    assert result.metrics["nearest_body"] == "55 Bar"
    assert_clean(result)


def test_asteroid_empty_cone_passes(cfg: SoloConfig) -> None:
    result = asteroid(make_ctx(cfg), FakeSkybot([]))
    assert result.status == "pass"
    assert result.metrics["n_bodies"] == 0
    assert "nearest_approach_arcsec" not in result.metrics
    assert_clean(result)


def test_asteroid_epochs_and_query_arguments(cfg: SoloConfig) -> None:
    sky = FakeSkybot([])
    asteroid(make_ctx(cfg, t0=1340.0, duration_h=3.0), sky)
    expected = T0 + BJD_OFFSET + np.linspace(-2.5, 2.5, 5) / 24.0
    assert [c["epoch_jd"] for c in sky.calls] == pytest.approx(list(expected))
    assert {c["observer"] for c in sky.calls} == {"C57"}
    assert {c["radius"] for c in sky.calls} == {200.0}
    assert {(c["ra"], c["dec"]) for c in sky.calls} == {(RA0, DEC0)}


@pytest.mark.parametrize(
    ("duration_h", "n_epochs", "expected"),
    [
        (1.0, 5, 5),
        (3.0, 5, 5),
        (3.5, 5, 6),
        (8.0, 5, 10),
        (12.0, 5, 12),
        (40.0, 5, 12),
        (3.0, 8, 8),
    ],
)
def test_asteroid_samples_at_least_one_epoch_per_hour_up_to_the_cap(
    cfg: SoloConfig, duration_h: float, n_epochs: int, expected: int
) -> None:
    sky = FakeSkybot([])
    asteroid(make_ctx(with_asteroid(cfg, n_epochs=n_epochs), duration_h=duration_h), sky)
    assert len(sky.calls) == expected
    half = 0.5 * duration_h + 1.0
    hours = [(c["epoch_jd"] - T0 - BJD_OFFSET) * 24.0 for c in sky.calls]
    assert hours[0] == pytest.approx(-half)
    assert hours[-1] == pytest.approx(half)
    assert np.diff(hours) == pytest.approx(2.0 * half / (expected - 1))


def test_asteroid_default_cone_radius_reaches_the_stamp_corner(cfg: SoloConfig) -> None:
    result = asteroid(make_ctx(cfg), FakeSkybot([]))
    assert cfg.vetting.asteroid.radius_arcsec == 200.0
    assert result.thresholds["radius_arcsec"] == 200.0


def test_asteroid_track_between_samples_is_interpolated(cfg: SoloConfig) -> None:
    body = Body(7, "Fast", -20.0, 10.0, 60.0, 0.0, 17.0, report_velocity=False)
    result = asteroid(make_ctx(cfg), FakeSkybot([body]))
    assert result.status == "fail"
    assert result.metrics["nearest_approach_arcsec"] == pytest.approx(10.0, abs=1e-6)
    sampled = math.hypot(-20.0, 10.0)
    assert sampled > 21.0


def test_asteroid_single_detection_is_extended_with_proper_motion(cfg: SoloConfig) -> None:
    moving = Body(8, "Lone", -40.0, 0.0, 60.0, 0.0, 17.0, window=(-0.1, 0.1))
    result = asteroid(make_ctx(cfg), FakeSkybot([moving]))
    assert result.status == "fail"
    assert result.metrics["nearest_approach_arcsec"] == pytest.approx(2.5, abs=1e-6)
    static = Body(8, "Lone", -40.0, 0.0, 60.0, 0.0, 19.0, window=(-0.1, 0.1), report_velocity=False)
    result = asteroid(make_ctx(cfg), FakeSkybot([static]))
    assert result.status == "pass"
    assert result.metrics["nearest_approach_arcsec"] == pytest.approx(40.0, abs=1e-6)


def test_asteroid_extension_is_limited_to_the_event_window(cfg: SoloConfig) -> None:
    body = Body(9, "Edge", -130.0, 0.0, 60.0, 0.0, 19.0, window=(1.2, 1.3))
    result = asteroid(make_ctx(cfg), FakeSkybot([body]))
    assert result.status == "pass"
    assert result.metrics["nearest_approach_arcsec"] == pytest.approx(40.0, abs=1e-6)


def test_asteroid_faint_bodies_are_ignored_and_unknown_magnitude_counts_as_bright(
    cfg: SoloConfig,
) -> None:
    faint = Body(1, "Dim", 0.0, 0.0, 0.0, 0.0, 22.0)
    result = asteroid(make_ctx(cfg), FakeSkybot([faint]))
    assert result.status == "pass"
    assert result.metrics["n_bodies"] == 0
    assert result.metrics["n_faint_ignored"] == 5
    unknown = Body(2, "Dark", 0.0, 0.0, 0.0, 0.0, float("nan"))
    result = asteroid(make_ctx(cfg), FakeSkybot([unknown]))
    assert result.status == "fail"
    boundary = Body(3, "Edge", 0.0, 0.0, 0.0, 0.0, cfg.vetting.asteroid.vmag_limit)
    assert asteroid(make_ctx(cfg), FakeSkybot([boundary])).status == "fail"


def test_asteroid_cross_threshold_boundary(cfg: SoloConfig) -> None:
    inside = Body(1, "In", 20.9, 0.0, 0.0, 0.0, 19.0)
    outside = Body(2, "Out", 21.1, 0.0, 0.0, 0.0, 19.0)
    assert asteroid(make_ctx(cfg), FakeSkybot([inside])).status == "fail"
    assert asteroid(make_ctx(cfg), FakeSkybot([outside])).status == "pass"
    wide = with_asteroid(cfg, cross_px=2.0)
    assert asteroid(make_ctx(wide), FakeSkybot([outside])).status == "fail"


def test_asteroid_unnamed_numberless_body(cfg: SoloConfig) -> None:
    class Unnumbered(FakeSkybot):
        def conesearch(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
            frame = super().conesearch(*args, **kwargs)
            frame["number"] = pd.array([pd.NA] * len(frame), dtype="Int64")
            return frame

    sky = Unnumbered([Body(0, "2020 AB1", 0.0, 0.0, 0.0, 0.0, 19.0)])
    result = asteroid(make_ctx(cfg), sky)
    assert result.status == "fail"
    assert result.metrics["nearest_body"] == "2020 AB1"
    assert result.metrics["n_bodies"] == 1


def test_asteroid_epoch_and_client_errors_are_not_run(cfg: SoloConfig) -> None:
    sky = FakeSkybot([], error=SkybotEpochError("skybot: epoch not spanned"))
    result = asteroid(make_ctx(cfg), sky)
    assert result.status == "not_run"
    assert "epoch" in result.note
    assert len(sky.calls) == 3
    assert result.metrics["n_epochs_failed"] == 3
    other = FakeSkybot([], error=ClientError("skybot: HTTP 500"))
    result = asteroid(make_ctx(cfg), other)
    assert result.status == "not_run"
    assert "HTTP 500" in result.note
    assert len(other.calls) == 1
    net = FakeSkybot([], error=requests.ConnectionError("down"))
    assert asteroid(make_ctx(cfg), net).status == "not_run"
    assert_clean(result)


class FlakySkybot(FakeSkybot):
    def __init__(self, bodies: list[Body], failing_calls: set[int]) -> None:
        super().__init__(bodies)
        self.failing_calls = failing_calls

    def conesearch(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        number = len(self.calls) + 1
        if number in self.failing_calls:
            self.calls.append({"failed": True})
            raise SkybotEpochError("skybot: epoch not spanned")
        return super().conesearch(*args, **kwargs)


def test_asteroid_skips_a_few_unavailable_epochs_and_says_so(cfg: SoloConfig) -> None:
    sky = FlakySkybot([], {2, 4})
    result = asteroid(make_ctx(cfg), sky)
    assert result.status == "pass"
    assert len(sky.calls) == cfg.vetting.asteroid.n_epochs
    assert result.metrics["n_epochs_failed"] == 2
    assert result.metrics["n_epochs_queried"] == cfg.vetting.asteroid.n_epochs - 2
    assert "2 of 5 SkyBoT epochs were unavailable" in result.note
    assert_clean(result)


def test_asteroid_with_too_many_unavailable_epochs_is_not_run(cfg: SoloConfig) -> None:
    sky = FlakySkybot([], {1, 3, 5})
    result = asteroid(make_ctx(cfg), sky)
    assert result.status == "not_run"
    assert "epoch outside" in result.note
    assert result.metrics["n_epochs_queried"] == 2
    assert result.metrics["n_epochs_failed"] == 3


def test_asteroid_crossing_is_still_found_when_other_epochs_are_unavailable(
    cfg: SoloConfig,
) -> None:
    sky = FlakySkybot([Body(1, "Near", 0.0, 0.0, 0.0, 0.0, 17.0)], {1, 3})
    result = asteroid(make_ctx(cfg), sky)
    assert result.status == "fail"
    assert result.metrics["n_epochs_failed"] == 2


def test_asteroid_crossing_found_before_an_error_still_fails(cfg: SoloConfig) -> None:
    sky = FakeSkybot(
        [Body(1, "Near", 0.0, 0.0, 0.0, 0.0, 17.0)],
        error=ClientError("skybot: HTTP 503"),
        fail_on_call=2,
    )
    result = asteroid(make_ctx(cfg), sky)
    assert result.status == "fail"
    assert result.metrics["n_epochs_queried"] == 2
    assert "error" in result.metrics

    clear = FakeSkybot(
        [Body(1, "Far", 0.0, 45.0, 0.0, 0.0, 17.0)],
        error=ClientError("skybot: HTTP 503"),
        fail_on_call=2,
    )
    assert asteroid(make_ctx(cfg), clear).status == "not_run"


def test_repeated_service_skips_are_logged_quietly_but_real_failures_loudly(
    cfg: SoloConfig, caplog: pytest.LogCaptureFixture
) -> None:
    skipped = ClientError("gaia: skipped after repeated failures; will be tried again in 280 s")
    with caplog.at_level(logging.INFO):
        result = neighbours(make_ctx(cfg), FakeGaia(error=skipped))
    assert result.status == "not_run" and "Gaia query failed" in result.note
    records = [r for r in caplog.records if "tier1.gaia_failed" in r.getMessage()]
    assert records and all(r.levelno == logging.INFO for r in records)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        neighbours(make_ctx(cfg), FakeGaia(error=ClientError("gaia: HTTP 500")))
    loud = [r for r in caplog.records if "tier1.gaia_failed" in r.getMessage()]
    assert loud and all(r.levelno == logging.WARNING for r in loud)


def test_asteroid_needs_a_position_and_a_duration(cfg: SoloConfig) -> None:
    sky = FakeSkybot([])
    assert asteroid(make_ctx(cfg, dec=None), sky).status == "not_run"
    assert asteroid(make_ctx(cfg, duration_h=0.0), sky).status == "not_run"
    assert sky.calls == []


def test_run_tier1_runs_all_three_in_order(cfg: SoloConfig) -> None:
    services = Tier1Services(
        known=KnownSources(),
        gaia=FakeGaia(gaia_frame([TARGET_ROW, (222, 40.0, 17.0)])),
        simbad=FakeSimbad([("Foo", "Star", 0.2)]),
        skybot=FakeSkybot([]),
    )
    results = run_tier1(make_ctx(cfg), services)
    assert [r.test for r in results] == ["known_object", "neighbours", "asteroid"]
    assert [r.status for r in results] == ["pass", "pass", "pass"]
    assert all(r.tier == 1 and r.event_id == f"{TIC}-S002-01" for r in results)


def test_run_tier1_skips_missing_clients(cfg: SoloConfig) -> None:
    toi = table("toi", {"tic_id": TIC, "toi": 1.01, "epoch_btjd": T0, "period_d": np.nan})
    services = Tier1Services(known=known_for(toi=toi), gaia=None, simbad=None, skybot=None)
    results = run_tier1(make_ctx(cfg), services)
    assert [r.test for r in results] == ["known_object", "neighbours", "asteroid"]
    assert results[0].status == "known"
    assert [r.status for r in results[1:]] == ["not_run", "not_run"]
    assert [r.note for r in results[1:]] == ["client unavailable", "client unavailable"]
    assert [r.metrics["missing_client"] for r in results[1:]] == ["gaia", "skybot"]


def test_run_tier1_converts_unexpected_exceptions(cfg: SoloConfig) -> None:
    services = Tier1Services(
        known=KnownSources(),
        gaia=FakeGaia(error=RuntimeError("boom")),
        skybot=FakeSkybot([], error=KeyError("odd")),
    )
    results = run_tier1(make_ctx(cfg), services)
    assert results[0].status == "pass"
    assert results[1].status == "not_run"
    assert "RuntimeError: boom" in results[1].note
    assert results[2].status == "not_run"
    assert "KeyError" in results[2].note


def test_default_services_only_require_the_known_tables() -> None:
    services = Tier1Services(known=KnownSources())
    assert services.gaia is None
    assert services.simbad is None
    assert services.skybot is None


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
TOI199_SPAN = (1354.1, 1381.5)
TOI199_PERIOD_D = 104.87242523178372
TOI199_EPOCH_BTJD = 2460877.951041 - BJD_OFFSET
TOI199_EVENT_T0 = TOI199_EPOCH_BTJD - 24 * TOI199_PERIOD_D
TOI199_DEPTH_PPM = 11850.15574512952
EB_CATALOGUE_PRIMARY_BTJD = 1675.63540658457 - 314.616737202224
EB_CATALOGUE_DEPTH_PPM = 6751.842189260001


def real_eb_table() -> pd.DataFrame:
    frame = normalize_tess_eb(read_csv_text(REAL_EB_HEADER + REAL_EB_ROW_TIC_309792357))
    frame["tic_id"] = np.int64(TIC)
    return frame


def toi199_tables(disposition: str = "CP") -> dict[str, pd.DataFrame]:
    return {
        "toi": table(
            "toi",
            {
                "tic_id": TIC,
                "toi": 199.01,
                "tfopwg_disposition": disposition,
                "epoch_btjd": TOI199_EPOCH_BTJD,
                "period_d": TOI199_PERIOD_D,
                "duration_h": 6.68859192230242,
                "depth_ppm": TOI199_DEPTH_PPM,
            },
        ),
        "nea": table(
            "nea",
            {
                "tic_id": TIC,
                "pl_name": "TOI-199 b",
                "hostname": "TOI-199",
                "epoch_btjd": 2458256.1286 - BJD_OFFSET,
                "period_d": 104.854,
                "duration_h": 6.6885919,
            },
        ),
        "tce": table(
            "tce",
            {
                "tic_id": TIC,
                "planet_number": 1,
                "epoch_btjd": 1361.03,
                "period_d": 9.75485,
                "sector": 2,
            },
        ),
    }


def toi199_ctx(cfg: SoloConfig, *, t0: float = TOI199_EVENT_T0, depth_ppm: float = 11850.0):
    return make_ctx(cfg, t0=t0, duration_h=6.69, depth_ppm=depth_ppm, span=TOI199_SPAN)


def test_real_eb_row_places_the_catalogue_primary_on_the_planet_transit() -> None:
    assert pytest.approx(1361.0187, abs=1e-3) == EB_CATALOGUE_PRIMARY_BTJD
    assert pytest.approx(1361.0128, abs=1e-3) == TOI199_EVENT_T0
    assert pytest.approx(-0.0058, abs=5e-4) == TOI199_EVENT_T0 - EB_CATALOGUE_PRIMARY_BTJD
    assert pytest.approx(1.755, abs=1e-3) == TOI199_DEPTH_PPM / EB_CATALOGUE_DEPTH_PPM


def test_toi199_host_with_planet_rows_and_eb_row_is_known_not_failed(cfg: SoloConfig) -> None:
    known = known_for(eb=real_eb_table(), **toi199_tables())
    result = known_object(toi199_ctx(cfg), known)
    assert result.status == "known"
    assert result.metrics["catalogue"] == "toi"
    assert result.metrics["catalogue_id"] == "TOI-199.01"
    assert result.metrics["matched_catalogues"] == "toi,nea,tce"
    assert result.metrics["eb_source"] == "tess_eb"
    assert result.metrics["eb_period_d"] == pytest.approx(314.616737202224)
    assert result.metrics["eb_nearest_eclipse"] == "primary"
    assert result.metrics["eb_nearest_dt_d"] == pytest.approx(-0.0058, abs=5e-4)
    assert result.metrics["eb_depth_ratio"] == pytest.approx(1.755, abs=1e-3)
    assert result.metrics["eb_match"] == "depth_mismatch"
    assert "eb_overridden_by" not in result.metrics
    assert_clean(result)


def test_toi199_event_at_the_eb_depth_is_kept_by_the_confirmed_planet_match(
    cfg: SoloConfig,
) -> None:
    known = known_for(eb=real_eb_table(), **toi199_tables())
    ctx = toi199_ctx(cfg, depth_ppm=7000.0)
    result = known_object(ctx, known)
    assert result.status == "known"
    assert result.metrics["eb_match"] == "eclipse"
    assert result.metrics["eb_overridden_by"] == "toi"
    assert result.metrics["catalogue_id"] == "TOI-199.01"
    assert "overrides" in result.note
    nea_only = known_for(eb=real_eb_table(), nea=toi199_tables()["nea"])
    result = known_object(ctx, nea_only)
    assert result.status == "known"
    assert result.metrics["eb_overridden_by"] == "nea"


def test_toi199_event_with_only_the_eb_row_does_not_fail_on_the_depth_mismatch(
    cfg: SoloConfig,
) -> None:
    result = known_object(toi199_ctx(cfg), known_for(eb=real_eb_table()))
    assert result.status == "uncertain"
    assert result.metrics["eb_match"] == "depth_mismatch"
    assert result.metrics["eb_nearest_dt_d"] == pytest.approx(-0.0058, abs=5e-4)
    assert "catalogued as an eclipsing binary" in result.note
    assert "depth ratio 1.76" in result.note
    assert_clean(result)


def test_event_at_an_eb_eclipse_with_the_catalogued_depth_still_fails(cfg: SoloConfig) -> None:
    ctx = toi199_ctx(cfg, t0=EB_CATALOGUE_PRIMARY_BTJD, depth_ppm=7000.0)
    result = known_object(ctx, known_for(eb=real_eb_table()))
    assert result.status == "fail"
    assert result.note == "catalogued eclipsing binary"
    assert result.metrics["eb_match"] == "eclipse"
    assert result.metrics["eb_nearest_eclipse"] == "primary"
    assert result.metrics["eb_nearest_dt_d"] == pytest.approx(0.0, abs=1e-9)
    assert result.metrics["eb_source"] == "tess_eb"
    assert_clean(result)


def test_eb_fail_is_not_overridden_by_a_candidate_or_false_positive_row(cfg: SoloConfig) -> None:
    ctx = toi199_ctx(cfg, depth_ppm=7000.0)
    for disposition in ("PC", "APC", "FP", ""):
        known = known_for(eb=real_eb_table(), toi=toi199_tables(disposition)["toi"])
        result = known_object(ctx, known)
        assert result.status == "fail"
        assert result.metrics["catalogue_id"] == "TOI-199.01"
        assert "eb_overridden_by" not in result.metrics
    for disposition in ("CP", "KP"):
        known = known_for(eb=real_eb_table(), toi=toi199_tables(disposition)["toi"])
        assert known_object(ctx, known).status == "known"


def test_event_away_from_every_eb_eclipse_is_uncertain_with_the_nearest_offset(
    cfg: SoloConfig,
) -> None:
    ctx = toi199_ctx(cfg, t0=1365.0, depth_ppm=7000.0)
    result = known_object(ctx, known_for(eb=real_eb_table()))
    assert result.status == "uncertain"
    assert result.metrics["eb_match"] == "no_match"
    assert result.metrics["eb_nearest_eclipse"] == "primary"
    assert result.metrics["eb_nearest_dt_d"] == pytest.approx(1365.0 - EB_CATALOGUE_PRIMARY_BTJD)
    assert "does not match its ephemeris" in result.note
    assert "+3.981" in result.note


def test_eb_host_with_a_non_eclipse_catalogue_match_is_known(cfg: SoloConfig) -> None:
    eb = table("eb", {"tic_id": TIC, "period_d": 15.0, "epoch_btjd": T0 + 3.4})
    toi = table("toi", {"tic_id": TIC, "toi": 222.01, "epoch_btjd": T0, "period_d": 15.0})
    result = known_object(make_ctx(cfg), known_for(eb=eb, toi=toi))
    assert result.status == "known"
    assert result.metrics["eb_match"] == "no_match"
    assert result.metrics["eb_nearest_dt_d"] == pytest.approx(-3.4)
    assert "not at an eclipse" in result.note


def test_eb_secondary_eclipse_is_found_at_the_catalogued_phase(cfg: SoloConfig) -> None:
    period = 2.3
    epoch = T0 - 0.3 * period - 5 * period
    eb = table(
        "eb",
        {
            "tic_id": TIC,
            "period_d": period,
            "epoch_btjd": epoch,
            "sec_phase": 0.3,
            "depth_pri_ppm": 20000.0,
            "depth_sec_ppm": 2000.0,
        },
    )
    result = known_object(make_ctx(cfg), known_for(eb=eb))
    assert result.status == "fail"
    assert result.metrics["eb_nearest_eclipse"] == "secondary"
    assert result.metrics["eb_depth_ratio"] == pytest.approx(1.0)
    half_phase = table("eb", {"tic_id": TIC, "period_d": period, "epoch_btjd": epoch})
    assert known_object(make_ctx(cfg), known_for(eb=half_phase)).status == "uncertain"
    default_half = table("eb", {"tic_id": TIC, "period_d": period, "epoch_btjd": T0 - 0.5 * period})
    result = known_object(make_ctx(cfg), known_for(eb=default_half))
    assert result.status == "fail"
    assert result.metrics["eb_nearest_eclipse"] == "secondary"


def test_eb_depth_window_is_symmetric_around_the_catalogued_depth(cfg: SoloConfig) -> None:
    eb = table("eb", {"tic_id": TIC, "period_d": 3.0, "epoch_btjd": T0, "depth_pri_ppm": 4000.0})
    inside = [2700.0, 4000.0, 5900.0]
    outside = [2600.0, 6100.0]
    for depth in inside:
        assert known_object(make_ctx(cfg, depth_ppm=depth), known_for(eb=eb)).status == "fail"
    for depth in outside:
        result = known_object(make_ctx(cfg, depth_ppm=depth), known_for(eb=eb))
        assert result.status == "uncertain"
        assert result.metrics["eb_match"] == "depth_mismatch"
    assert tier1.EB_DEPTH_RATIO_MAX == 1.5


def test_eb_without_a_period_uses_its_epoch_only(cfg: SoloConfig) -> None:
    for period in (np.nan, 0.0):
        eb = table("eb", {"tic_id": TIC, "period_d": period, "epoch_btjd": T0 + 0.05})
        result = known_object(make_ctx(cfg), known_for(eb=eb))
        assert result.status == "fail"
        assert result.metrics["eb_nearest_eclipse"] == "primary"
    far = table("eb", {"tic_id": TIC, "period_d": np.nan, "epoch_btjd": T0 + 5.0})
    result = known_object(make_ctx(cfg), known_for(eb=far))
    assert result.status == "uncertain"
    assert result.metrics["eb_match"] == "no_match"


def test_eb_without_an_epoch_cannot_be_matched(cfg: SoloConfig) -> None:
    eb = table("eb", {"tic_id": TIC, "period_d": 2.3, "morphology": 0.8})
    result = known_object(make_ctx(cfg), known_for(eb=eb))
    assert result.status == "uncertain"
    assert result.metrics["eb_match"] == "no_ephemeris"
    assert result.metrics["eb_period_d"] == pytest.approx(2.3)
    assert result.metrics["eb_morphology"] == pytest.approx(0.8)
    assert "ephemeris is unusable" in result.note
    toi = table("toi", {"tic_id": TIC, "toi": 1.01, "epoch_btjd": T0, "period_d": 5.0})
    assert known_object(make_ctx(cfg), known_for(eb=eb, toi=toi)).status == "known"


def test_eb_tolerance_grows_with_the_catalogued_eclipse_width(cfg: SoloConfig) -> None:
    narrow = table(
        "eb", {"tic_id": TIC, "period_d": 40.0, "epoch_btjd": T0 + 1.0, "width_pri_h": 1.0}
    )
    wide = table(
        "eb", {"tic_id": TIC, "period_d": 40.0, "epoch_btjd": T0 + 1.0, "width_pri_h": 24.0}
    )
    ctx = make_ctx(cfg)
    assert known_object(ctx, known_for(eb=narrow)).status == "uncertain"
    result = known_object(ctx, known_for(eb=wide))
    assert result.status == "fail"
    assert result.metrics["eb_tolerance_d"] == pytest.approx(
        cfg.recovery.match_tolerance_durations * 24.0 / 24.0
    )
    assert result.metrics["eb_nearest_dt_d"] == pytest.approx(-1.0)


def test_eb_rows_are_all_assessed_and_the_matching_row_is_reported(cfg: SoloConfig) -> None:
    eb = table(
        "eb",
        {"tic_id": TIC, "period_d": 7.7, "epoch_btjd": T0 + 2.0, "morphology": 0.1},
        {"tic_id": TIC, "period_d": 3.1, "epoch_btjd": T0 - 3.1 * 4, "morphology": 0.9},
    )
    result = known_object(make_ctx(cfg), known_for(eb=eb))
    assert result.status == "fail"
    assert result.metrics["eb_period_d"] == pytest.approx(3.1)
    assert result.metrics["eb_morphology"] == pytest.approx(0.9)
    assert result.metrics["n_eb"] == 2


def test_simbad_eb_is_overridden_only_by_a_confirmed_planet_match(cfg: SoloConfig) -> None:
    simbad = FakeSimbad([("V* XX Aqr", "EB*", 0.6)])
    confirmed = table(
        "toi",
        {
            "tic_id": TIC,
            "toi": 1.01,
            "tfopwg_disposition": "KP",
            "epoch_btjd": T0,
            "period_d": 5.0,
        },
    )
    result = known_object(make_ctx(cfg), known_for(toi=confirmed), simbad)
    assert result.status == "known"
    assert result.metrics["eb_source"] == "simbad"
    assert result.metrics["eb_overridden_by"] == "toi"
    candidate = table(
        "toi",
        {"tic_id": TIC, "toi": 1.01, "tfopwg_disposition": "PC", "epoch_btjd": T0, "period_d": 5.0},
    )
    result = known_object(make_ctx(cfg), known_for(toi=candidate), simbad)
    assert result.status == "fail"
    assert result.metrics["catalogue_id"] == "TOI-1.01"


def test_eb_thresholds_record_the_depth_window(cfg: SoloConfig) -> None:
    result = known_object(make_ctx(cfg), KnownSources())
    assert result.thresholds["eb_depth_ratio_max"] == 1.5


GAIA_CSV_HEADER = (
    "source_id,ra,dec,pmra,pmdec,parallax,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,"
    "ruwe,eb_source_id\n"
)
HIGH_PM_MAS_YR = (664.3, 179.1)
GAIA_TO_TIC_EPOCH_YR = 2016.0 - 2000.0
HIGH_PM_TARGET_ID = 4934923028038871296
HIGH_PM_DISPLACEMENT_ARCSEC = math.hypot(
    HIGH_PM_MAS_YR[0] * GAIA_TO_TIC_EPOCH_YR / 1000.0,
    HIGH_PM_MAS_YR[1] * GAIA_TO_TIC_EPOCH_YR / 1000.0,
)


def high_proper_motion_frame() -> pd.DataFrame:
    shift_ra = HIGH_PM_MAS_YR[0] * GAIA_TO_TIC_EPOCH_YR / 1000.0 / 3600.0
    shift_dec = HIGH_PM_MAS_YR[1] * GAIA_TO_TIC_EPOCH_YR / 1000.0 / 3600.0
    cos_dec = math.cos(math.radians(DEC0))
    text = (
        GAIA_CSV_HEADER
        + f"{HIGH_PM_TARGET_ID},{RA0 + shift_ra / cos_dec:.10f},{DEC0 + shift_dec:.10f},"
        f"{HIGH_PM_MAS_YR[0]},{HIGH_PM_MAS_YR[1]},175.0,10.0,10.5,9.5,1.0,\n"
        + f"111,{RA0 + 5.0 / 3600.0 / cos_dec:.10f},{DEC0:.10f},0.0,0.0,1.0,20.0,20.5,19.5,1.0,\n"
        + f"222,{RA0:.10f},{DEC0 + 40.0 / 3600.0:.10f},,,,11.0,11.5,10.5,1.0,\n"
    )
    return GaiaClient._frame(text, RA0, DEC0)


def test_high_proper_motion_target_is_found_by_its_j2000_position(cfg: SoloConfig) -> None:
    frame = high_proper_motion_frame()
    assert pytest.approx(11.0089, abs=1e-3) == HIGH_PM_DISPLACEMENT_ARCSEC
    assert frame.loc[0, "source_id"] == 111
    result = neighbours(make_ctx(cfg), FakeGaia(frame))
    assert result.metrics["target_source_id"] == HIGH_PM_TARGET_ID
    assert result.metrics["target_sep_arcsec"] == pytest.approx(0.0, abs=1e-3)
    assert result.metrics["target_sep_gaia_epoch_arcsec"] == pytest.approx(
        HIGH_PM_DISPLACEMENT_ARCSEC, abs=1e-3
    )
    assert result.metrics["candidate_source_ids"] == "222"
    assert result.metrics["nearest_neighbour_sep_arcsec"] == pytest.approx(40.0, abs=1e-3)
    assert result.status == "uncertain"
    assert_clean(result)


def test_neighbours_query_a_cone_widened_by_the_proper_motion_margin(cfg: SoloConfig) -> None:
    margin = tier1.MAX_PROPER_MOTION_ARCSEC_YR * GAIA_TO_TIC_EPOCH_YR
    assert margin == 32.0 == tier1.PM_MARGIN_ARCSEC
    gaia = FakeGaia(gaia_frame([TARGET_ROW, (222, 40.0, 17.0)]))
    result = neighbours(make_ctx(cfg), gaia)
    assert gaia.calls == [(RA0, DEC0, pytest.approx(63.0 + margin))]
    assert result.thresholds["radius_arcsec"] == pytest.approx(63.0)
    assert result.thresholds["pm_margin_arcsec"] == pytest.approx(margin)


def test_neighbours_select_by_the_j2000_separation_when_the_client_provides_it(
    cfg: SoloConfig,
) -> None:
    frame = gaia_frame([TARGET_ROW, (222, 70.0, 11.0), (333, 50.0, 11.5)])
    frame["sep_j2000_arcsec"] = frame["source_id"].map({111: 0.4, 222: 30.0, 333: 80.0})
    result = neighbours(make_ctx(cfg), FakeGaia(frame))
    assert result.metrics["n_neighbours"] == 1
    assert result.metrics["candidate_source_ids"] == "222"
    assert result.metrics["nearest_neighbour_sep_arcsec"] == pytest.approx(30.0)
    assert result.metrics["target_sep_gaia_epoch_arcsec"] == pytest.approx(0.4)


def test_neighbours_fall_back_to_the_gaia_epoch_separation_without_the_j2000_column(
    cfg: SoloConfig,
) -> None:
    frame = gaia_frame([TARGET_ROW, (222, 40.0, 11.0)])
    assert "sep_j2000_arcsec" not in frame.columns
    result = neighbours(make_ctx(cfg), FakeGaia(frame))
    assert result.metrics["target_source_id"] == 111
    assert result.metrics["nearest_neighbour_sep_arcsec"] == pytest.approx(40.0)


def test_asteroid_places_a_nudged_answer_at_its_true_epoch(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Nudged(FakeSkybot):
        def conesearch(
            self,
            ra_deg: float,
            dec_deg: float,
            epoch_jd: float,
            radius_arcsec: float = 60.0,
            observer: str = "C57",
        ) -> pd.DataFrame:
            frame = super().conesearch(ra_deg, dec_deg, epoch_jd + 0.02, radius_arcsec, observer)
            frame["epoch_offset_d"] = 0.02
            return frame

    seen: list[list[float]] = []
    original = tier1._closest_approach

    def spy(detections: list[Any], lo_h: float, hi_h: float, step_h: float) -> tuple[float, float]:
        seen.append(sorted(d.hours for d in detections))
        return original(detections, lo_h, hi_h, step_h)

    monkeypatch.setattr(tier1, "_closest_approach", spy)
    result = asteroid(make_ctx(cfg), Nudged([Body(1, "Near", 0.0, 0.0, 0.0, 0.0, 17.0)]))
    assert result.status == "fail"
    nominal = np.linspace(-2.5, 2.5, 5)
    assert seen == [pytest.approx(list(nominal + 0.02 * 24.0))] * 2


AENNA_DURATION_H = 3.5


def aenna_like(vmag: float = 15.4) -> Body:
    return Body(1234, "Aenna", 94.0, 0.0, 18.3, 0.0, vmag)


def test_asteroid_bright_body_near_the_background_pixels_is_uncertain(cfg: SoloConfig) -> None:
    ctx = make_ctx(cfg, duration_h=AENNA_DURATION_H)
    result = asteroid(ctx, FakeSkybot([aenna_like()]))
    assert result.status == "uncertain"
    assert result.metrics["n_background_bodies"] == 1
    assert result.metrics["nearest_background_body"] == "1234 Aenna"
    assert result.metrics["nearest_background_vmag"] == pytest.approx(15.4)
    assert result.metrics["nearest_background_sep_arcsec"] == pytest.approx(94.0 - 18.3 * 2.75)
    assert result.metrics["nearest_background_hours_from_t0"] == pytest.approx(-2.75)
    assert result.metrics["nearest_background_btjd"] == pytest.approx(T0 - 2.75 / 24.0)
    assert result.metrics["nearest_approach_arcsec"] == pytest.approx(94.0 - 18.3 * 1.75)
    assert result.thresholds["background_reach_arcsec"] == pytest.approx(136.5)
    assert "1234 Aenna" in result.note
    assert "V 15.4" in result.note
    assert "44 arcsec" in result.note
    assert "2.8 h before mid-event" in result.note
    assert "background" in result.note
    assert_clean(result)


def test_asteroid_faint_body_near_the_background_pixels_passes(cfg: SoloConfig) -> None:
    ctx = make_ctx(cfg, duration_h=AENNA_DURATION_H)
    result = asteroid(ctx, FakeSkybot([aenna_like(19.0)]))
    assert result.status == "pass"
    assert result.metrics["n_background_bodies"] == 0
    assert "nearest_background_body" not in result.metrics
    assert result.metrics["n_bodies"] == 1
    boundary = asteroid(ctx, FakeSkybot([aenna_like(tier1.BACKGROUND_VMAG_MAX)]))
    assert boundary.status == "uncertain"
    beyond = asteroid(ctx, FakeSkybot([aenna_like(tier1.BACKGROUND_VMAG_MAX + 0.01)]))
    assert beyond.status == "pass"


def test_asteroid_body_beyond_the_background_reach_passes(cfg: SoloConfig) -> None:
    far = Body(5, "Far", 0.0, 150.0, 0.0, 0.0, 15.0)
    result = asteroid(make_ctx(cfg, duration_h=AENNA_DURATION_H), FakeSkybot([far]))
    assert result.status == "pass"
    assert result.metrics["n_bodies"] == 1
    assert result.metrics["n_background_bodies"] == 0
    assert result.metrics["nearest_approach_arcsec"] == pytest.approx(150.0)
    assert_clean(result)


@pytest.mark.parametrize("velocity", [-30.0, 30.0])
@pytest.mark.parametrize(("start", "status"), [(218.0, "uncertain"), (220.0, "pass")])
def test_asteroid_background_window_extends_one_hour_either_side_of_the_event(
    cfg: SoloConfig, start: float, status: str, velocity: float
) -> None:
    body = Body(6, "Slow", start, 0.0, velocity, 0.0, 15.0)
    result = asteroid(make_ctx(cfg, duration_h=AENNA_DURATION_H), FakeSkybot([body]))
    assert result.status == status
    if status == "uncertain":
        assert result.metrics["nearest_background_sep_arcsec"] == pytest.approx(start - 82.5)
        edge = 2.75 * (1.0 if velocity < 0.0 else -1.0)
        assert result.metrics["nearest_background_hours_from_t0"] == pytest.approx(edge)
    else:
        assert result.metrics["n_background_bodies"] == 0


def test_asteroid_unknown_magnitude_counts_for_the_background(cfg: SoloConfig) -> None:
    unknown = Body(9, "Dark", 0.0, 100.0, 0.0, 0.0, float("nan"))
    result = asteroid(make_ctx(cfg), FakeSkybot([unknown]))
    assert result.status == "uncertain"
    assert "V unknown" in result.note
    assert_clean(result)


def test_asteroid_crossing_still_fails_for_a_body_too_faint_for_the_background(
    cfg: SoloConfig,
) -> None:
    crossing = Body(10, "Dim", 10.0, 0.0, 0.0, 0.0, 19.5)
    result = asteroid(make_ctx(cfg, duration_h=AENNA_DURATION_H), FakeSkybot([crossing]))
    assert result.status == "fail"
    assert result.metrics["n_background_bodies"] == 0
    assert result.metrics["n_crossing"] == 1
    bright = Body(11, "Near", 10.0, 0.0, 0.0, 0.0, 12.0)
    other = asteroid(make_ctx(cfg, duration_h=AENNA_DURATION_H), FakeSkybot([bright, aenna_like()]))
    assert other.status == "fail"
    assert "11 Near" in other.note


def test_asteroid_reports_the_nearest_of_several_background_bodies(cfg: SoloConfig) -> None:
    bodies = [
        Body(20, "Mid", 0.0, 110.0, 0.0, 0.0, 16.0),
        Body(21, "Close", 0.0, 70.0, 0.0, 0.0, 17.0),
        Body(22, "Dim", 0.0, 40.0, 0.0, 0.0, 19.0),
    ]
    result = asteroid(make_ctx(cfg), FakeSkybot(bodies))
    assert result.status == "uncertain"
    assert result.metrics["n_background_bodies"] == 2
    assert result.metrics["nearest_background_body"] == "21 Close"
    assert result.metrics["n_bodies"] == 3
    assert "2 such bodies" in result.note


def test_asteroid_background_track_is_interpolated_between_epochs(cfg: SoloConfig) -> None:
    fast = Body(30, "Quick", -300.0, 130.0, 150.0, 0.0, 15.0, report_velocity=False)
    result = asteroid(make_ctx(cfg, duration_h=AENNA_DURATION_H), FakeSkybot([fast]))
    assert result.status == "uncertain"
    assert result.metrics["nearest_background_sep_arcsec"] == pytest.approx(130.0, abs=1e-6)
    assert result.metrics["nearest_approach_arcsec"] == pytest.approx(math.hypot(37.5, 130.0))


def test_asteroid_missing_epochs_do_not_hide_a_background_body(cfg: SoloConfig) -> None:
    sky = FlakySkybot([aenna_like()], {1, 3})
    result = asteroid(make_ctx(cfg, duration_h=AENNA_DURATION_H), sky)
    assert result.status == "uncertain"
    assert result.metrics["n_epochs_failed"] == 2
    assert "2 of 6 SkyBoT epochs were unavailable" in result.note


def test_asteroid_too_few_epochs_is_not_run_even_with_a_background_body(cfg: SoloConfig) -> None:
    sky = FlakySkybot([aenna_like()], {1, 2, 3, 4})
    result = asteroid(make_ctx(cfg, duration_h=AENNA_DURATION_H), sky)
    assert result.status == "not_run"


def test_asteroid_retry_logging_stays_at_info_level(
    cfg: SoloConfig, caplog: pytest.LogCaptureFixture
) -> None:
    skipped = ClientError("skybot: skipped after repeated failures; will be tried again in 60 s")
    with caplog.at_level(logging.INFO):
        result = asteroid(make_ctx(cfg), FakeSkybot([], error=skipped))
    assert result.status == "not_run"
    records = [r for r in caplog.records if "tier1.skybot_failed" in r.getMessage()]
    assert records and all(r.levelno == logging.INFO for r in records)


def host_toi(**fields: Any) -> pd.DataFrame:
    row = {
        "tic_id": TIC,
        "toi": 2525.01,
        "tfopwg_disposition": "CP",
        "epoch_btjd": T0 - 45.0 + 0.66,
        "period_d": 15.0,
        "duration_h": 4.05,
        "depth_ppm": 10300.0,
    }
    row.update(fields)
    return table("toi", row)


def test_known_timing_variation_planet_with_the_same_shape_is_known(cfg: SoloConfig) -> None:
    toi = table(
        "toi",
        {
            "tic_id": TIC,
            "toi": 2525.01,
            "tfopwg_disposition": "CP",
            "epoch_btjd": T0 - 45.0 + 0.66,
            "period_d": 15.0,
            "duration_h": 4.05,
            "depth_ppm": 10300.0,
        },
        {
            "tic_id": TIC,
            "toi": 2525.02,
            "tfopwg_disposition": "PC",
            "epoch_btjd": T0 - 30.0 + 2.5,
            "period_d": 30.0,
            "duration_h": 6.0,
            "depth_ppm": 900.0,
        },
    )
    ctoi = table("ctoi", {"tic_id": TIC, "ctoi": 2525.0, "disposition": "PC"})
    nea = table(
        "nea",
        {
            "tic_id": TIC,
            "pl_name": "TOI-2525 b",
            "hostname": "TOI-2525",
            "epoch_btjd": T0 - 45.0 + 0.66,
            "period_d": 15.0,
        },
    )
    ctx = make_ctx(cfg, duration_h=3.5, depth_ppm=11575.0)
    result = known_object(ctx, known_for(toi=toi, ctoi=ctoi, nea=nea))
    assert result.status == "known"
    assert result.metrics["catalogue"] == "toi"
    assert result.metrics["catalogue_id"] == "TOI-2525.01"
    assert result.metrics["shape_match"] is True
    assert result.metrics["dt_d"] == pytest.approx(-0.66)
    assert result.metrics["depth_ratio"] == pytest.approx(11575.0 / 10300.0)
    assert result.metrics["duration_ratio"] == pytest.approx(3.5 / 4.05)
    assert result.metrics["catalogue_depth_ppm"] == pytest.approx(10300.0)
    assert result.metrics["catalogue_duration_h"] == pytest.approx(4.05)
    assert result.note == (
        "same depth and duration as TOI-2525.01; timing differs by 0.660 d, "
        "which can mean timing variations or an unknown period"
    )
    assert "n_matched" not in result.metrics
    assert_clean(result)


def test_known_blank_period_ctoi_with_the_same_shape_is_known_at_any_epoch(
    cfg: SoloConfig,
) -> None:
    ctoi = table(
        "ctoi",
        {
            "tic_id": TIC,
            "ctoi": 218977148.01,
            "disposition": "PC",
            "epoch_btjd": T0 - 9.0,
            "duration_h": 3.2,
            "depth_ppm": 2100.0,
        },
    )
    result = known_object(make_ctx(cfg), known_for(ctoi=ctoi))
    assert result.status == "known"
    assert result.metrics["catalogue"] == "ctoi"
    assert result.metrics["catalogue_id"] == "CTOI-218977148.01"
    assert result.metrics["dt_d"] == pytest.approx(9.0)
    assert "no catalogued period" in result.note
    assert "unknown period" in result.note
    assert_clean(result)
    later = known_object(make_ctx(cfg), known_for(ctoi=ctoi.assign(epoch_btjd=T0 + 400.0)))
    assert later.status == "known"
    assert later.metrics["dt_d"] == pytest.approx(-400.0)


def test_known_blank_period_ctoi_with_another_shape_is_a_host_only(cfg: SoloConfig) -> None:
    ctoi = table(
        "ctoi",
        {
            "tic_id": TIC,
            "ctoi": 265466589.01,
            "disposition": "PC",
            "epoch_btjd": T0 - 9.0,
            "duration_h": 3.2,
            "depth_ppm": 9000.0,
        },
    )
    result = known_object(make_ctx(cfg), known_for(ctoi=ctoi))
    assert result.status == "uncertain"
    assert "CTOI-265466589.01" in result.note


def test_known_host_with_a_different_depth_is_uncertain_not_a_pass(cfg: SoloConfig) -> None:
    toi = host_toi(toi=5.01, depth_ppm=400.0)
    result = known_object(make_ctx(cfg, depth_ppm=2000.0, duration_h=4.0), known_for(toi=toi))
    assert result.status == "uncertain"
    assert result.note == ("the star hosts TOI-5.01; this event matches none of its known transits")
    assert result.metrics["n_host_planets"] == 1
    assert "catalogue" not in result.metrics
    assert_clean(result)


def test_known_host_with_a_different_duration_is_uncertain(cfg: SoloConfig) -> None:
    toi = host_toi(toi=5.01, depth_ppm=2000.0, duration_h=9.0)
    result = known_object(make_ctx(cfg, depth_ppm=2000.0, duration_h=4.0), known_for(toi=toi))
    assert result.status == "uncertain"


@pytest.mark.parametrize(
    ("depth", "status"),
    [(1334.0, "known"), (2990.0, "known"), (1330.0, "uncertain"), (3010.0, "uncertain")],
)
def test_known_shape_ratio_limit_is_one_and_a_half(
    cfg: SoloConfig, depth: float, status: str
) -> None:
    toi = host_toi(toi=5.01, depth_ppm=depth, duration_h=4.0)
    result = known_object(make_ctx(cfg, depth_ppm=2000.0, duration_h=4.0), known_for(toi=toi))
    assert result.status == status


def test_known_duration_ratio_limit_is_one_and_a_half(cfg: SoloConfig) -> None:
    wide = host_toi(toi=5.01, depth_ppm=2000.0, duration_h=4.0 / 1.49)
    assert known_object(make_ctx(cfg, duration_h=4.0), known_for(toi=wide)).status == "known"
    longer = host_toi(toi=5.01, depth_ppm=2000.0, duration_h=4.0 * 1.51)
    assert known_object(make_ctx(cfg, duration_h=4.0), known_for(toi=longer)).status == "uncertain"


def test_known_missing_depth_or_duration_falls_back_to_the_host_rule(cfg: SoloConfig) -> None:
    ctx = make_ctx(cfg, depth_ppm=2000.0, duration_h=4.0)
    no_depth = host_toi(toi=5.01, depth_ppm=np.nan, duration_h=4.0)
    assert known_object(ctx, known_for(toi=no_depth)).status == "uncertain"
    no_duration = host_toi(toi=5.01, depth_ppm=2000.0, duration_h=np.nan)
    assert known_object(ctx, known_for(toi=no_duration)).status == "uncertain"
    nea = table(
        "nea", {"tic_id": TIC, "pl_name": "Foo b", "epoch_btjd": T0 + 20.0, "period_d": 9.0}
    )
    result = known_object(ctx, known_for(nea=nea))
    assert result.status == "uncertain"
    assert "Foo b" in result.note
    assert_clean(result)


def test_known_star_without_catalogue_rows_still_passes(cfg: SoloConfig) -> None:
    result = known_object(make_ctx(cfg), known_for())
    assert result.status == "pass"
    assert result.note == "no catalogued object at this time"
    tce = table(
        "tce",
        {
            "tic_id": TIC,
            "planet_number": 1,
            "epoch_btjd": T0 + 5.0,
            "period_d": 40.0,
            "duration_h": 3.0,
            "depth_ppm": 2000.0,
        },
    )
    assert known_object(make_ctx(cfg), known_for(tce=tce)).status == "pass"


@pytest.mark.parametrize("disposition", ["FP", "FA"])
def test_known_false_positive_only_host_keeps_the_old_behaviour(
    cfg: SoloConfig, disposition: str
) -> None:
    toi = host_toi(
        toi=7.01,
        tfopwg_disposition=disposition,
        epoch_btjd=T0 + 3.0,
        period_d=50.0,
        depth_ppm=2000.0,
        duration_h=3.0,
    )
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "pass"
    assert result.metrics["host_ids"] == "TOI-7.01"
    assert "n_host_planets" not in result.metrics
    ctoi = table(
        "ctoi",
        {
            "tic_id": TIC,
            "ctoi": 9.01,
            "disposition": disposition,
            "epoch_btjd": T0 + 3.0,
            "duration_h": 3.0,
            "depth_ppm": 2000.0,
        },
    )
    assert known_object(make_ctx(cfg), known_for(ctoi=ctoi)).status == "pass"


def test_known_false_positive_rows_are_not_listed_as_hosted_planets(cfg: SoloConfig) -> None:
    toi = table(
        "toi",
        {
            "tic_id": TIC,
            "toi": 7.01,
            "tfopwg_disposition": "FP",
            "epoch_btjd": T0 + 3.0,
            "period_d": 50.0,
        },
        {
            "tic_id": TIC,
            "toi": 7.02,
            "tfopwg_disposition": "PC",
            "epoch_btjd": T0 + 5.0,
            "period_d": 50.0,
        },
    )
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "uncertain"
    assert result.metrics["host_planet_ids"] == "TOI-7.02"
    assert "TOI-7.01" not in result.note


def test_known_ephemeris_match_is_unchanged_when_the_shape_differs(cfg: SoloConfig) -> None:
    toi = host_toi(toi=3.01, epoch_btjd=T0 - 15.0 + 0.05, period_d=5.0, depth_ppm=50.0)
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "known"
    assert "shape_match" not in result.metrics
    assert result.metrics["catalogue_id"] == "TOI-3.01"


def test_known_false_positive_ephemeris_match_still_fails_with_a_shape_match_elsewhere(
    cfg: SoloConfig,
) -> None:
    toi = table(
        "toi",
        {
            "tic_id": TIC,
            "toi": 4.01,
            "tfopwg_disposition": "FP",
            "epoch_btjd": T0 + 0.02,
            "period_d": 5.0,
        },
        {
            "tic_id": TIC,
            "toi": 4.02,
            "tfopwg_disposition": "PC",
            "epoch_btjd": T0 + 2.0,
            "period_d": 50.0,
            "duration_h": 3.0,
            "depth_ppm": 2000.0,
        },
    )
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "fail"


def test_known_shape_match_prefers_a_confirmed_row(cfg: SoloConfig) -> None:
    toi = table(
        "toi",
        {
            "tic_id": TIC,
            "toi": 6.01,
            "tfopwg_disposition": "PC",
            "epoch_btjd": T0 + 0.5,
            "period_d": 100.0,
            "duration_h": 3.0,
            "depth_ppm": 2000.0,
        },
        {
            "tic_id": TIC,
            "toi": 6.02,
            "tfopwg_disposition": "CP",
            "epoch_btjd": T0 + 3.0,
            "period_d": 100.0,
            "duration_h": 3.0,
            "depth_ppm": 2000.0,
        },
    )
    result = known_object(make_ctx(cfg), known_for(toi=toi))
    assert result.status == "known"
    assert result.metrics["catalogue_id"] == "TOI-6.02"


def test_known_shape_match_of_a_confirmed_planet_overrides_an_eclipse_flag(
    cfg: SoloConfig,
) -> None:
    toi = table(
        "toi",
        {
            "tic_id": TIC,
            "toi": 199.01,
            "tfopwg_disposition": "CP",
            "epoch_btjd": TOI199_EPOCH_BTJD + 40.0,
            "period_d": TOI199_PERIOD_D,
            "duration_h": 6.69,
            "depth_ppm": 7000.0,
        },
    )
    ctx = toi199_ctx(cfg, depth_ppm=7000.0)
    result = known_object(ctx, known_for(eb=real_eb_table(), toi=toi))
    assert result.status == "known"
    assert result.metrics["shape_match"] is True
    assert result.metrics["eb_match"] == "eclipse"
    assert result.metrics["eb_overridden_by"] == "toi"
    assert "overrides" in result.note
    candidate = toi.assign(tfopwg_disposition="PC")
    failed = known_object(ctx, known_for(eb=real_eb_table(), toi=candidate))
    assert failed.status == "fail"


def test_known_shape_match_on_an_eb_host_away_from_the_eclipse_is_known(cfg: SoloConfig) -> None:
    toi = table(
        "toi",
        {
            "tic_id": TIC,
            "toi": 199.01,
            "tfopwg_disposition": "PC",
            "epoch_btjd": TOI199_EPOCH_BTJD + 40.0,
            "period_d": TOI199_PERIOD_D,
            "duration_h": 6.69,
            "depth_ppm": 11850.0,
        },
    )
    result = known_object(toi199_ctx(cfg), known_for(eb=real_eb_table(), toi=toi))
    assert result.status == "known"
    assert "also catalogued as an eclipsing binary" in result.note


def test_known_simbad_failure_still_reports_not_run_for_an_unmatched_host(
    cfg: SoloConfig,
) -> None:
    down = FakeSimbad(error=ClientError("simbad: HTTP 503"))
    result = known_object(make_ctx(cfg), known_for(toi=host_toi(toi=5.01, depth_ppm=9.0)), down)
    assert result.status == "not_run"
    shape = host_toi(toi=5.01, depth_ppm=2000.0, duration_h=3.0)
    assert known_object(make_ctx(cfg), known_for(toi=shape), down).status == "known"


def psf_weight(sep_arcsec: float) -> float:
    return float(ncx2.cdf(4.0, 2, (sep_arcsec / 21.0 / 0.85) ** 2))


def psf_required(depth_ppm: float, sep_arcsec: float, delta_tmag: float) -> float:
    return (
        depth_ppm
        * 1e-6
        * (1.0 - math.exp(-2.0))
        / (psf_weight(sep_arcsec) * 10.0 ** (-0.4 * delta_tmag))
    )


def test_neighbours_psf_metric_for_a_neighbour_on_top_of_the_target(cfg: SoloConfig) -> None:
    gaia = FakeGaia(gaia_frame([TARGET_ROW, (222, 0.0, 12.5)]))
    result = neighbours(make_ctx(cfg, gaia_source_id=111), gaia)
    assert result.metrics["psf_min_required_depth"] == pytest.approx(0.002 / 0.1)
    assert result.metrics["psf_limiting_sep_arcsec"] == pytest.approx(0.0)
    assert result.metrics["psf_limiting_delta_tmag"] == pytest.approx(2.5)
    assert_clean(result)


@pytest.mark.parametrize("sep", [10.0, 21.0, 42.0, 63.0])
def test_neighbours_psf_metric_follows_the_gaussian_psf_weight(cfg: SoloConfig, sep: float) -> None:
    gaia = FakeGaia(gaia_frame([TARGET_ROW, (222, sep, 11.0)]))
    result = neighbours(make_ctx(cfg), gaia)
    assert result.metrics["psf_min_required_depth"] == pytest.approx(psf_required(2000.0, sep, 1.0))
    assert psf_weight(sep) < psf_weight(0.0)
    assert psf_weight(0.0) == pytest.approx(1.0 - math.exp(-2.0))


def test_neighbours_psf_metric_grows_with_separation_and_faintness(cfg: SoloConfig) -> None:
    def metric(sep: float, tmag: float) -> float:
        gaia = FakeGaia(gaia_frame([TARGET_ROW, (222, sep, tmag)]))
        return float(neighbours(make_ctx(cfg), gaia).metrics["psf_min_required_depth"] or 0.0)

    assert metric(20.0, 12.0) < metric(40.0, 12.0) < metric(60.0, 12.0)
    assert metric(30.0, 11.0) < metric(30.0, 13.0) < metric(30.0, 17.0)


def test_neighbours_psf_metric_is_the_minimum_over_neighbours(cfg: SoloConfig) -> None:
    rows = [TARGET_ROW, (222, 50.0, 11.0), (333, 30.0, 13.0), (444, 20.0, 16.0)]
    result = neighbours(make_ctx(cfg), FakeGaia(gaia_frame(rows)))
    expected = min(
        psf_required(2000.0, 50.0, 1.0),
        psf_required(2000.0, 30.0, 3.0),
        psf_required(2000.0, 20.0, 6.0),
    )
    assert result.metrics["psf_min_required_depth"] == pytest.approx(expected)
    by_separation = {
        50.0: psf_required(2000.0, 50.0, 1.0),
        30.0: psf_required(2000.0, 30.0, 3.0),
        20.0: psf_required(2000.0, 20.0, 6.0),
    }
    assert result.metrics["psf_limiting_sep_arcsec"] == pytest.approx(
        min(by_separation, key=lambda sep: by_separation[sep])
    )
    assert result.metrics["n_neighbours"] == 3


def test_neighbours_psf_metric_scales_with_the_event_depth(cfg: SoloConfig) -> None:
    gaia = FakeGaia(gaia_frame([TARGET_ROW, (222, 30.0, 12.0)]))
    shallow = neighbours(make_ctx(cfg, depth_ppm=1000.0), gaia)
    deep = neighbours(make_ctx(cfg, depth_ppm=4000.0), gaia)
    assert deep.metrics["psf_min_required_depth"] == pytest.approx(
        4.0 * float(shallow.metrics["psf_min_required_depth"] or 0.0)
    )


def test_neighbours_psf_metric_uses_the_target_tmag_from_the_target_record(
    cfg: SoloConfig,
) -> None:
    gaia = FakeGaia(gaia_frame([TARGET_ROW, (222, 30.0, 12.0)]))
    result = neighbours(make_ctx(cfg, tmag=9.0), gaia)
    assert result.metrics["psf_min_required_depth"] == pytest.approx(
        psf_required(2000.0, 30.0, 3.0)
    )


def test_neighbours_psf_metric_is_effectively_unbounded_without_neighbours(
    cfg: SoloConfig,
) -> None:
    for rows in (
        [TARGET_ROW],
        [TARGET_ROW, (222, 64.0, 11.0)],
        [TARGET_ROW, (222, 30.0, 18.5)],
        [TARGET_ROW, (222, 30.0, float("nan"))],
    ):
        result = neighbours(make_ctx(cfg), FakeGaia(gaia_frame(rows)))
        assert result.status == "pass"
        assert result.metrics["psf_min_required_depth"] == PSF_NO_NEIGHBOUR_DEPTH
        assert result.metrics["n_neighbours"] == 0
        assert_clean(result)


def test_neighbours_psf_metric_does_not_change_the_status(cfg: SoloConfig) -> None:
    uncertain = neighbours(
        make_ctx(cfg), FakeGaia(gaia_frame([TARGET_ROW, (222, 40.0, 11.0), (333, 25.0, 13.0)]))
    )
    assert uncertain.status == "uncertain"
    assert uncertain.metrics["psf_min_required_depth"] is not None
    failed = neighbours(
        make_ctx(cfg, tmag=14.0, depth_ppm=50000.0),
        FakeGaia(gaia_frame([(111, 0.4, 14.0), (222, 30.0, 10.0)])),
    )
    assert failed.status == "fail"
    assert failed.metrics["psf_min_required_depth"] == pytest.approx(
        psf_required(50000.0, 30.0, -4.0)
    )
