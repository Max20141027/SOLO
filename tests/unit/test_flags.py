from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from solo.config import SoloConfig
from solo.data.tables import (
    CTOI_SCHEMA,
    TCE_SCHEMA,
    TOI_SCHEMA,
    KnownSources,
)
from solo.flags import QLP_NOTE, pipeline_flags
from solo.io import read_flags, write_flags
from solo.models import EventRecord

SCHEMAS = {"toi": TOI_SCHEMA, "ctoi": CTOI_SCHEMA, "tce": TCE_SCHEMA}
DTYPES = {"int64": "int64", "float64": "float64", "str": "object"}
DEFAULTS: dict[str, Any] = {"int64": 0, "float64": np.nan, "str": ""}
TIC = 1001
EPOCH = 1330.0
PERIOD = 6.0


def table(kind: str, *rows: dict[str, Any]) -> pd.DataFrame:
    schema = SCHEMAS[kind]
    data = {
        name: pd.Series([row.get(name, DEFAULTS[dtype]) for row in rows], dtype=DTYPES[dtype])
        for name, dtype in schema.items()
    }
    return pd.DataFrame(data)


def event(
    t0: float, *, tic_id: int = TIC, duration_h: float = 3.0, rank: int = 1, sector: int = 2
) -> EventRecord:
    return EventRecord(
        event_id=f"{tic_id}-S{sector:03d}-{rank:02d}",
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
        rank_in_star=rank,
    )


def tce_row(**over: Any) -> dict[str, Any]:
    row = {
        "tic_id": TIC,
        "planet_number": 1,
        "epoch_btjd": EPOCH,
        "period_d": PERIOD,
        "duration_h": 3.0,
        "sector": 2,
    }
    row.update(over)
    return row


def toi_row(**over: Any) -> dict[str, Any]:
    row = {
        "tic_id": TIC,
        "toi": 500.01,
        "tfopwg_disposition": "PC",
        "source": "spoc",
        "detection": "SPOC",
        "epoch_btjd": EPOCH,
        "period_d": PERIOD,
        "duration_h": 3.0,
        "alerted_utc": "2019-03-01T00:00:00Z",
    }
    row.update(over)
    return row


def ctoi_row(**over: Any) -> dict[str, Any]:
    row = {
        "tic_id": TIC,
        "ctoi": 12.01,
        "source": "QLP",
        "epoch_btjd": EPOCH,
        "period_d": PERIOD,
        "duration_h": 3.0,
    }
    row.update(over)
    return row


def sources(**frames: pd.DataFrame) -> KnownSources:
    return KnownSources(sector=2, **frames)


def one(known: KnownSources, ev: EventRecord, cfg: SoloConfig):
    result = pipeline_flags([ev], known, cfg)
    assert len(result) == 1
    return result[0]


def test_spoc_tce_match_fills_fields(cfg: SoloConfig) -> None:
    known = sources(tce=table("tce", tce_row(planet_number=2)))
    flags = one(known, event(EPOCH + 2 * PERIOD + 0.03), cfg)
    assert flags.spoc_tce is True
    assert flags.spoc_tce_planet == 2
    assert flags.spoc_tce_dt_d == pytest.approx(0.03)
    assert flags.spoc_tce_period_d == pytest.approx(PERIOD)
    assert flags.event_id == f"{TIC}-S002-01"
    assert flags.sector == 2


def test_tce_at_other_time_does_not_flag(cfg: SoloConfig) -> None:
    known = sources(tce=table("tce", tce_row()))
    flags = one(known, event(EPOCH + PERIOD / 2.0), cfg)
    assert flags.spoc_tce is False
    assert flags.spoc_tce_planet is None
    assert flags.spoc_tce_dt_d is None
    assert flags.spoc_tce_period_d is None


def test_a_short_period_tce_cannot_match_by_covering_most_of_its_phase(cfg: SoloConfig) -> None:
    known = sources(tce=table("tce", tce_row(period_d=0.5)))
    assert one(known, event(EPOCH + 3 * 0.5 + 0.02), cfg).spoc_tce is True
    assert one(known, event(EPOCH + 3 * 0.5 + 0.09), cfg).spoc_tce is False
    assert one(known, event(EPOCH + 3 * 0.5 + 0.25), cfg).spoc_tce is False


def test_a_short_period_toi_is_capped_the_same_way(cfg: SoloConfig) -> None:
    known = sources(toi=table("toi", toi_row(period_d=0.5)))
    assert one(known, event(EPOCH + 4 * 0.5 + 0.02), cfg).toi_at_time is True
    assert one(known, event(EPOCH + 4 * 0.5 + 0.09), cfg).toi_at_time is False


def test_long_periods_keep_the_full_tolerance(cfg: SoloConfig) -> None:
    known = sources(tce=table("tce", tce_row(period_d=40.0)))
    assert one(known, event(EPOCH + 40.0 + 0.09), cfg).spoc_tce is True


def test_tce_without_period_matches_only_its_epoch(cfg: SoloConfig) -> None:
    known = sources(tce=table("tce", tce_row(period_d=np.nan)))
    assert one(known, event(EPOCH + 0.05), cfg).spoc_tce is True
    assert one(known, event(EPOCH + PERIOD), cfg).spoc_tce is False
    flags = one(known, event(EPOCH), cfg)
    assert flags.spoc_tce_period_d is None


def test_tce_with_missing_epoch_never_matches(cfg: SoloConfig) -> None:
    known = sources(tce=table("tce", tce_row(epoch_btjd=np.nan)))
    assert one(known, event(EPOCH), cfg).spoc_tce is False


def test_tolerance_uses_event_duration_and_minimum(cfg: SoloConfig) -> None:
    known = sources(tce=table("tce", tce_row()))
    wide = 1.5 * 8.0 / 24.0
    assert one(known, event(EPOCH + wide - 1e-6, duration_h=8.0), cfg).spoc_tce is True
    assert one(known, event(EPOCH + wide + 1e-3, duration_h=8.0), cfg).spoc_tce is False
    floor = cfg.recovery.min_match_tolerance_d
    assert one(known, event(EPOCH + floor - 1e-6, duration_h=0.5), cfg).spoc_tce is True
    assert one(known, event(EPOCH + floor + 1e-3, duration_h=0.5), cfg).spoc_tce is False


def test_closest_tce_wins(cfg: SoloConfig) -> None:
    known = sources(
        tce=table(
            "tce",
            tce_row(planet_number=1, epoch_btjd=EPOCH + 0.08),
            tce_row(planet_number=2, epoch_btjd=EPOCH + 0.01),
        )
    )
    flags = one(known, event(EPOCH), cfg)
    assert flags.spoc_tce_planet == 2
    assert flags.spoc_tce_dt_d == pytest.approx(-0.01)


def test_other_star_rows_are_ignored(cfg: SoloConfig) -> None:
    known = sources(
        tce=table("tce", tce_row(tic_id=TIC + 1)), toi=table("toi", toi_row(tic_id=TIC + 1))
    )
    flags = one(known, event(EPOCH), cfg)
    assert flags.spoc_tce is False
    assert flags.toi_at_time is False
    assert flags.toi_id is None


def test_toi_without_cutoff_counts_any_alert_date(cfg: SoloConfig) -> None:
    known = sources(toi=table("toi", toi_row(tfopwg_disposition="CP")))
    flags = one(known, event(EPOCH + PERIOD), cfg)
    assert flags.toi_at_time is True
    assert flags.toi_id == pytest.approx(500.01)
    assert flags.toi_disposition == "CP"
    assert flags.toi_alerted_utc == "2019-03-01T00:00:00Z"


def test_toi_cutoff_before_and_after_alert(cfg: SoloConfig) -> None:
    known = sources(toi=table("toi", toi_row()))
    early = cfg.model_copy(
        update={"recovery": cfg.recovery.model_copy(update={"toi_alert_cutoff_utc": "2019-01-01"})}
    )
    flags = one(known, event(EPOCH), early)
    assert flags.toi_at_time is False
    assert flags.toi_id == pytest.approx(500.01)
    assert flags.toi_alerted_utc == "2019-03-01T00:00:00Z"
    late = cfg.model_copy(
        update={
            "recovery": cfg.recovery.model_copy(
                update={"toi_alert_cutoff_utc": "2019-03-01T00:00:00Z"}
            )
        }
    )
    assert one(known, event(EPOCH), late).toi_at_time is True


def test_toi_with_unknown_alert_date_counts_as_existing(cfg: SoloConfig) -> None:
    known = sources(toi=table("toi", toi_row(alerted_utc="")))
    cutoff = cfg.model_copy(
        update={"recovery": cfg.recovery.model_copy(update={"toi_alert_cutoff_utc": "2019-01-01"})}
    )
    assert one(known, event(EPOCH), cutoff).toi_at_time is True


def test_toi_picks_earlier_alert_inside_cutoff(cfg: SoloConfig) -> None:
    known = sources(
        toi=table(
            "toi",
            toi_row(toi=501.01, alerted_utc="2021-01-01T00:00:00Z", epoch_btjd=EPOCH),
            toi_row(toi=502.01, alerted_utc="2018-12-01T00:00:00Z", epoch_btjd=EPOCH + 0.04),
        )
    )
    cutoff = cfg.model_copy(
        update={"recovery": cfg.recovery.model_copy(update={"toi_alert_cutoff_utc": "2019-01-01"})}
    )
    flags = one(known, event(EPOCH), cutoff)
    assert flags.toi_at_time is True
    assert flags.toi_id == pytest.approx(502.01)


def test_toi_at_non_matching_time_is_false(cfg: SoloConfig) -> None:
    known = sources(toi=table("toi", toi_row()))
    flags = one(known, event(EPOCH + PERIOD / 2.0), cfg)
    assert flags.toi_at_time is False
    assert flags.toi_id is None
    assert flags.toi_disposition == ""


def test_empty_toi_table_gives_unknown(cfg: SoloConfig) -> None:
    flags = one(sources(), event(EPOCH), cfg)
    assert flags.toi_at_time is None
    assert flags.qlp_public is None
    assert flags.spoc_tce is False
    assert flags.qlp_note == QLP_NOTE


def test_qlp_from_toi_source_and_detection(cfg: SoloConfig) -> None:
    by_source = sources(toi=table("toi", toi_row(source="qlp-s39-tois", detection="")))
    assert one(by_source, event(EPOCH), cfg).qlp_public is True
    by_detection = sources(toi=table("toi", toi_row(source="spoc", detection="SPOC/QLP")))
    assert one(by_detection, event(EPOCH), cfg).qlp_public is True
    spoc_only = sources(toi=table("toi", toi_row(source="spoc", detection="SPOC")))
    assert one(spoc_only, event(EPOCH), cfg).qlp_public is False


def test_qlp_from_ctoi_and_time_matching(cfg: SoloConfig) -> None:
    known = sources(toi=table("toi", toi_row(tic_id=TIC + 5)), ctoi=table("ctoi", ctoi_row()))
    assert one(known, event(EPOCH), cfg).qlp_public is True
    assert one(known, event(EPOCH + PERIOD / 2.0), cfg).qlp_public is False
    other_source = sources(
        toi=table("toi", toi_row(tic_id=TIC + 5)), ctoi=table("ctoi", ctoi_row(source="spoc"))
    )
    assert one(other_source, event(EPOCH), cfg).qlp_public is False


def test_qlp_unknown_only_when_no_catalogue_information(cfg: SoloConfig) -> None:
    only_ctoi = sources(ctoi=table("ctoi", ctoi_row(tic_id=TIC + 9)))
    assert one(only_ctoi, event(EPOCH), cfg).qlp_public is False
    assert one(sources(), event(EPOCH), cfg).qlp_public is None


def test_many_events_keep_order_and_identity(cfg: SoloConfig) -> None:
    known = sources(
        tce=table("tce", tce_row(), tce_row(tic_id=TIC + 1, epoch_btjd=EPOCH + 1.0)),
        toi=table("toi", toi_row()),
    )
    events = [
        event(EPOCH, rank=1),
        event(EPOCH + 3.0, rank=2),
        event(EPOCH + 1.0, tic_id=TIC + 1, rank=1),
        event(EPOCH, tic_id=TIC + 2, rank=1),
    ]
    flags = pipeline_flags(events, known, cfg)
    assert [f.event_id for f in flags] == [e.event_id for e in events]
    assert [f.spoc_tce for f in flags] == [True, False, True, False]
    assert [f.toi_at_time for f in flags] == [True, False, False, False]
    assert pipeline_flags([], known, cfg) == []


def test_invalid_cutoff_is_rejected(cfg: SoloConfig) -> None:
    bad = cfg.model_copy(
        update={"recovery": cfg.recovery.model_copy(update={"toi_alert_cutoff_utc": "not a date"})}
    )
    with pytest.raises(ValueError, match="toi_alert_cutoff_utc"):
        pipeline_flags([event(EPOCH)], sources(), bad)


def test_flags_round_trip_through_parquet(cfg: SoloConfig, tmp_path) -> None:
    known = sources(
        tce=table("tce", tce_row()),
        toi=table("toi", toi_row(source="qlp")),
    )
    flags = pipeline_flags([event(EPOCH), event(EPOCH + 3.0, rank=2)], known, cfg)
    path = tmp_path / "flags.parquet"
    write_flags(flags, path)
    assert read_flags(path) == flags


DV_STAR = 69818173
DV_EPOCH = 1356.9957
DV_PERIOD = 21.2255
DV_EVENT_T0 = 1378.2181


def dv_row(**over: Any) -> dict[str, Any]:
    row = {
        "tic_id": DV_STAR,
        "epoch_btjd": DV_EPOCH,
        "period_d": DV_PERIOD,
        "duration_h": 5.15,
        "sector_start": 1,
        "sector_end": 46,
    }
    row.update(over)
    return tce_row(**row)


def test_multi_sector_tce_matches_an_event_one_cycle_after_its_epoch(cfg: SoloConfig) -> None:
    known = sources(tce=table("tce", dv_row()))
    flags = one(known, event(DV_EVENT_T0, tic_id=DV_STAR, duration_h=3.54), cfg)
    assert flags.spoc_tce is True
    assert flags.spoc_tce_planet == 1
    assert flags.spoc_tce_dt_d == pytest.approx(-0.0031, abs=1e-4)
    assert flags.spoc_tce_period_d == pytest.approx(DV_PERIOD)


def test_multi_sector_tce_does_not_match_between_its_transits(cfg: SoloConfig) -> None:
    known = sources(tce=table("tce", dv_row()))
    for shift in (-10.0, -2.0, 2.0, 10.0):
        flags = one(known, event(DV_EVENT_T0 + shift, tic_id=DV_STAR, duration_h=3.54), cfg)
        assert flags.spoc_tce is False


def test_multi_sector_tce_matches_many_cycles_away(cfg: SoloConfig) -> None:
    known = sources(tce=table("tce", dv_row()))
    flags = one(known, event(DV_EPOCH + 40 * DV_PERIOD - 0.01, tic_id=DV_STAR), cfg)
    assert flags.spoc_tce is True
    assert flags.spoc_tce_dt_d == pytest.approx(-0.01, abs=1e-6)


def test_multi_sector_tce_without_a_period_only_matches_at_its_epoch(cfg: SoloConfig) -> None:
    known = sources(tce=table("tce", dv_row(period_d=np.nan)))
    assert one(known, event(DV_EPOCH + 0.02, tic_id=DV_STAR), cfg).spoc_tce is True
    assert one(known, event(DV_EVENT_T0, tic_id=DV_STAR), cfg).spoc_tce is False


def test_multi_sector_tce_with_a_zero_or_negative_period_is_treated_as_missing(
    cfg: SoloConfig,
) -> None:
    for bad in (0.0, -3.0):
        known = sources(tce=table("tce", dv_row(period_d=bad)))
        assert one(known, event(DV_EPOCH + 0.02, tic_id=DV_STAR), cfg).spoc_tce is True
        assert one(known, event(DV_EVENT_T0, tic_id=DV_STAR), cfg).spoc_tce is False


def test_the_closest_run_row_is_reported_when_two_runs_both_match(cfg: SoloConfig) -> None:
    known = sources(
        tce=table(
            "tce",
            dv_row(planet_number=1),
            dv_row(
                planet_number=3,
                epoch_btjd=DV_EPOCH + 0.04,
                period_d=DV_PERIOD,
                sector_start=2,
                sector_end=2,
            ),
        )
    )
    flags = one(known, event(DV_EVENT_T0, tic_id=DV_STAR, duration_h=3.54), cfg)
    assert flags.spoc_tce_planet == 1
