from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from solo.config import SoloConfig
from solo.data.tables import SOURCE_NAMES, KnownSources, empty_table
from solo.logging import get_logger
from solo.models import EventRecord

log = get_logger(__name__)

__all__ = [
    "LIST_COLUMNS",
    "ValidationInputs",
    "frame_from_rows",
    "parse_times",
    "summarise",
    "validate_list",
]

HOURS_PER_DAY = 24.0
BTJD_EPOCH_UTC = "2014-12-08T12:00:00Z"
MIN_MATCH_D = 0.1
LIST_COLUMNS = (
    "object",
    "tic_id",
    "sector",
    "role",
    "cadence",
    "phase",
    "file",
    "expected_btjd",
    "expected_duration_h",
    "expected_source",
)

TceLoader = Callable[[int], pd.DataFrame | None]


@dataclass
class ValidationInputs:
    known_dir: Path
    tce: TceLoader
    run_roots: Mapping[int, Path]
    deep: bool = True


def parse_times(text: Any) -> list[float]:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return []
    out: list[float] = []
    for part in str(text).replace(",", ";").split(";"):
        part = part.strip()
        if part:
            out.append(float(part))
    return out


def _known(directory: Path, sector: int, tce: pd.DataFrame | None) -> KnownSources:
    frames: dict[str, pd.DataFrame] = {}
    for name in SOURCE_NAMES:
        path = Path(directory) / f"{name}.parquet"
        frames[name] = pd.read_parquet(path) if path.is_file() else empty_table(name)
    frames["tce"] = tce if tce is not None else empty_table("tce")
    return KnownSources(
        toi=frames["toi"],
        ctoi=frames["ctoi"],
        nea=frames["nea"],
        eb=frames["eb"],
        tce=frames["tce"],
        sector=int(sector),
    )


def _deep(events: list[EventRecord], products: Any, cfg: SoloConfig) -> list[EventRecord]:
    from solo.stages.s3_search.evidence import attach_level2
    from solo.stages.s3_search.periodic import attach_periodic

    deep = attach_level2(
        events, products.lc, products.detrends, products.target, cfg, seed=cfg.compute.seed
    )
    return attach_periodic(deep, products.lc, products.detrends, products.target, cfg, n_threads=1)


def _ensemble_for(run_root: Path | None, camera: int, ccd: int) -> Any:
    if run_root is None:
        return None
    from solo.inject.hosts import ensemble_subset
    from solo.stages.s4_vetting.ensemble import ENSEMBLE_NAME, read_ensemble

    path = Path(run_root) / ENSEMBLE_NAME
    if not path.is_file():
        return None
    return ensemble_subset(read_ensemble(path), camera, ccd)


def _event_rows(
    row: Mapping[str, Any],
    file: Path,
    cfg: SoloConfig,
    inputs: ValidationInputs,
) -> tuple[list[dict[str, Any]], bool | None]:
    from solo.flags import pipeline_flags
    from solo.inject.worker import LIGHT_CURVE_TESTS, light_curve_rows
    from solo.sector import analyze_star
    from solo.stages.s4_vetting.cascade import decide
    from solo.stages.s4_vetting.context import VetContext, detrend_for_event
    from solo.stages.s4_vetting.tier1 import known_object

    sector = int(row["sector"])
    products = analyze_star(file, cfg, level1=True)
    above = [e for e in products.events if e.above_threshold]
    if inputs.deep and above:
        above = _deep(above, products, cfg)
    camera = int(products.lc.meta.get("CAMERA") or 0)
    ccd = int(products.lc.meta.get("CCD") or 0)
    run_root = inputs.run_roots.get(sector)
    ensemble = _ensemble_for(run_root, camera, ccd)
    tce = inputs.tce(sector)
    known = _known(inputs.known_dir, sector, tce)
    flags = {f.event_id: f for f in pipeline_flags(above, known, cfg)}
    finite = products.lc.time[products.lc.usable]
    sector_end = float(finite.max()) if finite.size else math.nan
    out: list[dict[str, Any]] = []
    for event in above:
        rows = light_curve_rows(event, products, file, cfg, ensemble, run_root, camera, ccd)
        verdict = decide(event, list(rows.values()))
        catalogue = known_object(
            VetContext(
                event=event,
                lc=products.lc,
                det=detrend_for_event(event, products.detrends),
                target=products.target,
                cfg=cfg,
                star_events=list(products.events),
                detrends=products.detrends,
            ),
            known,
        )
        flag = flags.get(event.event_id)
        record: dict[str, Any] = {
            "object": row["object"],
            "tic_id": int(row["tic_id"]),
            "sector": sector,
            "event_id": event.event_id,
            "t0": event.t0,
            "duration_h": event.duration_h,
            "depth_ppm": event.depth_ppm,
            "snr": event.snr_emp,
            "family": event.template_family,
            "would_detect": event.periodic.get("would_detect"),
            "periodic_sde": event.periodic.get("sde"),
            "spoc_tce": (bool(flag.spoc_tce) if flag is not None else None)
            if tce is not None
            else None,
            "toi_at_time": flag.toi_at_time if flag is not None else None,
            "toi_alerted_utc": flag.toi_alerted_utc if flag is not None else "",
            "toi_alert_after_sector_d": _alert_lag_d(
                flag.toi_alerted_utc if flag is not None else "", sector_end
            ),
            "lc_verdict": verdict.verdict,
            "lc_stopped_at": verdict.stopped_at or "",
            "known_object": catalogue.status,
            "known_note": catalogue.note,
        }
        for test in LIGHT_CURVE_TESTS:
            result = rows.get(test)
            record[f"status_{test}"] = result.status if result is not None else "missing"
        out.append(record)
    return out, tce is not None


def _alert_lag_d(alerted: str, sector_end_btjd: float) -> float | None:
    if not alerted or not math.isfinite(sector_end_btjd):
        return None
    stamp = pd.to_datetime(alerted, utc=True, errors="coerce")
    if pd.isna(stamp):
        return None
    end = pd.Timestamp(BTJD_EPOCH_UTC) + pd.to_timedelta(sector_end_btjd, unit="D")
    return float((stamp - end).total_seconds() / 86400.0)


def _match(events: list[dict[str, Any]], moment: float, duration_h: float) -> dict[str, Any] | None:
    half = max(0.5 * duration_h / HOURS_PER_DAY, MIN_MATCH_D)
    hits = [e for e in events if abs(float(e["t0"]) - moment) <= half]
    return max(hits, key=lambda e: float(e["snr"])) if hits else None


def validate_list(
    frame: pd.DataFrame, cfg: SoloConfig, inputs: ValidationInputs
) -> tuple[pd.DataFrame, pd.DataFrame]:
    events_out: list[dict[str, Any]] = []
    table: list[dict[str, Any]] = []
    for record in frame.to_dict("records"):
        row = {str(key): value for key, value in record.items()}
        base = {key: row.get(key) for key in LIST_COLUMNS if key != "expected_btjd"}
        moments = parse_times(row.get("expected_btjd"))
        duration = float(row.get("expected_duration_h") or 0.0)
        if str(row.get("phase")) != "3":
            table.append({**base, "status": "later_phase"})
            continue
        file = Path(str(row.get("file") or ""))
        if not str(row.get("file") or "") or not file.is_file():
            table.append({**base, "status": "not_on_disk"})
            continue
        try:
            found, tce_checked = _event_rows(row, file, cfg, inputs)
        except Exception as exc:
            log.warning("validate.failed", object=row.get("object"), error=repr(exc))
            table.append({**base, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            continue
        events_out.extend(found)
        if not moments:
            table.append({**base, "status": "searched", "n_events": len(found)})
            continue
        for moment in moments:
            hit = _match(found, moment, duration)
            entry: dict[str, Any] = {
                **base,
                "status": "searched",
                "expected_btjd": moment,
                "n_events": len(found),
                "detected": hit is not None,
                "tce_table_checked": tce_checked,
            }
            if hit is not None:
                entry.update(
                    {
                        key: hit[key]
                        for key in (
                            "event_id",
                            "t0",
                            "snr",
                            "depth_ppm",
                            "duration_h",
                            "family",
                            "would_detect",
                            "spoc_tce",
                            "toi_at_time",
                            "toi_alerted_utc",
                            "toi_alert_after_sector_d",
                            "lc_verdict",
                            "lc_stopped_at",
                            "known_object",
                            "known_note",
                        )
                    }
                )
            table.append(entry)
    return pd.DataFrame(table), pd.DataFrame(events_out)


def summarise(table: pd.DataFrame) -> dict[str, Any]:
    searched = table[table.get("status") == "searched"] if "status" in table else table.iloc[0:0]
    timed = searched[searched["detected"].notna()] if "detected" in searched else searched.iloc[0:0]
    out: dict[str, Any] = {"n_rows": len(table), "n_searched_transits": len(timed)}
    for role, part in timed.groupby("role") if "role" in timed else []:
        n = len(part)
        k = int(part["detected"].fillna(False).astype(bool).sum())
        out[f"{role!s}_detected"] = f"{k} of {n}"
    for cadence, part in timed.groupby("cadence") if "cadence" in timed else []:
        n = len(part)
        k = int(part["detected"].fillna(False).astype(bool).sum())
        out[f"cadence_{cadence!s}_detected"] = f"{k} of {n}"
    later = table[table.get("status") == "later_phase"] if "status" in table else table.iloc[0:0]
    out["later_phase_objects"] = sorted({str(v) for v in later.get("object", [])})
    return out


def frame_from_rows(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    for name in LIST_COLUMNS:
        if name not in frame.columns:
            frame[name] = None
    return frame[list(LIST_COLUMNS)]
