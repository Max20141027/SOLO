from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solo.config import SoloConfig
from solo.data.tables import KnownSources, table_snapshot, toi_table
from solo.io.atomic import atomic_write_text
from solo.io.rundir import RunDir
from solo.logging import get_logger

log = get_logger(__name__)

__all__ = [
    "MISS_REASONS",
    "diagnose_misses",
    "match_transits",
    "recover_tois",
    "sector_toi_transits",
]

HOURS_PER_DAY = 24.0
SECONDS_PER_DAY = 86400.0
MAX_TRANSITS_PER_TOI = 2000
MIN_EXPECTED_SNR = 3.0
NOISE_WINDOW_DURATIONS = 3.0
MIN_NOISE_WINDOW_D = 0.5
MIN_NOISE_POINTS = 30
MAD_TO_SIGMA = 1.4826
DEFAULT_MAX_REBUILDS = 400
REBUILD_LOG_EVERY = 25
WILSON_Z = 1.0
MAX_DETAIL_CHARS = 160
FILE_TIC = re.compile(r"-(\d{16})-")
MISS_REASONS = (
    "star_not_searched",
    "transit_in_gap",
    "partial_coverage",
    "duration_out_of_range",
    "depth_below_noise",
    "event_cap",
    "below_threshold_snr",
    "rebuild_failed",
    "other",
)
VERDICT_LABELS = ("survivor", "known", "rejected", "none")
TRANSIT_COLUMNS = (
    "toi",
    "tic_id",
    "tfopwg_disposition",
    "transit_btjd",
    "n",
    "period_d",
    "duration_h",
    "depth_ppm",
    "source",
    "alerted_utc",
    "sector",
)
MATCH_COLUMNS = (
    "recovered",
    "recovered_below_threshold",
    "event_id",
    "event_t0",
    "dt_d",
    "snr_emp",
    "event_depth_ppm",
    "event_duration_h",
    "depth_ratio",
    "match_tolerance_d",
    "verdict",
    "stopped_at",
)
DIAGNOSIS_COLUMNS = (
    "reason",
    "detail",
    "coverage_frac",
    "n_in_transit",
    "n_expected",
    "local_sigma_ppm",
    "expected_snr",
)
EVENT_COLUMNS_READ = (
    "event_id",
    "tic_id",
    "t0",
    "duration_h",
    "depth_ppm",
    "snr_emp",
    "above_threshold",
)
STAR_COLUMNS_READ = ("tic_id", "sector", "t_start", "t_end", "status")
NUMERIC_DIAGNOSIS = (
    "coverage_frac",
    "n_in_transit",
    "n_expected",
    "local_sigma_ppm",
    "expected_snr",
)

Rebuild = Callable[[Path, SoloConfig], Any]


def _empty_transits() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "toi": pd.Series(dtype="float64"),
            "tic_id": pd.Series(dtype="int64"),
            "tfopwg_disposition": pd.Series(dtype=object),
            "transit_btjd": pd.Series(dtype="float64"),
            "n": pd.Series(dtype="int64"),
            "period_d": pd.Series(dtype="float64"),
            "duration_h": pd.Series(dtype="float64"),
            "depth_ppm": pd.Series(dtype="float64"),
            "source": pd.Series(dtype=object),
            "alerted_utc": pd.Series(dtype=object),
            "sector": pd.Series(dtype="int64"),
        }
    )


def _predicted(
    epoch: float, period: float, t_lo: float, t_hi: float
) -> tuple[np.ndarray, np.ndarray]:
    none = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
    if not (math.isfinite(epoch) and math.isfinite(t_lo) and math.isfinite(t_hi)):
        return none
    if t_hi < t_lo:
        return none
    if math.isfinite(period) and period > 0.0:
        n_lo = math.ceil((t_lo - epoch) / period)
        n_hi = math.floor((t_hi - epoch) / period)
        count = n_hi - n_lo + 1
        if count <= 0:
            return none
        if count > MAX_TRANSITS_PER_TOI:
            log.warning("recovery.ephemeris_skipped", period_d=period, n_transits=int(count))
            return none
        cycles = np.arange(n_lo, n_hi + 1, dtype=np.int64)
        return cycles, epoch + cycles * period
    if t_lo <= epoch <= t_hi:
        return np.zeros(1, dtype=np.int64), np.asarray([epoch], dtype=np.float64)
    return none


def sector_toi_transits(tois: pd.DataFrame, stars: pd.DataFrame, sector: int) -> pd.DataFrame:
    frame = stars
    if "sector" in frame.columns:
        frame = frame[frame["sector"] == sector]
    spans = frame.drop_duplicates("tic_id")[["tic_id", "t_start", "t_end"]]
    joined = tois.merge(spans, on="tic_id", how="inner")
    if joined.empty:
        return _empty_transits()
    columns: dict[str, list[Any]] = {name: [] for name in TRANSIT_COLUMNS}
    rows = zip(
        joined["toi"].to_numpy(dtype="float64"),
        joined["tic_id"].to_numpy(dtype="int64"),
        joined["tfopwg_disposition"].tolist(),
        joined["epoch_btjd"].to_numpy(dtype="float64"),
        joined["period_d"].to_numpy(dtype="float64"),
        joined["duration_h"].to_numpy(dtype="float64"),
        joined["depth_ppm"].to_numpy(dtype="float64"),
        joined["source"].tolist(),
        joined["alerted_utc"].tolist(),
        joined["t_start"].to_numpy(dtype="float64"),
        joined["t_end"].to_numpy(dtype="float64"),
        strict=True,
    )
    for toi, tic, disposition, epoch, period, duration, depth, source, alerted, lo, hi in rows:
        cycles, times = _predicted(float(epoch), float(period), float(lo), float(hi))
        for cycle, moment in zip(cycles.tolist(), times.tolist(), strict=True):
            columns["toi"].append(float(toi))
            columns["tic_id"].append(int(tic))
            columns["tfopwg_disposition"].append(disposition)
            columns["transit_btjd"].append(float(moment))
            columns["n"].append(int(cycle))
            columns["period_d"].append(float(period))
            columns["duration_h"].append(float(duration))
            columns["depth_ppm"].append(float(depth))
            columns["source"].append(source)
            columns["alerted_utc"].append(alerted)
            columns["sector"].append(int(sector))
    if not columns["toi"]:
        return _empty_transits()
    out = pd.DataFrame(columns)
    out = out.astype(
        {
            "toi": "float64",
            "tic_id": "int64",
            "transit_btjd": "float64",
            "n": "int64",
            "period_d": "float64",
            "duration_h": "float64",
            "depth_ppm": "float64",
            "sector": "int64",
        }
    )
    return out.sort_values(["tic_id", "transit_btjd", "toi"], kind="stable").reset_index(drop=True)


def _tolerance_d(duration_h: np.ndarray, cfg: SoloConfig) -> np.ndarray:
    recovery = cfg.recovery
    scaled = (
        recovery.match_tolerance_durations
        * np.where(np.isfinite(duration_h), duration_h, 0.0)
        / HOURS_PER_DAY
    )
    return np.maximum(recovery.min_match_tolerance_d, scaled)


def _require_columns(frame: pd.DataFrame, names: tuple[str, ...], what: str) -> None:
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise ValueError(f"{what} lacks columns {missing}")


def match_transits(
    transits: pd.DataFrame,
    events: pd.DataFrame,
    verdicts: pd.DataFrame | None,
    cfg: SoloConfig,
) -> pd.DataFrame:
    _require_columns(events, EVENT_COLUMNS_READ, "events")
    n = len(transits)
    tolerance = _tolerance_d(transits["duration_h"].to_numpy(dtype="float64"), cfg)
    outcome: dict[str, list[Any]] = {name: [] for name in MATCH_COLUMNS}
    verdict_of: dict[str, tuple[str, str]] = {}
    if verdicts is not None and not verdicts.empty:
        _require_columns(verdicts, ("event_id", "verdict"), "verdicts")
        stopped = (
            verdicts["stopped_at"].tolist()
            if "stopped_at" in verdicts.columns
            else [None] * len(verdicts)
        )
        for event_id, label, stop in zip(
            verdicts["event_id"].tolist(), verdicts["verdict"].tolist(), stopped, strict=True
        ):
            verdict_of[str(event_id)] = (str(label), "" if stop is None else str(stop))
    wanted = set(transits["tic_id"].astype("int64").tolist())
    pool = events[events["tic_id"].isin(wanted)]
    by_star: dict[int, dict[str, np.ndarray]] = {}
    for _, sub in pool.groupby("tic_id"):
        by_star[int(sub["tic_id"].iloc[0])] = {
            "t0": sub["t0"].to_numpy(dtype="float64"),
            "snr": sub["snr_emp"].to_numpy(dtype="float64"),
            "above": sub["above_threshold"].fillna(False).to_numpy(dtype=bool),
            "depth": sub["depth_ppm"].to_numpy(dtype="float64"),
            "duration": sub["duration_h"].to_numpy(dtype="float64"),
            "id": sub["event_id"].to_numpy(dtype=object),
        }
    tics = transits["tic_id"].to_numpy(dtype="int64")
    moments = transits["transit_btjd"].to_numpy(dtype="float64")
    depths = transits["depth_ppm"].to_numpy(dtype="float64")
    for i in range(n):
        pick = _best_event(by_star.get(int(tics[i])), float(moments[i]), float(tolerance[i]))
        outcome["match_tolerance_d"].append(float(tolerance[i]))
        if pick is None:
            outcome["recovered"].append(False)
            outcome["recovered_below_threshold"].append(False)
            outcome["event_id"].append("")
            outcome["event_t0"].append(np.nan)
            outcome["dt_d"].append(np.nan)
            outcome["snr_emp"].append(np.nan)
            outcome["event_depth_ppm"].append(np.nan)
            outcome["event_duration_h"].append(np.nan)
            outcome["depth_ratio"].append(np.nan)
            outcome["verdict"].append("none")
            outcome["stopped_at"].append("")
            continue
        star, j, above = pick
        event_id = str(star["id"][j])
        event_depth = float(star["depth"][j])
        label, stop = verdict_of.get(event_id, ("none", "")) if above else ("none", "")
        ratio = event_depth / depths[i] if math.isfinite(depths[i]) and depths[i] > 0 else np.nan
        outcome["recovered"].append(bool(above))
        outcome["recovered_below_threshold"].append(not above)
        outcome["event_id"].append(event_id)
        outcome["event_t0"].append(float(star["t0"][j]))
        outcome["dt_d"].append(float(star["t0"][j] - moments[i]))
        outcome["snr_emp"].append(float(star["snr"][j]))
        outcome["event_depth_ppm"].append(event_depth)
        outcome["event_duration_h"].append(float(star["duration"][j]))
        outcome["depth_ratio"].append(float(ratio))
        outcome["verdict"].append(label)
        outcome["stopped_at"].append(stop)
    extra = pd.DataFrame(outcome, index=transits.index)
    extra = extra.astype(
        {
            "recovered": "bool",
            "recovered_below_threshold": "bool",
            "event_t0": "float64",
            "dt_d": "float64",
            "snr_emp": "float64",
            "event_depth_ppm": "float64",
            "event_duration_h": "float64",
            "depth_ratio": "float64",
            "match_tolerance_d": "float64",
        }
    )
    return pd.concat([transits, extra], axis=1)


def _best_event(
    star: dict[str, np.ndarray] | None, moment: float, tolerance: float
) -> tuple[dict[str, np.ndarray], int, bool] | None:
    if star is None or not math.isfinite(moment):
        return None
    with np.errstate(invalid="ignore"):
        inside = np.abs(star["t0"] - moment) <= tolerance
    if not inside.any():
        return None
    above = inside & star["above"]
    pool = above if above.any() else inside
    candidates = np.flatnonzero(pool)
    snr = np.where(np.isfinite(star["snr"][candidates]), star["snr"][candidates], -np.inf)
    best = int(candidates[int(np.argmax(snr))])
    return star, best, bool(above.any())


def _tics_on_disk(cfg: SoloConfig, sector: int) -> dict[int, Path]:
    directory = cfg.data.root / "cache" / "bulk" / f"s{sector:04d}"
    found: dict[int, Path] = {}
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.name.endswith("_lc.fits"):
                    continue
                match = FILE_TIC.search(entry.name)
                if match is not None:
                    found[int(match.group(1))] = Path(entry.path)
    except OSError as exc:
        log.warning("recovery.bulk_dir_unreadable", path=str(directory), error=str(exc))
    return found


def _manifest_files(run_dir: RunDir, sector: int) -> dict[int, Path]:
    path = run_dir.manifest_subset_path
    if not path.is_file():
        return {}
    try:
        frame = pd.read_parquet(path, columns=["path", "tic_id", "sector"])
    except (KeyError, ValueError, OSError) as exc:
        log.warning("recovery.manifest_subset_unreadable", path=str(path), error=str(exc))
        return {}
    frame = frame[frame["sector"] == sector].dropna(subset=["tic_id", "path"])
    return {
        int(tic): Path(str(name))
        for tic, name in zip(frame["tic_id"].tolist(), frame["path"].tolist(), strict=True)
    }


def _default_rebuild(path: Path, cfg: SoloConfig) -> Any:
    from solo.sector import analyze_star

    return analyze_star(path, cfg, level1=False)


def _pick_detrend(detrends: list[Any], duration_h: float, cfg: SoloConfig) -> Any:
    if len(detrends) == 1:
        return detrends[0]
    from solo.stages.s2_detrend import band_index_for_duration

    index = band_index_for_duration(duration_h, cfg)
    return detrends[min(index, len(detrends) - 1)]


def _label(value: Any) -> str:
    if value is None or (not isinstance(value, str) and bool(pd.isna(value))):
        return ""
    return str(value)


def _short(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= MAX_DETAIL_CHARS else text[:MAX_DETAIL_CHARS]


def _blank_diagnosis() -> dict[str, Any]:
    return {
        "reason": "other",
        "detail": "",
        "coverage_frac": np.nan,
        "n_in_transit": np.nan,
        "n_expected": np.nan,
        "local_sigma_ppm": np.nan,
        "expected_snr": np.nan,
    }


def _robust_sigma(values: np.ndarray) -> float:
    centre = float(np.median(values))
    sigma = MAD_TO_SIGMA * float(np.median(np.abs(values - centre)))
    if sigma > 0.0:
        return sigma
    return float(np.std(values))


def _diagnose_in_star(
    products: Any, moment: float, duration_h: float, depth_ppm: float, cfg: SoloConfig
) -> dict[str, Any]:
    out = _blank_diagnosis()
    lc = products.lc
    det = _pick_detrend(list(products.detrends), duration_h, cfg)
    time = np.asarray(lc.time, dtype=np.float64)
    flat = np.asarray(det.flux_flat, dtype=np.float64)
    usable = np.asarray(det.usable, dtype=bool) & np.isfinite(flat)
    if usable.shape == np.asarray(lc.usable).shape:
        usable &= np.asarray(lc.usable, dtype=bool)
    cadence_d = float(lc.cadence_s) / SECONDS_PER_DAY
    if not (math.isfinite(cadence_d) and cadence_d > 0.0):
        cadence_d = float(np.median(np.diff(time))) if time.size > 1 else float("nan")
    duration_d = duration_h / HOURS_PER_DAY
    offset = np.abs(time - moment)
    in_window = usable & (offset <= 0.5 * duration_d)
    n_obs = int(in_window.sum())
    n_expected = max(duration_d / cadence_d, 1.0) if math.isfinite(cadence_d) else float("nan")
    coverage = min(n_obs / n_expected, 1.0) if math.isfinite(n_expected) else float("nan")
    out["n_in_transit"] = n_obs
    out["n_expected"] = n_expected
    out["coverage_frac"] = coverage
    if n_obs == 0:
        out["reason"] = "transit_in_gap"
        out["detail"] = "no usable cadence within half a duration of the predicted time"
        return out
    if math.isfinite(coverage) and coverage < cfg.search.min_coverage:
        out["reason"] = "partial_coverage"
        out["detail"] = (
            f"coverage {coverage:.2f} below the search minimum {cfg.search.min_coverage:.2f}"
        )
        return out
    if not (math.isfinite(depth_ppm) and depth_ppm > 0.0):
        out["detail"] = "catalogued depth unavailable"
        return out
    half_width = max(NOISE_WINDOW_DURATIONS * duration_d, MIN_NOISE_WINDOW_D)
    near = usable & (offset <= half_width) & (offset > duration_d)
    if int(near.sum()) < MIN_NOISE_POINTS:
        near = usable & (offset > duration_d)
    if int(near.sum()) < MIN_NOISE_POINTS:
        out["detail"] = "too few usable cadences to estimate the local scatter"
        return out
    sigma = _robust_sigma(flat[near])
    if not (math.isfinite(sigma) and sigma > 0.0):
        out["detail"] = "local scatter is not positive"
        return out
    snr = depth_ppm * 1.0e-6 / (sigma / math.sqrt(n_obs))
    out["local_sigma_ppm"] = sigma * 1.0e6
    out["expected_snr"] = snr
    if snr < MIN_EXPECTED_SNR:
        out["reason"] = "depth_below_noise"
        out["detail"] = f"expected single-event S/N {snr:.2f} below {MIN_EXPECTED_SNR:g}"
    elif _capped(products, duration_h, cfg):
        out["reason"] = "event_cap"
        out["detail"] = (
            f"expected single-event S/N {snr:.2f}, but the search already kept "
            f"{cfg.search.max_events_per_star} stronger events in this duration band"
        )
    else:
        out["reason"] = "below_threshold_snr"
        out["detail"] = f"expected single-event S/N {snr:.2f} but no event found above threshold"
    return out


def _capped(products: Any, duration_h: float, cfg: SoloConfig) -> bool:
    cap = cfg.search.max_events_per_star
    counts: dict[tuple[Any, int], int] = {}
    for event in getattr(products, "events", None) or []:
        band = event.scale_band_h
        if not event.above_threshold or band is None:
            continue
        if not band[0] <= duration_h <= band[1]:
            continue
        key = (tuple(band), int(event.detrend_iteration))
        counts[key] = counts.get(key, 0) + 1
    return any(count >= cap for count in counts.values())


def diagnose_misses(
    table: pd.DataFrame,
    run_dir: RunDir,
    cfg: SoloConfig,
    *,
    rebuild: Rebuild | None = None,
    max_rebuilds: int | None = DEFAULT_MAX_REBUILDS,
) -> pd.DataFrame:
    recovered = (
        table["recovered"].fillna(False).to_numpy(dtype=bool)
        if "recovered" in table.columns
        else np.zeros(len(table), dtype=bool)
    )
    below = (
        table["recovered_below_threshold"].fillna(False).to_numpy(dtype=bool)
        if "recovered_below_threshold" in table.columns
        else np.zeros(len(table), dtype=bool)
    )
    misses = table.loc[~(recovered | below)]
    n = len(misses)
    results: list[dict[str, Any]] = [_blank_diagnosis() for _ in range(n)]
    if n == 0:
        return _with_diagnosis(misses, results)
    searched = (
        misses["searched"].fillna(True).to_numpy(dtype=bool)
        if "searched" in misses.columns
        else np.ones(n, dtype=bool)
    )
    durations = misses["duration_h"].to_numpy(dtype="float64")
    depths = misses["depth_ppm"].to_numpy(dtype="float64")
    moments = misses["transit_btjd"].to_numpy(dtype="float64")
    tics = misses["tic_id"].to_numpy(dtype="int64")
    details = misses["detail"].tolist() if "detail" in misses.columns else [""] * n
    low, high = cfg.search.duration_min_h, cfg.search.duration_max_h
    pending: dict[int, list[int]] = {}
    for i in range(n):
        if not searched[i]:
            results[i]["reason"] = "star_not_searched"
            results[i]["detail"] = _label(details[i])
        elif math.isfinite(durations[i]) and not low <= durations[i] <= high:
            results[i]["reason"] = "duration_out_of_range"
            results[i]["detail"] = (
                f"catalogued duration {durations[i]:.2f} h outside {low:g}-{high:g} h"
            )
        elif not math.isfinite(durations[i]) or durations[i] <= 0.0:
            results[i]["detail"] = "catalogued duration unavailable"
        elif not math.isfinite(moments[i]):
            results[i]["detail"] = "predicted transit time unavailable"
        else:
            pending.setdefault(int(tics[i]), []).append(i)
    if pending:
        _diagnose_stars(
            pending,
            results,
            misses,
            moments,
            durations,
            depths,
            run_dir,
            cfg,
            rebuild,
            max_rebuilds,
        )
    return _with_diagnosis(misses, results)


def _diagnose_stars(
    pending: dict[int, list[int]],
    results: list[dict[str, Any]],
    misses: pd.DataFrame,
    moments: np.ndarray,
    durations: np.ndarray,
    depths: np.ndarray,
    run_dir: RunDir,
    cfg: SoloConfig,
    rebuild: Rebuild | None,
    max_rebuilds: int | None,
) -> None:
    sector_values = (
        misses["sector"].dropna() if "sector" in misses.columns else pd.Series(dtype=int)
    )
    sector = int(sector_values.iloc[0]) if len(sector_values) else _sector_from_run(run_dir)
    files = _manifest_files(run_dir, sector)
    on_disk: dict[int, Path] | None = None
    build = rebuild or _default_rebuild
    done = 0
    for tic in sorted(pending):
        positions = pending[tic]
        if max_rebuilds is not None and done >= max_rebuilds:
            for i in positions:
                results[i]["detail"] = f"rebuild limit {max_rebuilds} reached"
            continue
        path = files.get(tic)
        if path is None or not path.is_file():
            if on_disk is None:
                on_disk = _tics_on_disk(cfg, sector)
            path = on_disk.get(tic)
        if path is None or not path.is_file():
            for i in positions:
                results[i]["reason"] = "rebuild_failed"
                results[i]["detail"] = "light-curve file not found"
            continue
        done += 1
        if done % REBUILD_LOG_EVERY == 0:
            log.info("recovery.rebuild_progress", rebuilt=done, remaining=len(pending) - done)
        try:
            products = build(path, cfg)
        except Exception as exc:
            log.warning("recovery.rebuild_failed", tic_id=tic, error=repr(exc))
            for i in positions:
                results[i]["reason"] = "rebuild_failed"
                results[i]["detail"] = _short(exc)
            continue
        for i in positions:
            try:
                results[i] = _diagnose_in_star(
                    products, float(moments[i]), float(durations[i]), float(depths[i]), cfg
                )
            except Exception as exc:
                log.warning("recovery.diagnosis_failed", tic_id=tic, error=repr(exc))
                results[i]["reason"] = "rebuild_failed"
                results[i]["detail"] = _short(exc)
        del products


def _sector_from_run(run_dir: RunDir) -> int:
    path = run_dir.sector_path
    if path.is_file():
        try:
            return int(json.loads(path.read_text(encoding="utf-8"))["sector"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    raise ValueError(f"cannot determine the sector of run {run_dir.run_id}")


def _with_diagnosis(misses: pd.DataFrame, results: list[dict[str, Any]]) -> pd.DataFrame:
    base = misses.drop(columns=[c for c in DIAGNOSIS_COLUMNS if c in misses.columns])
    extra = pd.DataFrame(results, columns=list(DIAGNOSIS_COLUMNS), index=base.index)
    extra = extra.astype(dict.fromkeys(NUMERIC_DIAGNOSIS, "float64"))
    return pd.concat([base, extra], axis=1)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    return value


def _fraction(k: int, n: int) -> dict[str, float | int | None]:
    if n <= 0:
        return {
            "n": 0,
            "recovered": 0,
            "fraction": None,
            "err": None,
            "wilson_lo": None,
            "wilson_hi": None,
        }
    f = k / n
    z2 = WILSON_Z**2
    denom = 1.0 + z2 / n
    centre = (f + z2 / (2.0 * n)) / denom
    half = WILSON_Z * math.sqrt(f * (1.0 - f) / n + z2 / (4.0 * n * n)) / denom
    return {
        "n": int(n),
        "recovered": int(k),
        "fraction": f,
        "err": math.sqrt(f * (1.0 - f) / n),
        "wilson_lo": max(0.0, centre - half),
        "wilson_hi": min(1.0, centre + half),
    }


def _sector_listed(text: Any, sector: int) -> bool:
    if not isinstance(text, str):
        return False
    for token in re.split(r"[,\s;]+", text.strip()):
        if not token:
            continue
        if "-" in token:
            lo, _, hi = token.partition("-")
            if lo.isdigit() and hi.isdigit() and int(lo) <= sector <= int(hi):
                return True
        elif token.isdigit() and int(token) == sector:
            return True
    return False


def _read_run_frame(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"recovery input not found: {path}")
    try:
        return pd.read_parquet(path, columns=list(columns))
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{path}: cannot read columns {list(columns)}: {exc}") from exc


def _target_tics(cfg: SoloConfig, sector: int, target_list: pd.DataFrame | None) -> set[int] | None:
    frame = target_list
    if frame is None:
        try:
            from solo.data.bulk import sector_target_list

            frame = sector_target_list(sector, cfg)
        except Exception as exc:
            log.warning("recovery.target_list_unavailable", error=repr(exc))
            return None
    return {int(t) for t in frame["tic_id"].tolist()}


def _not_searched(
    tois: pd.DataFrame,
    stars: pd.DataFrame,
    searched: set[int],
    targets: set[int] | None,
    cfg: SoloConfig,
    sector: int,
) -> pd.DataFrame:
    status_of = dict(
        zip(stars["tic_id"].astype("int64").tolist(), stars["status"].tolist(), strict=True)
    )
    in_sector = tois["tic_id"].isin(status_of.keys()) | tois["sectors"].map(
        lambda text: _sector_listed(text, sector)
    )
    if targets is not None:
        in_sector |= tois["tic_id"].isin(targets)
    candidates = tois[in_sector & ~tois["tic_id"].isin(searched)]
    details: list[str] = []
    on_disk: dict[int, Path] | None = None
    for tic in candidates["tic_id"].astype("int64").tolist():
        status = status_of.get(tic)
        if status == "no_data":
            details.append("no_usable_data")
        elif status is not None:
            details.append("analysis_failed")
        elif targets is not None and tic not in targets:
            details.append("not_in_sector_target_list")
        elif tic in (on_disk := on_disk if on_disk is not None else _tics_on_disk(cfg, sector)):
            details.append("not_in_run")
        else:
            details.append("no_light_curve_file")
    out = candidates[["toi", "tic_id", "tfopwg_disposition", "source", "alerted_utc"]].copy()
    out["reason"] = "star_not_searched"
    out["detail"] = details
    return out.reset_index(drop=True)


def _count_by(values: pd.Series, labels: tuple[str, ...]) -> dict[str, int]:
    counts = {label: 0 for label in labels}
    for label, count in values.value_counts().items():
        counts[str(label)] = int(count)
    return counts


def recover_tois(
    run_dir: RunDir,
    cfg: SoloConfig,
    *,
    known: KnownSources | None = None,
    target_list: pd.DataFrame | None = None,
    rebuild: Rebuild | None = None,
    max_rebuilds: int | None = DEFAULT_MAX_REBUILDS,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    stars = _read_run_frame(run_dir.stars_path, STAR_COLUMNS_READ)
    sector = _run_sector(run_dir, stars)
    events = _read_run_frame(run_dir.events_path, EVENT_COLUMNS_READ)
    verdicts = (
        pd.read_parquet(run_dir.verdicts_path, columns=["event_id", "verdict", "stopped_at"])
        if run_dir.verdicts_path.is_file()
        else None
    )
    if known is not None:
        tois = known.toi
        snapshot = known.snapshots.get("toi")
    else:
        tois = toi_table(cfg)
        snapshot = table_snapshot(cfg, "toi")
    tois = tois.drop_duplicates(["tic_id", "toi"]).reset_index(drop=True)
    ok = stars[stars["status"] == "ok"].drop_duplicates("tic_id")
    searched = {int(t) for t in ok["tic_id"].tolist()}
    targets = _target_tics(cfg, sector, target_list)

    transits = sector_toi_transits(tois, ok, sector)
    matched = match_transits(transits, events, verdicts, cfg)
    diagnosis = diagnose_misses(matched, run_dir, cfg, rebuild=rebuild, max_rebuilds=max_rebuilds)
    table = matched.join(diagnosis[list(DIAGNOSIS_COLUMNS)])
    table["reason"] = table["reason"].fillna("")
    table["detail"] = table["detail"].fillna("")
    not_searched = _not_searched(tois, stars, searched, targets, cfg, sector)
    misses = table[~(table["recovered"] | table["recovered_below_threshold"])]

    recovery_dir = Path(out_dir) if out_dir is not None else run_dir.recovery_dir
    recovery_dir.mkdir(parents=True, exist_ok=True)
    csv_path = recovery_dir / "toi_recovery.csv"
    misses_path = recovery_dir / "misses.csv"
    not_searched_path = recovery_dir / "not_searched.csv"
    json_path = recovery_dir / "toi_recovery.json"
    atomic_write_text(csv_path, table.to_csv(index=False, lineterminator="\n"))
    atomic_write_text(misses_path, misses.to_csv(index=False, lineterminator="\n"))
    atomic_write_text(not_searched_path, not_searched.to_csv(index=False, lineterminator="\n"))

    n_transits = len(table)
    n_recovered = int(table["recovered"].sum())
    n_below = int(table["recovered_below_threshold"].sum())
    recovered_rows = table[table["recovered"]]
    in_sector = _in_sector_count(tois, stars, targets, sector)
    per_toi = table.groupby(["tic_id", "toi"]).agg(n=("recovered", "size"), k=("recovered", "sum"))
    single = per_toi[per_toi["n"] == 1]
    by_disposition: dict[str, Any] = {}
    for label, sub in table.groupby(table["tfopwg_disposition"].replace("", "unknown")):
        by_disposition[str(label)] = _fraction(int(sub["recovered"].sum()), len(sub))
    ratios = recovered_rows["depth_ratio"].to_numpy(dtype="float64")
    ratios = ratios[np.isfinite(ratios)]
    summary: dict[str, Any] = {
        "run_id": run_dir.run_id,
        "sector": sector,
        "n_tois_in_table": len(tois),
        "n_tois_in_sector": in_sector,
        "n_tois_searched": int(tois["tic_id"].isin(searched).sum()),
        "n_tois_not_searched": len(not_searched),
        "not_searched_by_detail": _count_by(
            not_searched["detail"],
            (
                "not_in_sector_target_list",
                "no_light_curve_file",
                "not_in_run",
                "analysis_failed",
                "no_usable_data",
            ),
        ),
        "n_tois_with_transits": len(per_toi),
        "n_tois_recovered": int((per_toi["k"] > 0).sum()),
        "n_transits": n_transits,
        "n_recovered": n_recovered,
        "recovered_fraction": n_recovered / n_transits if n_transits else None,
        "recovered_fraction_stats": _fraction(n_recovered, n_transits),
        "n_below_threshold": n_below,
        "n_missed": len(misses),
        "misses_by_reason": _count_by(misses["reason"], MISS_REASONS),
        "by_disposition": by_disposition,
        "single_transit": _fraction(int(single["k"].sum()), len(single)),
        "recovered_by_verdict": _count_by(recovered_rows["verdict"], VERDICT_LABELS),
        "median_depth_ratio": float(np.median(ratios)) if ratios.size else None,
        "toi_snapshot": snapshot.as_dict() if snapshot is not None else None,
        "files": {
            "csv": csv_path,
            "misses": misses_path,
            "not_searched": not_searched_path,
            "json": json_path,
        },
    }
    summary = _json_safe(summary)
    atomic_write_text(json_path, json.dumps(summary, indent=1, sort_keys=True, allow_nan=False))
    log.info(
        "recovery.done",
        run_id=run_dir.run_id,
        n_transits=n_transits,
        n_recovered=n_recovered,
        n_below_threshold=n_below,
        n_missed=len(misses),
    )
    return summary


def _in_sector_count(
    tois: pd.DataFrame, stars: pd.DataFrame, targets: set[int] | None, sector: int
) -> int:
    mask = tois["tic_id"].isin(stars["tic_id"].astype("int64").tolist()) | tois["sectors"].map(
        lambda text: _sector_listed(text, sector)
    )
    if targets is not None:
        mask |= tois["tic_id"].isin(targets)
    return int(mask.sum())


def _run_sector(run_dir: RunDir, stars: pd.DataFrame) -> int:
    values = stars["sector"].dropna()
    if len(values):
        return int(values.iloc[0])
    return _sector_from_run(run_dir)
