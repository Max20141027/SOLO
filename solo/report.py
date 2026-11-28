from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solo.config import SoloConfig
from solo.data.cache import DataRootUnavailable
from solo.data.guard import as_drive_error
from solo.io.atomic import atomic_write_text
from solo.io.rundir import RunDir
from solo.jobs import JobRunner
from solo.logging import get_logger
from solo.run_record import RECORD_FILE, run_record, run_record_text
from solo.stages.s4_vetting.cascade import (
    LEAD_SNR_MARGIN,
    LEAD_STATUS_TESTS,
    SUPPLEMENTARY_HARD_TESTS,
    SUPPLEMENTARY_TIERS,
    TEST_SPECS,
    lead_clean,
    lead_grade,
)
from solo.stages.s4_vetting.tier0 import RJUP_PER_RSUN
from solo.vet import (
    KNOWN_DIR_NAME,
    KNOWN_PROVENANCE_NAME,
    STAGE_ORDER,
    VET_STATE_NAME,
    run_search_config,
)

log = get_logger(__name__)

__all__ = ["TOP_FIGURES", "build_summary", "write_report"]

TOP_FIGURES = 20
SECTOR_JOB = "sector"
LEVEL1_KEYS = (
    "dbic_u_v",
    "dbic_v_trap",
    "dbic_gauss_trap",
    "dbic_flat_trap",
    "dbic_step_trap",
    "dbic_ramp_trap",
    "dbic_edge_ramp_trap",
    "trap_depth_ppm",
    "trap_duration_h",
    "trap_ingress_frac",
    "sigma_ppm",
)
LEVEL2_KEYS = (
    "lnbf_transit_flat",
    "lnbf_transit_v",
    "lnbf_transit_gauss",
    "k_median",
    "b_median",
    "duration_h_median",
    "period_d_median",
    "logz_err",
)
PERIODIC_KEYS = (
    "would_detect",
    "reason",
    "tls_period",
    "tls_sde",
    "tls_n_transits_observed",
    "bls_period",
    "bls_snr",
    "event_in_solution",
    "sde_above_threshold",
    "enough_transits",
)
STAR_KEYS = ("tmag", "camera", "ccd", "ra_deg", "dec_deg", "teff_k", "radius_rsun", "crowdsap")
FLAG_KEYS = (
    "spoc_tce",
    "spoc_tce_planet",
    "spoc_tce_dt_d",
    "spoc_tce_period_d",
    "qlp_public",
    "toi_at_time",
    "toi_id",
    "toi_disposition",
    "toi_alerted_utc",
)
EVENT_KEYS = (
    "event_id",
    "tic_id",
    "sector",
    "rank_in_star",
    "t0",
    "t0_err",
    "duration_h",
    "depth_ppm",
    "depth_err_ppm",
    "snr_white",
    "snr_emp",
    "dlogl",
    "template_family",
    "ingress_frac",
    "coverage_frac",
    "partial",
    "gap_adjacent",
    "nearest_gap_h",
    "nearest_dump_h",
    "scale_band_lo_h",
    "scale_band_hi_h",
    "detrend_iteration",
)
VERDICT_KEYS = ("verdict", "stopped_at", "n_fail", "n_uncertain", "n_known", "reasons")
CALIBRATION_KEYS = (
    "n_stars",
    "stat",
    "target_fa_per_star",
    "current_threshold",
    "recommended_threshold",
    "fa_at_current",
    "n_real_above_current",
    "n_inverted_above_current",
    "purity_at_current",
    "recommended_by_scale_band",
)
METRIC_COLUMNS = {
    "psf_min_required_depth": ("neighbours", "psf_min_required_depth"),
    "bkg_dflux": ("bkg_excursion", "dFLUX"),
    "bkg_dbkg": ("bkg_excursion", "dBKG"),
    "bkg_zbkg": ("bkg_excursion", "zBKG"),
    "bkg_ratio": ("bkg_excursion", "r"),
    "bkg_reason": ("bkg_excursion", "reason"),
    "sap_depth_ppm": ("sap_concordance", "depth_sap_ppm"),
    "pdcsap_depth_ppm": ("sap_concordance", "depth_pdcsap_ppm"),
    "sap_pdcsap_ratio": ("sap_concordance", "ratio"),
    "sap_reason": ("sap_concordance", "reason"),
    "variability_ratio": ("variability", "ratio"),
    "variability_global_ratio": ("variability", "global_ratio"),
    "variability_event_rank": ("variability", "event_rank"),
    "asteroid_background_sep_arcsec": ("asteroid", "nearest_background_sep_arcsec"),
}
METRIC_TESTS = frozenset(test for test, _ in METRIC_COLUMNS.values())
RECOVERY_DROPPED = frozenset({"files", "curve"})
HARD_TESTS = {spec.name: spec.tier for spec in TEST_SPECS if spec.hard} | {
    name: SUPPLEMENTARY_TIERS[name] for name in SUPPLEMENTARY_HARD_TESTS
}
TEST_TIER = {spec.name: spec.tier for spec in TEST_SPECS} | SUPPLEMENTARY_TIERS
TEST_ORDER = [spec.name for spec in TEST_SPECS] + [
    name for name in SUPPLEMENTARY_TIERS if name not in {spec.name for spec in TEST_SPECS}
]


def _clean(value: Any) -> Any:
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return value
    if isinstance(value, Mapping):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, np.ndarray | list | tuple | set | frozenset):
        return [_clean(item) for item in (sorted(value) if isinstance(value, set) else value)]
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("report.json_unreadable", path=str(path), error=str(exc))
        return None
    return raw if isinstance(raw, dict) else None


def _rules_tag(vetting: pd.DataFrame | None) -> str:
    if vetting is None or "rules_tag" not in vetting.columns:
        return ""
    tags = sorted({str(tag) for tag in vetting["rules_tag"].dropna() if str(tag)})
    if len(tags) > 1:
        raise ValueError(f"the vetting table mixes results from different rule versions: {tags}")
    return tags[0] if tags else ""


def _read_frame(path: Path, columns: Sequence[str] | None = None) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return pd.read_parquet(path, columns=list(columns) if columns is not None else None)
    except (KeyError, ValueError):
        return pd.read_parquet(path)


def _load_dict(text: Any) -> dict[str, Any]:
    if not isinstance(text, str) or not text:
        return {}
    try:
        loaded = json.loads(text)
    except ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _above_threshold(frame: pd.DataFrame) -> pd.DataFrame:
    if "above_threshold" not in frame.columns:
        return frame
    return frame[frame["above_threshold"].fillna(False).astype(bool)].reset_index(drop=True)


def _events_frame(run_dir: RunDir) -> pd.DataFrame:
    path = run_dir.enriched_events_path
    if not path.is_file():
        path = run_dir.events_path
    frame = _read_frame(path)
    if frame is None:
        raise FileNotFoundError(
            f"{run_dir.events_path} not found; run the sector search for this run first"
        )
    return _above_threshold(frame)


def _counts_by_test(rows: pd.DataFrame) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    if rows.empty:
        return out
    grouped = rows.groupby(["test", "status"]).size().reset_index(name="n")
    for test, status, count in zip(grouped["test"], grouped["status"], grouped["n"], strict=True):
        out.setdefault(str(test), {})[str(status)] = int(count)
    return {name: out[name] for name in TEST_ORDER if name in out} | {
        name: out[name] for name in out if name not in TEST_ORDER
    }


def _near_edge_count(rows: pd.DataFrame) -> int:
    if rows.empty or "note" not in rows.columns:
        return 0
    pixel = rows["test"].isin(["centroid", "pixel_blur"]) & (rows["status"] == "uncertain")
    near = rows["note"].astype(str).str.contains("of a data gap or of the data edge", regex=False)
    return int((pixel & near).sum())


def _first_hard_tier(vetting: pd.DataFrame) -> dict[str, int]:
    failed = vetting[(vetting["status"] == "fail") & vetting["test"].isin(list(HARD_TESTS))]
    tiers: dict[str, int] = {}
    for event_id, test in zip(failed["event_id"], failed["test"], strict=True):
        tier = HARD_TESTS[str(test)]
        key = str(event_id)
        if key not in tiers or tier < tiers[key]:
            tiers[key] = tier
    return tiers


def _vet_state(run_dir: RunDir) -> dict[str, Any]:
    return _read_json(run_dir.root / VET_STATE_NAME) or {}


def _stage_clock(run_dir: RunDir) -> dict[str, dict[str, Any]]:
    if not run_dir.jobs_path.is_file():
        return {}
    clock: dict[str, dict[str, Any]] = {}
    try:
        with JobRunner(run_dir.jobs_path, workers=1) as runner:
            for job_id in (SECTOR_JOB, *STAGE_ORDER):
                try:
                    status = runner.status(job_id)
                except LookupError:
                    continue
                clock[job_id] = {
                    "wall_s": round(float(status.elapsed_s), 1),
                    "compute_s": round(float(status.compute_s), 1),
                    "total": int(status.total),
                    "done": int(status.done),
                    "failed": int(status.failed),
                    "pending": int(status.pending),
                }
    except (sqlite3.Error, OSError, ValueError) as exc:
        log.warning("report.jobs_unreadable", path=str(run_dir.jobs_path), error=str(exc))
    return clock


def _star_counts(run_dir: RunDir, stars: pd.DataFrame | None) -> dict[str, int]:
    sector_json = _read_json(run_dir.sector_path) or {}
    n_items = sector_json.get("n_items")
    if stars is None or stars.empty:
        return {
            "n_targets": int(n_items) if isinstance(n_items, int) else 0,
            "n_processed": 0,
            "n_failed": 0,
            "n_no_data": 0,
        }
    status = (
        stars["status"].fillna("")
        if "status" in stars.columns
        else pd.Series("ok", index=stars.index)
    )
    return {
        "n_targets": int(n_items) if isinstance(n_items, int) else len(stars),
        "n_processed": int((status == "ok").sum()),
        "n_failed": int((status == "failed").sum()),
        "n_no_data": int((status == "no_data").sum()),
    }


def _calibration_block(run_dir: RunDir) -> dict[str, Any] | None:
    raw = _read_json(run_dir.calibration_dir / "calibration.json")
    if raw is None:
        return None
    return {key: _clean(raw[key]) for key in CALIBRATION_KEYS if key in raw}


def _recovery_block(run_dir: RunDir) -> dict[str, Any] | None:
    raw = _read_json(run_dir.recovery_dir / "toi_recovery.json")
    if raw is None:
        return None
    return {key: _clean(value) for key, value in raw.items() if key not in RECOVERY_DROPPED}


def _known_block(run_dir: RunDir) -> dict[str, Any] | None:
    return _read_json(run_dir.root / KNOWN_DIR_NAME / KNOWN_PROVENANCE_NAME)


def _config_hash(run_dir: RunDir, cfg: SoloConfig) -> str:
    record = _read_json(run_dir.provenance_path) or {}
    value = record.get("config_hash")
    return str(value) if value else cfg.hash()


def _sector_of(run_dir: RunDir, events: pd.DataFrame, stars: pd.DataFrame | None) -> int | None:
    if not events.empty:
        return int(events["sector"].iloc[0])
    if stars is not None and not stars.empty and "sector" in stars.columns:
        return int(stars["sector"].dropna().iloc[0])
    value = (_read_json(run_dir.sector_path) or {}).get("sector")
    return int(value) if isinstance(value, int) else None


def _tier_survivors(n_events: int, vetting: pd.DataFrame, reached: int | None) -> dict[str, int]:
    first = _first_hard_tier(vetting)
    top = max(TEST_TIER.values()) if reached is None else reached
    alive: dict[str, int] = {}
    for tier in range(0, top + 1):
        rejected = sum(1 for value in first.values() if value <= tier)
        alive[str(tier)] = n_events - rejected
    return alive


def build_summary(run_dir: RunDir, cfg: SoloConfig) -> dict[str, Any]:
    search_cfg = run_search_config(run_dir, cfg)
    events = _events_frame(run_dir)
    stars = _read_frame(run_dir.stars_path)
    verdicts = _read_frame(run_dir.verdicts_path)
    vetting = _read_frame(run_dir.vetting_path, ["event_id", "tier", "test", "status", "rules_tag"])
    flags = _read_frame(run_dir.flags_path)
    state = _vet_state(run_dir)
    n_raw = len(events)
    summary: dict[str, Any] = {
        "run_id": run_dir.run_id,
        "sector": _sector_of(run_dir, events, stars),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_hash": _config_hash(run_dir, cfg),
        "snr_threshold": float(search_cfg.search.snr_threshold),
        "n_raw_events": n_raw,
    }
    summary.update(_star_counts(run_dir, stars))
    vetted = verdicts is not None and vetting is not None
    summary["vetted"] = bool(vetted)
    labels: Counter[str] = Counter()
    rejected_by_test: Counter[str] = Counter()
    if verdicts is not None:
        labels.update(str(v) for v in verdicts["verdict"])
        stopped = verdicts.loc[verdicts["verdict"] == "rejected", "stopped_at"]
        rejected_by_test.update(str(v) for v in stopped.dropna())
    n_rejected = labels.get("rejected", 0)
    n_known = labels.get("known", 0)
    n_survivors = labels.get("survivor", 0)
    summary["n_rejected_by_test"] = {
        name: rejected_by_test[name] for name in TEST_ORDER if name in rejected_by_test
    }
    summary["n_rejected"] = n_rejected
    summary["n_survivors"] = n_survivors
    summary["n_known"] = n_known
    summary["kill_fraction"] = n_rejected / n_raw if n_raw else None
    summary["kill_fraction_incl_known"] = (n_rejected + n_known) / n_raw if n_raw else None
    reached = state.get("reached_tier")
    summary["tier_survivors"] = (
        _tier_survivors(n_raw, vetting, int(reached) if isinstance(reached, int) else None)
        if vetting is not None
        else {}
    )
    summary["test_status_counts"] = _counts_by_test(vetting) if vetting is not None else {}
    summary["n_pixel_uncertain_near_edge"] = _near_edge_count(vetting) if vetting is not None else 0
    caps = state.get("caps") or {}
    summary["caps"] = _clean(caps)
    summary["caps_hit"] = {
        stage: _clean(info)
        for stage, info in caps.items()
        if isinstance(info, Mapping) and int(info.get("dropped", 0) or 0) > 0
    }
    spoc = flagged_toi = novel = 0
    if flags is not None and not flags.empty:
        spoc = int(flags["spoc_tce"].fillna(False).astype(bool).sum())
        flagged_toi = int(flags["toi_at_time"].fillna(False).astype(bool).sum())
        survivor_ids = (
            set(verdicts.loc[verdicts["verdict"] == "survivor", "event_id"])
            if verdicts is not None
            else set()
        )
        spoc_ids = set(flags.loc[flags["spoc_tce"].fillna(False).astype(bool), "event_id"])
        novel = len(survivor_ids - spoc_ids)
    summary["n_spoc_tce_flagged"] = spoc
    summary["n_toi_at_time"] = flagged_toi
    summary["n_novel_survivors"] = novel
    summary["calibration"] = _calibration_block(run_dir)
    summary["recovery"] = _recovery_block(run_dir)
    summary["stage_wall_clock"] = _stage_clock(run_dir)
    summary["rules_tag"] = _rules_tag(vetting)
    summary["vetting_run"] = (
        {
            key: _clean(state.get(key))
            for key in (
                "rules_version",
                "rules_tag",
                "max_tier",
                "vet_all",
                "reached_tier",
                "completed_stages",
                "paused",
                "pause_kind",
                "pause_reason",
                "missing_tables",
                "n_missing_tier0",
                "search_sections_differing",
                "started_at",
                "updated_at",
            )
        }
        if state
        else None
    )
    summary["known_tables"] = _clean(_known_block(run_dir))
    return summary


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(key): value for key, value in row.items()} for row in frame.to_dict("records")]


def _flatten(prefix: str, values: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    return {f"{prefix}{key}": values.get(key) for key in keys}


def _event_rows(run_dir: RunDir) -> pd.DataFrame:
    events = _events_frame(run_dir)
    stars = _read_frame(run_dir.stars_path)
    verdicts = _read_frame(run_dir.verdicts_path)
    vetting = _read_frame(run_dir.vetting_path, ["event_id", "tier", "test", "status", "metrics"])
    flags = _read_frame(run_dir.flags_path)
    star_lookup: dict[int, dict[str, Any]] = {}
    if stars is not None and not stars.empty:
        wanted = [key for key in STAR_KEYS if key in stars.columns]
        star_lookup = {
            int(row["tic_id"]): {key: row[key] for key in wanted}
            for row in _records(stars.drop_duplicates("tic_id"))
        }
    verdict_lookup: dict[str, dict[str, Any]] = {}
    if verdicts is not None:
        for verdict_row in _records(verdicts):
            reasons = _load_list(verdict_row.get("reasons"))
            verdict_row["reasons"] = "; ".join(reasons)
            verdict_lookup[str(verdict_row["event_id"])] = verdict_row
    flag_lookup: dict[str, dict[str, Any]] = {}
    if flags is not None:
        flag_lookup = {str(row["event_id"]): row for row in _records(flags)}
    status_lookup: dict[str, dict[str, str]] = {}
    metric_lookup: dict[str, dict[str, Any]] = {}
    test_columns: list[str] = []
    if vetting is not None and not vetting.empty:
        unique = vetting.drop_duplicates(["event_id", "test"], keep="last")
        present = set(unique["test"].astype(str))
        test_columns = [name for name in TEST_ORDER if name in present] + sorted(
            present - set(TEST_ORDER)
        )
        for event_id, test, status in zip(
            unique["event_id"], unique["test"], unique["status"], strict=True
        ):
            status_lookup.setdefault(str(event_id), {})[str(test)] = str(status)
        if "metrics" in unique.columns:
            measured = unique[unique["test"].isin(list(METRIC_TESTS))]
            for event_id, test, text in zip(
                measured["event_id"], measured["test"], measured["metrics"], strict=True
            ):
                values = _load_dict(text)
                found = metric_lookup.setdefault(str(event_id), {})
                for column, (source, key) in METRIC_COLUMNS.items():
                    if source == test:
                        found[column] = values.get(key)
    rows: list[dict[str, Any]] = []
    for record in _records(events):
        event_id = str(record["event_id"])
        row: dict[str, Any] = {key: record.get(key) for key in EVENT_KEYS}
        star = star_lookup.get(int(record["tic_id"]), {})
        row.update({key: star.get(key) for key in STAR_KEYS})
        verdict = verdict_lookup.get(event_id, {})
        row.update({key: verdict.get(key) for key in VERDICT_KEYS})
        flag = flag_lookup.get(event_id, {})
        row.update({key: flag.get(key) for key in FLAG_KEYS})
        statuses = status_lookup.get(event_id, {})
        row.update({f"status_{name}": statuses.get(name, "") for name in test_columns})
        measured_values = metric_lookup.get(event_id, {})
        row.update({column: measured_values.get(column) for column in METRIC_COLUMNS})
        row.update(_flatten("l1_", _load_dict(record.get("level1_shape")), LEVEL1_KEYS))
        row.update(_flatten("l2_", _load_dict(record.get("level2_evidence")), LEVEL2_KEYS))
        row.update(_flatten("periodic_", _load_dict(record.get("periodic")), PERIODIC_KEYS))
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = noise_columns(
        frame, _read_frame(run_dir.events_inverted_path, ["tic_id", "t0", "snr_emp"])
    )
    return frame.sort_values(["snr_emp", "event_id"], ascending=[False, True]).reset_index(
        drop=True
    )


def _load_list(text: Any) -> list[str]:
    if not isinstance(text, str) or not text:
        return []
    try:
        loaded = json.loads(text)
    except ValueError:
        return [text]
    return [str(item) for item in loaded] if isinstance(loaded, list) else [str(loaded)]


def _csv_text(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, lineterminator="\n", float_format="%.8g")


def _star_file(run_dir: RunDir, cfg: SoloConfig, tic_id: int, sector: int) -> Path | None:
    subset = _read_frame(run_dir.manifest_subset_path)
    if subset is not None and {"path", "tic_id", "sector"} <= set(subset.columns):
        match = subset[(subset["tic_id"] == tic_id) & (subset["sector"] == sector)]
        for path in match["path"]:
            if Path(str(path)).is_file():
                return Path(str(path))
    stars = _read_frame(run_dir.stars_path)
    if stars is not None and "file_name" in stars.columns:
        names = stars.loc[stars["tic_id"] == tic_id, "file_name"].dropna()
        for name in names:
            candidate = cfg.data.root / "cache" / "bulk" / f"s{sector:04d}" / str(name)
            if candidate.is_file():
                return candidate
    return None


def _write_figures(
    run_dir: RunDir, cfg: SoloConfig, survivors: pd.DataFrame, limit: int
) -> list[Path]:
    from solo.io.records import read_events
    from solo.models import EventRecord
    from solo.plotting import plot_lightcurve_with_events
    from solo.sector import analyze_star
    from solo.stages.s4_vetting.context import detrend_for_event

    path = run_dir.enriched_events_path
    if not path.is_file():
        path = run_dir.events_path
    by_star: dict[tuple[int, int], list[EventRecord]] = {}
    for stored in read_events(path):
        if stored.above_threshold:
            by_star.setdefault((stored.tic_id, stored.sector), []).append(stored)
    search_cfg = run_search_config(run_dir, cfg)
    written: list[Path] = []
    cache: dict[tuple[int, int], Any] = {}
    for row in _records(survivors.head(limit)):
        key = (int(row["tic_id"]), int(row["sector"]))
        event = next((e for e in by_star.get(key, []) if e.event_id == row["event_id"]), None)
        if event is None:
            continue
        try:
            if key not in cache:
                fits_path = _star_file(run_dir, cfg, key[0], key[1])
                if fits_path is None:
                    raise FileNotFoundError(f"light-curve file of TIC {key[0]} is not on disk")
                cache[key] = analyze_star(
                    fits_path, search_cfg, run_id=run_dir.run_id, level1=False
                )
            products = cache[key]
            det = detrend_for_event(event, list(products.detrends))
            others = [e for e in by_star[key] if e.event_id != event.event_id]
            target = run_dir.figure_path(event.event_id)
            plot_lightcurve_with_events(
                products.lc,
                det,
                [event, *others],
                target,
                title=(
                    f"TIC {event.tic_id} sector {event.sector} {event.event_id}: "
                    f"{row.get('verdict')} (SNR {event.snr_emp:.1f})"
                ),
            )
            written.append(target)
        except DataRootUnavailable:
            raise
        except Exception as exc:
            lost = as_drive_error(cfg, exc, action=f"write the figures of run {run_dir.run_id}")
            if lost is not None:
                raise lost from exc
            log.warning(
                "report.figure_failed",
                event_id=str(row["event_id"]),
                error=f"{type(exc).__name__}: {exc}",
            )
    return written


PROMISING_SNR_MARGIN = LEAD_SNR_MARGIN
PROMISING_NOISE_RATIO = 1.25
PROMISING_BUMP_FRACTION = 0.5
NEARBY_BUMP_D = 0.5
PROMISING_COLUMNS = (
    "rank",
    "event_id",
    "tic_id",
    "t0",
    "duration_h",
    "depth_ppm",
    "snr_emp",
    "grade",
    "rp_min_rjup",
    "rp_min_rearth",
    "tmag",
    "trap_ingress_frac",
    "dbic_u_v",
    "psf_min_required_depth",
    "centroid",
    "caveats",
    "description",
)
GRADE_SENTENCES = {
    "A": "Grade A: the pixel images or the neighbour check make a blend with a nearby star unlikely.",
    "B": "Grade B: a blend with a nearby star has not been ruled out.",
}
UNCERTAIN_CAVEATS = {
    "systematics_window": "close to a data dump or other spacecraft pause",
    "flare_artifact": "a flare might explain part of it",
}
REARTH_PER_RSUN = 6.957e8 / 6.3781e6
SMALL_PLANET_RJUP = 0.6
MAX_PROMISING_IN_SUMMARY = 10


def _flag_is_true(value: Any) -> bool:
    return isinstance(value, bool | np.bool_) and bool(value)


def _number_or_zero(value: Any) -> float:
    if value is None:
        return 0.0
    number = float(value)
    return 0.0 if math.isnan(number) else number


def noise_columns(events: pd.DataFrame, inverted: pd.DataFrame | None) -> pd.DataFrame:
    star_noise: list[float] = []
    nearby: list[float] = []
    groups: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if inverted is not None and not inverted.empty:
        for tic, part in inverted.groupby("tic_id"):
            groups[int(str(tic))] = (
                part["t0"].to_numpy(dtype=float),
                part["snr_emp"].to_numpy(dtype=float),
            )
    for tic, t0 in zip(events["tic_id"], events["t0"], strict=True):
        times, snrs = groups.get(int(tic), (np.empty(0), np.empty(0)))
        star_noise.append(float(snrs.max()) if snrs.size else 0.0)
        near = np.abs(times - float(t0)) <= NEARBY_BUMP_D
        nearby.append(float(snrs[near].max()) if near.any() else 0.0)
    out = events.copy()
    out["star_noise_snr"] = star_noise
    out["nearby_bump_snr"] = nearby
    return out


def _clean_text(value: Any) -> str:
    return "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _pixel_caveat(status: str) -> str | None:
    if status == "pass":
        return None
    return (
        "the pixel check was not clear" if status == "uncertain" else "the pixel check was not run"
    )


def _promising_row(row: Mapping[str, Any], cfg: SoloConfig) -> dict[str, Any] | None:
    if _clean_text(row.get("verdict")) != "survivor":
        return None
    if _flag_is_true(row.get("spoc_tce")) or _flag_is_true(row.get("toi_at_time")):
        return None
    if _flag_is_true(row.get("qlp_public")):
        return None
    snr = float(row.get("snr_emp") or 0.0)
    if snr < cfg.search.snr_threshold + PROMISING_SNR_MARGIN:
        return None
    noise = _number_or_zero(row.get("star_noise_snr"))
    if noise > 0.0 and snr < PROMISING_NOISE_RATIO * noise:
        return None
    if _number_or_zero(row.get("nearby_bump_snr")) >= PROMISING_BUMP_FRACTION * snr:
        return None
    statuses = {test: _clean_text(row.get(f"status_{test}")) for test in LEAD_STATUS_TESTS}
    ingress = _optional_float(row.get("l1_trap_ingress_frac"))
    dbic = _optional_float(row.get("l1_dbic_u_v"))
    if not lead_clean(
        statuses,
        ingress_frac=ingress,
        dbic_u_v=dbic,
        radius_rsun=row.get("radius_rsun"),
        depth_ppm=row.get("depth_ppm"),
        coverage_frac=row.get("coverage_frac"),
    ):
        return None
    required = _optional_float(row.get("psf_min_required_depth"))
    grade = lead_grade(statuses["centroid"], statuses["neighbours"], required)
    caveats: list[str] = []
    if _flag_is_true(row.get("partial")):
        caveats.append("partly covered by a data gap")
    elif _flag_is_true(row.get("gap_adjacent")):
        caveats.append("close to a data gap")
    if _flag_is_true(row.get("periodic_would_detect")):
        caveats.append("a periodic search might also see it")
    for test, text in UNCERTAIN_CAVEATS.items():
        if statuses[test] == "uncertain":
            caveats.append(text)
    pixel = _pixel_caveat(statuses["centroid"])
    if pixel is not None:
        caveats.append(pixel)
    depth_ppm = float(row.get("depth_ppm") or 0.0)
    radius = float(row["radius_rsun"])
    fraction = math.sqrt(max(depth_ppm, 0.0) / 1.0e6)
    out = {
        "event_id": str(row["event_id"]),
        "tic_id": int(row["tic_id"]),
        "t0": float(row["t0"]),
        "duration_h": float(row["duration_h"]),
        "depth_ppm": depth_ppm,
        "snr_emp": snr,
        "grade": grade,
        "rp_min_rjup": radius * fraction * RJUP_PER_RSUN,
        "rp_min_rearth": radius * fraction * REARTH_PER_RSUN,
        "tmag": row.get("tmag"),
        "trap_ingress_frac": ingress,
        "dbic_u_v": dbic,
        "psf_min_required_depth": required,
        "centroid": statuses["centroid"],
        "caveats": "; ".join(caveats),
    }
    out["description"] = candidate_sentence(out)
    return out


def candidate_sentence(row: Mapping[str, Any]) -> str:
    text = (
        f"TIC {int(row['tic_id'])}: a {float(row['duration_h']):.1f}-hour dip of "
        f"{float(row['depth_ppm']):,.0f} ppm at BTJD {float(row['t0']):.2f}, "
        f"signal-to-noise {float(row['snr_emp']):.0f}. NASA's pipeline did not flag it."
    )
    rjup, rearth = row.get("rp_min_rjup"), row.get("rp_min_rearth")
    if rjup is not None and rearth is not None and not math.isnan(float(rjup)):
        if float(rjup) < SMALL_PLANET_RJUP:
            text += f" If it is a planet it is at least about {float(rearth):.1f} Earth radii."
        else:
            text += f" If it is a planet it is at least about {float(rjup):.1f} Jupiter radii."
    grade = _clean_text(row.get("grade"))
    if grade in GRADE_SENTENCES:
        text += f" {GRADE_SENTENCES[grade]}"
    caveats = _clean_text(row.get("caveats"))
    text += f" Caveats: {caveats}." if caveats else " No caveats from the automatic checks."
    return text


def promising_candidates(table: pd.DataFrame, cfg: SoloConfig) -> pd.DataFrame:
    rows = []
    if not table.empty:
        for record in _records(table):
            candidate = _promising_row(record, cfg)
            if candidate is not None:
                rows.append(candidate)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=list(PROMISING_COLUMNS))
    frame = frame.sort_values(["snr_emp", "event_id"], ascending=[False, True]).reset_index(
        drop=True
    )
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    return frame[list(PROMISING_COLUMNS)]


def promising_for_run(run_dir: RunDir, cfg: SoloConfig) -> pd.DataFrame:
    return promising_candidates(_event_rows(run_dir), cfg)


def write_report(
    run_dir: RunDir,
    cfg: SoloConfig,
    *,
    figures: bool = True,
    max_figures: int = TOP_FIGURES,
) -> dict[str, Path]:
    summary = build_summary(run_dir, cfg)
    table = _event_rows(run_dir)
    if table.empty:
        survivors = table
    else:
        keep = table["verdict"].isin(["survivor", "known"])
        survivors = table[keep].reset_index(drop=True)
        survivors.insert(0, "rank", np.arange(1, len(survivors) + 1))
    events_path = run_dir.root / "events_table.csv"
    survivors_path = run_dir.root / "survivors.csv"
    promising = promising_candidates(table, cfg)
    promising_path = run_dir.root / "promising.csv"
    atomic_write_text(events_path, _csv_text(table))
    atomic_write_text(survivors_path, _csv_text(survivors))
    atomic_write_text(promising_path, _csv_text(promising))
    record_path = run_dir.root / RECORD_FILE
    atomic_write_text(record_path, run_record_text(run_record(run_dir)))
    written: list[Path] = []
    stopped: DataRootUnavailable | None = None
    if figures and not survivors.empty:
        top = survivors[survivors["verdict"] == "survivor"]
        try:
            written = _write_figures(run_dir, cfg, top, max_figures)
        except DataRootUnavailable as exc:
            stopped = exc
            log.error("report.figures_stopped", run_id=run_dir.run_id, error=str(exc))
    summary["n_promising"] = len(promising)
    summary["promising"] = _records(promising.head(MAX_PROMISING_IN_SUMMARY))
    summary["n_figures"] = len(written)
    summary["figures_stopped"] = None if stopped is None else str(stopped)
    atomic_write_text(
        run_dir.summary_path,
        json.dumps(_clean(summary), indent=2, allow_nan=False) + "\n",
    )
    if stopped is not None:
        raise stopped
    log.info(
        "report.written",
        run_id=run_dir.run_id,
        n_events=len(table),
        n_survivors=summary["n_survivors"],
        n_figures=len(written),
    )
    return {
        "summary": run_dir.summary_path,
        "events_table": events_path,
        "survivors": survivors_path,
        "promising": promising_path,
        "run_record": record_path,
        "figures": run_dir.figures_dir,
    }
