from __future__ import annotations

import json
import math
import re
import traceback
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solo.jobs import spawn_context
from solo.logging import get_logger
from solo.ml.crosscheck import (
    QLP_DEFAULTS,
    catalogue_tags,
    independent_depth,
    qlp_path,
    qlp_verdict,
)
from solo.ml.diplength import measure_dip
from solo.ml.features import design_matrix, event_feature_rows
from solo.ml.lcfeatures import LC_FEATURES, file_lc_features, read_lc
from solo.ml.windows import N_GLOBAL, N_LOCAL, star_windows

log = get_logger(__name__)

__all__ = [
    "ML_FILE",
    "ML_HEALTH_FILE",
    "MlModels",
    "cluster_pileups",
    "decide",
    "load_models",
    "model_choices",
    "model_dir",
    "models_folder",
    "rank_run",
    "reason_phrases",
    "remember_run_model",
    "run_model",
    "summary_lines",
    "veto_for",
]

ML_FILE = "s4_ml.parquet"
ML_HEALTH_FILE = "ml_health.json"
META_FILE = "ml_meta.json"
RUN_MODEL_FILE = "ml_model.json"
CHOICE_GLOB = "ml_model_*.json"
BASE_ID = "base"
BASE_NAME = "Base"
BUNDLED_DIR = Path(__file__).resolve().parent / "models"
ID_OK = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,39}$")
TOP_SHARE = 0.95
CLIP = 5.0
TABLE_ROWS = 20
TEST_WORDS = {
    "systematics_window": "spacecraft glitch timing",
    "shape": "dip shape",
    "depth_radius": "depth vs star size",
    "flare_artifact": "star flare",
    "secondary": "second eclipse",
    "sector_coincidence": "other stars dipping at the same time",
    "codip": "same dip in nearby stars on the chip",
    "flux_recovery": "raw vs cleaned light",
    "known_object": "already a catalogued object",
    "stellar_companion": "companion star",
    "neighbour_leak": "light leak from a nearby star",
}
ALWAYS_VETOES = ("codip", "known_object", "stellar_companion", "neighbour_leak")
GLITCH_VETO = "sector_coincidence"
DEFAULT_VETO_MODE = "all"
VETO_MODES = ("soft", "all", "none")
CLUSTER_VETO = "time_cluster"
CLUSTER_DEFAULTS = {"enabled": True, "window_h": 2.0, "min_score": 0.9, "p_max": 0.001}
QLP_VETO = "qlp_crosscheck"
LENGTH_RATIO = 2.0
WINDOW_CACHE = "s4_ml_windows.npz"
WINDOW_KEYS = ("t0", "duration_h", "depth_ppm", "scale_band_lo_h", "scale_band_hi_h")
EVENT_WORDS = {
    "duration_h": "dip length",
    "depth_ppm": "dip depth",
    "depth_err_ppm": "depth uncertainty",
    "snr_white": "how clearly the dip stands out",
    "snr_emp": "how clearly the dip stands out",
    "dlogl": "how clearly the dip stands out",
    "ingress_frac": "sharpness of the dip edges",
    "coverage_frac": "data coverage of the dip",
    "partial": "data gap near the dip",
    "gap_adjacent": "data gap near the dip",
    "nearest_gap_h": "data gap near the dip",
    "nearest_dump_h": "thruster firing near the dip",
    "rank_in_star": "other dips on the same star",
    "scale_band_lo_h": "search time scale",
    "scale_band_hi_h": "search time scale",
    "detrend_iteration": "cleaning pass",
    "family_box": "best-fitting dip shape",
    "family_comet": "best-fitting dip shape",
    "lc__sap_pdc_ratio": "raw vs cleaned dip depth",
    "lc__raw_over_sap": "sky background subtraction",
    "lc__bkg_rise_frac": "sky background subtraction",
    "lc__pointing_mpx": "spacecraft pointing wobble",
    "lc__pointing_z": "spacecraft pointing wobble",
    "lc__stray_frac": "stray light flags",
    "lc__flagged_frac": "stray light flags",
}
STATUS_WORDS = {"pass": "passed", "fail": "failed", "uncertain": "unsure", "not_run": "not run"}


def models_folder(data_root: Path) -> Path:
    """Where the planet models are read from: SOLO's own copy, unless the data folder has a set."""
    own = Path(data_root) / "models" / "phase4"
    return own if (own / META_FILE).is_file() else BUNDLED_DIR


def model_dir(cfg: Any) -> Path:
    return models_folder(Path(cfg.data.root))


def _group(name: str) -> str:
    if name.startswith("l1__"):
        return "dip shape fit"
    if name.startswith(("m__", "status__")):
        test = name.split("==")[0].split("__")[1]
        return TEST_WORDS.get(test, test.replace("_", " ") + " check")
    return EVENT_WORDS.get(name, name.replace("_", " "))


def reason_phrases(
    names: tuple[str, ...], contrib: np.ndarray, x: np.ndarray, top: int = 3
) -> list[str]:
    groups: dict[str, float] = {}
    status: dict[str, str] = {}
    for j, name in enumerate(names):
        g = _group(name)
        groups[g] = groups.get(g, 0.0) + float(contrib[j])
        if "==" in name and x[j] == 1.0:
            status[g] = STATUS_WORDS.get(name.split("==", 1)[1], name.split("==", 1)[1])
    ranked = sorted(groups.items(), key=lambda kv: -abs(kv[1]))[:top]
    out = []
    for g, v in ranked:
        if abs(v) < 1e-9:
            continue
        label = f"{g} ({status[g]})" if g in status else g
        out.append(f"{label} {'+' if v > 0 else '-'}")
    return out


@dataclass
class MlModels:
    m1: Any = None
    m2: Any = None
    meta: dict[str, Any] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


def _words(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    return []


def _choice(
    model_id: str, name: Any, block: dict[str, Any], extra: dict[str, Any]
) -> dict[str, Any]:
    return {
        "id": model_id,
        "name": str(name or model_id),
        "about": str(extra.get("about") or ""),
        "facts": _words(extra.get("facts")),
        "model1": block,
    }


def model_choices(directory: Path) -> list[dict[str, Any]]:
    directory = Path(directory)
    try:
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        base = meta["model1"]
        if not isinstance(base, dict):
            return []
    except Exception:
        return []
    out = [_choice(BASE_ID, base.get("name") or BASE_NAME, base, base)]
    seen = {BASE_ID}
    for path in sorted(directory.glob(CHOICE_GLOB)):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            model_id = str(entry["id"])
            block = entry["model1"]
            usable = (
                isinstance(block, dict)
                and isinstance(block.get("file"), str)
                and isinstance(block.get("features"), list)
                and Path(block["file"]).name == block["file"]
            )
        except Exception:
            continue
        if not usable or model_id in seen or not ID_OK.match(model_id):
            continue
        seen.add(model_id)
        out.append(_choice(model_id, entry.get("name"), block, entry))
    return out


def run_model(root: Path) -> str | None:
    try:
        wanted = json.loads((Path(root) / RUN_MODEL_FILE).read_text(encoding="utf-8"))["model1"]
    except Exception:
        return None
    return wanted if isinstance(wanted, str) and ID_OK.match(wanted) else None


def remember_run_model(root: Path, directory: Path, model_id: str) -> str:
    found = next((c for c in model_choices(directory) if c["id"] == model_id), None)
    if found is None:
        raise ValueError(f"there is no planet model {model_id!r} in {directory}")
    if not (Path(directory) / found["model1"]["file"]).is_file():
        raise ValueError(f"the file of planet model {model_id!r} is missing from {directory}")
    tmp = Path(root) / (RUN_MODEL_FILE + ".tmp")
    tmp.write_text(json.dumps({"model1": model_id}, indent=1), encoding="utf-8")
    tmp.replace(Path(root) / RUN_MODEL_FILE)
    return str(found["name"])


def load_models(directory: Path, choice: str | None = None) -> MlModels:
    from solo.ml.gbm import load_gbm

    models = MlModels()
    directory = Path(directory)
    try:
        models.meta = json.loads((directory / META_FILE).read_text())
    except Exception as exc:
        models.problems.append(f"model settings file unreadable ({type(exc).__name__})")
        return models
    wanted = choice if choice is not None else BASE_ID
    picked = next((c for c in model_choices(directory) if c["id"] == wanted), None)
    if picked is None:
        models.problems.append(
            f"model 1 not loaded (no planet model {wanted!r} in the models folder)"
        )
        return _load_model2(models, directory)
    models.meta["model1"] = {**picked["model1"], "id": picked["id"], "name": picked["name"]}
    try:
        m1 = load_gbm(directory / models.meta["model1"]["file"])
        expected = tuple(models.meta["model1"]["features"])
        if m1.feature_names != expected:
            raise ValueError("feature list differs from training")
        models.m1 = m1
    except Exception as exc:
        models.problems.append(f"model 1 not loaded ({type(exc).__name__}: {exc})")
    return _load_model2(models, directory)


def _load_model2(models: MlModels, directory: Path) -> MlModels:
    from solo.ml.cnn import ShapeNet

    try:
        models.m2 = ShapeNet.load(directory / models.meta["model2"]["file"])
    except Exception as exc:
        models.problems.append(f"model 2 not loaded ({type(exc).__name__}: {exc})")
    return models


def veto_for(statuses: dict[str, Any], m2: float | None, meta: dict[str, Any]) -> str | None:
    mode = str(meta.get("veto_mode", DEFAULT_VETO_MODE))
    for test in ALWAYS_VETOES:
        if statuses.get(test) == "fail":
            return test
    if statuses.get(GLITCH_VETO) != "fail" or mode == "none":
        return None
    if mode == "all":
        return GLITCH_VETO
    if (
        mode == "soft"
        and m2 is not None
        and math.isfinite(m2)
        and m2 < float(meta["model2"]["cut95"])
    ):
        return GLITCH_VETO
    return None


def decide(
    m1: float | None,
    m2: float | None,
    coverage: float,
    clean: bool,
    meta: dict[str, Any],
    veto: str | None = None,
) -> tuple[str, str]:
    if veto is not None:
        return "DROP", f"a check failed: {TEST_WORDS.get(veto, veto)}"
    valid = [v is not None and math.isfinite(v) for v in (m1, m2)]
    if not all(valid):
        return "KEEP", "a model score is missing"
    if not clean:
        return "KEEP", "features out of format"
    if coverage < float(meta["model1"]["min_coverage"]):
        return "KEEP", "too few features present"
    low1 = m1 < float(meta["model1"]["cut_drop"])
    low2 = m2 < float(meta["model2"]["cut_drop"])
    if low1 and low2:
        return "DROP", "both models score it below their strict cutoffs"
    if low1 or low2:
        return "KEEP", "only one model scores it low"
    return "KEEP", "planet-like"


def cluster_pileups(
    t0: np.ndarray, tic: np.ndarray, pool: np.ndarray, window_h: float, p_max: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy.stats import poisson

    n = len(t0)
    hit = np.zeros(n, bool)
    others = np.zeros(n, int)
    chance = np.ones(n)
    idx = np.flatnonzero(pool & np.isfinite(t0))
    if idx.size < 2:
        return hit, others, chance
    span = float(np.ptp(t0[idx]))
    if span <= 0:
        return hit, others, chance
    half = window_h / 24.0
    rate = idx.size / span * 2 * half
    order = idx[np.argsort(t0[idx])]
    ts = t0[order]
    for i in idx:
        lo = np.searchsorted(ts, t0[i] - half)
        hi = np.searchsorted(ts, t0[i] + half, side="right")
        others[i] = int(np.sum(tic[order[lo:hi]] != tic[i]))
        chance[i] = float(poisson.sf(others[i] - 1, rate)) if others[i] > 0 else 1.0
        hit[i] = chance[i] < p_max
    return hit, others, chance


def _star_job(args: tuple[str, list[dict[str, Any]], Any]) -> tuple[list[dict[str, Any]], str]:
    path, rows, cfg = args
    try:
        return star_windows(Path(path), rows, cfg), ""
    except Exception as exc:
        return [], "".join(traceback.format_exception_only(exc)).strip()[:300]


def _star_files(root: Path, cfg: Any) -> dict[tuple[int, int], str]:
    files: dict[tuple[int, int], str] = {}
    subset = root / "manifest_subset.parquet"
    if subset.is_file():
        frame = pd.read_parquet(subset, columns=["tic_id", "sector", "path"])
        for tic, sec, path in zip(frame["tic_id"], frame["sector"], frame["path"], strict=True):
            if pd.notna(tic) and pd.notna(sec) and isinstance(path, str):
                files[(int(tic), int(sec))] = path
    stars = root / "s3_stars.parquet"
    if stars.is_file():
        frame = pd.read_parquet(stars, columns=["tic_id", "sector", "file_name"])
        for tic, sec, name in zip(
            frame["tic_id"], frame["sector"], frame["file_name"], strict=True
        ):
            key = (int(tic), int(sec))
            if key not in files and isinstance(name, str) and name:
                files[key] = str(Path(cfg.data.root) / "cache" / "bulk" / f"s{int(sec):04d}" / name)
    return files


def _shape_scores(
    frame: pd.DataFrame,
    root: Path,
    cfg: Any,
    models: MlModels,
    workers: int,
    say: Callable[[str], None],
) -> tuple[np.ndarray, dict[str, Any]]:
    n = len(frame)
    scores = np.full(n, np.nan)
    info: dict[str, Any] = {"windows_cut": 0, "window_errors": 0, "error_examples": []}
    if models.m2 is None or n == 0:
        return scores, info
    files = _star_files(root, cfg)
    cols = ["event_id", *WINDOW_KEYS]
    local = np.zeros((n, 2, N_LOCAL), np.float32)
    glob = np.zeros((n, 2, N_GLOBAL), np.float32)
    have = np.zeros(n, bool)
    where = {eid: i for i, eid in enumerate(frame["event_id"])}
    cached = _read_window_cache(root / WINDOW_CACHE)
    jobs = []
    for (tic, sec), group in frame.groupby(["tic_id", "sector"], sort=False):
        path = files.get((int(tic), int(sec)))
        rows = group[cols].to_dict("records")
        hits = [cached.get(_window_key(r)) for r in rows]
        if rows and all(h is not None for h in hits):
            for r, (lw, gw) in zip(rows, hits, strict=True):
                i = where[r["event_id"]]
                local[i], glob[i], have[i] = lw, gw, True
            continue
        if path is None or not Path(path).is_file():
            info["window_errors"] += len(rows)
            if len(info["error_examples"]) < 5:
                info["error_examples"].append(f"TIC {tic}: light curve file not found")
            continue
        jobs.append((path, rows, cfg))
    info["windows_from_cache"] = int(have.sum())
    say(
        f"shape model: cutting dip windows for {len(jobs)} stars with {workers} workers "
        f"({int(have.sum())} dips already cut in an earlier scoring of this run)"
    )
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=spawn_context()) as pool:
        for result, error in pool.map(_star_job, jobs, chunksize=4):
            done += 1
            if error:
                info["window_errors"] += 1
                if len(info["error_examples"]) < 5:
                    info["error_examples"].append(error)
            for w in result:
                i = where.get(w["event_id"])
                if i is None:
                    continue
                local[i, 0] = np.clip(np.nan_to_num(w["local"].astype(np.float32)), -CLIP, CLIP)
                local[i, 1] = w["local_mask"]
                glob[i, 0] = np.clip(np.nan_to_num(w["global"].astype(np.float32)), -CLIP, CLIP)
                glob[i, 1] = w["global_mask"]
                have[i] = True
            if done % 500 == 0:
                say(f"shape model: {done} of {len(jobs)} stars done")
    info["windows_cut"] = int(have.sum())
    idx = np.flatnonzero(have)
    if idx.size:
        scores[idx] = models.m2.predict(local[idx], glob[idx])
        try:
            _write_window_cache(root / WINDOW_CACHE, frame.iloc[idx], local[idx], glob[idx])
        except Exception as exc:
            log.warning("ml.window_cache_failed", error=f"{type(exc).__name__}: {exc}")
    return scores, info


def _window_key(r: dict[str, Any]) -> tuple:
    return (str(r["event_id"]), *(float(r[k]) for k in WINDOW_KEYS))


def _read_window_cache(path: Path) -> dict[tuple, tuple[np.ndarray, np.ndarray]]:
    if not path.is_file():
        return {}
    try:
        with np.load(path) as z:
            keys = z["keys"]
            ids = z["event_id"]
            lw = z["local"].astype(np.float32)
            gw = z["global"].astype(np.float32)
    except Exception as exc:
        log.warning("ml.window_cache_unreadable", error=f"{type(exc).__name__}: {exc}")
        return {}
    return {
        (str(e), *(float(v) for v in k)): (lw[i], gw[i])
        for i, (e, k) in enumerate(zip(ids, keys, strict=True))
    }


def _write_window_cache(path: Path, rows: pd.DataFrame, lw: np.ndarray, gw: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        event_id=rows["event_id"].to_numpy(str),
        keys=rows[list(WINDOW_KEYS)].to_numpy(np.float64),
        local=lw.astype(np.float16),
        **{"global": gw.astype(np.float16)},
    )
    tmp.replace(path)


def _lc_job(args: tuple[str, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], str]:
    path, rows = args
    try:
        return file_lc_features(Path(path), rows), ""
    except Exception as exc:
        return [], "".join(traceback.format_exception_only(exc)).strip()[:300]


def _lc_features(
    frame: pd.DataFrame, files: dict[tuple[int, int], str], workers: int, say: Callable[[str], None]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    info: dict[str, Any] = {"lc_star_errors": 0, "lc_error_examples": []}
    jobs = []
    for (tic, sec), group in frame.groupby(["tic_id", "sector"], sort=False):
        path = files.get((int(tic), int(sec)))
        if path is None or not Path(path).is_file():
            info["lc_star_errors"] += 1
            continue
        jobs.append((path, group[["event_id", "t0", "duration_h"]].to_dict("records")))
    say(f"light-curve clues: reading {len(jobs)} star files with {workers} workers")
    out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=spawn_context()) as pool:
        for result, error in pool.map(_lc_job, jobs, chunksize=8):
            out.extend(result)
            if error:
                info["lc_star_errors"] += 1
                if len(info["lc_error_examples"]) < 5:
                    info["lc_error_examples"].append(error)
    lc = pd.DataFrame(out, columns=["event_id", *LC_FEATURES])
    merged = frame[["event_id"]].merge(lc.drop_duplicates("event_id"), on="event_id", how="left")
    info["lc_dips_measured"] = int(merged[list(LC_FEATURES)].notna().any(axis=1).sum())
    return merged, info


def _length_job(args: tuple[str, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], str]:
    path, rows = args
    try:
        lc = read_lc(Path(path))
        return [
            {"i": r["i"], **measure_dip(lc, float(r["t0"]), float(r["duration_h"]))} for r in rows
        ], ""
    except Exception as exc:
        return [], "".join(traceback.format_exception_only(exc)).strip()[:300]


def _measured_lengths(
    frame: pd.DataFrame,
    pick: list[int],
    files: dict[tuple[int, int], str],
    workers: int,
    say: Callable[[str], None],
) -> tuple[np.ndarray, np.ndarray, int]:
    hours = np.full(len(frame), np.nan)
    depth = np.full(len(frame), np.nan)
    stars: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for i in pick:
        key = (int(frame["tic_id"].iat[i]), int(frame["sector"].iat[i]))
        stars.setdefault(key, []).append(
            {"i": i, "t0": frame["t0"].iat[i], "duration_h": frame["duration_h"].iat[i]}
        )
    jobs = [
        (files[k], rows) for k, rows in stars.items() if k in files and Path(files[k]).is_file()
    ]
    say(f"dip length: measuring {len(pick)} kept dips on the unsmoothed light of {len(jobs)} stars")
    errors = 0
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=spawn_context()) as pool:
        for result, error in pool.map(_length_job, jobs, chunksize=8):
            errors += bool(error)
            for r in result:
                hours[r["i"]] = r["measured_duration_h"]
                depth[r["i"]] = r["measured_depth_ppm"]
    return hours, depth, errors


def _qlp_one(
    args: tuple[Path, int, int, float, float, str | None, dict[str, Any]],
) -> tuple[str, float, float, float]:
    cache, tic, sector, t0, dur, spoc_file, settings = args
    try:
        path = qlp_path(cache, tic, sector)
        if path is None:
            return "no QLP light curve", np.nan, np.nan, np.nan
        q = independent_depth(path, t0, dur)
        if spoc_file is None or not Path(spoc_file).is_file():
            return "unavailable", q[0] * 1e6, q[1] * 1e6, np.nan
        spoc = independent_depth(Path(spoc_file), t0, dur, ("SAP_FLUX",))[0]
        return qlp_verdict(spoc, q, settings), q[0] * 1e6, q[1] * 1e6, spoc * 1e6
    except Exception as exc:
        log.warning("ml.qlp_failed", tic=tic, error=f"{type(exc).__name__}: {exc}")
        return "unavailable", np.nan, np.nan, np.nan


def _leads(root: Path) -> dict[str, str]:
    path = root / "vet_leads.json"
    if not path.is_file():
        return {}
    try:
        return {k: str(v.get("grade", "")) for k, v in json.loads(path.read_text()).items()}
    except Exception:
        return {}


def rank_run(
    root: Path,
    cfg: Any,
    *,
    workers: int = 1,
    models: MlModels | None = None,
    say: Callable[[str], None] = lambda line: None,
) -> dict[str, Any]:
    root = Path(root)
    if models is None:
        models = load_models(model_dir(cfg), run_model(root))
    for problem in models.problems:
        say(f"WARNING: {problem}; affected dips are kept and not scored by that model")
        log.warning("ml.model_problem", problem=problem)
    if models.m1 is not None and models.meta.get("model1", {}).get("name"):
        say(f"Model 1 is {models.meta['model1']['name']}.")
    frame = event_feature_rows(root)
    n = len(frame)
    health: dict[str, Any] = {"n_dips": n, "problems": list(models.problems)}
    files = _star_files(root, cfg) if n else {}
    needs_lc = models.m1 is not None and any(f.startswith("lc__") for f in models.m1.feature_names)
    if needs_lc and n:
        try:
            lc, info = _lc_features(frame, files, workers, say)
            health.update(info)
            for c in LC_FEATURES:
                frame[c] = lc[c].to_numpy()
        except Exception as exc:
            msg = f"light-curve clues failed ({type(exc).__name__}: {exc})"
            say(f"WARNING: {msg}; dips missing them are kept")
            health["problems"].append(msg)
            log.warning("ml.lc_features_failed", error=msg)
    m1 = np.full(n, np.nan)
    contrib = None
    coverage = np.zeros(n)
    clean = np.zeros(n, bool)
    names: tuple[str, ...] = ()
    fm = None
    if models.m1 is not None and n:
        try:
            names = models.m1.feature_names
            fm = design_matrix(frame, names)
            coverage = fm.coverage()
            clean = (fm.bad_values == 0) & (len(fm.missing_columns) == 0)
            if fm.missing_columns:
                msg = f"columns missing from this run: {', '.join(fm.missing_columns[:8])}"
                say(f"WARNING: model 1 {msg}; no dip can be dropped")
                health["problems"].append(msg)
            m1 = models.m1.predict(fm.x)
            contrib = models.m1.contributions(fm.x)
        except Exception as exc:
            msg = f"model 1 scoring failed ({type(exc).__name__}: {exc})"
            say(f"WARNING: {msg}; all dips kept")
            health["problems"].append(msg)
            log.warning("ml.model1_failed", error=msg)
            m1 = np.full(n, np.nan)
            contrib = None
    m2 = np.full(n, np.nan)
    try:
        m2, info = _shape_scores(frame, root, cfg, models, workers, say)
        health.update(info)
    except Exception as exc:
        msg = f"model 2 scoring failed ({type(exc).__name__}: {exc})"
        say(f"WARNING: {msg}; all dips kept")
        health["problems"].append(msg)
        log.warning("ml.model2_failed", error=msg)
        m2 = np.full(n, np.nan)
    meta = models.meta
    if meta and str(meta.get("veto_mode", DEFAULT_VETO_MODE)) not in VETO_MODES:
        msg = f"unknown veto_mode {meta.get('veto_mode')!r}; using {DEFAULT_VETO_MODE}"
        say(f"WARNING: {msg}")
        health["problems"].append(msg)
        meta = {**meta, "veto_mode": DEFAULT_VETO_MODE}
    status_cols = {t: f"status__{t}" for t in (*ALWAYS_VETOES, GLITCH_VETO)}
    verdicts, why, reasons, vetoes = [], [], [], []
    for i in range(n):
        a = float(m1[i]) if np.isfinite(m1[i]) else None
        b = float(m2[i]) if np.isfinite(m2[i]) else None
        statuses = {t: frame[c].iat[i] for t, c in status_cols.items() if c in frame.columns}
        veto = veto_for(statuses, b, meta) if meta else None
        if meta:
            v, w = decide(a, b, float(coverage[i]), bool(clean[i]), meta, veto)
        else:
            v, w = "KEEP", "model settings missing"
        verdicts.append(v)
        why.append(w)
        vetoes.append(veto or "")
        reasons.append(
            "; ".join(reason_phrases(names, contrib[i], fm.x[i]))
            if contrib is not None and fm is not None
            else ""
        )
    cluster = (
        {**CLUSTER_DEFAULTS, **(meta.get("cluster_veto") or {})}
        if meta
        else {**CLUSTER_DEFAULTS, "enabled": False}
    )
    if cluster["enabled"] and n:
        keep_now = np.array([v == "KEEP" for v in verdicts])
        hit, others, chance = cluster_pileups(
            frame["t0"].to_numpy(float),
            frame["tic_id"].to_numpy(),
            keep_now & np.isfinite(m1) & (m1 >= float(cluster["min_score"])),
            float(cluster["window_h"]),
            float(cluster["p_max"]),
        )
        for i in np.flatnonzero(hit):
            verdicts[i] = "DROP"
            vetoes[i] = CLUSTER_VETO
            why[i] = (
                f"same-moment pile-up: {others[i]} other stars had dips scoring {cluster['min_score']:g} or more "
                f"within {cluster['window_h']:g} h (chance about 1 in {1 / max(chance[i], 1e-12):,.0f})"
            )
    try:
        tags = catalogue_tags(root)
    except Exception as exc:
        tags = {}
        health["problems"].append(f"catalogue tags failed ({type(exc).__name__}: {exc})")
    catalogue = [tags.get(int(t), "") for t in frame["tic_id"]]
    p2v = frame["p2_verdict"] if "p2_verdict" in frame.columns else pd.Series([None] * n)
    known = np.array([bool(c) or v == "known" for c, v in zip(catalogue, p2v, strict=True)], bool)
    keep_now = [i for i in range(n) if verdicts[i] == "KEEP"]
    measured_h = np.full(n, np.nan)
    measured_depth = np.full(n, np.nan)
    if meta and keep_now:
        try:
            measured_h, measured_depth, length_errors = _measured_lengths(
                frame, keep_now, files, workers, say
            )
            health["n_length_errors"] = length_errors
        except Exception as exc:
            msg = f"dip length measure failed ({type(exc).__name__}: {exc})"
            say(f"WARNING: {msg}; SOLO's own lengths are used")
            health["problems"].append(msg)
    solo_h = frame["duration_h"].to_numpy(float) if n else np.zeros(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = measured_h / solo_h
    length_off = np.isfinite(ratio) & ((ratio >= LENGTH_RATIO) | (ratio <= 1.0 / LENGTH_RATIO))
    qlp_meta = meta.get("qlp_crosscheck") if meta else None
    qlp = (
        {**QLP_DEFAULTS, **qlp_meta}
        if isinstance(qlp_meta, dict)
        else {**QLP_DEFAULTS, "enabled": False}
    )
    qlp_status = [""] * n
    qlp_depth = np.full(n, np.nan)
    qlp_sigma = np.full(n, np.nan)
    spoc_box = np.full(n, np.nan)
    if qlp["enabled"] and n:
        pick = [
            i
            for i in np.argsort(np.where(np.isfinite(m1), -m1, np.inf), kind="stable")
            if verdicts[i] == "KEEP"
            and not known[i]
            and np.isfinite(m1[i])
            and m1[i] >= float(qlp["min_score"])
        ][: int(qlp["max_dips"])]
        cache = Path(cfg.data.root) / "cache"
        say(
            f"cross-check: comparing the top {len(pick)} new dips with MIT's independent light curves (QLP)"
        )
        jobs = [
            (
                cache,
                int(frame["tic_id"].iat[i]),
                int(frame["sector"].iat[i]),
                float(frame["t0"].iat[i]),
                float(measured_h[i] if length_off[i] else frame["duration_h"].iat[i]),
                files.get((int(frame["tic_id"].iat[i]), int(frame["sector"].iat[i]))),
                qlp,
            )
            for i in pick
        ]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i, (status, qd, qs, sb) in zip(pick, pool.map(_qlp_one, jobs), strict=True):
                qlp_status[i], qlp_depth[i], qlp_sigma[i], spoc_box[i] = status, qd, qs, sb
                if status == "does not see it":
                    verdicts[i] = "DROP"
                    vetoes[i] = QLP_VETO
                    why[i] = (
                        f"MIT's independent light curve shows no dip here ({qd:,.0f} ppm vs {sb:,.0f} ppm in SPOC, "
                        f"noise {qs:,.0f} ppm)"
                    )
    disagree = np.zeros(n, bool)
    v1, v2 = np.isfinite(m1), np.isfinite(m2)
    if meta and v1.any() and v2.any():
        top1 = np.quantile(m1[v1], TOP_SHARE)
        top2 = np.quantile(m2[v2], TOP_SHARE)
        both = v1 & v2
        disagree = both & (
            ((m2 >= top2) & (m1 < float(meta["model1"]["cut95"])))
            | ((m1 >= top1) & (m2 < float(meta["model2"]["cut95"])))
        )
    leads = _leads(root)
    out = pd.DataFrame(
        {
            "event_id": frame["event_id"],
            "tic_id": frame["tic_id"],
            "sector": frame["sector"],
            "t0": frame["t0"],
            "duration_h": frame["duration_h"],
            "depth_ppm": frame["depth_ppm"],
            "snr_emp": frame["snr_emp"],
            "m1_score": m1,
            "m2_score": m2,
            "feature_coverage": coverage,
            "ml_verdict": verdicts,
            "ml_why": why,
            "ml_veto": vetoes,
            "m2_disagrees": disagree,
            "m1_reasons": reasons,
            "m1_cut_drop": float(meta["model1"]["cut_drop"]) if meta else np.nan,
            "m2_cut_drop": float(meta["model2"]["cut_drop"]) if meta else np.nan,
            "p2_verdict": frame.get("p2_verdict", pd.Series([None] * n)),
            "p2_stopped_at": frame.get("p2_stopped_at", pd.Series([None] * n)),
            "p2_lead_grade": [leads.get(e, "") for e in frame["event_id"]],
            "measured_duration_h": measured_h,
            "measured_depth_ppm": measured_depth,
            "length_off": length_off,
            "catalogue": catalogue,
            "known": known,
            "qlp_status": qlp_status,
            "qlp_depth_ppm": qlp_depth,
            "qlp_sigma_ppm": qlp_sigma,
            "spoc_box_ppm": spoc_box,
        }
    )
    for c in LC_FEATURES:
        if c in frame.columns:
            out[c] = frame[c].to_numpy()
    order = np.argsort(np.where(np.isfinite(m1), -m1, np.inf), kind="stable")
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(1, n + 1)
    out["m1_rank"] = rank
    keep = out[out["ml_verdict"] == "KEEP"].sort_values(["m1_rank"])
    out["shortlist_pos"] = np.nan
    out.loc[keep.index, "shortlist_pos"] = np.arange(1, len(keep) + 1)
    tmp = root / (ML_FILE + ".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(root / ML_FILE)
    health.update(
        {
            "n_m1_scored": int(v1.sum()),
            "n_m1_null": int(n - v1.sum()),
            "n_m2_scored": int(v2.sum()),
            "n_m2_null": int(n - v2.sum()),
            "feature_coverage_mean": float(coverage.mean()) if n else None,
            "feature_coverage_min": float(coverage.min()) if n else None,
            "share_at_training_coverage": float(
                (coverage >= float(meta["model1"]["min_coverage"])).mean()
            )
            if n and meta
            else None,
            "n_keep": int((out["ml_verdict"] == "KEEP").sum()),
            "n_drop": int((out["ml_verdict"] == "DROP").sum()),
            "n_keep_because_failure": int(
                out["ml_why"]
                .isin(
                    [
                        "a model score is missing",
                        "features out of format",
                        "too few features present",
                        "model settings missing",
                    ]
                )
                .sum()
            ),
            "n_disagree": int(disagree.sum()),
            "veto_mode": str(meta.get("veto_mode", DEFAULT_VETO_MODE)) if meta else None,
            "n_drop_by_veto": {
                t: int(sum(1 for v in vetoes if v == t)) for t in (*ALWAYS_VETOES, GLITCH_VETO)
            },
            "n_drop_by_models": int(
                sum(1 for w in why if w == "both models score it below their strict cutoffs")
            ),
            "n_drop_by_cluster": int(sum(1 for v in vetoes if v == CLUSTER_VETO)),
            "cluster_veto": cluster,
            "n_drop_by_qlp": int(sum(1 for v in vetoes if v == QLP_VETO)),
            "qlp_crosscheck": qlp,
            "qlp_status_counts": {
                k: int(v) for k, v in pd.Series([q for q in qlp_status if q]).value_counts().items()
            },
            "n_known": int(known.sum()),
            "n_length_off": int(length_off.sum()),
            "models": {
                k: (
                    {kk: vv for kk, vv in v.items() if kk != "features"}
                    if isinstance(v, dict)
                    else v
                )
                for k, v in meta.items()
            },
        }
    )
    (root / ML_HEALTH_FILE).write_text(json.dumps(health, indent=1, default=str))
    return {"health": health, "table": out}


def _fmt(v: Any, spec: str) -> str:
    try:
        return format(float(v), spec) if v is not None and math.isfinite(float(v)) else "-"
    except (TypeError, ValueError):
        return "-"


def summary_lines(result: dict[str, Any], rows: int = TABLE_ROWS) -> list[str]:
    h = result["health"]
    t = result["table"]
    lines = [
        f"ML health: {h['n_dips']} dips; model 1 scored {h['n_m1_scored']} (null {h['n_m1_null']}), "
        f"model 2 scored {h['n_m2_scored']} (null {h['n_m2_null']}); features present "
        f"{_fmt(h['feature_coverage_mean'], '.0%')} on average; "
        f"KEEP {h['n_keep']}, DROP {h['n_drop']}; kept because of a failure {h['n_keep_because_failure']}; "
        f"models disagree on {h['n_disagree']}"
    ]
    if "veto_mode" in h:
        by = ", ".join(
            f"{TEST_WORDS.get(k, k)} {v}" for k, v in h.get("n_drop_by_veto", {}).items() if v
        )
        lines.append(
            f"Dropped by a failed check ({h['veto_mode']} glitch rule): {by or 'none'}; "
            f"dropped by both models: {h.get('n_drop_by_models', 0)}; "
            f"dropped as same-moment pile-ups: {h.get('n_drop_by_cluster', 0)}; "
            f"dropped by the MIT cross-check: {h.get('n_drop_by_qlp', 0)}"
        )
    for p in h.get("problems", []):
        lines.append(f"ML WARNING: {p}")
    kept = t[t["ml_verdict"] == "KEEP"].sort_values("m1_rank")
    known = _known(kept)
    lines.append(
        f"Short list (top {min(rows, len(kept))} of {len(kept)} kept dips by planet score; "
        "KNOWN = already a catalogued planet or eclipsing star; real h = length measured on the unsmoothed light):"
    )
    lines.extend(_table(kept.head(rows), len(t)))
    new = kept[~known]
    lines.append(
        f"Top new dips (top {min(rows, len(new))} of {len(new)} kept dips with no catalogue match):"
    )
    lines.extend(_table(new.head(rows), len(t), number=True))
    return lines


def _known(rows: pd.DataFrame) -> pd.Series:
    if "known" in rows.columns:
        return rows["known"].fillna(False).astype(bool)
    return rows["p2_verdict"].eq("known")


def _table(rows: pd.DataFrame, n: int, number: bool = False) -> list[str]:
    out = [
        f"{'#':>3} {'':5} {'TIC':>10} {'BTJD':>9} {'hours':>5} {'real h':>6} {'depth ppm':>9} {'score':>5} {'rank':>11} "
        f"{'shape model':>15}  {'checks':<16} reasons (+ raises, - lowers)"
    ]
    for pos, (_, r) in enumerate(rows.iterrows(), 1):
        m2 = r["m2_score"]
        if not np.isfinite(m2):
            view = "no score"
        elif r["m2_disagrees"]:
            view = f"DISAGREES {m2:.2f}"
        else:
            view = f"agrees {m2:.2f}"
        p2 = str(r["p2_verdict"] or "-")
        if r["p2_lead_grade"]:
            p2 += f" lead {r['p2_lead_grade']}"
        tag = "KNOWN" if bool(r.get("known", False)) or r["p2_verdict"] == "known" else ""
        num = pos if number else int(r["shortlist_pos"])
        out.append(
            f"{num:>3} {tag:5} {int(r['tic_id']):>10} {_fmt(r['t0'], '.2f'):>9} "
            f"{_fmt(r['duration_h'], '.1f'):>5} {_fmt(r.get('measured_duration_h'), '.1f'):>6} {_fmt(r['depth_ppm'], ',.0f'):>9} {_fmt(r['m1_score'], '.2f'):>5} "
            f"{str(int(r['m1_rank'])) + ' of ' + str(n):>11} {view:>15}  {p2:<16} {r['m1_reasons']}"
        )
    return out
