from __future__ import annotations

import io
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from solo.config import SoloConfig
from solo.io.atomic import atomic_write_bytes, atomic_write_text
from solo.io.rundir import RunDir
from solo.logging import get_logger
from solo.plotting import FIGURE_DPI

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

log = get_logger(__name__)

__all__ = [
    "CURVE_COLUMNS",
    "calibrate",
    "false_alarm_curve",
    "plot_false_alarm_curve",
    "poisson_interval",
    "recommend_threshold",
]

OVERALL = "all"
GROUPINGS = ("scale_band", "tmag_bin", "template_family")
TMAG_BIN_WIDTH = 2.0
POISSON_CONFIDENCE = 0.6827
NO_BAND = "none"
NO_TMAG = "unknown"
FIGSIZE_IN = (16.0, 4.8)
EVENT_COLUMNS_READ = (
    "event_id",
    "tic_id",
    "sector",
    "snr_emp",
    "partial",
    "above_threshold",
    "scale_band_lo_h",
    "scale_band_hi_h",
    "template_family",
)
STAR_COLUMNS_READ = ("tic_id", "sector", "tmag", "status")
CURVE_COLUMNS = (
    "by",
    "group",
    "threshold",
    "n_stars",
    "n_real",
    "n_inverted",
    "n_real_partial",
    "n_inverted_partial",
    "n_inverted_lo",
    "n_inverted_hi",
    "real_per_star",
    "fa_per_star",
    "fa_lo_per_star",
    "fa_hi_per_star",
    "excess",
    "purity",
)
_LEADING_NUMBER = re.compile(r"^\s*(-?\d+(?:\.\d+)?)")


def poisson_interval(
    counts: np.ndarray, confidence: float = POISSON_CONFIDENCE
) -> tuple[np.ndarray, np.ndarray]:
    n = np.asarray(counts, dtype=np.float64)
    alpha = 1.0 - confidence
    lower = 0.5 * stats.chi2.ppf(alpha / 2.0, 2.0 * np.maximum(n, 1.0))
    upper = 0.5 * stats.chi2.ppf(1.0 - alpha / 2.0, 2.0 * (n + 1.0))
    return np.where(n > 0, lower, 0.0), upper


def _band_label(lo: float, hi: float) -> str:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return NO_BAND
    return f"{lo:g}-{hi:g} h"


def _tmag_label(tmag: float) -> str:
    if not math.isfinite(tmag):
        return NO_TMAG
    low = math.floor(tmag / TMAG_BIN_WIDTH) * TMAG_BIN_WIDTH
    return f"{low:g}-{low + TMAG_BIN_WIDTH:g}"


def group_labels(frame: pd.DataFrame, by: str) -> pd.Series:
    if by not in GROUPINGS:
        raise ValueError(f"by must be one of {GROUPINGS} or None, got {by!r}")
    if by in frame.columns:
        return frame[by].astype(str)
    if by == "scale_band" and {"scale_band_lo_h", "scale_band_hi_h"} <= set(frame.columns):
        lo = frame["scale_band_lo_h"].to_numpy(dtype="float64")
        hi = frame["scale_band_hi_h"].to_numpy(dtype="float64")
        return pd.Series(
            [_band_label(a, b) for a, b in zip(lo, hi, strict=True)], index=frame.index
        )
    if by == "tmag_bin" and "tmag" in frame.columns:
        values = frame["tmag"].to_numpy(dtype="float64")
        return pd.Series([_tmag_label(v) for v in values], index=frame.index)
    raise ValueError(f"cannot derive grouping {by!r} from columns {sorted(frame.columns)}")


def _group_order(label: str) -> tuple[float, str]:
    match = _LEADING_NUMBER.match(label)
    return (float(match.group(1)) if match else math.inf, label)


def _stat_values(frame: pd.DataFrame, stat: str) -> np.ndarray:
    if frame.empty:
        return np.empty(0, dtype=np.float64)
    if stat not in frame.columns:
        raise ValueError(f"statistic column {stat!r} is missing from the event frame")
    return frame[stat].to_numpy(dtype="float64")


def _partial_flags(frame: pd.DataFrame) -> np.ndarray:
    if frame.empty or "partial" not in frame.columns:
        return np.zeros(len(frame), dtype=bool)
    return frame["partial"].fillna(False).to_numpy(dtype=bool)


def _cumulative(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    ordered = np.sort(values[np.isfinite(values)])
    return ordered.size - np.searchsorted(ordered, grid, side="left")


def _block(
    real_stat: np.ndarray,
    real_partial: np.ndarray,
    inv_stat: np.ndarray,
    inv_partial: np.ndarray,
    n_stars: int,
    grid: np.ndarray,
    by: str,
    group: str,
) -> pd.DataFrame:
    n_real = _cumulative(real_stat, grid)
    n_inv = _cumulative(inv_stat, grid)
    n_real_partial = _cumulative(real_stat[real_partial], grid)
    n_inv_partial = _cumulative(inv_stat[inv_partial], grid)
    lo, hi = poisson_interval(n_inv)
    if n_stars > 0:
        norm = float(n_stars)
        real_rate = n_real / norm
        fa = n_inv / norm
        fa_lo = lo / norm
        fa_hi = hi / norm
    else:
        real_rate = fa = fa_lo = fa_hi = np.full(grid.size, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        purity = np.where(n_real > 0, (n_real - n_inv) / np.maximum(n_real, 1), np.nan)
    return pd.DataFrame(
        {
            "by": by,
            "group": group,
            "threshold": grid,
            "n_stars": int(n_stars),
            "n_real": n_real.astype("int64"),
            "n_inverted": n_inv.astype("int64"),
            "n_real_partial": n_real_partial.astype("int64"),
            "n_inverted_partial": n_inv_partial.astype("int64"),
            "n_inverted_lo": lo,
            "n_inverted_hi": hi,
            "real_per_star": real_rate,
            "fa_per_star": fa,
            "fa_lo_per_star": fa_lo,
            "fa_hi_per_star": fa_hi,
            "excess": (n_real - n_inv).astype("int64"),
            "purity": purity,
        },
        columns=list(CURVE_COLUMNS),
    )


def _clean_grid(grid: Sequence[float]) -> np.ndarray:
    values = np.asarray(list(grid), dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("the threshold grid must be non-empty and finite")
    return np.unique(values)


def false_alarm_curve(
    real: pd.DataFrame,
    inverted: pd.DataFrame,
    n_stars: int | Mapping[str, int],
    grid: Sequence[float],
    *,
    stat: str = "snr_emp",
    by: str | None = None,
) -> pd.DataFrame:
    thresholds = _clean_grid(grid)
    if isinstance(n_stars, Mapping):
        if by is None:
            raise ValueError("a per-group n_stars mapping needs a grouping")
        if any(int(v) < 0 for v in n_stars.values()):
            raise ValueError("n_stars must not be negative")
    elif int(n_stars) < 0:
        raise ValueError("n_stars must not be negative")
    real_stat = _stat_values(real, stat)
    inv_stat = _stat_values(inverted, stat)
    real_partial = _partial_flags(real)
    inv_partial = _partial_flags(inverted)
    if by is None:
        count = int(n_stars) if not isinstance(n_stars, Mapping) else 0
        return _block(
            real_stat, real_partial, inv_stat, inv_partial, count, thresholds, OVERALL, OVERALL
        )
    real_groups = (
        group_labels(real, by).to_numpy(dtype=object)
        if not real.empty
        else np.empty(0, dtype=object)
    )
    inv_groups = (
        group_labels(inverted, by).to_numpy(dtype=object)
        if not inverted.empty
        else np.empty(0, dtype=object)
    )
    labels = set(real_groups.tolist()) | set(inv_groups.tolist())
    if isinstance(n_stars, Mapping):
        labels |= {str(k) for k in n_stars}
    blocks = []
    for label in sorted(labels, key=_group_order):
        r = real_groups == label
        i = inv_groups == label
        count = int(n_stars.get(label, 0)) if isinstance(n_stars, Mapping) else int(n_stars)
        blocks.append(
            _block(
                real_stat[r],
                real_partial[r],
                inv_stat[i],
                inv_partial[i],
                count,
                thresholds,
                by,
                label,
            )
        )
    if not blocks:
        return pd.DataFrame(columns=list(CURVE_COLUMNS))
    return pd.concat(blocks, ignore_index=True)


def _single_block(curve: pd.DataFrame) -> pd.DataFrame:
    if "group" in curve.columns and "by" in curve.columns:
        keys = curve[["by", "group"]].drop_duplicates()
        if len(keys) > 1:
            overall = curve[(curve["by"] == OVERALL) & (curve["group"] == OVERALL)]
            if overall.empty:
                raise ValueError("the curve holds several groups; pass a single block")
            return overall
    return curve


def recommend_threshold(curve: pd.DataFrame, target_fa_per_star: float) -> float | None:
    target = float(target_fa_per_star)
    if not math.isfinite(target) or target < 0.0:
        raise ValueError("target_fa_per_star must be finite and non-negative")
    block = _single_block(curve)
    if block.empty:
        return None
    rate = block["fa_per_star"].to_numpy(dtype="float64")
    threshold = block["threshold"].to_numpy(dtype="float64")
    ok = np.isfinite(rate) & (rate <= target)
    if not ok.any():
        return None
    return float(threshold[ok].min())


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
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


def _read_parquet(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(f"calibration input not found: {path}")
    try:
        return pd.read_parquet(path, columns=list(columns))
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{path}: cannot read columns {list(columns)}: {exc}") from exc


def _plot_axis_style(ax: Axes, xlabel: str) -> None:
    ax.set_xlabel(xlabel)
    ax.grid(alpha=0.25, lw=0.5)


def _markers(
    ax: Axes, recommended: float | None, current: float, *, with_labels: bool = True
) -> None:
    ax.axvline(
        current,
        color="tab:red",
        ls="--",
        lw=1.0,
        label=f"current {current:g}" if with_labels else None,
    )
    if recommended is not None:
        ax.axvline(
            recommended,
            color="tab:green",
            ls="-.",
            lw=1.2,
            label=f"recommended {recommended:g}" if with_labels else None,
        )


def _overall_rows(curve: pd.DataFrame) -> pd.DataFrame:
    if "by" in curve.columns and "group" in curve.columns:
        return curve[(curve["by"] == OVERALL) & (curve["group"] == OVERALL)]
    return curve


def _log_limits(series: Sequence[np.ndarray], target: float) -> tuple[float, float]:
    levels = [np.asarray([target], dtype=np.float64)]
    levels.extend(values[values > 0.0] for values in series)
    merged = np.concatenate(levels)
    return float(merged.min()) / 3.0, float(merged.max()) * 3.0


def plot_false_alarm_curve(
    curve: pd.DataFrame,
    path: Path,
    *,
    recommended: float | None,
    current: float,
    target_fa_per_star: float,
    title: str,
) -> Path:
    path = Path(path)
    overall = _overall_rows(curve)
    fig, (ax_rate, ax_purity, ax_band) = plt.subplots(
        1, 3, figsize=FIGSIZE_IN, constrained_layout=True
    )
    try:
        thr = overall["threshold"].to_numpy(dtype="float64")
        real = overall["real_per_star"].to_numpy(dtype="float64")
        fa = overall["fa_per_star"].to_numpy(dtype="float64")
        fa_lo = overall["fa_lo_per_star"].to_numpy(dtype="float64")
        fa_hi = overall["fa_hi_per_star"].to_numpy(dtype="float64")

        def positive(values: np.ndarray) -> np.ndarray:
            return np.where(values > 0.0, values, np.nan)

        ax_rate.plot(thr, positive(real), "o-", color="tab:blue", label="real events")
        ax_rate.plot(thr, positive(fa), "s-", color="tab:orange", label="inverted events")
        ax_rate.fill_between(
            thr, np.maximum(fa_lo, 1e-12), np.maximum(fa_hi, 1e-12), color="tab:orange", alpha=0.2
        )
        ax_rate.axhline(
            target_fa_per_star, color="0.3", ls=":", lw=1.0, label=f"target {target_fa_per_star:g}"
        )
        _markers(ax_rate, recommended, current)
        ax_rate.set_yscale("log")
        ax_rate.set_ylim(*_log_limits([real, fa], target_fa_per_star))
        ax_rate.set_ylabel("events per star at or above threshold")
        ax_rate.set_title("cumulative events per star")
        ax_rate.legend(fontsize=8)
        _plot_axis_style(ax_rate, "S/N threshold")

        purity = overall["purity"].to_numpy(dtype="float64")
        ax_purity.plot(thr, purity, "o-", color="tab:purple")
        ax_purity.axhline(0.0, color="0.5", lw=0.6)
        ax_purity.set_ylim(-0.1, 1.05)
        _markers(ax_purity, recommended, current, with_labels=False)
        ax_purity.set_ylabel("purity = (real - inverted) / real")
        ax_purity.set_title("purity")
        _plot_axis_style(ax_purity, "S/N threshold")

        bands = curve[curve["by"] == "scale_band"] if "by" in curve.columns else curve.iloc[0:0]
        if bands.empty:
            ax_band.text(
                0.5,
                0.5,
                "no scale-band breakdown",
                ha="center",
                va="center",
                transform=ax_band.transAxes,
            )
        else:
            for label, block in bands.groupby("group", sort=False):
                ax_band.plot(
                    block["threshold"],
                    positive(block["fa_per_star"].to_numpy(dtype="float64")),
                    "o-",
                    ms=4,
                    label=str(label),
                )
            ax_band.set_yscale("log")
            ax_band.set_ylim(
                *_log_limits([bands["fa_per_star"].to_numpy(dtype="float64")], target_fa_per_star)
            )
            ax_band.axhline(target_fa_per_star, color="0.3", ls=":", lw=1.0)
            _markers(ax_band, recommended, current, with_labels=False)
            ax_band.legend(fontsize=8, title="scale band")
        ax_band.set_ylabel("inverted events per star")
        ax_band.set_title("inverted events by scale band")
        _plot_axis_style(ax_band, "S/N threshold")
        fig.suptitle(title)
        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=FIGURE_DPI, format="png")
    finally:
        plt.close(fig)
    atomic_write_bytes(path, buffer.getvalue())
    return path


def _sector_of(stars: pd.DataFrame) -> int | None:
    sectors = stars["sector"].dropna()
    return int(sectors.iloc[0]) if len(sectors) else None


def _curve_csv(curve: pd.DataFrame) -> str:
    return curve.to_csv(index=False, lineterminator="\n")


def _recommended_by_group(
    real: pd.DataFrame, inverted: pd.DataFrame, n_stars: int, cfg: SoloConfig, by: str
) -> dict[str, float | None]:
    block = false_alarm_curve(real, inverted, n_stars, cfg.calibration.snr_grid, by=by)
    out: dict[str, float | None] = {}
    for label, sub in block.groupby("group", sort=False):
        out[str(label)] = recommend_threshold(sub, cfg.calibration.target_fa_per_star)
    return out


def calibrate(run_dir: RunDir, cfg: SoloConfig) -> dict[str, Any]:
    real = _read_parquet(run_dir.events_path, EVENT_COLUMNS_READ)
    inverted = _read_parquet(run_dir.events_inverted_path, EVENT_COLUMNS_READ)
    stars = _read_parquet(run_dir.stars_path, STAR_COLUMNS_READ)
    searched = stars[stars["status"] == "ok"].drop_duplicates("tic_id")
    n_stars = len(searched)
    if n_stars == 0:
        raise ValueError(f"{run_dir.stars_path}: no star has status 'ok'; nothing to calibrate")
    tmag = searched[["tic_id", "tmag"]]
    real = real.merge(tmag, on="tic_id", how="left")
    inverted = inverted.merge(tmag, on="tic_id", how="left")
    grid = cfg.calibration.snr_grid
    target = float(cfg.calibration.target_fa_per_star)
    current = float(cfg.search.snr_threshold)

    overall = false_alarm_curve(real, inverted, n_stars, grid)
    by_band = false_alarm_curve(real, inverted, n_stars, grid, by="scale_band")
    by_family = false_alarm_curve(real, inverted, n_stars, grid, by="template_family")
    stars_by_bin = group_labels(searched, "tmag_bin").value_counts().to_dict()
    by_tmag = false_alarm_curve(
        real, inverted, {str(k): int(v) for k, v in stars_by_bin.items()}, grid, by="tmag_bin"
    )
    combined = pd.concat([overall, by_band, by_tmag, by_family], ignore_index=True)

    recommended = recommend_threshold(overall, target)
    at_current = false_alarm_curve(real, inverted, n_stars, [current]).iloc[0]
    flagged = (
        int(real["above_threshold"].fillna(False).astype(bool).sum())
        if "above_threshold" in real.columns
        else 0
    )

    calibration_dir = run_dir.calibration_dir
    calibration_dir.mkdir(parents=True, exist_ok=True)
    csv_path = calibration_dir / "false_alarm_curve.csv"
    png_path = calibration_dir / "false_alarm_curve.png"
    json_path = calibration_dir / "calibration.json"
    sector = _sector_of(searched)
    atomic_write_text(csv_path, _curve_csv(combined))
    plot_false_alarm_curve(
        combined,
        png_path,
        recommended=recommended,
        current=current,
        target_fa_per_star=target,
        title=f"False-alarm calibration: run {run_dir.run_id}, sector {sector}, {n_stars} stars",
    )
    result: dict[str, Any] = {
        "run_id": run_dir.run_id,
        "sector": sector,
        "n_stars": n_stars,
        "n_stars_not_ok": int(len(stars) - len(stars[stars["status"] == "ok"])),
        "stat": "snr_emp",
        "target_fa_per_star": target,
        "current_threshold": current,
        "recommended_threshold": recommended,
        "fa_at_current": float(at_current["fa_per_star"]),
        "fa_at_current_lo": float(at_current["fa_lo_per_star"]),
        "fa_at_current_hi": float(at_current["fa_hi_per_star"]),
        "n_real_above_current": int(at_current["n_real"]),
        "n_inverted_above_current": int(at_current["n_inverted"]),
        "n_real_partial_above_current": int(at_current["n_real_partial"]),
        "n_inverted_partial_above_current": int(at_current["n_inverted_partial"]),
        "purity_at_current": float(at_current["purity"]),
        "n_real_flagged_above_threshold": flagged,
        "n_real_events": len(real),
        "n_inverted_events": len(inverted),
        "grid": [float(x) for x in np.unique(np.asarray(grid, dtype=np.float64))],
        "curve": overall.to_dict(orient="records"),
        "recommended_by_scale_band": _recommended_by_group(
            real, inverted, n_stars, cfg, "scale_band"
        ),
        "files": {"csv": csv_path, "png": png_path, "json": json_path},
    }
    result = _json_safe(result)
    atomic_write_text(json_path, json.dumps(result, indent=1, sort_keys=True, allow_nan=False))
    log.info(
        "calibration.done",
        run_id=run_dir.run_id,
        n_stars=n_stars,
        current=current,
        recommended=recommended,
        fa_at_current=result["fa_at_current"],
    )
    return result
