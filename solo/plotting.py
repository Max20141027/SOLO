from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.patches import Patch

from solo.models import DetrendRecord, EventRecord, Interval, LightCurveRecord

__all__ = ["FIGURE_DPI", "plot_lightcurve_with_events"]

FIGURE_DPI = 150

_FIGSIZE_IN = (14.0, 7.0)
_YLIM_UPPER_PERCENTILE = 99.5
_YLIM_PAD_FRAC = 0.1
_HOURS_PER_DAY = 24.0

_COLOR_FLUX = "0.25"
_COLOR_FLAGGED = "0.75"
_COLOR_TREND = "tab:blue"
_COLOR_EVENT = "red"
_COLOR_GAP = "0.6"
_COLOR_DUMP = "tab:orange"
_COLOR_EPHEMERIS = "tab:green"


def plot_lightcurve_with_events(
    lc: LightCurveRecord,
    det: DetrendRecord,
    events: list[EventRecord],
    path: Path,
    *,
    title: str = "",
    ephemeris: tuple[float, float] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    t = np.asarray(lc.time, dtype=np.float64)
    flux = np.asarray(lc.flux, dtype=np.float64)
    usable_lc = np.asarray(lc.usable, dtype=bool)
    trend = np.asarray(det.trend, dtype=np.float64)
    flat = np.asarray(det.flux_flat, dtype=np.float64)
    usable_flat = np.asarray(det.usable, dtype=bool) & np.isfinite(flat)
    cadence_d = float(lc.cadence_s) / 86400.0

    fig, (ax_raw, ax_flat) = plt.subplots(
        2, 1, sharex=True, figsize=_FIGSIZE_IN, constrained_layout=True
    )
    try:
        flagged = ~usable_lc
        if flagged.any():
            ax_raw.plot(
                t[flagged],
                flux[flagged],
                ".",
                ms=2,
                color=_COLOR_FLAGGED,
                label="flagged (usable=False)",
                rasterized=True,
            )
        ax_raw.plot(
            t[usable_lc],
            flux[usable_lc],
            ".",
            ms=2,
            color=_COLOR_FLUX,
            label=f"{lc.flux_column} (normalized)",
            rasterized=True,
        )
        finite_trend = np.isfinite(trend)
        if finite_trend.any():
            ax_raw.plot(
                t[finite_trend],
                trend[finite_trend],
                "-",
                lw=1.2,
                color=_COLOR_TREND,
                label=f"trend ({det.method})",
            )
        ax_raw.set_ylabel("normalized flux")
        ax_raw.ticklabel_format(axis="y", useOffset=False)
        ax_raw.legend(loc="upper right", fontsize=8, markerscale=4)
        ylim = _robust_ylim(np.concatenate([flux[usable_lc], trend[finite_trend]]))
        if ylim is not None:
            ax_raw.set_ylim(*ylim)

        ax_flat.plot(
            t[usable_flat],
            flat[usable_flat],
            ".",
            ms=2,
            color=_COLOR_FLUX,
            rasterized=True,
        )
        ax_flat.set_ylabel("flattened flux")
        ax_flat.set_xlabel("time [BTJD = BJD - 2457000]")
        ax_flat.ticklabel_format(axis="y", useOffset=False)
        ylim = _robust_ylim(flat[usable_flat])
        if ylim is not None:
            ax_flat.set_ylim(*ylim)

        _shade_intervals(ax_flat, lc.gaps, color=_COLOR_GAP, alpha=0.35, pad_d=0.0)
        _shade_intervals(ax_flat, lc.dumps, color=_COLOR_DUMP, alpha=0.5, pad_d=0.5 * cadence_d)
        for ev in events:
            half_width_d = 0.5 * ev.duration_h / _HOURS_PER_DAY
            ax_flat.axvspan(
                ev.t0 - half_width_d, ev.t0 + half_width_d, color=_COLOR_EVENT, alpha=0.3
            )
            ax_flat.text(
                ev.t0,
                0.97,
                f"#{ev.rank_in_star} SNR {ev.snr_emp:.1f}",
                transform=ax_flat.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8,
                color="darkred",
            )

        if ephemeris is not None and t.size:
            for t_pred in predicted_transit_times(ephemeris, float(t[0]), float(t[-1])):
                ax_flat.axvline(t_pred, color=_COLOR_EPHEMERIS, ls=":", lw=0.9)

        handles: list[Artist] = [
            Patch(facecolor=_COLOR_EVENT, alpha=0.3, label="event (+/- T14/2)"),
            Patch(facecolor=_COLOR_GAP, alpha=0.35, label="gap"),
            Patch(facecolor=_COLOR_DUMP, alpha=0.5, label="momentum dump"),
        ]
        if ephemeris is not None:
            handles.append(
                plt.Line2D([], [], color=_COLOR_EPHEMERIS, ls=":", lw=0.9, label="ephemeris")
            )
        ax_flat.legend(handles=handles, loc="lower right", fontsize=8)

        if t.size:
            ax_flat.set_xlim(float(t[0]), float(t[-1]))
        fig.suptitle(
            title or f"TIC {lc.tic_id}  Sector {lc.sector}  ({lc.author}, {lc.flux_column})"
        )
        fig.savefig(path, dpi=FIGURE_DPI, format="png")
    finally:
        plt.close(fig)
    return path


def predicted_transit_times(
    ephemeris: tuple[float, float], t_min: float, t_max: float
) -> list[float]:
    t0, period = ephemeris
    if not (period > 0) or not math.isfinite(period) or t_max < t_min:
        return []
    n_min = math.ceil((t_min - t0) / period)
    n_max = math.floor((t_max - t0) / period)
    return [t0 + n * period for n in range(n_min, n_max + 1)]


def _shade_intervals(
    ax: Axes, intervals: Iterable[Interval], *, color: str, alpha: float, pad_d: float
) -> None:
    for iv in intervals:
        ax.axvspan(iv.start - pad_d, iv.end + pad_d, color=color, alpha=alpha, lw=0)


def _robust_ylim(values: Sequence[float] | np.ndarray) -> tuple[float, float] | None:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return None
    lo = float(v.min())
    hi = float(np.percentile(v, _YLIM_UPPER_PERCENTILE))
    span = float(hi - lo)
    if span <= 0.0:
        span = max(abs(float(hi)) * 1e-3, 1e-6)
    pad = _YLIM_PAD_FRAC * span
    return float(lo) - pad, float(hi) + pad
