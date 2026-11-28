from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from solo.inject.completeness import LEVELS, TEFF_BINS_K, completeness_table, observed

TABLE_KEYS = ("tmag_bin", "rp_rearth", "t14_h", "b")
BIN_ORDER = ("6-8", "8-10", "10-12", "12-14")


def _heatmaps(table: pd.DataFrame, column: str, title: str, path: Path) -> None:
    radii = sorted(table["rp_rearth"].unique())
    durations = sorted(table["t14_h"].unique())
    bins = [b for b in BIN_ORDER if b in set(table["tmag_bin"])]
    fig, axes = plt.subplots(1, len(bins), figsize=(4.2 * len(bins), 4.4), squeeze=False)
    image = None
    for ax, label in zip(axes[0], bins, strict=True):
        part = table[table["tmag_bin"] == label]
        grid = np.full((len(radii), len(durations)), np.nan)
        for row in part.to_dict("records"):
            grid[radii.index(row["rp_rearth"]), durations.index(row["t14_h"])] = row[column]
        image = ax.imshow(grid, origin="lower", vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
        for i in range(len(radii)):
            for j in range(len(durations)):
                if np.isfinite(grid[i, j]):
                    shade = "black" if grid[i, j] > 0.6 else "white"
                    ax.text(
                        j,
                        i,
                        f"{100 * grid[i, j]:.0f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color=shade,
                    )
        ax.set_xticks(range(len(durations)), [f"{d:g}" for d in durations])
        ax.set_yticks(range(len(radii)), [f"{r:g}" for r in radii])
        ax.set_xlabel("dip length (hours)")
        ax.set_title(f"TESS magnitude {label}")
    axes[0][0].set_ylabel("planet size (Earth = 1)")
    if image is not None:
        fig.colorbar(image, ax=axes[0].tolist(), shrink=0.8, label="fraction found")
    fig.suptitle(title)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _teff_bin(values: pd.Series) -> pd.Series:
    edges = list(TEFF_BINS_K)
    labels = [f"{edges[i]:.0f}-{edges[i + 1]:.0f}" for i in range(len(edges) - 1)]
    return pd.cut(values, bins=edges, labels=labels).astype(str)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Completeness tables and maps from a fake-planet run."
    )
    parser.add_argument("injections", type=Path, help="injections.parquet from solo inject")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--min-coverage", type=float, default=0.5)
    args = parser.parse_args(argv)
    frame = pd.read_parquet(args.injections)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    seen = observed(frame, args.min_coverage)
    summary: dict[str, object] = {
        "n_injections": len(frame),
        "n_errors": int((frame["error"].fillna("") != "").sum()) if "error" in frame else 0,
        "n_observed": len(seen),
        "rules_version": sorted(int(v) for v in frame["rules_version"].dropna().unique()),
        "git_sha": sorted(str(v) for v in frame["git_sha"].dropna().unique()),
        "covers": "search stages 1-3 plus the light-curve checks; not the pixel, asteroid, "
        "neighbour or catalogue checks",
    }
    for name, subset in (("all", frame), ("observed", seen)):
        full = completeness_table(subset, TABLE_KEYS)
        full.to_csv(out / f"completeness_cells_{name}.csv", index=False)
        no_b = completeness_table(subset, ("tmag_bin", "rp_rearth", "t14_h"))
        no_b.to_csv(out / f"completeness_tmag_rp_t14_{name}.csv", index=False)
        completeness_table(subset, ("b",)).to_csv(
            out / f"completeness_by_b_{name}.csv", index=False
        )
        completeness_table(subset, ("rp_rearth", "b")).to_csv(
            out / f"completeness_rp_b_{name}.csv", index=False
        )
        with_teff = subset.assign(teff_bin=_teff_bin(subset["teff_k"]))
        completeness_table(with_teff, ("teff_bin", "rp_rearth")).to_csv(
            out / f"completeness_teff_rp_{name}.csv", index=False
        )
        for column, words in LEVELS:
            _heatmaps(
                no_b,
                f"c_{column}",
                f"Fraction of fake planets {words} ({name} times, averaged over impact parameter)",
                out / f"map_{column}_{name}.png",
            )
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
