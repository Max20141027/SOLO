"""Read-only access to SOLO run folders for the app."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solo.io.rundir import RunDir
from solo.run_record import run_record

__all__ = ["RunStore", "clean", "downsample"]

MAX_POINTS = 20_000
_TABLE_COLUMNS = (
    "event_id",
    "tic_id",
    "sector",
    "rank_in_star",
    "t0",
    "duration_h",
    "depth_ppm",
    "depth_err_ppm",
    "snr_emp",
    "snr_white",
    "template_family",
    "verdict",
    "stopped_at",
    "n_fail",
    "n_uncertain",
    "tmag",
    "teff_k",
    "radius_rsun",
    "toi_at_time",
    "toi_id",
    "spoc_tce",
    "m1_score",
    "m2_score",
    "lead_grade",
)
ML_FILE = "s4_ml.parquet"
LEADS_FILE = "vet_leads.json"


def clean(value: Any) -> Any:
    """Turn numpy, pandas and NaN values into plain JSON-safe values."""
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return value
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [clean(v) for v in value]
    if isinstance(value, pd.Timestamp | datetime):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    return str(value)


def downsample(n: int, limit: int = MAX_POINTS) -> slice:
    """A stride that keeps at most ``limit`` points out of ``n``."""
    step = max(1, math.ceil(n / limit)) if limit > 0 else 1
    return slice(None, None, step)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _stamp(path: Path) -> tuple[str, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (str(path), st.st_mtime_ns, st.st_size)


class _Kept:
    """The last few things read from disk, kept until the file changes.

    Whole-sector runs have tables of tens of thousands of rows that every page and
    every dip picture used to read again from disk.
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self._items: dict[Any, Any] = {}
        self._lock = threading.Lock()

    def get(self, key: Any, make: Callable[[], Any]) -> Any:
        with self._lock:
            if key in self._items:
                value = self._items.pop(key)
                self._items[key] = value  # most recently used goes last
                return value
        value = make()
        with self._lock:
            self._items[key] = value
            while len(self._items) > self.size:
                self._items.pop(next(iter(self._items)))
        return value


_FRAMES = _Kept(24)
_VETTING = _Kept(2)  # these are the biggest tables, so only two runs at a time


def _read_frame(path: Path) -> pd.DataFrame | None:
    """A run table, read once and kept until the file changes. Callers must not change it."""
    key = _stamp(path)
    if key is None:
        return None
    return _FRAMES.get(key, lambda: pd.read_parquet(path))


def _read_leads(path: Path) -> dict[str, str]:
    """event_id -> grade for the leads the checks announced (vet_leads.json)."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for value in raw.values():
            if isinstance(value, dict) and value.get("event_id"):
                out[str(value["event_id"])] = str(value.get("grade") or "lead")
    return out


def _vetting_rows(path: Path, event_id: str) -> pd.DataFrame | None:
    """One dip's rows of the (very large) check results table, without reading it all again."""
    key = _stamp(path)
    if key is None:
        return None

    def build() -> tuple[Any, dict[str, np.ndarray]]:
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        ids = table.column("event_id").to_numpy(zero_copy_only=False)
        codes, uniques = pd.factorize(ids)
        order = np.argsort(codes, kind="stable")
        bounds = np.searchsorted(codes[order], np.arange(len(uniques) + 1))
        index = {str(u): order[bounds[i] : bounds[i + 1]] for i, u in enumerate(uniques)}
        return table, index

    table, index = _VETTING.get(key, build)
    rows = index.get(event_id)
    if rows is None:
        return table.slice(0, 0).to_pandas()
    return table.take(rows).to_pandas()


def _mtime(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")
    except OSError:
        return None


_BULK_NAME = re.compile(r"^.*?-(\d{16})-.*lc\.fits$")
_DETREND_NAME = re.compile(r"^TIC(\d+)_S\d+_b\d+_i\d+\.npz$")


@dataclass
class RunStore:
    """Everything the app reads lives under ``data_root``."""

    data_root: Path
    _cache: dict[tuple[str, int, int], dict[str, Any]] = field(default_factory=dict, repr=False)
    _counts_cache: dict[str, Any] = field(default_factory=dict, repr=False)
    _folder_index: dict[str, tuple[float, dict[int, list[str]]]] = field(
        default_factory=dict, repr=False
    )

    @property
    def runs_root(self) -> Path:
        return Path(self.data_root) / "runs"

    def run_dir(self, run_id: str) -> RunDir:
        rd = RunDir.locate(self.data_root, run_id)  # validates the id: no path tricks
        if not rd.root.is_dir():
            raise FileNotFoundError(run_id)
        return rd

    # ----- runs -------------------------------------------------------------------------

    def list_runs(self) -> list[dict[str, Any]]:
        if not self.runs_root.is_dir():
            return []
        out = []
        for path in sorted(self.runs_root.iterdir()):
            if not path.is_dir():
                continue
            try:
                rd = RunDir.locate(self.data_root, path.name)
            except ValueError:
                continue
            out.append(self._run_card(rd))
        out.sort(key=lambda r: r.get("updated_at") or "", reverse=True)
        return out

    def _counts(self, rd: RunDir) -> dict[str, Any]:
        """Counts straight from the run's tables, for runs without a report (summary.json)."""
        paths = [p for p in (rd.events_path, rd.verdicts_path, rd.stars_path) if p.is_file()]
        stamp = tuple((str(p), p.stat().st_mtime) for p in paths)
        hit = self._counts_cache.get(rd.run_id)
        if hit and hit[0] == stamp:
            return hit[1]
        out: dict[str, Any] = {}
        try:
            import pyarrow.parquet as pq

            if rd.events_path.is_file():
                cols = pq.read_schema(rd.events_path).names
                if "above_threshold" in cols:
                    t = pq.read_table(rd.events_path, columns=["above_threshold"]).column(0)
                    out["n_raw_events"] = int(sum(1 for v in t.to_pylist() if v))
                else:
                    out["n_raw_events"] = pq.ParquetFile(rd.events_path).metadata.num_rows
            if rd.stars_path.is_file():
                out["n_processed"] = pq.ParquetFile(rd.stars_path).metadata.num_rows
            if rd.verdicts_path.is_file():
                v = pq.read_table(rd.verdicts_path, columns=["event_id", "verdict"]).to_pandas()
                counts = v.drop_duplicates("event_id", keep="last")["verdict"].value_counts()
                out["n_survivors"] = int(counts.get("survivor", 0))
                out["n_rejected"] = int(counts.get("rejected", 0))
                out["n_known"] = int(counts.get("known", 0))
        except Exception:
            out = {}
        self._counts_cache[rd.run_id] = (stamp, out)
        return out

    def _run_card(self, rd: RunDir) -> dict[str, Any]:
        summary = _read_json(rd.summary_path)
        if summary.get("n_survivors") is None or summary.get("n_raw_events") is None:
            summary = {**self._counts(rd), **{k: v for k, v in summary.items() if v is not None}}
        sector_info = _read_json(rd.sector_path)
        has_events = rd.events_path.is_file() or rd.enriched_events_path.is_file()
        newest = max(
            (p for p in (rd.summary_path, rd.enriched_events_path, rd.events_path) if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            default=rd.root,
        )
        return clean(
            {
                "run_id": rd.run_id,
                "sector": summary.get("sector", sector_info.get("sector")),
                "vetted": bool(summary.get("vetted", rd.verdicts_path.is_file())),
                # The checks stopped part-way (a download limit, a catalogue that was down).
                "vet_paused": bool(_read_json(rd.root / "vet_run.json").get("paused")),
                "has_events": has_events,
                "has_summary": rd.summary_path.is_file(),
                "n_raw_events": summary.get("n_raw_events"),
                "n_survivors": summary.get("n_survivors"),
                "n_rejected": summary.get("n_rejected"),
                "n_known": summary.get("n_known"),
                "n_stars": summary.get("n_processed", summary.get("n_targets")),
                "n_promising": summary.get("n_promising"),
                "updated_at": _mtime(newest),
            }
        )

    def run_summary(self, run_id: str) -> dict[str, Any]:
        rd = self.run_dir(run_id)
        card = self._run_card(rd)
        card["summary"] = clean(_read_json(rd.summary_path))
        card["record"] = clean(run_record(rd))
        return card

    # ----- candidates -------------------------------------------------------------------

    def _events(self, rd: RunDir) -> pd.DataFrame:
        """The run's dips above the signal threshold (kept until the file changes)."""
        path = rd.enriched_events_path if rd.enriched_events_path.is_file() else rd.events_path
        key = _stamp(path)
        if key is None:
            return pd.DataFrame()

        def build() -> pd.DataFrame:
            frame = _read_frame(path)
            if frame is None:
                return pd.DataFrame()
            if "above_threshold" in frame.columns:
                frame = frame[frame["above_threshold"].fillna(False).astype(bool)]
            return frame.reset_index(drop=True)

        return _FRAMES.get(("events", key), build)

    def _candidate_stamps(self, rd: RunDir) -> tuple[Any, ...]:
        paths = (
            rd.enriched_events_path,
            rd.events_path,
            rd.verdicts_path,
            rd.stars_path,
            rd.flags_path,
            rd.root / ML_FILE,
            rd.root / LEADS_FILE,
        )
        return tuple(_stamp(p) for p in paths)

    def candidates_version(self, run_id: str) -> str:
        """Changes whenever any table behind the dip list changes."""
        rd = self.run_dir(run_id)
        text = repr((rd.run_id, self._candidate_stamps(rd)))
        return hashlib.sha1(text.encode(), usedforsecurity=False).hexdigest()[:16]

    def candidates_json(self, run_id: str, verdict: str | None = None) -> bytes:
        """The candidates list as JSON, made once per version of the run's tables."""
        rd = self.run_dir(run_id)
        key = ("candidates", rd.run_id, verdict, self._candidate_stamps(rd))

        def build() -> bytes:
            rows = self.candidates(run_id)
            if verdict is not None:
                rows = [r for r in rows if r.get("verdict") == verdict]
            return json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()

        return bytes(_FRAMES.get(key, build))

    def candidates(self, run_id: str) -> list[dict[str, Any]]:
        rd = self.run_dir(run_id)
        events = self._events(rd)
        if events.empty:
            return []
        table = events.copy()
        verdicts = _read_frame(rd.verdicts_path)
        if verdicts is not None and not verdicts.empty:
            keep = [
                c
                for c in ("event_id", "verdict", "stopped_at", "n_fail", "n_uncertain")
                if c in verdicts.columns
            ]
            table = table.merge(
                verdicts[keep].drop_duplicates("event_id"), on="event_id", how="left"
            )
        stars = _read_frame(rd.stars_path)
        if stars is not None and not stars.empty and "tic_id" in stars.columns:
            keep = [c for c in ("tic_id", "tmag", "teff_k", "radius_rsun") if c in stars.columns]
            table = table.merge(stars[keep].drop_duplicates("tic_id"), on="tic_id", how="left")
        flags = _read_frame(rd.flags_path)
        if flags is not None and not flags.empty:
            keep = [
                c for c in ("event_id", "toi_at_time", "toi_id", "spoc_tce") if c in flags.columns
            ]
            table = table.merge(flags[keep].drop_duplicates("event_id"), on="event_id", how="left")
        ml = _read_frame(rd.root / ML_FILE)
        if ml is not None and not ml.empty and "event_id" in ml.columns:
            keep = [c for c in ("event_id", "m1_score", "m2_score") if c in ml.columns]
            if len(keep) > 1:
                table = table.merge(ml[keep].drop_duplicates("event_id"), on="event_id", how="left")
        leads = _read_leads(rd.root / LEADS_FILE)
        if leads:
            table["lead_grade"] = table["event_id"].map(leads)
        cols = [c for c in _TABLE_COLUMNS if c in table.columns]
        table = table[cols].sort_values(["snr_emp", "event_id"], ascending=[False, True])
        return [clean(row) for row in table.to_dict("records")]

    def candidate(self, run_id: str, event_id: str) -> dict[str, Any]:
        rd = self.run_dir(run_id)
        events = self._events(rd)
        if events.empty or event_id not in set(events["event_id"]):
            raise KeyError(event_id)
        row = events[events["event_id"] == event_id].iloc[0].to_dict()
        for name in ("level1_shape", "level2_evidence", "periodic"):
            text = row.get(name)
            row[name] = json.loads(text) if isinstance(text, str) and text else {}
        out: dict[str, Any] = {"event": clean(row)}
        verdicts = _read_frame(rd.verdicts_path)
        if verdicts is not None and not verdicts.empty:
            match = verdicts[verdicts["event_id"] == event_id]
            if not match.empty:
                verdict = match.iloc[-1].to_dict()
                reasons = verdict.get("reasons")
                if isinstance(reasons, str):
                    try:
                        verdict["reasons"] = json.loads(reasons)
                    except ValueError:
                        verdict["reasons"] = [reasons]
                out["verdict"] = clean(verdict)
        vetting = _vetting_rows(rd.vetting_path, event_id)
        tests: list[dict[str, Any]] = []
        if vetting is not None and not vetting.empty:
            rows = vetting.drop_duplicates("test", keep="last")
            for test in rows.sort_values(["tier", "test"]).to_dict("records"):
                for name in ("metrics", "thresholds"):
                    text = test.get(name)
                    if isinstance(text, str) and text:
                        with contextlib.suppress(ValueError):
                            test[name] = json.loads(text)
                tests.append(clean(test))
        out["tests"] = tests
        stars = _read_frame(rd.stars_path)
        if stars is not None and "tic_id" in stars.columns:
            match = stars[stars["tic_id"] == row["tic_id"]]
            out["star"] = clean(match.iloc[0].to_dict()) if not match.empty else None
        others = events[(events["tic_id"] == row["tic_id"]) & (events["event_id"] != event_id)]
        out["other_events"] = clean(others["event_id"].tolist())
        out["record"] = clean(run_record(rd))
        return out

    # ----- light curves -----------------------------------------------------------------

    def _index(self, folder: Path, pattern: re.Pattern[str]) -> dict[int, list[str]]:
        """File names in a big folder, by TIC number.

        A whole-sector folder holds tens of thousands of files, and searching it for every
        star took seconds on Windows. It is read once and read again only if it changes.
        """
        try:
            stamp = folder.stat().st_mtime
        except OSError:
            return {}
        key = str(folder)
        hit = self._folder_index.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
        out: dict[int, list[str]] = {}
        with contextlib.suppress(OSError), os.scandir(folder) as it:
            for entry in it:
                m = pattern.match(entry.name)
                if m:
                    out.setdefault(int(m.group(1)), []).append(entry.name)
        for names in out.values():
            names.sort()
        self._folder_index[key] = (stamp, out)
        return out

    def _bulk_fits(self, tic_id: int, sector: int) -> Path | None:
        folder = Path(self.data_root) / "cache" / "bulk" / f"s{sector:04d}"
        names = self._index(folder, _BULK_NAME).get(tic_id)
        return folder / names[0] if names else None

    def _arrays(self, rd: RunDir, tic_id: int, sector: int) -> dict[str, Any]:
        """Time, normalised flux and (if saved) flattened flux for one star, cached."""
        from solo.io.records import load_detrend, load_lightcurve

        key = (rd.run_id, tic_id, sector)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        npz = rd.lc_path(tic_id, sector)
        source = "run"
        if npz.is_file():
            lc = load_lightcurve(npz)
        else:
            fits = self._bulk_fits(tic_id, sector)
            if fits is None:
                raise FileNotFoundError(f"no light curve for TIC {tic_id} sector {sector} here")
            from solo.config import load_config
            from solo.stages.s1_ingest import ingest_file

            lc = ingest_file(fits, load_config(None))
            source = "cache"
        time = np.asarray(lc.time, dtype=float)
        flux = np.asarray(lc.flux, dtype=float)
        usable = np.asarray(lc.usable, dtype=bool) & np.isfinite(flux)
        median = float(np.nanmedian(flux[usable])) if usable.any() else 1.0
        norm = flux / median if median else flux
        flat = None
        prefix = f"TIC{tic_id}_S{sector:03d}_b"
        detrends = [
            rd.detrend_dir / n
            for n in self._index(rd.detrend_dir, _DETREND_NAME).get(tic_id, [])
            if n.startswith(prefix)
        ]
        if detrends:
            det = load_detrend(detrends[-1])
            if len(det.flux_flat) == len(time):
                flat = np.asarray(det.flux_flat, dtype=float)
        out = {
            "lc": lc,
            "time": time,
            "norm": norm,
            "flat": flat,
            "usable": usable,
            "source": source,
        }
        if len(self._cache) >= 64:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = out
        return out

    def cutout(self, run_id: str, event_id: str, *, n_bins: int = 80) -> dict[str, Any]:
        """The light curve around one dip: binned, locally levelled, hours from mid-dip."""
        rd = self.run_dir(run_id)
        events = self._events(rd)
        if events.empty or event_id not in set(events["event_id"]):
            raise KeyError(event_id)
        ev = events[events["event_id"] == event_id].iloc[0]
        t0, dur_h = float(ev["t0"]), float(ev["duration_h"])
        arrays = self._arrays(rd, int(ev["tic_id"]), int(ev["sector"]))
        y_all = arrays["flat"] if arrays["flat"] is not None else arrays["norm"]
        half_d = max(3.0 * dur_h / 24.0, 0.4)
        sel = arrays["usable"] & (np.abs(arrays["time"] - t0) <= half_d)
        hours = (arrays["time"][sel] - t0) * 24.0
        y = y_all[sel]
        outside = np.abs(hours) > 0.75 * dur_h
        if outside.sum() >= 5:
            # level the window with a straight line through the points outside the dip
            coef = np.polyfit(hours[outside], y[outside], 1)
            y = y / np.polyval(coef, hours)
        edges = np.linspace(-half_d * 24.0, half_d * 24.0, n_bins + 1)
        idx = np.digitize(hours, edges) - 1
        bh, bf, be = [], [], []
        for i in range(n_bins):
            m = idx == i
            if m.sum() >= 2:
                bh.append(float(hours[m].mean()))
                bf.append(float(np.median(y[m])))
                be.append(float(np.std(y[m]) / np.sqrt(m.sum())))
        step = downsample(len(hours), 3000)
        return clean(
            {
                "event_id": event_id,
                "t0": t0,
                "duration_h": dur_h,
                "depth_ppm": float(ev["depth_ppm"]),
                "window_h": half_d * 24.0,
                "hours": np.round(hours[step], 4),
                "flux": np.round(y[step], 7),
                "bin_hours": np.round(np.array(bh), 4),
                "bin_flux": np.round(np.array(bf), 7),
                "bin_err": np.round(np.array(be), 7),
                "flattened": arrays["flat"] is not None,
            }
        )

    def lightcurve(
        self, run_id: str, tic_id: int, sector: int, *, max_points: int = MAX_POINTS
    ) -> dict[str, Any]:
        """Light curve already on this computer. Never downloads anything."""
        rd = self.run_dir(run_id)
        arrays = self._arrays(rd, tic_id, sector)
        lc, time, norm, flat, usable, source = (
            arrays["lc"],
            arrays["time"],
            arrays["norm"],
            arrays["flat"],
            arrays["usable"],
            arrays["source"],
        )
        keep = np.flatnonzero(usable)
        step = downsample(len(keep), max_points)
        keep = keep[step]
        return clean(
            {
                "tic_id": tic_id,
                "sector": sector,
                "source": source,
                "author": lc.author,
                "cadence_s": lc.cadence_s,
                "n_points": int(usable.sum()),
                "n_shown": len(keep),
                "time": np.round(time[keep], 6),
                "flux": np.round(norm[keep], 7),
                "flat": None if flat is None else np.round(flat[keep], 7),
                "gaps": [g.model_dump() for g in lc.gaps],
                "dumps": [d.model_dump() for d in lc.dumps],
            }
        )
