from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from pathlib import Path

# On GitHub's build machines the command-line helper colours its help text, which puts
# control codes between the letters the tests look for. This has to be set before the
# helper is first imported, so it stands here, above the other imports.
os.environ.setdefault("_TYPER_FORCE_DISABLE_TERMINAL", "1")

import numpy as np
import pytest
import structlog
from solo.logging import get_logger

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"
PIMEN_NPZ = FIXTURE_DIR / "pimen_s1.npz"
PIMEN_META = FIXTURE_DIR / "pimen_s1_meta.json"

PIMEN_TIC = 261136679
PIMEN_C_PERIOD_D = 6.2679
PIMEN_C_EPOCH_BTJD = 1325.504
PIMEN_C_DEPTH_PPM = 290.0
PIMEN_C_DURATION_H = 3.0


@pytest.fixture(autouse=True)
def _ignore_local_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("solo.config.LOCAL_CONFIG_NAME", "local.disabled.yaml")
    monkeypatch.setenv("SOLO_IGNORE_LOCAL_CONFIG", "1")
    monkeypatch.delenv("SOLO_DRIVE_LABEL", raising=False)
    # SOLO keeps 50 GB of the data drive free. A test must not pass or fail by how full
    # this computer's disk happens to be (GitHub's machines have about 17 GB free), so the
    # tests run with no floor. A test about the floor sets its own on the settings it uses.
    monkeypatch.setenv("SOLO_DISK_FLOOR_GB", "0")


@pytest.fixture(autouse=True)
def _isolate_notifications(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SOLO_NOTIFY_DESKTOP", "0")
    monkeypatch.setenv("SOLO_NOTIFY_PATH", str(tmp_path / "notifications.jsonl"))
    yield
    from solo.data.guard import reset_implicit_sessions

    reset_implicit_sessions()


@pytest.fixture(autouse=True)
def _test_client_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """The app answers only to this computer's own names; the test client calls itself
    "testserver", so let that name in for tests."""
    import sys

    server = sys.modules.get("solo.app.server")
    if server is not None:
        monkeypatch.setattr(server, "LOCAL_HOSTS", server.LOCAL_HOSTS | {"testserver"})


@pytest.fixture(autouse=True)
def _stdlib_structlog_configured():
    root = logging.getLogger()
    level = root.level
    get_logger("tests")
    yield
    for handler in list(root.handlers):
        if handler.get_name() == "solo":
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)
    structlog.reset_defaults()
    get_logger("tests")


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from solo.config import load_config

    monkeypatch.setenv("SOLO_DATA_DIR", str(tmp_path / "solo_data"))
    return load_config()


@pytest.fixture
def synthetic_lc() -> Callable[..., dict[str, np.ndarray]]:
    def _make(
        n_days: float = 27.4,
        cadence_s: float = 120.0,
        sigma_ppm: float = 200.0,
        seed: int = 0,
        dip: tuple[float, float, float] | None = None,
        gap: tuple[float, float] | None = None,
        flare_at: tuple[float, float, int] | None = None,
        dump_at: tuple[float, int] | None = None,
        nan_at: list[float] | None = None,
        t_start: float = 1325.0,
        level: float = 1000.0,
    ) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        dt = cadence_s / 86400.0
        n = round(n_days / dt)
        time = t_start + dt * np.arange(n)
        flux = np.ones(n)
        if dip is not None:
            t0, dur_h, depth_ppm = dip
            in_tr = np.abs(time - t0) < 0.5 * dur_h / 24.0
            flux[in_tr] -= depth_ppm * 1e-6
        flux += rng.normal(0.0, sigma_ppm * 1e-6, n)
        quality = np.zeros(n, dtype=np.int32)
        if flare_at is not None:
            t_f, amp_ppm, n_c = flare_at
            i0 = int(np.searchsorted(time, t_f))
            flux[i0 : i0 + n_c] += amp_ppm * 1e-6
        if dump_at is not None:
            t_d, n_c = dump_at
            i0 = int(np.searchsorted(time, t_d))
            quality[i0 : i0 + n_c] |= 32
        keep = np.ones(n, dtype=bool)
        if gap is not None:
            keep &= ~((time >= gap[0]) & (time <= gap[1]))
        time, flux, quality = time[keep], flux[keep], quality[keep]
        flux = flux * level
        flux_err = np.full(flux.size, sigma_ppm * 1e-6 * level)
        if nan_at:
            for t_nan in nan_at:
                flux[int(np.argmin(np.abs(time - t_nan)))] = np.nan
        return {"time": time, "flux": flux, "flux_err": flux_err, "quality": quality}

    return _make


@pytest.fixture
def pimen_arrays() -> dict[str, np.ndarray | dict]:
    if not PIMEN_NPZ.exists():
        pytest.skip("Pi Mensae fixture not built yet (tests/fixtures/make_pimen_fixture.py)")
    with np.load(PIMEN_NPZ) as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}
    meta = json.loads(PIMEN_META.read_text(encoding="utf-8")) if PIMEN_META.exists() else {}
    return {
        "time": arrays["time"].astype(np.float64),
        "flux": arrays["flux"].astype(np.float64),
        "flux_err": arrays["flux_err"].astype(np.float64),
        "quality": arrays["quality"].astype(np.int32),
        "meta": meta,
    }


@pytest.fixture
def pimen_lc(cfg, pimen_arrays):
    from solo.stages.s1_ingest import clean

    a = pimen_arrays
    return clean(
        a["time"],
        a["flux"],
        a["flux_err"],
        a["quality"],
        cfg=cfg,
        tic_id=PIMEN_TIC,
        sector=1,
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        dilution_state="crowding_corrected",
        source_file=str(PIMEN_NPZ.name),
        meta=a["meta"],
    )
