from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from solo.models import DetrendRecord, EventRecord, Interval, LightCurveRecord

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MIN_PNG_BYTES = 5 * 1024


def _synthetic_records(
    *, with_nan: bool = False
) -> tuple[LightCurveRecord, DetrendRecord, EventRecord]:
    rng = np.random.default_rng(42)
    dt_d = 120.0 / 86400.0
    t = 1325.0 + dt_d * np.arange(5000)
    flux = 1.0 + rng.normal(0.0, 2e-4, t.size)
    t0, dur_h, depth = 1328.0, 3.0, 1e-3
    flux[np.abs(t - t0) < 0.5 * dur_h / 24.0] -= depth

    keep = ~((t > 1330.0) & (t < 1330.5))
    t, flux = t[keep], flux[keep]
    n = t.size
    usable = np.ones(n, dtype=bool)
    quality = np.zeros(n, dtype=np.int32)
    i_dump = int(np.searchsorted(t, 1331.0))
    quality[i_dump : i_dump + 3] = 32
    usable[i_dump : i_dump + 3] = False
    if with_nan:
        flux[10] = np.nan
        usable[10] = False

    lc = LightCurveRecord(
        tic_id=123,
        sector=7,
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        dilution_state="crowding_corrected",
        time=t,
        flux=flux,
        flux_err=np.full(n, 2e-4),
        quality=quality,
        usable=usable,
        segments=[Interval(start=float(t[0]), end=float(t[-1]), kind="segment")],
        gaps=[Interval(start=1330.0, end=1330.5, kind="gap")],
        dumps=[Interval(start=float(t[i_dump]), end=float(t[i_dump + 2]), kind="dump")],
    )
    det = DetrendRecord(
        tic_id=123,
        sector=7,
        method="biweight",
        params={"window_d": 0.5},
        trend=np.ones(n),
        flux_flat=flux.copy(),
        usable=usable,
        transit_mask=np.zeros(n, dtype=bool),
        cdpp_ppm={"1.0": 150.0},
        point_scatter_ppm=200.0,
        red_noise_beta=1.05,
    )
    ev = EventRecord(
        event_id="123-S007-01",
        tic_id=123,
        sector=7,
        t0=t0,
        duration_h=dur_h,
        depth_ppm=1000.0,
        depth_err_ppm=60.0,
        snr_white=16.7,
        snr_emp=14.2,
        dlogl=139.4,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )
    return lc, det, ev


def test_backend_is_agg() -> None:
    import matplotlib
    import solo.plotting  # noqa: F401 - importing selects the backend

    assert matplotlib.get_backend().lower() == "agg"


def test_plot_writes_png_with_events_and_ephemeris(tmp_path: Path) -> None:
    from solo.plotting import plot_lightcurve_with_events

    lc, det, ev = _synthetic_records()
    target = tmp_path / "figures" / "TIC123_S7.png"
    out = plot_lightcurve_with_events(
        lc, det, [ev], target, title="synthetic", ephemeris=(ev.t0, 2.5)
    )
    assert out == target
    assert out.exists()
    assert out.stat().st_size > MIN_PNG_BYTES
    assert out.read_bytes()[:8] == PNG_SIGNATURE


def test_plot_without_events_or_ephemeris_and_with_nan(tmp_path: Path) -> None:
    from solo.plotting import plot_lightcurve_with_events

    lc, det, _ = _synthetic_records(with_nan=True)
    out = plot_lightcurve_with_events(lc, det, [], tmp_path / "plain.png")
    assert out.exists()
    assert out.stat().st_size > MIN_PNG_BYTES


def test_plot_closes_figure_when_savefig_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib.figure
    import matplotlib.pyplot as plt
    from solo.plotting import plot_lightcurve_with_events

    lc, det, ev = _synthetic_records()
    before = plt.get_fignums()

    def _boom(self: matplotlib.figure.Figure, *args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated savefig failure")

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _boom)

    with pytest.raises(RuntimeError, match="simulated savefig failure"):
        plot_lightcurve_with_events(lc, det, [ev], tmp_path / "err.png")

    assert plt.get_fignums() == before, "Figure leaked into matplotlib's Gcf registry"


def test_predicted_transit_times_cover_the_data_range() -> None:
    from solo.plotting import predicted_transit_times

    times = predicted_transit_times((1325.504, 6.2679), 1325.297, 1353.177)
    assert times == pytest.approx([1325.504 + n * 6.2679 for n in range(5)])
    assert predicted_transit_times((1325.504, 6.2679), 1326.0, 1331.0) == []
    assert predicted_transit_times((0.0, 0.0), 0.0, 10.0) == []
