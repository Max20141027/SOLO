from __future__ import annotations

import numpy as np
import pytest
from solo.config import load_config
from solo.stages.s3_search.templates import Template, duration_grid_h, template_bank

CADENCE_D = 120.0 / 86400.0


@pytest.mark.parametrize(
    ("family", "ingress"),
    [("box", 0.0), ("trapezoid", 0.1), ("trapezoid", 0.25), ("trapezoid", 0.5)],
)
def test_profile_bounds_and_support(family: str, ingress: float) -> None:
    tpl = Template(family, 6.0, ingress)
    dt = np.linspace(-0.5, 0.5, 2001)
    p = tpl.profile(dt)
    assert p.shape == dt.shape
    assert p.min() >= 0.0 and p.max() <= 1.0
    assert np.all(p[np.abs(dt) > 0.125 + 1e-9] == 0.0)
    assert p[np.argmin(np.abs(dt))] == 1.0
    assert np.all(p[np.abs(dt) < 0.125 - 1e-9] > 0.0)


@pytest.mark.parametrize("ingress", [0.0, 0.1, 0.25, 0.5])
def test_profile_symmetric(ingress: float) -> None:
    family = "box" if ingress == 0.0 else "trapezoid"
    tpl = Template(family, 9.0, ingress)
    dt = np.linspace(-0.3, 0.3, 1201)
    p = tpl.profile(dt)
    assert np.allclose(p, p[::-1])


def test_box_profile_is_flat_on_closed_interval() -> None:
    tpl = Template("box", 6.0, 0.0)
    dt = np.arange(-95, 96) * CADENCE_D
    p = tpl.profile(dt)
    assert np.count_nonzero(p) == 181
    assert np.all(p[np.abs(dt) <= 90 * CADENCE_D] == 1.0)


def test_trapezoid_ramp_geometry() -> None:
    tpl = Template("trapezoid", 8.0, 0.25)
    hours = np.array([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    p = tpl.profile(hours / 24.0)
    assert np.allclose(p, [0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0])
    v = Template("trapezoid", 8.0, 0.5)
    assert np.allclose(v.profile(hours / 24.0), [0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.0])


@pytest.mark.parametrize("duration_h", [0.5, 6.0, 30.0])
@pytest.mark.parametrize("ingress", [0.0, 0.5])
def test_kernel_is_odd_centred_and_padded(duration_h: float, ingress: float) -> None:
    family = "box" if ingress == 0.0 else "trapezoid"
    k = Template(family, duration_h, ingress).kernel(CADENCE_D)
    assert k.ndim == 1 and k.size % 2 == 1
    mid = k.size // 2
    assert k[mid] == 1.0
    assert k[0] == 0.0 and k[-1] == 0.0
    assert np.allclose(k, k[::-1])
    half_cadences = 0.5 * duration_h / 24.0 / CADENCE_D
    expected_half = int(np.ceil(half_cadences - 1e-9)) + 1
    assert k.size == 2 * expected_half + 1


def test_kernel_six_hours_covers_181_cadences() -> None:
    k = Template("box", 6.0, 0.0).kernel(CADENCE_D)
    assert k.size == 183
    assert np.count_nonzero(k) == 181


def test_kernel_rejects_bad_cadence() -> None:
    with pytest.raises(ValueError):
        Template("box", 6.0, 0.0).kernel(0.0)


def test_template_validation() -> None:
    with pytest.raises(ValueError):
        Template("gaussian", 6.0, 0.0)
    with pytest.raises(ValueError):
        Template("box", -1.0, 0.0)
    with pytest.raises(ValueError):
        Template("trapezoid", 6.0, 0.7)
    with pytest.raises(ValueError):
        Template("box", 6.0, 0.1)
    with pytest.raises(ValueError):
        Template("comet", 6.0, 0.1)
    with pytest.raises(ValueError):
        Template("comet", 6.0, 0.0, 2.0)
    with pytest.raises(ValueError):
        Template("comet", 6.0, 0.25, 3.0, 0.0)
    assert Template("comet", 6.0, 0.25, 3.0).profile(np.zeros(3)).tolist() == [1.0, 1.0, 1.0]


def test_duration_grid_is_geometric(cfg) -> None:
    grid = duration_grid_h(cfg)
    s = cfg.search
    assert grid.size == s.n_durations
    assert grid[0] == pytest.approx(s.duration_min_h)
    assert grid[-1] == pytest.approx(s.duration_max_h)
    assert np.all(np.diff(grid) > 0)
    ratios = grid[1:] / grid[:-1]
    assert np.allclose(ratios, ratios[0])


def test_bank_size_matches_config(cfg) -> None:
    bank = template_bank(cfg)
    s = cfg.search
    n_ramps = len({f for f in s.ingress_fractions if f > 0})
    assert len(bank) == s.n_durations * (1 + n_ramps)
    assert len(bank) == 96
    assert len(set(bank)) == len(bank)
    assert {t.family for t in bank} == {"box", "trapezoid"}
    boxes = [t for t in bank if t.family == "box"]
    assert len(boxes) == s.n_durations
    assert all(t.ingress_frac == 0.0 for t in boxes)
    traps = [t for t in bank if t.family == "trapezoid"]
    assert {t.ingress_frac for t in traps} == {f for f in s.ingress_fractions if f > 0}
    assert np.allclose(sorted({t.duration_h for t in bank}), duration_grid_h(cfg))


def test_bank_families_from_config(cfg) -> None:
    box_only = load_config(overrides={"search": {"families": ["box"]}})
    assert len(template_bank(box_only)) == box_only.search.n_durations
    comet = load_config(overrides={"search": {"families": ["comet"]}})
    bank = template_bank(comet)
    assert len(bank) == comet.search.n_durations * len(comet.search.comet_tau_fracs)
    assert {t.family for t in bank} == {"comet"}


def test_bank_raises_on_empty_families() -> None:
    empty = load_config(overrides={"search": {"families": []}})
    assert empty.search.families == []
    with pytest.raises(ValueError, match="empty bank"):
        template_bank(empty)


def test_bank_raises_on_trapezoid_only_with_no_ingress() -> None:
    cfg = load_config(overrides={"search": {"families": ["trapezoid"], "ingress_fractions": [0.0]}})
    with pytest.raises(ValueError, match="empty bank"):
        template_bank(cfg)


def test_bank_nonempty_configs_still_work(cfg) -> None:
    assert len(template_bank(cfg)) > 0
    trapezoid_only = load_config(overrides={"search": {"families": ["trapezoid"]}})
    assert len(template_bank(trapezoid_only)) > 0
