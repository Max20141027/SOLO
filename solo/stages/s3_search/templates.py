from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from solo.config import SoloConfig
from solo.models import EventRecord

HOURS_PER_DAY = 24.0

DEFAULT_COMET_EXTENT_TAUS = 5.0

_EDGE_TOL_D = 1e-12

_CADENCE_TOL = 1e-9

_FAMILIES = ("box", "trapezoid", "comet")


@dataclass(frozen=True)
class Template:
    family: str
    duration_h: float
    ingress_frac: float
    egress_tau_frac: float = 0.0
    extent_taus: float = DEFAULT_COMET_EXTENT_TAUS

    def __post_init__(self) -> None:
        if self.family not in _FAMILIES:
            raise ValueError(
                f"unknown template family {self.family!r}; expected one of {_FAMILIES}"
            )
        if not self.duration_h > 0.0:
            raise ValueError(f"duration_h must be positive, got {self.duration_h}")
        if not 0.0 <= self.ingress_frac <= 0.5:
            raise ValueError(f"ingress_frac must be within [0, 0.5], got {self.ingress_frac}")
        if self.family == "box" and self.ingress_frac != 0.0:
            raise ValueError("box templates must have ingress_frac == 0")
        if self.egress_tau_frac < 0.0:
            raise ValueError("egress_tau_frac must be >= 0")
        if self.family == "comet":
            if not self.ingress_frac > 0.0:
                raise ValueError("comet templates need ingress_frac > 0")
            if not self.egress_tau_frac > 0.0:
                raise ValueError("comet templates need egress_tau_frac > 0")
            if not self.extent_taus > 0.0:
                raise ValueError(f"extent_taus must be positive, got {self.extent_taus}")

    @property
    def duration_d(self) -> float:
        return self.duration_h / HOURS_PER_DAY

    @property
    def ingress_h(self) -> float:
        return self.duration_h * self.ingress_frac

    @property
    def tau_h(self) -> float:
        return self.ingress_h * self.egress_tau_frac if self.family == "comet" else 0.0

    @property
    def support_d(self) -> tuple[float, float]:
        if self.family == "comet":
            return (-self.ingress_h / HOURS_PER_DAY, self.extent_taus * self.tau_h / HOURS_PER_DAY)
        half_d = 0.5 * self.duration_d
        return (-half_d, half_d)

    def _comet_profile(self, dt: np.ndarray) -> np.ndarray:
        d_in = self.ingress_h / HOURS_PER_DAY
        tau = self.tau_h / HOURS_PER_DAY
        out = np.zeros(dt.shape, dtype=np.float64)
        rising = (dt >= -d_in - _EDGE_TOL_D) & (dt < 0.0)
        out[rising] = np.clip(1.0 + dt[rising] / d_in, 0.0, 1.0)
        decaying = (dt >= 0.0) & (dt <= self.extent_taus * tau + _EDGE_TOL_D)
        out[decaying] = np.exp(-dt[decaying] / tau)
        return out

    def profile(self, dt_d: np.ndarray) -> np.ndarray:
        dt = np.asarray(dt_d, dtype=np.float64)
        if self.family == "comet":
            return self._comet_profile(dt)
        half_d = 0.5 * self.duration_d
        abs_dt = np.abs(dt)
        inside = abs_dt <= half_d + _EDGE_TOL_D
        out = np.zeros(dt.shape, dtype=np.float64)
        if self.ingress_frac <= 0.0:
            out[inside] = 1.0
            return out
        ramp_d = self.ingress_frac * self.duration_d
        edge_distance = half_d - abs_dt[inside]
        out[inside] = np.clip(edge_distance / ramp_d, 0.0, 1.0)
        return out

    def kernel(self, cadence_d: float) -> np.ndarray:
        if not cadence_d > 0.0:
            raise ValueError(f"cadence_d must be positive, got {cadence_d}")
        lo, hi = self.support_d
        half_d = max(-lo, hi)
        n_half = int(np.ceil(half_d / cadence_d - _CADENCE_TOL)) + 1
        offsets = np.arange(-n_half, n_half + 1, dtype=np.float64) * cadence_d
        return self.profile(offsets)


def duration_grid_h(cfg: SoloConfig) -> np.ndarray:
    s = cfg.search
    if s.duration_max_h < s.duration_min_h:
        raise ValueError(
            f"search.duration_max_h ({s.duration_max_h}) < duration_min_h ({s.duration_min_h})"
        )
    return np.geomspace(s.duration_min_h, s.duration_max_h, s.n_durations)


def _comet_tau_fracs(cfg: SoloConfig) -> list[float]:
    fracs = list(dict.fromkeys(float(f) for f in cfg.search.comet_tau_fracs))
    if not fracs:
        raise ValueError(
            "search.families includes 'comet' but search.comet_tau_fracs is empty; "
            "give at least one egress decay fraction >= 1"
        )
    bad = [f for f in fracs if not f >= 1.0]
    if bad:
        raise ValueError(
            f"search.comet_tau_fracs must all be >= 1 (tau no shorter than the ingress), got {bad}"
        )
    return fracs


def comet_template(duration_h: float, tau_frac: float, extent_taus: float) -> Template:
    return Template("comet", duration_h, 1.0 / (1.0 + tau_frac), tau_frac, extent_taus)


def template_from_event(event: EventRecord, cfg: SoloConfig) -> Template:
    family = event.template_family
    if family == "box":
        return Template("box", event.duration_h, 0.0)
    if family == "trapezoid":
        return Template("trapezoid", event.duration_h, event.ingress_frac)
    f = event.ingress_frac
    if not f > 0.0:
        raise ValueError(f"comet event {event.event_id} has ingress_frac {f}; expected > 0")
    return Template("comet", event.duration_h, f, (1.0 - f) / f, cfg.search.comet_extent_taus)


def template_bank(cfg: SoloConfig) -> list[Template]:
    durations = [float(d) for d in duration_grid_h(cfg)]
    ramps = list(dict.fromkeys(float(f) for f in cfg.search.ingress_fractions if f > 0.0))
    bank: list[Template] = []
    for family in cfg.search.families:
        if family == "box":
            bank.extend(Template("box", d, 0.0) for d in durations)
        elif family == "trapezoid":
            bank.extend(Template("trapezoid", d, f) for d in durations for f in ramps)
        elif family == "comet":
            tau_fracs = _comet_tau_fracs(cfg)
            extent = cfg.search.comet_extent_taus
            bank.extend(comet_template(d, tf, extent) for d in durations for tf in tau_fracs)
        else:
            raise ValueError(f"unknown template family {family!r}")
    if not bank:
        raise ValueError(
            "template_bank produced an empty bank: cfg.search.families="
            f"{cfg.search.families!r}, cfg.search.ingress_fractions="
            f"{cfg.search.ingress_fractions!r}. families must be non-empty, and a "
            "trapezoid-only bank needs at least one ingress_fractions entry > 0; fix the "
            "search config rather than silently searching with zero templates"
        )
    return bank
