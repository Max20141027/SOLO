from __future__ import annotations

import gzip
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from solo.data.clients import ClientError
from solo.logging import get_logger

log = get_logger(__name__)

__all__ = [
    "CONES_NAME",
    "FRAME_COLUMNS",
    "HITS_NAME",
    "Cone",
    "LocalAsteroidClient",
    "MpcOrbit",
    "compute_cones",
    "hg_magnitude",
    "latest_mpcorb",
    "orbit_class",
    "read_mpcorb",
    "tess_ephemeris",
    "unpack_epoch",
]

HITS_NAME = "asteroids_local_hits.parquet"
CONES_NAME = "asteroids_local_cones.parquet"
HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
TESS_ID = "-95"
EPHEMERIS_STEP = "30m"
EPOCH_KEY_DIGITS = 4
MATCH_ARCSEC = 1.0
ARCSEC_PER_DEG = 3600.0
HOURS_PER_DAY = 24.0
PACKED_DIGITS = "123456789ABCDEFGHIJKLMNOPQRSTUV"
CENTURIES = {"I": 1800, "J": 1900, "K": 2000}
DEFAULT_G = 0.15
FRAME_COLUMNS = (
    "number",
    "name",
    "ra",
    "dec",
    "class_name",
    "v_mag",
    "dist_arcsec",
    "d_ra_arcsec_h",
    "d_dec_arcsec_h",
    "epoch_offset_d",
)


@dataclass(frozen=True)
class MpcOrbit:
    name: str
    number: int | None
    h: float
    g: float
    epoch_jd: float
    mean_anomaly: float
    peri_arg: float
    node: float
    inclination: float
    eccentricity: float
    motion: float
    semi_major: float


@dataclass(frozen=True)
class Cone:
    ra: float
    dec: float
    epoch_jd: float
    radius_arcsec: float


def unpack_epoch(packed: str) -> float:
    year = CENTURIES[packed[0]] + int(packed[1:3])
    month = PACKED_DIGITS.index(packed[3]) + 1
    day = PACKED_DIGITS.index(packed[4]) + 1
    shift = (14 - month) // 12
    y = year + 4800 - shift
    m = month + 12 * shift - 3
    jdn = day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    return jdn - 0.5


def _number(name: str) -> int | None:
    if name.startswith("(") and ")" in name:
        digits = name[1 : name.index(")")]
        if digits.isdigit():
            return int(digits)
    return None


def read_mpcorb(path: Path, limit: int | None = None) -> list[MpcOrbit]:
    orbits: list[MpcOrbit] = []
    started = False
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as handle:
        for line in handle:
            if not started:
                started = line.startswith("-----")
                continue
            if len(line) < 103 or not line[0:7].strip():
                continue
            try:
                h = float(line[8:13]) if line[8:13].strip() else math.nan
                g = float(line[14:19]) if line[14:19].strip() else DEFAULT_G
                orbit = MpcOrbit(
                    name="",
                    number=None,
                    h=h,
                    g=g,
                    epoch_jd=unpack_epoch(line[20:25].strip()),
                    mean_anomaly=float(line[26:35]),
                    peri_arg=float(line[37:46]),
                    node=float(line[48:57]),
                    inclination=float(line[59:68]),
                    eccentricity=float(line[70:79]),
                    motion=float(line[80:91]),
                    semi_major=float(line[92:103]),
                )
            except (ValueError, KeyError, IndexError):
                continue
            name = line[166:194].strip() or line[0:7].strip()
            orbits.append(MpcOrbit(**{**orbit.__dict__, "name": name, "number": _number(name)}))
            if limit is not None and len(orbits) >= limit:
                break
    return orbits


def latest_mpcorb(data_root: Path) -> Path:
    found = sorted((Path(data_root) / "cache" / "tables" / "mpcorb").glob("MPCORB_*.DAT*"))
    if not found:
        raise FileNotFoundError(
            "no MPCORB file under cache/tables/mpcorb; download the Minor Planet Center orbit list first"
        )
    return found[-1]


def orbit_class(semi_major: float, eccentricity: float) -> str:
    perihelion = semi_major * (1.0 - eccentricity)
    if perihelion < 1.3:
        return "NEA"
    if semi_major < 2.0:
        return "Hungaria"
    if semi_major < 3.3:
        return "MB"
    if semi_major < 5.5:
        return "Outer MB / Trojan"
    return "Distant"


def hg_magnitude(h: float, g: float, r_au: float, delta_au: float, phase_rad: float) -> float:
    if not (math.isfinite(h) and r_au > 0.0 and delta_au > 0.0):
        return math.nan
    tangent = math.tan(0.5 * phase_rad)
    phi1 = math.exp(-3.33 * tangent**0.63)
    phi2 = math.exp(-1.87 * tangent**1.22)
    blend = (1.0 - g) * phi1 + g * phi2
    if not blend > 0.0:
        return math.nan
    return h + 5.0 * math.log10(r_au * delta_au) - 2.5 * math.log10(blend)


def tess_ephemeris(
    jd_start: float, jd_stop: float, session: requests.Session | None = None
) -> np.ndarray:
    params = {
        "format": "text",
        "COMMAND": f"'{TESS_ID}'",
        "EPHEM_TYPE": "'VECTORS'",
        "CENTER": "'500@10'",
        "START_TIME": f"'JD{jd_start - 0.1:.5f}'",
        "STOP_TIME": f"'JD{jd_stop + 0.1:.5f}'",
        "STEP_SIZE": f"'{EPHEMERIS_STEP}'",
        "VEC_TABLE": "'2'",
        "OUT_UNITS": "'AU-D'",
        "REF_PLANE": "'ECLIPTIC'",
        "REF_SYSTEM": "'ICRF'",
        "TIME_TYPE": "'TDB'",
        "CSV_FORMAT": "'YES'",
    }
    http = session or requests.Session()
    response = http.get(HORIZONS_URL, params=params, timeout=120)
    response.raise_for_status()
    text = response.text
    start, stop = text.find("$$SOE"), text.find("$$EOE")
    if start < 0 or stop < 0:
        raise ClientError(f"horizons: no TESS ephemeris in the answer: {text[:200]!r}")
    rows = []
    for line in text[start + 5 : stop].strip().splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        rows.append([float(cells[0]), *(float(v) for v in cells[2:8])])
    table = np.asarray(rows, dtype=np.float64)
    if table.shape[0] < 2:
        raise ClientError("horizons: TESS ephemeris has fewer than two rows")
    return table


def _observer(table: np.ndarray, jd: float) -> tuple[list[float], list[float]]:
    times = table[:, 0]
    right = int(np.clip(np.searchsorted(times, jd), 1, len(times) - 1))
    left = right - 1
    step = float(times[right] - times[left])
    s = (jd - float(times[left])) / step
    p0, p1 = table[left, 1:4], table[right, 1:4]
    v0, v1 = table[left, 4:7] * step, table[right, 4:7] * step
    h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
    h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
    pos = h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1
    d00, d10 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1
    d01, d11 = -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
    vel = (d00 * p0 + d10 * v0 + d01 * p1 + d11 * v1) / step
    return [float(v) for v in pos], [float(v) for v in vel]


def _unit(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    return np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])


def _ecliptic_to_equatorial(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    eps = math.radians(23.439279444444445)
    x, y, z = vec
    return np.array(
        [x, y * math.cos(eps) - z * math.sin(eps), y * math.sin(eps) + z * math.cos(eps)]
    )


def _states(kete: Any, orbits: Sequence[MpcOrbit]) -> list[Any]:
    states = []
    for orbit in orbits:
        if not (orbit.motion > 0.0 and 0.0 <= orbit.eccentricity < 1.0):
            continue
        peri_time = orbit.epoch_jd - orbit.mean_anomaly / orbit.motion
        elements = kete.CometElements(
            orbit.name,
            orbit.epoch_jd,
            orbit.eccentricity,
            orbit.inclination,
            orbit.semi_major * (1.0 - orbit.eccentricity),
            orbit.peri_arg,
            peri_time,
            orbit.node,
        )
        states.append(elements.state)
    counts: dict[float, int] = {}
    for state in states:
        key = round(state.jd, 4)
        counts[key] = counts.get(key, 0) + 1
    common = max(counts, key=lambda k: counts[k])
    same = [s for s in states if round(s.jd, 4) == common]
    odd = [s for s in states if round(s.jd, 4) != common]
    moved = list(kete.propagate_n_body(odd, common)) if odd else []
    return same + moved


def _row(state: Any, observer: Any, cone: Cone, orbit: MpcOrbit | None) -> dict[str, Any]:
    rel = np.asarray(list(state.pos), dtype=np.float64) - np.asarray(list(observer.pos))
    rel_v = np.asarray(list(state.vel), dtype=np.float64) - np.asarray(list(observer.vel))
    eq = _ecliptic_to_equatorial(rel)
    eq_v = _ecliptic_to_equatorial(rel_v)
    delta = float(np.linalg.norm(eq))
    u = eq / delta
    ra = math.degrees(math.atan2(u[1], u[0])) % 360.0
    dec = math.degrees(math.asin(max(-1.0, min(1.0, u[2]))))
    e_ra = np.array([-math.sin(math.radians(ra)), math.cos(math.radians(ra)), 0.0])
    e_dec = np.cross(u, e_ra)
    perp = (eq_v - float(eq_v @ u) * u) / delta
    scale = math.degrees(1.0) * ARCSEC_PER_DEG / HOURS_PER_DAY
    centre = _unit(cone.ra, cone.dec)
    dist = math.degrees(math.acos(max(-1.0, min(1.0, float(u @ centre))))) * ARCSEC_PER_DEG
    sun = float(np.linalg.norm(np.asarray(list(state.pos))))
    obs_sun = float(np.linalg.norm(np.asarray(list(observer.pos))))
    cos_phase = (sun**2 + delta**2 - obs_sun**2) / (2.0 * sun * delta)
    phase = math.acos(max(-1.0, min(1.0, cos_phase)))
    h = orbit.h if orbit is not None else math.nan
    g = orbit.g if orbit is not None else DEFAULT_G
    return {
        "number": orbit.number if orbit is not None else None,
        "name": state.desig,
        "ra": ra,
        "dec": dec,
        "class_name": orbit_class(orbit.semi_major, orbit.eccentricity) if orbit else "",
        "v_mag": hg_magnitude(h, g, sun, delta, phase),
        "dist_arcsec": dist,
        "d_ra_arcsec_h": float(perp @ e_ra) * scale,
        "d_dec_arcsec_h": float(perp @ e_dec) * scale,
        "epoch_offset_d": 0.0,
    }


def compute_cones(
    cones: Sequence[Cone],
    orbits: Sequence[MpcOrbit],
    ephemeris: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        import kete
    except ImportError as exc:
        raise RuntimeError(
            "the local asteroid check needs the extra package kete, which SOLO does not "
            "install by itself. Add it with: uv pip install kete. The default asteroid "
            "check (--asteroids skybot) needs nothing extra."
        ) from exc

    by_name = {orbit.name: orbit for orbit in orbits}
    states = _states(kete, orbits)
    fovs = []
    for cone in cones:
        pos, vel = _observer(ephemeris, cone.epoch_jd)
        observer = kete.State(
            "TESS", cone.epoch_jd, pos, vel, frame=kete.Frames.Ecliptic, center_id=10
        )
        pointing = kete.Vector.from_ra_dec(cone.ra, cone.dec)
        fovs.append(kete.ConeFOV(pointing, cone.radius_arcsec / ARCSEC_PER_DEG, observer))
    found = kete.fov_state_check(states, fovs) if fovs else []
    index = {_cone_key(c.epoch_jd, c.ra, c.dec): i for i, c in enumerate(cones)}
    rows: list[dict[str, Any]] = []
    for sim in found:
        fov = sim.fov
        eq = fov.pointing.as_equatorial
        i = index.get(_cone_key(fov.observer.jd, eq.ra, eq.dec))
        if i is None:
            i = _nearest(cones, fov.observer.jd, eq.ra, eq.dec)
        if i is None:
            continue
        cone = cones[i]
        for state in sim.states:
            row = _row(state, fov.observer, cone, by_name.get(state.desig))
            if row["dist_arcsec"] <= cone.radius_arcsec:
                rows.append({"cone": i, **row})
    cone_frame = pd.DataFrame(
        {
            "cone": np.arange(len(cones), dtype=np.int64),
            "ra": [c.ra for c in cones],
            "dec": [c.dec for c in cones],
            "epoch_jd": [c.epoch_jd for c in cones],
            "radius_arcsec": [c.radius_arcsec for c in cones],
        }
    )
    hits = pd.DataFrame(rows, columns=["cone", *FRAME_COLUMNS])
    return cone_frame, hits


def _cone_key(epoch_jd: float, ra: float, dec: float) -> tuple[float, float, float]:
    return (round(float(epoch_jd), EPOCH_KEY_DIGITS), round(float(ra), 4), round(float(dec), 4))


def _separation_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    cosine = float(_unit(ra1, dec1) @ _unit(ra2, dec2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine)))) * ARCSEC_PER_DEG


def _nearest(cones: Sequence[Cone], jd: float, ra: float, dec: float) -> int | None:
    best, best_sep = None, MATCH_ARCSEC
    for i, cone in enumerate(cones):
        if abs(cone.epoch_jd - jd) > 10.0 ** (-EPOCH_KEY_DIGITS):
            continue
        sep = _separation_arcsec(cone.ra, cone.dec, ra, dec)
        if sep <= best_sep:
            best, best_sep = i, sep
    return best


class LocalAsteroidClient:
    name = "local_asteroids"

    def __init__(self, cones: pd.DataFrame, hits: pd.DataFrame) -> None:
        self._cones = cones.reset_index(drop=True)
        self._hits = {int(str(k)): part.drop(columns=["cone"]) for k, part in hits.groupby("cone")}
        self._by_epoch: dict[float, list[int]] = {}
        epochs = self._cones["epoch_jd"].to_numpy(dtype=np.float64)
        numbers = self._cones["cone"].to_numpy(dtype=np.int64)
        self._ra = self._cones["ra"].to_numpy(dtype=np.float64)
        self._dec = self._cones["dec"].to_numpy(dtype=np.float64)
        self._radius = self._cones["radius_arcsec"].to_numpy(dtype=np.float64)
        for position, epoch in enumerate(epochs):
            key = round(float(epoch), EPOCH_KEY_DIGITS)
            self._by_epoch.setdefault(key, []).append(position)
        self._numbers = numbers
        self.last_attempts = 0
        self.total_attempts = 0

    @classmethod
    def from_run(cls, run_root: Path) -> LocalAsteroidClient:
        root = Path(run_root)
        return cls(pd.read_parquet(root / CONES_NAME), pd.read_parquet(root / HITS_NAME))

    def _find(self, ra: float, dec: float, epoch_jd: float, radius: float) -> int | None:
        candidates: Iterable[int] = self._by_epoch.get(round(float(epoch_jd), EPOCH_KEY_DIGITS), [])
        for position in candidates:
            if float(self._radius[position]) + 1e-6 < radius:
                continue
            sep = _separation_arcsec(float(self._ra[position]), float(self._dec[position]), ra, dec)
            if sep <= MATCH_ARCSEC:
                return int(self._numbers[position])
        return None

    def conesearch(
        self,
        ra_deg: float,
        dec_deg: float,
        epoch_jd: float,
        radius_arcsec: float = 60.0,
        observer: str = "C57",
    ) -> pd.DataFrame:
        self.last_attempts = 1
        self.total_attempts += 1
        cone = self._find(float(ra_deg), float(dec_deg), float(epoch_jd), float(radius_arcsec))
        if cone is None:
            raise ClientError(
                f"local asteroids: no precomputed cone at RA {ra_deg:.5f} Dec {dec_deg:.5f} "
                f"JD {epoch_jd:.5f}; run solo asteroids for this run first"
            )
        part = self._hits.get(cone)
        if part is None:
            return pd.DataFrame({name: pd.Series(dtype="float64") for name in FRAME_COLUMNS})
        frame = part[part["dist_arcsec"] <= float(radius_arcsec)].reset_index(drop=True)
        return frame[list(FRAME_COLUMNS)]
