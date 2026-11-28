from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from numpy.typing import ArrayLike, NDArray

from solo.config import SoloConfig
from solo.data.bulk import RETRIABLE_STATUS, new_session
from solo.data.guard import require_drive
from solo.io.atomic import atomic_write_text
from solo.logging import get_logger

log = get_logger(__name__)

__all__ = [
    "GAIA_MIRROR_URL",
    "GAIA_TAP_URL",
    "SIMBAD_MIRROR_URL",
    "SIMBAD_TAP_URL",
    "SKYBOT_URL",
    "ClientError",
    "GaiaClient",
    "SimbadClient",
    "SkybotClient",
    "SkybotEpochError",
    "SkybotTransientError",
    "gaia_adql",
    "gaia_g_to_tmag",
    "propagate_proper_motion",
    "separation_arcsec",
    "simbad_adql",
]

GAIA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
# Heidelberg's copy of the Gaia archive, used when ESA can't be reached.
GAIA_MIRROR_URL = "https://gaia.ari.uni-heidelberg.de/tap/sync"
SIMBAD_TAP_URL = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"
# Harvard's copy of the same database, used when Strasbourg can't be reached.
SIMBAD_MIRROR_URL = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"
SKYBOT_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
CLIENT_TIMEOUT_S = (15.0, 60.0)
RETRY_AFTER_CAP_S = 60.0
EPOCH_RETRY_BASE_S = 0.3
EPOCH_RETRY_DELAY_CAP_S = 2.0
MAX_RETRY_WAIT_S = 30.0
MAX_TOTAL_S = 120.0
BREAKER_THRESHOLD = 3
BREAKER_COOLDOWN_S = 300.0
SKYBOT_EPOCH_MARKER = "not spanned"
SKYBOT_EPOCH_NUDGES_D = (0.01, -0.01, 0.02, -0.02)
SKYBOT_TRANSIENT_MARKERS = ("connection closed", "connection reset", "timed out", "timeout")
SKYBOT_TRANSIENT_RETRIES = 4
SKYBOT_TRANSIENT_BASE_S = 1.5
SKYBOT_TRANSIENT_CAP_S = 15.0
ARCSEC_PER_DEG = 3600.0
MAS_PER_DEG = 3.6e6
GAIA_EPOCH_YEAR = 2016.0
TIC_EPOCH_YEAR = 2000.0
MIN_COS_DEC = 1.0e-9

TMAG_POLY = (-0.00522555, 0.0891337, -0.633923, 0.0324473)

GAIA_COLUMNS = (
    "source_id",
    "ra",
    "dec",
    "pmra",
    "pmdec",
    "parallax",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
    "ruwe",
)
GAIA_NUMERIC = GAIA_COLUMNS[1:]
SIMBAD_COLUMNS = ("main_id", "otype", "ra", "dec")


class ClientError(RuntimeError):
    gave_up = False


class SkybotEpochError(ClientError):
    def __init__(self, message: str = "", *, attempts: int = 0) -> None:
        super().__init__(message)
        self.attempts = attempts


class SkybotTransientError(ClientError):
    pass


def gaia_g_to_tmag(g: ArrayLike, bp_rp: ArrayLike) -> NDArray[np.float64]:
    colour = np.asarray(bp_rp, dtype=np.float64)
    offset = np.polyval(TMAG_POLY, colour)
    return np.asarray(g, dtype=np.float64) + offset


def separation_arcsec(
    ra_deg: ArrayLike, dec_deg: ArrayLike, ra0_deg: float, dec0_deg: float
) -> NDArray[np.float64]:
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    ra0 = math.radians(ra0_deg)
    dec0 = math.radians(dec0_deg)
    d_ra = ra - ra0
    numerator = np.hypot(
        np.cos(dec) * np.sin(d_ra),
        math.cos(dec0) * np.sin(dec) - math.sin(dec0) * np.cos(dec) * np.cos(d_ra),
    )
    denominator = math.sin(dec0) * np.sin(dec) + math.cos(dec0) * np.cos(dec) * np.cos(d_ra)
    return np.degrees(np.arctan2(numerator, denominator)) * ARCSEC_PER_DEG


def propagate_proper_motion(
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    pmra_mas_yr: ArrayLike,
    pmdec_mas_yr: ArrayLike,
    years: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    pmra = np.nan_to_num(np.asarray(pmra_mas_yr, dtype=np.float64), nan=0.0)
    pmdec = np.nan_to_num(np.asarray(pmdec_mas_yr, dtype=np.float64), nan=0.0)
    cos_dec = np.maximum(np.cos(np.radians(dec)), MIN_COS_DEC)
    new_ra = (ra + pmra * years / MAS_PER_DEG / cos_dec) % 360.0
    new_dec = np.clip(dec + pmdec * years / MAS_PER_DEG, -90.0, 90.0)
    return new_ra, new_dec


def _validated_cone(
    ra_deg: float, dec_deg: float, radius_arcsec: float
) -> tuple[float, float, float]:
    ra = float(ra_deg)
    dec = float(dec_deg)
    radius = float(radius_arcsec)
    if not (math.isfinite(ra) and math.isfinite(dec) and math.isfinite(radius)):
        raise ValueError("cone search needs finite ra, dec and radius")
    if not -90.0 <= dec <= 90.0:
        raise ValueError(f"declination {dec} is outside [-90, 90]")
    if radius <= 0.0:
        raise ValueError("cone search radius must be positive")
    return round(ra % 360.0, 6), round(dec, 6), round(radius, 3)


def gaia_adql(ra_deg: float, dec_deg: float, radius_arcsec: float) -> str:
    columns = ", ".join(f"g.{name}" for name in GAIA_COLUMNS)
    radius_deg = radius_arcsec / ARCSEC_PER_DEG
    return (
        f"SELECT {columns}, e.source_id AS eb_source_id "
        "FROM gaiadr3.gaia_source AS g "
        "LEFT JOIN gaiadr3.vari_eclipsing_binary AS e ON g.source_id = e.source_id "
        "WHERE 1=CONTAINS(POINT('ICRS', g.ra, g.dec), "
        f"CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.8f}))"
    )


def simbad_adql(ra_deg: float, dec_deg: float, radius_arcsec: float) -> str:
    radius_deg = radius_arcsec / ARCSEC_PER_DEG
    return (
        f"SELECT {', '.join(SIMBAD_COLUMNS)} FROM basic "
        "WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.8f}))"
    )


def _read_tap_csv(text: str, required: Sequence[str], service: str) -> pd.DataFrame:
    if not text.strip():
        raise ClientError(f"{service}: empty response")
    try:
        raw = pd.read_csv(StringIO(text))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ClientError(f"{service}: response is not CSV: {text[:200]!r}") from exc
    missing = [name for name in required if name not in raw.columns]
    if missing:
        raise ClientError(f"{service}: response lacks columns {missing}: {text[:200]!r}")
    return raw


def _floats(raw: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(raw[name], errors="coerce").astype("float64")


def _strings(raw: pd.DataFrame, name: str) -> pd.Series:
    def clean(value: Any) -> str:
        return "" if value is None or bool(pd.isna(value)) else str(value).strip()

    return raw[name].map(clean).astype(object)


def _sexagesimal_deg(text: Any, scale: float) -> float:
    try:
        parts = str(text).split()
        sign = -1.0 if parts[0].startswith("-") else 1.0
        values = [abs(float(p)) for p in parts[:3]]
        values += [0.0] * (3 - len(values))
    except (IndexError, ValueError):
        return float("nan")
    return sign * (values[0] + values[1] / 60.0 + values[2] / 3600.0) * scale


class _Breaker:
    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._open_until = 0.0

    def remaining_s(self) -> float:
        with self._lock:
            if self._failures < BREAKER_THRESHOLD:
                return 0.0
            return max(0.0, self._open_until - self._clock())

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= BREAKER_THRESHOLD:
                self._open_until = self._clock() + BREAKER_COOLDOWN_S

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._open_until = 0.0


class _Client:
    url: str = ""
    mirror: str | None = None
    name = "client"

    def __init__(
        self,
        cfg: SoloConfig,
        session: requests.Session | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = cfg
        self.session = session or new_session()
        self._sleep = sleep
        self._clock = clock
        self._breaker = _Breaker(clock)

    @property
    def cache_dir(self) -> Path:
        return self.cfg.data.root / "cache" / "clients" / self.name

    def cache_path(self, material: str) -> Path:
        digest = hashlib.sha1(material.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, path: Path) -> Any | None:
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning(
                "clients.cache_unreadable", client=self.name, path=str(path), error=str(exc)
            )
            return None
        if not isinstance(payload, dict) or "payload" not in payload:
            log.warning("clients.cache_malformed", client=self.name, path=str(path))
            return None
        return payload["payload"]

    def _write_cache(self, path: Path, query: dict[str, Any], payload: Any) -> None:
        record = {
            "client": self.name,
            "query": query,
            "fetched_at": datetime.now(UTC).isoformat(),
            "payload": payload,
        }
        atomic_write_text(path, json.dumps(record, indent=1, sort_keys=True))

    def _resolve(
        self,
        material: str,
        query: dict[str, Any],
        fetch: Callable[[], Any],
        build: Callable[[Any], pd.DataFrame],
    ) -> pd.DataFrame:
        path = self.cache_path(material)
        cached = self._read_cache(path)
        if cached is not None:
            try:
                return build(cached)
            except ClientError as exc:
                log.warning(
                    "clients.cache_invalid", client=self.name, path=str(path), error=str(exc)
                )
        require_drive(self.cfg, action=f"query {self.name}", quiet=True)
        payload = fetch()
        frame = build(payload)
        try:
            self._write_cache(path, query, payload)
        except OSError as exc:
            log.warning(
                "clients.cache_write_failed", client=self.name, path=str(path), error=str(exc)
            )
        return frame

    def _check_breaker(self) -> None:
        remaining = self._breaker.remaining_s()
        if remaining <= 0.0:
            return
        retry_at = datetime.now(UTC) + timedelta(seconds=remaining)
        raise ClientError(
            f"{self.name}: skipped after repeated failures; "
            f"will be tried again in {remaining:.0f} s (about {retry_at:%H:%M:%S} UTC)"
        )

    def _send(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, str] | None = None,
        data: dict[str, str] | None = None,
    ) -> requests.Response:
        self._check_breaker()
        try:
            response = self._send_with_retries(method, url, params=params, data=data)
        except ClientError as exc:
            if exc.gave_up:
                self._breaker.record_failure()
                if self._breaker.remaining_s() > 0.0:
                    log.warning(
                        "clients.breaker_open", client=self.name, cooldown_s=BREAKER_COOLDOWN_S
                    )
            raise
        self._breaker.record_success()
        return response

    def _send_with_retries(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, str] | None = None,
        data: dict[str, str] | None = None,
    ) -> requests.Response:
        retry_max = self.cfg.data.retry_max
        last = "no attempt was made"
        waited = 0.0
        attempts = 0
        started = self._clock()
        for attempt in range(retry_max + 1):
            attempts = attempt + 1
            delay = self.cfg.data.retry_base_s * 2**attempt
            try:
                response = self.session.request(
                    method, url, params=params, data=data, timeout=CLIENT_TIMEOUT_S
                )
            except (
                requests.ConnectionError,
                requests.Timeout,
                requests.exceptions.ChunkedEncodingError,
            ) as exc:
                last = f"{type(exc).__name__}: {exc}"
            except requests.RequestException as exc:
                raise ClientError(f"{self.name}: {type(exc).__name__}: {exc}") from exc
            else:
                if response.status_code in RETRIABLE_STATUS:
                    last = f"HTTP {response.status_code}"
                    delay = max(delay, _retry_after(response))
                elif response.status_code >= 400:
                    raise ClientError(
                        f"{self.name}: HTTP {response.status_code}: {response.text[:200]!r}"
                    )
                else:
                    return response
            if attempt >= retry_max or (
                attempt > 0 and self._out_of_budget(waited, delay, started)
            ):
                break
            log.warning(
                "clients.retry",
                client=self.name,
                attempt=attempts,
                delay_s=delay,
                error=last,
            )
            self._sleep(delay)
            waited += delay
        error = ClientError(f"{self.name}: gave up after {attempts} attempts: {last}")
        error.gave_up = True
        raise error

    def _out_of_budget(self, waited: float, delay: float, started: float) -> bool:
        if waited + delay > MAX_RETRY_WAIT_S:
            return True
        return self._clock() - started + delay + CLIENT_TIMEOUT_S[1] > MAX_TOTAL_S

    def _tap_fetch(self, adql: str) -> str:
        """Ask the main server; if it can't answer, switch to the mirror for good.

        "Can't answer" covers a server that is down, one that replies with an error
        (seen 28 Nov 2026: SIMBAD in Strasbourg sent "404 not found" for its own query
        address) and one that sends a web page instead of a table (the same day ESA's
        Gaia archive sent its maintenance page with "200 OK").
        """
        try:
            return self._tap_table(self.url, adql)
        except ClientError as exc:
            if not self.mirror or self.url == self.mirror:
                raise
            log.warning("clients.mirror", client=self.name, url=self.mirror, error=str(exc))
            self.url = self.mirror  # stay on the mirror for the rest of this run
            self._breaker = _Breaker(self._clock)
            return self._tap_table(self.url, adql)

    def _tap_table(self, url: str, adql: str) -> str:
        text = self._tap_text(url, adql)
        if text.lstrip()[:1] == "<":
            raise ClientError(
                f"{self.name}: the server sent a web page instead of a table: {text[:120]!r}"
            )
        return text

    def _tap_text(self, url: str, adql: str) -> str:
        response = self._send(
            "POST",
            url,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
        )
        return response.content.decode("utf-8-sig", errors="replace").replace("\r\n", "\n")


def _retry_after(response: requests.Response) -> float:
    header = response.headers.get("Retry-After")
    try:
        return min(max(float(header), 0.0), RETRY_AFTER_CAP_S) if header is not None else 0.0
    except ValueError:
        return 0.0


class GaiaClient(_Client):
    name = "gaia"

    def __init__(
        self,
        cfg: SoloConfig,
        session: requests.Session | None = None,
        url: str = GAIA_TAP_URL,
        *,
        mirror: str | None = GAIA_MIRROR_URL,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(cfg, session, sleep=sleep, clock=clock)
        self.url = url
        self.mirror = mirror if url == GAIA_TAP_URL else None

    def cone(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> pd.DataFrame:
        ra, dec, radius = _validated_cone(ra_deg, dec_deg, radius_arcsec)
        adql = gaia_adql(ra, dec, radius)
        query = {"ra": ra, "dec": dec, "radius_arcsec": radius, "adql": adql}
        return self._resolve(
            adql,
            query,
            lambda: self._tap_fetch(adql),
            lambda text: self._frame(text, float(ra_deg), float(dec_deg)),
        )

    @staticmethod
    def _frame(text: str, ra0: float, dec0: float) -> pd.DataFrame:
        raw = _read_tap_csv(text, (*GAIA_COLUMNS, "eb_source_id"), "gaia")
        frame = pd.DataFrame({"source_id": raw["source_id"].astype("int64")})
        for name in GAIA_NUMERIC:
            frame[name] = _floats(raw, name)
        frame["in_vari_eb"] = raw["eb_source_id"].notna().to_numpy(dtype=bool)
        frame["sep_arcsec"] = separation_arcsec(frame["ra"], frame["dec"], ra0, dec0)
        g = frame["phot_g_mean_mag"].to_numpy()
        colour = (frame["phot_bp_mean_mag"] - frame["phot_rp_mean_mag"]).to_numpy()
        tmag = gaia_g_to_tmag(g, colour)
        frame["tmag"] = np.where(np.isnan(tmag), g, tmag)
        ra_j2000, dec_j2000 = propagate_proper_motion(
            frame["ra"],
            frame["dec"],
            frame["pmra"],
            frame["pmdec"],
            TIC_EPOCH_YEAR - GAIA_EPOCH_YEAR,
        )
        frame["ra_j2000"] = ra_j2000
        frame["dec_j2000"] = dec_j2000
        frame["sep_j2000_arcsec"] = separation_arcsec(ra_j2000, dec_j2000, ra0, dec0)
        return frame.sort_values("sep_arcsec", kind="stable").reset_index(drop=True)


class SimbadClient(_Client):
    name = "simbad"

    def __init__(
        self,
        cfg: SoloConfig,
        session: requests.Session | None = None,
        url: str = SIMBAD_TAP_URL,
        *,
        mirror: str | None = SIMBAD_MIRROR_URL,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(cfg, session, sleep=sleep, clock=clock)
        self.url = url
        self.mirror = mirror if url == SIMBAD_TAP_URL else None

    def cone(self, ra_deg: float, dec_deg: float, radius_arcsec: float = 10.0) -> pd.DataFrame:
        ra, dec, radius = _validated_cone(ra_deg, dec_deg, radius_arcsec)
        adql = simbad_adql(ra, dec, radius)
        query = {"ra": ra, "dec": dec, "radius_arcsec": radius, "adql": adql}
        return self._resolve(
            adql,
            query,
            lambda: self._tap_fetch(adql),
            lambda text: self._frame(text, float(ra_deg), float(dec_deg)),
        )

    @staticmethod
    def _frame(text: str, ra0: float, dec0: float) -> pd.DataFrame:
        raw = _read_tap_csv(text, SIMBAD_COLUMNS, "simbad")
        frame = pd.DataFrame(
            {
                "main_id": _strings(raw, "main_id"),
                "otype": _strings(raw, "otype"),
                "ra": _floats(raw, "ra"),
                "dec": _floats(raw, "dec"),
            }
        )
        frame["sep_arcsec"] = separation_arcsec(frame["ra"], frame["dec"], ra0, dec0)
        return frame.sort_values("sep_arcsec", kind="stable").reset_index(drop=True)


class SkybotClient(_Client):
    name = "skybot"

    def __init__(
        self,
        cfg: SoloConfig,
        session: requests.Session | None = None,
        url: str = SKYBOT_URL,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        epoch_retries: int = 6,
        epoch_nudges: Sequence[float] = SKYBOT_EPOCH_NUDGES_D,
        transient_retries: int = SKYBOT_TRANSIENT_RETRIES,
    ) -> None:
        super().__init__(cfg, session, sleep=sleep, clock=clock)
        self.url = url
        self.epoch_retries = max(0, int(epoch_retries))
        self.transient_retries = max(0, int(transient_retries))
        self.epoch_nudges = tuple(float(nudge) for nudge in epoch_nudges)
        self.last_attempts = 0
        self.total_attempts = 0

    def conesearch(
        self,
        ra_deg: float,
        dec_deg: float,
        epoch_jd: float,
        radius_arcsec: float = 60.0,
        observer: str = "C57",
    ) -> pd.DataFrame:
        ra, dec, radius = _validated_cone(ra_deg, dec_deg, radius_arcsec)
        epoch = round(float(epoch_jd), 2)
        if not math.isfinite(epoch):
            raise ValueError("epoch_jd must be finite")
        self.last_attempts = 0
        params = {
            "-ep": f"{epoch:.2f}",
            "-ra": f"{ra:.6f}",
            "-dec": f"{dec:.6f}",
            "-rs": f"{radius:.3f}",
            "-mime": "json",
            "-output": "basic",
            "-observer": str(observer),
        }
        material = json.dumps(params, sort_keys=True, separators=(",", ":"))
        query = {
            "ra": ra,
            "dec": dec,
            "epoch_jd": epoch,
            "radius_arcsec": radius,
            "observer": observer,
        }
        return self._resolve(
            material,
            query,
            lambda: self._rows(params),
            self._frame,
        )

    def _finish(self, made: int) -> None:
        self.last_attempts = made
        self.total_attempts += made

    def _rows(self, params: dict[str, str]) -> Any:
        attempts = self.epoch_retries + 1
        made = 0
        for attempt in range(attempts):
            made += 1
            try:
                rows = self._fetch(params)
            except SkybotEpochError:
                if attempt + 1 >= attempts:
                    break
                delay = min(EPOCH_RETRY_BASE_S * 2**attempt, EPOCH_RETRY_DELAY_CAP_S)
                log.info(
                    "clients.skybot_epoch_retry",
                    attempt=attempt + 1,
                    delay_s=delay,
                    ep=params["-ep"],
                )
                self._sleep(delay)
            else:
                self._finish(made)
                return rows
        epoch = float(params["-ep"])
        for nudge in self.epoch_nudges:
            made += 1
            nudged = {**params, "-ep": f"{epoch + nudge:.2f}"}
            log.info(
                "clients.skybot_epoch_nudge",
                attempt=made,
                nudge_d=nudge,
                ep=params["-ep"],
                nudged_ep=nudged["-ep"],
            )
            try:
                rows = self._fetch(nudged)
            except SkybotEpochError:
                continue
            self._finish(made)
            return {"epoch_offset_d": nudge, "rows": rows}
        self._finish(made)
        raise SkybotEpochError(
            f"skybot: epoch {params['-ep']} not spanned after {made} attempts", attempts=made
        )

    def _fetch(self, params: dict[str, str]) -> list[dict[str, Any]]:
        attempt = 0
        while True:
            try:
                return self._parse(self._send("GET", self.url, params=params))
            except SkybotTransientError as exc:
                if attempt >= self.transient_retries:
                    raise
                delay = min(SKYBOT_TRANSIENT_BASE_S * 2**attempt, SKYBOT_TRANSIENT_CAP_S)
                attempt += 1
                log.info(
                    "clients.skybot_transient_retry",
                    attempt=attempt,
                    delay_s=delay,
                    ep=params["-ep"],
                    error=str(exc),
                )
                self._sleep(delay)

    @staticmethod
    def _parse(response: requests.Response) -> list[dict[str, Any]]:
        if response.status_code == 204 or not response.content.strip():
            return []
        try:
            body = response.json()
        except ValueError as exc:
            raise ClientError(f"skybot: response is not JSON: {response.text[:200]!r}") from exc
        if isinstance(body, list):
            return [row for row in body if isinstance(row, dict)]
        if isinstance(body, dict):
            message = str(body.get("message", ""))
            if SKYBOT_EPOCH_MARKER in message:
                raise SkybotEpochError(f"skybot: {message}")
            if any(marker in message.lower() for marker in SKYBOT_TRANSIENT_MARKERS):
                raise SkybotTransientError(f"skybot: {message}")
            raise ClientError(f"skybot: {message or body!r}")
        raise ClientError(f"skybot: unexpected response {response.text[:200]!r}")

    @staticmethod
    def _frame(payload: Any) -> pd.DataFrame:
        if isinstance(payload, dict):
            rows = payload.get("rows", [])
            offset = float(payload.get("epoch_offset_d", 0.0))
        else:
            rows = payload
            offset = 0.0
        raw = pd.DataFrame(rows)

        def column(name: str) -> pd.Series:
            if name in raw.columns:
                return raw[name]
            return pd.Series([None] * len(raw), index=raw.index, dtype=object)

        def floats(name: str) -> pd.Series:
            return pd.to_numeric(column(name), errors="coerce").astype("float64")

        number = pd.to_numeric(column("Num"), errors="coerce").astype("Int64")
        frame = pd.DataFrame(
            {
                "number": number,
                "name": _clean_names(column("Name")),
                "ra": column("RA (hms)").map(lambda v: _sexagesimal_deg(v, 15.0)).astype("float64"),
                "dec": column("DEC (dms)")
                .map(lambda v: _sexagesimal_deg(v, 1.0))
                .astype("float64"),
                "v_mag": floats("VMag (mag)"),
                "class_name": _clean_names(column("Class")),
                "dist_arcsec": floats("d (arcsec)"),
                "d_ra_arcsec_h": floats("dRA (arcsec/h)"),
                "d_dec_arcsec_h": floats("dDEC (arcsec/h)"),
                "epoch_offset_d": pd.Series(offset, index=raw.index, dtype="float64"),
            }
        )
        return frame.sort_values("dist_arcsec", kind="stable").reset_index(drop=True)


def _clean_names(column: pd.Series) -> pd.Series:
    return column.map(lambda v: "" if v is None or bool(pd.isna(v)) else str(v).strip()).astype(
        object
    )
