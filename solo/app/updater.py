"""SOLO keeps itself up to date.

Updates come from the latest public GitHub release. SOLO fetches the release's own
update file and checks it against the release's checksum list; if that file can't be
had, it takes GitHub's copy of the code for the same release instead. GitHub counts
how often the update file is fetched, which is the only tally of updates there is:
SOLO itself sends nothing about anyone.

How an update is installed (only in a copy set up by an installer):
1. the new version is downloaded and unpacked next to the current one (app.new);
2. running checks and reports are allowed to finish; searches and downloads are
   paused the gentle way (like Ctrl+C), so they save their progress;
3. a small helper, run by SOLO's own Python outside the app, swaps the folders,
   installs the new parts (with uv when more than SOLO's own code changed), rolls
   back if anything fails, and reopens SOLO;
4. SOLO continues the paused jobs and shows what changed.

An install that failed is not tried again for six hours, unless someone presses
"Check now".
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from solo import __version__

__all__ = [
    "DOWNLOADS_BEFORE_RELEASES",
    "UPDATE_REPO",
    "UpdateManager",
    "install_dir",
    "local_changelog",
    "parse_changelog",
]

UPDATE_REPO = "Max20141027/SOLO"
# The files of a release, by the end of their names. Each fetch of an install file is
# one install; each fetch of the update file is one copy of SOLO updating itself.
INSTALL_FILES = (
    "-windows-files.zip",  # the Windows one-line install
    "-mac-linux.tar.gz",  # the macOS and Linux one-line install
    "-windows.zip",  # the Windows Setup program
    "-mac.dmg",
    ".AppImage",
    "-mac-linux.zip",
)
UPDATE_FILE = "-update.zip"
SUMS_FILE = "SHA256SUMS.txt"
CHECK_EVERY_S = 6 * 3600
RETRY_FAILED_AFTER_S = 6 * 3600  # how long a failed install waits before it is tried again
LIGHT_WAIT_S = 10 * 60  # longest an update waits for running checks and reports
API = "https://api.github.com"
HELPER_NAME = "run_update.py"
# Copies handed out before SOLO had GitHub releases (GitHub can't count these).
DOWNLOADS_BEFORE_RELEASES: list[dict[str, Any]] = [
    {"what": "Owner's PC (test installer, Nov 2026)", "count": 1},
    {"what": "Owner's laptop (test installer, Nov 2026)", "count": 1},
]


def _vkey(v: str) -> tuple[int, ...]:
    try:
        from packaging.version import Version

        return tuple(Version(v).release)
    except Exception:
        return tuple(int(x) for x in re.findall(r"\d+", v)[:4]) or (0,)


def newer(a: str, b: str) -> bool:
    """Is version a newer than version b?"""
    return _vkey(a) > _vkey(b)


def parse_changelog(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = re.match(r"^##\s+v?([\w.\-]+)\s*(?:\((.*?)\))?", line)
        if m:
            out.append({"version": m.group(1), "date": m.group(2) or "", "items": []})
        elif out and line.lstrip().startswith(("- ", "* ")):
            out[-1]["items"].append(line.lstrip()[2:].strip())
        elif out and out[-1]["items"] and line.startswith("  ") and line.strip():
            out[-1]["items"][-1] += " " + line.strip()
    return out


def local_changelog() -> list[dict[str, Any]]:
    here = Path(__file__).resolve().parent.parent
    for p in (here / "CHANGELOG.md", here.parent / "CHANGELOG.md"):
        if p.is_file():
            return parse_changelog(p.read_text(encoding="utf-8"))
    return []


def install_dir() -> Path | None:
    """The folder made by the installer, or None for any other copy (no self-update)."""
    forced = os.environ.get("SOLO_INSTALL_DIR")  # for tests
    if forced:
        return Path(forced)
    env = Path(sys.prefix)
    root = env.parent
    has_uv = (root / "uv.exe").is_file() or (root / "uv").is_file()
    if env.name == "env" and has_uv and (root / "app" / "pyproject.toml").is_file():
        return root
    return None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class UpdateManager:
    def __init__(
        self,
        home: Path,
        settings: Callable[[], dict[str, Any]],
        runner: Any,
        *,
        quit_app: Callable[[], None] | None = None,
        http: Any = None,
    ) -> None:
        self.home = Path(home)
        self.settings = settings
        self.runner = runner
        self.quit_app = quit_app
        self.http = http
        self.state: dict[str, Any] = {"status": "idle", "checked": None, "error": None}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ----- where updates come from ---------------------------------------------------

    def _session(self) -> Any:
        if self.http is not None:
            return self.http
        import requests

        s = requests.Session()
        s.headers["User-Agent"] = f"SOLO/{__version__}"
        return s

    def _get(self, url: str) -> Any:
        """One request to GitHub, as any visitor: SOLO has no key and needs none."""
        r = self._session().get(url, headers={"Accept": "application/vnd.github+json"}, timeout=60)
        if r.status_code in (401, 403, 429):
            # GitHub answers only a few dozen such requests an hour per internet address.
            raise RuntimeError(
                "GitHub isn't answering update checks from this internet address right "
                "now. SOLO will try again later."
            )
        if r.status_code == 404:
            raise RuntimeError("GitHub has no release of SOLO to update from right now.")
        r.raise_for_status()
        return r

    def check(self) -> dict[str, Any]:
        with self._lock:
            self.state.update(status="checking", error=None)
        try:
            rel = self._get(f"{API}/repos/{UPDATE_REPO}/releases/latest").json()
            version = str(rel.get("tag_name", "0")).lstrip("v")
            log = f"## {version}\n" + str(rel.get("body") or "")
            files = {
                str(a.get("name", "")): a.get("browser_download_url")
                for a in rel.get("assets") or []
            }
            changes = [c for c in parse_changelog(log) if newer(c["version"], __version__)]
            available = newer(version, __version__)
            with self._lock:
                self.state.update(
                    status="available" if available else "current",
                    version=version,
                    changes=changes,
                    url=rel.get("zipball_url"),
                    update_file=f"SOLO-{version}{UPDATE_FILE}",
                    update_url=files.get(f"SOLO-{version}{UPDATE_FILE}"),
                    sums_url=files.get(SUMS_FILE),
                    checked=_now(),
                )
        except Exception as exc:
            with self._lock:
                self.state.update(status="error", error=str(exc), checked=_now())
        return self.status()

    def downloads(self) -> dict[str, Any]:
        """How often each release of SOLO was installed and updated to.

        GitHub counts each fetch of a file attached to a release and shows the counts to
        anyone; SOLO itself sends nothing about the people who use it.
        """
        rels = self._get(f"{API}/repos/{UPDATE_REPO}/releases?per_page=100").json()
        releases: list[dict[str, Any]] = []
        for rel in rels:
            files: list[dict[str, Any]] = [
                {"name": str(a.get("name", "")), "count": int(a.get("download_count", 0))}
                for a in rel.get("assets", [])
            ]
            releases.append(
                {
                    "version": str(rel.get("tag_name", "")).lstrip("v"),
                    "date": str(rel.get("published_at") or "")[:10],
                    "draft": bool(rel.get("draft")),
                    "files": files,
                    "installs": sum(f["count"] for f in files if f["name"].endswith(INSTALL_FILES)),
                    "updates": sum(f["count"] for f in files if f["name"].endswith(UPDATE_FILE)),
                }
            )
        before = sum(int(b["count"]) for b in DOWNLOADS_BEFORE_RELEASES)
        return {
            "installs": before + sum(r["installs"] for r in releases),
            "updates": sum(r["updates"] for r in releases),
            "before_releases": DOWNLOADS_BEFORE_RELEASES,
            "releases": releases,
            "checked": _now(),
        }

    # ----- status ----------------------------------------------------------------------

    def _result_path(self) -> Path:
        return self.home / "update_result.json"

    def status(self) -> dict[str, Any]:
        hidden = ("url", "update_file", "update_url", "sums_url")
        with self._lock:
            out = {k: v for k, v in self.state.items() if k not in hidden}
        out["current"] = __version__
        out["can_install"] = install_dir() is not None
        out["auto"] = bool(self.settings().get("auto_update", False))
        try:
            res = json.loads(self._result_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return out
        if not isinstance(res, dict):
            return out
        if not res.get("seen"):
            out["just_updated"] = res
        wait = self._wait_after_failure(res, out)
        if wait > max(time.time(), float(out.get("deferred_until") or 0)):
            out["deferred_until"] = wait
        return out

    def _wait_after_failure(self, res: dict[str, Any], status: dict[str, Any]) -> float:
        """Until when a failed install of this same version is left alone.

        Without this, a copy that updates by itself would close, fail and reopen
        every two minutes for as long as the cause lasts. "Check now" ends the wait.
        """
        if res.get("ok") or not res.get("to") or res.get("to") != status.get("version"):
            return 0.0
        try:
            failed = datetime.fromisoformat(str(res.get("at"))).timestamp()
        except ValueError:
            return 0.0
        if failed <= float(status.get("asked") or 0):
            return 0.0
        return failed + RETRY_FAILED_AFTER_S

    def mark_seen(self) -> None:
        p = self._result_path()
        try:
            res = json.loads(p.read_text(encoding="utf-8"))
            res["seen"] = True
            p.write_text(json.dumps(res), encoding="utf-8")
        except (OSError, ValueError):
            pass

    def defer(self, hours: float = 6) -> None:
        with self._lock:
            self.state["deferred_until"] = time.time() + hours * 3600
            if hours <= 0:  # someone asked for the update now
                self.state["asked"] = time.time()

    # ----- background checking --------------------------------------------------------

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="solo-updates", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        self._stop.wait(5)
        while not self._stop.is_set():
            if self.state.get("status") not in ("preparing", "pausing", "installing"):
                self.check()
            self._stop.wait(CHECK_EVERY_S)

    # ----- installing -----------------------------------------------------------------

    def apply(self) -> dict[str, Any]:
        root = install_dir()
        if root is None:
            raise RuntimeError("Only SOLO installed with the Windows installer can update itself.")
        with self._lock:
            if self.state.get("status") in ("preparing", "pausing", "installing"):
                return dict(self.state)
            if self.state.get("status") != "available":
                raise RuntimeError("There is no update to install.")
            self.state.update(status="preparing", step="Downloading the update", error=None)
        threading.Thread(target=self._apply, args=(root,), name="solo-update", daemon=True).start()
        return self.status()

    def _step(self, status: str, step: str) -> None:
        with self._lock:
            self.state.update(status=status, step=step)

    def _apply(self, root: Path) -> None:
        try:
            self._download(root)
            # Let checks and reports finish; hold everything else.
            self.runner.hold = True
            give_up = time.monotonic() + LIGHT_WAIT_S
            while self.runner.busy_light() and time.monotonic() < give_up:
                names = ", ".join(self.runner.busy_light())
                self._step("preparing", f"Waiting up to 10 minutes for {names} to finish")
                time.sleep(5)
            # Anything still running now is paused; checks start over after the update.
            self._step("pausing", "Pausing searches so they can continue after the update")
            self.runner.pause_all()
            end = time.monotonic() + 15 * 60
            while self.runner.any_running() and time.monotonic() < end:
                self.runner.tick()
                time.sleep(1)
            if self.runner.any_running():
                raise RuntimeError("A search did not pause within 15 minutes; update put off.")
            self._step("installing", "Installing; SOLO reopens by itself in a few minutes")
            self._launch_helper(root)
            time.sleep(1.5)
            if self.quit_app is not None:
                self.quit_app()
        except Exception as exc:
            self.runner.hold = False
            with self._lock:
                self.state.update(status="error", error=f"Update stopped: {exc}")

    def _checked(self, data: bytes) -> bytes:
        """The update file, if it matches the release's checksum list."""
        sums_url, name = self.state.get("sums_url"), str(self.state.get("update_file"))
        if not sums_url:
            return data
        for line in self._get(sums_url).text.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("*") == name:
                if parts[0].lower() != hashlib.sha256(data).hexdigest():
                    raise RuntimeError("the update file does not match its checksum")
                return data
        return data

    def _fetch(self) -> bytes:
        """The new version as a zip file."""
        update_url = self.state.get("update_url")
        if update_url:
            try:
                return self._checked(self._get(update_url).content)
            except Exception as exc:
                # Never leave a copy stuck on an old version over this one file.
                print(f"update file not usable ({exc}); taking the code zip", file=sys.stderr)
        url = self.state.get("url")
        if not url:
            raise RuntimeError("no download address")
        return self._get(url).content

    def _download(self, root: Path) -> None:
        data = self._fetch()
        new = root / "app.new"
        shutil.rmtree(new, ignore_errors=True)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            top = names[0].split("/")[0] + "/" if names and "/" in names[0] else ""
            for name in names:
                rel = name[len(top) :] if top and name.startswith(top) else name
                if not rel or rel.endswith("/"):
                    continue
                target = (new / rel).resolve()
                if new.resolve() not in target.parents:
                    raise RuntimeError("the update file has a bad path in it")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))
        for must in ("pyproject.toml", "uv.lock", "solo/__init__.py"):
            if not (new / must).is_file():
                raise RuntimeError(f"the update is missing {must}")

    def _base_python(self, root: Path) -> str:
        cfg = root / "env" / "pyvenv.cfg"
        try:
            for line in cfg.read_text(encoding="utf-8").splitlines():
                if line.split("=")[0].strip() == "home":
                    home = Path(line.split("=", 1)[1].strip())
                    for name in ("pythonw.exe", "python.exe", "python3", "python"):
                        if (home / name).is_file():
                            return str(home / name)
        except OSError:
            pass
        return sys.executable

    def _launch_helper(self, root: Path) -> None:
        helper = self.home / HELPER_NAME
        helper.parent.mkdir(parents=True, exist_ok=True)
        # Prefer the new version's helper, so fixes to updating apply at once.
        fresh = root / "app.new" / "solo" / "app" / "update_helper.py"
        shutil.copyfile(
            fresh if fresh.is_file() else Path(__file__).with_name("update_helper.py"), helper
        )
        args = [
            self._base_python(root),
            str(helper),
            "--root",
            str(root),
            "--home",
            str(self.home),
            "--pid",
            str(os.getpid()),
            "--from-version",
            __version__,
            "--to-version",
            str(self.state.get("version")),
        ]
        # The helper must run as plain Python, not inside SOLO's environment (which it
        # replaces), so drop the setting that points Python at that environment.
        env = {k: v for k, v in os.environ.items() if k.upper() != "__PYVENV_LAUNCHER__"}
        kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "close_fds": True, "env": env}
        if os.name == "nt":
            kwargs["creationflags"] = 0x00000008 | 0x00000200 | 0x08000000  # detached, no window
        else:
            kwargs["start_new_session"] = True
        subprocess.Popen(args, **kwargs)
