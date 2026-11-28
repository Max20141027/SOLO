from __future__ import annotations

import os
import platform
import shutil
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING

from ulid import ULID

import solo
from solo.config import SoloConfig
from solo.logging import get_logger
from solo.models import RunRecord

if TYPE_CHECKING:
    from solo.io.rundir import RunDir

__all__ = [
    "git_state",
    "make_run_record",
    "new_run_id",
    "read_provenance",
    "science_packages",
    "write_provenance",
]

log = get_logger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_GIT_TIMEOUT_S = 15.0

_SCIENCE_DISTRIBUTIONS: dict[str, str] = {
    "numpy": "numpy",
    "scipy": "scipy",
    "astropy": "astropy",
    "lightkurve": "lightkurve",
    "astroquery": "astroquery",
    "wotan": "wotan",
    "celerite2": "celerite2",
    "batman": "batman-package",
    "transitleastsquares": "transitleastsquares",
    "numba": "numba",
}


def new_run_id() -> str:
    return str(ULID())


def _git(git: str, root: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            [git, *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _same_directory(a: Path, b: Path) -> bool:
    try:
        return os.path.normcase(str(a.resolve())) == os.path.normcase(str(b.resolve()))
    except OSError:
        return False


def git_state(repo_root: Path | None = None) -> tuple[str | None, bool | None]:
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    git = shutil.which("git")
    if git is None or not root.is_dir():
        return (None, None)
    top = _git(git, root, "rev-parse", "--show-toplevel")
    if not top or not _same_directory(Path(top), root):
        return (None, None)
    sha = _git(git, root, "rev-parse", "HEAD")
    if not sha or len(sha) != 40:
        return (None, None)
    status = _git(git, root, "status", "--porcelain")
    dirty = None if status is None else bool(status.strip())
    return (sha, dirty)


def science_packages() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, dist in _SCIENCE_DISTRIBUTIONS.items():
        try:
            out[name] = version(dist)
        except PackageNotFoundError:
            log.debug("science package not installed", package=name, distribution=dist)
    return out


def make_run_record(cfg: SoloConfig, command: str, run_id: str | None = None) -> RunRecord:
    sha, dirty = git_state()
    return RunRecord(
        run_id=run_id or new_run_id(),
        created_at=datetime.now(UTC),
        command=command,
        config_hash=cfg.hash(),
        config_snapshot=cfg.to_dict(),
        git_sha=sha,
        git_dirty=dirty,
        solo_version=solo.__version__,
        python_version=platform.python_version(),
        packages=science_packages(),
        platform=platform.platform(),
        cpu_count=os.cpu_count() or 1,
        seed=cfg.compute.seed,
    )


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def _restore_config(snapshot: dict[str, object]) -> SoloConfig:
    _unset = object()
    saved = os.environ.pop("SOLO_DATA_DIR", _unset)
    try:
        return SoloConfig.model_validate(snapshot)
    finally:
        if saved is not _unset:
            os.environ["SOLO_DATA_DIR"] = saved  # type: ignore[assignment]


def write_provenance(run: RunRecord, run_dir: RunDir) -> Path:
    run_dir.root.mkdir(parents=True, exist_ok=True)
    cfg = _restore_config(run.config_snapshot)
    _write_text(run_dir.config_path, cfg.to_yaml())
    _write_text(run_dir.provenance_path, run.model_dump_json(indent=2) + "\n")
    log.debug("provenance written", run_id=run.run_id, path=str(run_dir.provenance_path))
    return run_dir.provenance_path


def read_provenance(run_dir: RunDir) -> RunRecord:
    return RunRecord.model_validate_json(run_dir.provenance_path.read_text(encoding="utf-8"))
