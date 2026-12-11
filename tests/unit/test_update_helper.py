"""The helper that installs a downloaded update, and the wait after a failed install."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from solo.app import update_helper

PYPROJECT = """\
[project]
name = "solo-tess"
version = "{version}"
dependencies = ["numpy>=2.0"{extra}]

[project.scripts]
solo = "solo.cli:app"

[build-system]
requires = ["hatchling>=1.25"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["solo"]
{hatch}
[tool.hatch.build.targets.wheel.force-include]
"CHANGELOG.md" = "solo/CHANGELOG.md"

[tool.ruff]
line-length = {line}
"""

LOCK = """\
version = 1

[[package]]
name = "numpy"
version = "{numpy}"

[[package]]
name = "solo-tess"
version = "{version}"
source = {{ virtual = "." }}
dependencies = [{{ name = "numpy" }}]
"""

METADATA = "Metadata-Version: 2.4\nName: solo-tess\nVersion: {version}\n\nVersion: not this one\n"


def _app(folder: Path, version: str, files: dict[str, str], **kw: str) -> None:
    (folder / "solo").mkdir(parents=True)
    text = PYPROJECT.format(
        version=version,
        extra=kw.get("extra", ""),
        hatch=kw.get("hatch", ""),
        line=kw.get("line", "100"),
    )
    (folder / "pyproject.toml").write_text(text, encoding="utf-8")
    lock = LOCK.format(version=version, numpy=kw.get("numpy", "2.1.0"))
    (folder / "uv.lock").write_text(lock, encoding="utf-8")
    (folder / "LICENSE").write_text(kw.get("licence", "MIT"), encoding="utf-8")
    (folder / "CHANGELOG.md").write_text(f"## {version}\n- news\n", encoding="utf-8")
    for rel, body in files.items():
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")


OLD_FILES = {
    "solo/__init__.py": "old",
    "solo/gone.py": "gone",
    "solo/app/launcher.py": "old launcher",
}
NEW_FILES = {
    "solo/__init__.py": "new",
    "solo/added.py": "added",
    "solo/app/launcher.py": "new launcher",
    "solo/app/web/a,b.js": "comma",
    "solo/__pycache__/x.cpython-312.pyc": "cache",
    "tests/test_x.py": "not part of the package",
}


def _installed(tmp_path: Path, new_version: str = "1.0.1", **new_kw: str) -> tuple[Path, Path]:
    """An installed 1.0.0 the way the helper finds it after it has swapped the folders."""
    root = tmp_path / "inst"
    _app(root / "app.old", "1.0.0", OLD_FILES)
    _app(root / "app", new_version, NEW_FILES, **new_kw)
    site = root / "env" / "Lib" / "site-packages"
    for rel, body in {**OLD_FILES, "solo/CHANGELOG.md": "old news"}.items():
        path = site / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    (site / "solo" / "__pycache__").mkdir()
    (site / "solo" / "__pycache__" / "gone.cpython-312.pyc").write_text("stale")
    (site / "numpy").mkdir()
    (site / "numpy" / "__init__.py").write_text("numpy")
    info = site / "solo_tess-1.0.0.dist-info"
    (info / "licenses").mkdir(parents=True)
    (info / "METADATA").write_text(METADATA.format(version="1.0.0"), encoding="utf-8")
    (info / "entry_points.txt").write_text("[console_scripts]\nsolo = solo.cli:app\n")
    (info / "direct_url.json").write_text('{"url":"file:///x","dir_info":{"editable":false}}')
    (info / "licenses" / "LICENSE").write_text("MIT")
    (info / "RECORD").write_text(
        "../../Scripts/solo.exe,sha256=abc,46080\n"
        "solo/__init__.py,sha256=old,3\n"
        "solo/gone.py,sha256=old,4\n"
        "solo_tess-1.0.0.dist-info/METADATA,sha256=old,10\n"
        "solo_tess-1.0.0.dist-info/RECORD,,\n",
        encoding="utf-8",
    )
    return root, site


def _digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def test_an_update_of_solos_own_code_is_put_in_place_without_uv(tmp_path: Path) -> None:
    root, site = _installed(tmp_path)
    assert update_helper._install_directly(root, tmp_path) is True

    assert (site / "solo" / "__init__.py").read_text() == "new"
    assert (site / "solo" / "added.py").read_text() == "added"
    assert (site / "solo" / "CHANGELOG.md").read_text() == "## 1.0.1\n- news\n"
    assert not (site / "solo" / "gone.py").exists()
    assert not (site / "solo" / "__pycache__").exists()
    assert not (site / "tests").exists()
    assert (site / "numpy" / "__init__.py").read_text() == "numpy"

    assert not (site / "solo_tess-1.0.0.dist-info").exists()
    info = site / "solo_tess-1.0.1.dist-info"
    meta = (info / "METADATA").read_text(encoding="utf-8")
    assert meta == METADATA.format(version="1.0.1")
    assert (info / "entry_points.txt").is_file() and (info / "licenses" / "LICENSE").is_file()

    rows = list(csv.reader(io.StringIO((info / "RECORD").read_text(encoding="utf-8"))))
    by_path = {row[0]: row for row in rows}
    assert by_path["../../Scripts/solo.exe"] == ["../../Scripts/solo.exe", "sha256=abc", "46080"]
    assert by_path["solo_tess-1.0.1.dist-info/RECORD"] == [
        "solo_tess-1.0.1.dist-info/RECORD",
        "",
        "",
    ]
    assert "solo/gone.py" not in by_path and "solo/app/web/a,b.js" in by_path
    assert not any("1.0.0" in path or "__pycache__" in path for path in by_path)
    on_disk = {
        p.relative_to(site).as_posix()
        for top in ("solo", "solo_tess-1.0.1.dist-info")
        for p in (site / top).rglob("*")
        if p.is_file()
    }
    assert on_disk == set(by_path) - {"../../Scripts/solo.exe"}
    for path, row in by_path.items():
        if path.startswith("..") or path.endswith("/RECORD"):
            continue
        data = (site / path).read_bytes()
        assert row[1:] == [_digest(data), str(len(data))], path

    assert not (root / "env" / update_helper.STAGE_NAME).exists()
    assert "put in place directly" in (tmp_path / "update.log").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "change",
    [
        {"numpy": "2.2.0"},
        {"extra": ', "scipy>=1.14"'},
        {"hatch": 'exclude = ["solo/secret"]\n'},
        {"licence": "another licence"},
    ],
)
def test_an_update_that_changes_other_parts_is_left_to_uv(tmp_path: Path, change) -> None:
    root, site = _installed(tmp_path, **change)
    assert update_helper._install_directly(root, tmp_path) is False
    assert (site / "solo" / "__init__.py").read_text() == "old"
    assert (site / "solo_tess-1.0.0.dist-info" / "METADATA").is_file()


def test_a_build_that_is_more_than_a_plain_copy_is_left_to_uv(tmp_path: Path) -> None:
    _app(tmp_path / "plain", "1.0.0", OLD_FILES)
    files = update_helper._package_files(tmp_path / "plain")
    assert files is not None
    assert sorted(files) == [
        "solo/CHANGELOG.md",
        "solo/__init__.py",
        "solo/app/launcher.py",
        "solo/gone.py",
    ]
    _app(tmp_path / "more", "1.0.0", OLD_FILES, hatch='exclude = ["solo/secret"]\n')
    assert update_helper._package_files(tmp_path / "more") is None


def test_settings_that_do_not_touch_the_install_do_not_matter(tmp_path: Path) -> None:
    root, site = _installed(tmp_path, line="120")
    assert update_helper._install_directly(root, tmp_path) is True
    assert (site / "solo" / "__init__.py").read_text() == "new"


def test_a_copy_that_is_not_installed_the_usual_way_is_left_to_uv(tmp_path: Path) -> None:
    root, site = _installed(tmp_path)
    info = site / "solo_tess-1.0.0.dist-info"
    (info / "direct_url.json").write_text('{"url":"file:///x","dir_info":{"editable":true}}')
    assert update_helper._install_directly(root, tmp_path) is False
    info.rename(site / "solo_tess-0.9.0.dist-info")
    assert update_helper._install_directly(root, tmp_path) is False
    assert (site / "solo" / "__init__.py").read_text() == "old"


def test_a_direct_install_that_cannot_finish_puts_the_old_one_back(
    tmp_path: Path, monkeypatch
) -> None:
    root, site = _installed(tmp_path)
    real = update_helper._move

    def move(src: Path, dst: Path, tries: int = 120) -> None:
        if dst == site / "solo_tess-1.0.1.dist-info":
            raise PermissionError("in use")
        real(src, dst, tries)

    monkeypatch.setattr(update_helper, "_move", move)
    assert update_helper._install_directly(root, tmp_path) is False
    assert (site / "solo" / "__init__.py").read_text() == "old"
    assert (site / "solo" / "gone.py").is_file()
    assert (site / "solo_tess-1.0.0.dist-info" / "METADATA").is_file()
    assert not (site / "solo_tess-1.0.1.dist-info").exists()
    assert not (root / "env" / update_helper.STAGE_NAME).exists()


def test_an_undo_that_could_not_finish_is_finished_before_the_helper_gives_up(
    tmp_path: Path, monkeypatch
) -> None:
    root, site = _installed(tmp_path)
    _swap_back(root)
    real = update_helper._move
    held = {"old solo": True}
    calls: list[Path] = []

    def move(src: Path, dst: Path, tries: int = 120) -> None:
        if dst == site / "solo_tess-1.0.1.dist-info":
            raise PermissionError("in use")
        if held["old solo"] and src == root / "env" / update_helper.STAGE_NAME / "old" / "solo":
            raise PermissionError("in use")
        real(src, dst, tries)

    def sync(r: Path, h: Path) -> int:
        calls.append(r)
        if len(calls) == 4:  # the install of the old version, after three tries of the new one
            held["old solo"] = False
        return 2

    monkeypatch.setattr(update_helper, "DIRECT_INSTALL", True)
    monkeypatch.setattr(update_helper, "_move", move)
    monkeypatch.setattr(update_helper, "_sync", sync)
    monkeypatch.setattr(update_helper, "_fix_shortcuts", lambda *a: None)
    monkeypatch.setattr(update_helper.time, "sleep", lambda s: None)
    home = tmp_path / "home"
    assert _run(root, home) == 1
    assert len(calls) == 4
    assert (site / "solo" / "__init__.py").read_text() == "old"
    assert (site / "solo" / "gone.py").is_file()
    assert (site / "solo_tess-1.0.0.dist-info" / "METADATA").is_file()
    assert not (site / "solo_tess-1.0.1.dist-info").exists()
    assert not (root / "env" / update_helper.STAGE_NAME).exists()
    assert (root / "app" / "solo" / "gone.py").is_file()
    assert json.loads((home / "update_result.json").read_text(encoding="utf-8"))["ok"] is False


def test_what_an_earlier_update_left_behind_is_never_put_back(tmp_path: Path, monkeypatch) -> None:
    root, site = _installed(tmp_path, numpy="2.2.0")
    _swap_back(root)
    stale = root / "env" / update_helper.STAGE_NAME / "old" / "solo"
    stale.mkdir(parents=True)
    (stale / "__init__.py").write_text("much older")
    monkeypatch.setattr(update_helper, "DIRECT_INSTALL", True)
    monkeypatch.setattr(update_helper, "_sync", lambda r, h: 2)
    monkeypatch.setattr(update_helper, "_fix_shortcuts", lambda *a: None)
    monkeypatch.setattr(update_helper.time, "sleep", lambda s: None)
    assert _run(root, tmp_path / "home") == 1
    assert (site / "solo" / "__init__.py").read_text() == "old"
    assert not (root / "env" / update_helper.STAGE_NAME).exists()


def _swap_back(root: Path) -> None:
    """Undo the folder swap, so that main() can do it itself."""
    (root / "app").rename(root / "app.new")
    (root / "app.old").rename(root / "app")


def _run(root: Path, home: Path) -> int:
    args = ["--root", str(root), "--home", str(home), "--no-reopen"]
    return update_helper.main([*args, "--from-version", "1.0.0", "--to-version", "1.0.1"])


def test_the_helper_does_not_call_uv_when_only_solo_changed(tmp_path: Path, monkeypatch) -> None:
    root, site = _installed(tmp_path)
    _swap_back(root)
    calls: list[Path] = []
    monkeypatch.setattr(update_helper, "DIRECT_INSTALL", True)
    monkeypatch.setattr(update_helper, "_sync", lambda r, h: calls.append(r) or 2)
    monkeypatch.setattr(update_helper, "_fix_shortcuts", lambda *a: None)
    monkeypatch.setattr(update_helper.time, "sleep", lambda s: None)
    home = tmp_path / "home"
    assert _run(root, home) == 0
    assert calls == []
    assert (site / "solo" / "__init__.py").read_text() == "new"
    result = json.loads((home / "update_result.json").read_text(encoding="utf-8"))
    assert result["ok"] is True and result["to"] == "1.0.1"
    assert (root / "app.old" / "solo" / "gone.py").is_file()


def test_the_helper_still_uses_uv_when_other_parts_changed(tmp_path: Path, monkeypatch) -> None:
    root, site = _installed(tmp_path, numpy="2.2.0")
    _swap_back(root)
    calls: list[Path] = []
    monkeypatch.setattr(update_helper, "DIRECT_INSTALL", True)
    monkeypatch.setattr(update_helper, "_sync", lambda r, h: calls.append(r) or 0)
    monkeypatch.setattr(update_helper, "_fix_shortcuts", lambda *a: None)
    monkeypatch.setattr(update_helper.time, "sleep", lambda s: None)
    assert _run(root, tmp_path / "home") == 0
    assert calls == [root]
    assert (site / "solo" / "__init__.py").read_text() == "old"


def test_a_failed_uv_install_goes_back_to_the_old_version(tmp_path: Path, monkeypatch) -> None:
    root, _ = _installed(tmp_path, numpy="2.2.0")
    _swap_back(root)
    calls: list[Path] = []
    monkeypatch.setattr(update_helper, "DIRECT_INSTALL", True)
    monkeypatch.setattr(update_helper, "_sync", lambda r, h: calls.append(r) or 2)
    monkeypatch.setattr(update_helper, "_fix_shortcuts", lambda *a: None)
    monkeypatch.setattr(update_helper.time, "sleep", lambda s: None)
    home = tmp_path / "home"
    assert _run(root, home) == 1
    assert len(calls) == 4
    assert (root / "app" / "solo" / "gone.py").is_file() and not (root / "app.old").exists()
    result = json.loads((home / "update_result.json").read_text(encoding="utf-8"))
    assert result["ok"] is False and "try again later" in result["message"]


def test_other_systems_keep_installing_through_uv(tmp_path: Path, monkeypatch) -> None:
    root, site = _installed(tmp_path)
    _swap_back(root)
    calls: list[Path] = []
    monkeypatch.setattr(update_helper, "DIRECT_INSTALL", False)
    monkeypatch.setattr(update_helper, "_sync", lambda r, h: calls.append(r) or 0)
    monkeypatch.setattr(update_helper, "_fix_shortcuts", lambda *a: None)
    monkeypatch.setattr(update_helper.time, "sleep", lambda s: None)
    assert _run(root, tmp_path / "home") == 0
    assert calls == [root]
    assert (site / "solo" / "__init__.py").read_text() == "old"


class _Resp:
    status_code = 200
    text = ""
    content = b""

    def json(self) -> dict:
        return {"tag_name": "v99.0.0", "body": "- fix\n", "assets": []}

    def raise_for_status(self) -> None:
        return None


class _Http:
    def get(self, url, headers=None, timeout=None):
        return _Resp()


def _result(home: Path, *, ok: bool, to: str, hours_ago: float) -> None:
    at = datetime.now(UTC) - timedelta(hours=hours_ago)
    home.mkdir(parents=True, exist_ok=True)
    result = {"from": "0.1.0", "to": to, "ok": ok, "at": at.isoformat(timespec="seconds")}
    (home / "update_result.json").write_text(json.dumps(result), encoding="utf-8")


def _manager(home: Path, monkeypatch):
    from solo.app.updater import UpdateManager

    monkeypatch.setenv("SOLO_INSTALL_DIR", str(home / "inst"))
    um = UpdateManager(home, lambda: {"auto_update": True}, None, http=_Http())
    assert um.check()["status"] == "available"
    return um


def test_a_failed_install_is_not_tried_again_at_once(tmp_path: Path, monkeypatch) -> None:
    from solo.app.updater import RETRY_FAILED_AFTER_S

    _result(tmp_path, ok=False, to="99.0.0", hours_ago=0.1)
    um = _manager(tmp_path, monkeypatch)
    st = um.status()
    assert st["just_updated"]["ok"] is False
    left = st["deferred_until"] - time.time()
    assert RETRY_FAILED_AFTER_S - 900 < left <= RETRY_FAILED_AFTER_S
    um.mark_seen()
    assert um.status()["deferred_until"] > time.time() + 3600
    # "Check now" is someone asking for it: no more waiting.
    um.defer(0)
    assert um.status()["deferred_until"] <= time.time()


def test_only_a_recent_failure_of_the_same_version_waits(tmp_path: Path, monkeypatch) -> None:
    for name, kw in {
        "old": {"ok": False, "to": "99.0.0", "hours_ago": 7},
        "other": {"ok": False, "to": "98.0.0", "hours_ago": 0.1},
        "fine": {"ok": True, "to": "99.0.0", "hours_ago": 0.1},
    }.items():
        home = tmp_path / name
        _result(home, **kw)
        um = _manager(home, monkeypatch)
        assert float(um.status().get("deferred_until") or 0) <= time.time(), name
    (tmp_path / "old" / "update_result.json").write_text("[1]", encoding="utf-8")
    assert "deferred_until" not in _manager(tmp_path / "old", monkeypatch).status()


def test_later_still_wins_when_it_is_longer(tmp_path: Path, monkeypatch) -> None:
    _result(tmp_path, ok=False, to="99.0.0", hours_ago=5.5)
    um = _manager(tmp_path, monkeypatch)
    um.defer(6)
    assert um.status()["deferred_until"] > time.time() + 5 * 3600
