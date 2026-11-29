from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
WINDOWS = REPO / "install" / "windows"
NSI = WINDOWS / "solo-setup.nsi"
GET_SOLO = WINDOWS / "get-solo.ps1"
UNINSTALL = WINDOWS / "uninstall.ps1"


def _defines() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in NSI.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*!define\s+(\w+)\s+(['\"])(.*)\2\s*$", line)
        if m:
            out[m.group(1)] = m.group(3)
    return out


def test_the_last_page_of_setup_can_start_solo() -> None:
    # Setup's last page builds  Exec "$\"<program>$\" <parameters>"  from these two.
    # A plain quote inside the parameters ends that command early and makensis stops with
    # "Exec expects 1 parameters, got 2", which is how the 0.5.7 installer build failed.
    defines = _defines()
    assert defines["MUI_FINISHPAGE_RUN"] == "${SOLO_PY}"
    assert defines["MUI_FINISHPAGE_RUN_PARAMETERS"] == "${SOLO_LAUNCH}"
    launch = defines["SOLO_LAUNCH"]
    assert "launcher.py" in launch
    assert '"' not in launch.replace('$\\"', "")
    assert launch.count('$\\"') == 2


def test_the_one_line_install_is_plain_text_with_two_blanks_to_fill() -> None:
    # `irm ... | iex` hands the file over as text: a byte-order mark or a non-ASCII
    # letter at the start would break the very first line on Windows PowerShell 5.1.
    raw = GET_SOLO.read_bytes()
    assert raw.isascii()
    text = raw.decode("ascii")
    assert text.count("@VERSION@") == 1
    assert text.count("@SHA256@") == 1
    # `exit` would close the PowerShell window the line was pasted into.
    code = [line.split("#")[0] for line in text.splitlines()]
    assert not any(re.search(r"\bexit\b", line) for line in code)


def test_the_one_line_install_sets_solo_up_the_way_setup_does() -> None:
    nsi = NSI.read_text(encoding="utf-8")
    ps1 = GET_SOLO.read_text(encoding="ascii")
    options = r"sync --project .*?(--frozen[^'\r\n]*)"
    from_setup = re.search(options, nsi)
    from_script = re.search(options, ps1)
    assert from_setup and from_script
    assert from_setup.group(1).strip() == from_script.group(1).strip()
    for setting in re.findall(r'"(UV_[A-Z_]+)"', nsi):
        assert setting in ps1
    python = r"python\cpython-3.12-windows-x86_64-none\pythonw.exe"
    assert python in nsi and python in ps1
    for shortcut in ("SOLO.lnk", "SOLO (example stars).lnk"):
        assert shortcut in nsi and shortcut in ps1
    assert r"Software\Microsoft\Windows\CurrentVersion\Uninstall\SOLO" in ps1


def test_the_release_build_fills_and_ships_the_one_line_install() -> None:
    build = (WINDOWS / "build_installer.sh").read_text(encoding="utf-8")
    assert "s/@VERSION@/$version/" in build and "s/@SHA256@/$sum/" in build
    assert "app uv.exe solo.ico uninstall.ps1" in build
    release = (REPO / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "install/windows/build/get-solo.ps1" in release
    assert "SOLO-$v-windows-files.zip" in release
    ps1 = GET_SOLO.read_text(encoding="ascii")
    assert "SOLO-$version-windows-files.zip" in ps1


GET_SOLO_SH = REPO / "install" / "get-solo.sh"
INSTALL_SH = REPO / "install" / "install.sh"
RELEASE = REPO / ".github" / "workflows" / "release.yml"


def test_the_mac_and_linux_one_line_install_is_safe_to_pipe_into_a_shell() -> None:
    raw = GET_SOLO_SH.read_bytes()
    assert raw.isascii() and b"\r" not in raw
    text = raw.decode("ascii")
    assert text.count("@VERSION@") == 1
    assert text.count("@SHA256@") == 1
    # Everything runs from main, called on the last line: half a download does nothing.
    assert text.rstrip().splitlines()[-1] == 'main "$@"'
    assert "SOLO-$version-mac-linux.tar.gz" in text
    release = RELEASE.read_text(encoding="utf-8")
    assert "SOLO-$v-mac-linux.tar.gz" in release
    assert "install/get-solo.sh > dist/get-solo.sh" in release


def test_the_install_script_says_plainly_which_computers_it_cannot_serve() -> None:
    text = INSTALL_SH.read_text(encoding="utf-8")
    assert "Intel chip" in text and "macOS 14" in text and "ARM chip" in text
    # Removing SOLO must work everywhere, so it comes before those checks.
    assert text.index('"--uninstall"') < text.index("Intel chip")
    launcher = (REPO / "install" / "mac" / "launcher.sh").read_text(encoding="utf-8")
    assert "Intel chip" in launcher and "macOS 14" in launcher


def test_a_release_is_tried_on_every_system_before_it_is_shown() -> None:
    import yaml

    jobs = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))["jobs"]
    assert jobs["test-mac-linux"]["needs"] == "release"
    assert jobs["test-windows"]["needs"] == "release"
    assert sorted(jobs["publish"]["needs"]) == ["test-mac-linux", "test-windows"]
    assert sorted(jobs["test-mac-linux"]["strategy"]["matrix"]["os"]) == [
        "macos-latest",
        "ubuntu-latest",
    ]
    # The release is made in one place only, after the tests, from the files they tried.
    text = RELEASE.read_text(encoding="utf-8")
    assert text.count("gh release create") == 1
    made_by = [name for name, job in jobs.items() if "gh release create" in str(job)]
    assert made_by == ["publish"]

    def uses(job: str) -> list[tuple[str, str]]:
        return [
            (str(step.get("uses", "")).split("@")[0], str(step.get("with", {}).get("name", "")))
            for step in jobs[job]["steps"]
            if "uses" in step
        ]

    assert ("actions/upload-artifact", "downloads") in uses("release")
    for tester in ("test-mac-linux", "test-windows", "publish"):
        assert ("actions/download-artifact", "downloads") in uses(tester)
    # The test machines must not fetch from the release page: that would count as downloads.
    assert "gh release download" not in text


def test_the_release_carries_a_file_for_updates_that_the_app_asks_for() -> None:
    from solo.app.updater import INSTALL_FILES, SUMS_FILE, UPDATE_FILE

    release = RELEASE.read_text(encoding="utf-8")
    assert f'"dist/SOLO-$v{UPDATE_FILE}"' in release
    assert SUMS_FILE in release
    for ending in INSTALL_FILES:
        # Every kind of install file the app counts is a file the release really makes.
        assert ending in release or ending in (WINDOWS / "build_installer.sh").read_text(
            encoding="utf-8"
        )


def _sh() -> str | None:
    return shutil.which("sh")


@pytest.mark.skipif(_sh() is None, reason="no POSIX shell here")
@pytest.mark.parametrize(
    "script", ["install/get-solo.sh", "install/install.sh", "install/mac/launcher.sh"]
)
def test_the_shell_scripts_have_no_syntax_errors(script: str) -> None:
    subprocess.run([str(_sh()), "-n", str(REPO / script)], check=True, timeout=60)


def _filled_get_solo(tmp_path: Path, archive: Path, digest: str | None = None) -> Path:
    import hashlib

    digest = digest or hashlib.sha256(archive.read_bytes()).hexdigest()
    text = GET_SOLO_SH.read_text(encoding="ascii")
    out = tmp_path / "get-solo.filled.sh"
    out.write_bytes(text.replace("@VERSION@", "1.2.3").replace("@SHA256@", digest).encode("ascii"))
    return out


def _fake_release(tmp_path: Path) -> Path:
    import tarfile

    src = tmp_path / "SOLO-1.2.3" / "install"
    src.mkdir(parents=True)
    (src / "install.sh").write_bytes(b'#!/bin/sh\necho "installed" > "$SOLO_TEST_MARKER"\n')
    archive = tmp_path / "solo.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tmp_path / "SOLO-1.2.3", arcname="SOLO-1.2.3")
    return archive


def _pipe_into_sh(script: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess:
    with script.open("rb") as stdin:
        return subprocess.run(
            [str(_sh()), "-s", "--", *args],
            stdin=stdin,
            env={**os.environ, **env},
            capture_output=True,
            timeout=120,
        )


unix_only = pytest.mark.skipif(
    os.name == "nt" or _sh() is None, reason="the one-line install is for macOS and Linux"
)


@unix_only
def test_the_one_line_install_runs_the_checked_download(tmp_path: Path) -> None:
    archive = _fake_release(tmp_path)
    marker = tmp_path / "marker.txt"
    done = _pipe_into_sh(
        _filled_get_solo(tmp_path, archive),
        {
            "SOLO_SETUP_ARCHIVE": str(archive),
            "SOLO_TEST_MARKER": str(marker),
            "SOLO_INSTALL_ROOT": str(tmp_path / "root"),
        },
    )
    assert done.returncode == 0, done.stderr
    assert marker.read_text(encoding="ascii").strip() == "installed"


@unix_only
def test_the_one_line_install_refuses_a_download_with_the_wrong_checksum(tmp_path: Path) -> None:
    archive = _fake_release(tmp_path)
    marker = tmp_path / "marker.txt"
    done = _pipe_into_sh(
        _filled_get_solo(tmp_path, archive, digest="0" * 64),
        {
            "SOLO_SETUP_ARCHIVE": str(archive),
            "SOLO_TEST_MARKER": str(marker),
            "SOLO_INSTALL_ROOT": str(tmp_path / "root"),
        },
    )
    assert done.returncode == 1
    assert b"does not match" in done.stderr
    assert not marker.exists()


@unix_only
def test_the_one_line_uninstall_does_nothing_where_solo_is_not_installed(tmp_path: Path) -> None:
    archive = _fake_release(tmp_path)
    root = tmp_path / "root"
    done = _pipe_into_sh(
        _filled_get_solo(tmp_path, archive),
        {"SOLO_INSTALL_ROOT": str(root)},
        "--uninstall",
    )
    assert done.returncode == 0
    assert b"not installed" in done.stdout
    assert not root.exists()


def _run_uninstall(folder: Path) -> None:
    shutil.copy(UNINSTALL, folder / "uninstall.ps1")
    subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(folder / "uninstall.ps1"),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )


@pytest.mark.skipif(os.name != "nt", reason="the uninstall script is Windows PowerShell")
def test_uninstall_removes_a_trial_install_and_nothing_else(tmp_path: Path) -> None:
    home = tmp_path / "SOLO trial"
    for folder in ("app", "env/Scripts", "python", "shortcuts"):
        (home / folder).mkdir(parents=True)
    for file in ("uv.exe", "solo.ico", "trial", "app/pyproject.toml", "env/Scripts/x.txt"):
        (home / file).write_text("x", encoding="ascii")
    (home / "shortcuts" / "SOLO.lnk").write_text("x", encoding="ascii")
    (home / "my notes.txt").write_text("mine", encoding="ascii")
    _run_uninstall(home)
    assert sorted(p.name for p in home.iterdir()) == ["my notes.txt"]


@pytest.mark.skipif(os.name != "nt", reason="the uninstall script is Windows PowerShell")
def test_uninstall_leaves_a_folder_that_is_not_a_solo_install_alone(tmp_path: Path) -> None:
    home = tmp_path / "not solo"
    (home / "app").mkdir(parents=True)
    (home / "env").mkdir()
    (home / "trial").write_text("x", encoding="ascii")
    (home / "app" / "keep.txt").write_text("mine", encoding="ascii")
    _run_uninstall(home)
    assert (home / "app" / "keep.txt").read_text(encoding="ascii") == "mine"
    assert (home / "env").is_dir()
