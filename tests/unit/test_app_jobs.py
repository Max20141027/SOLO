"""The app's job runner, settings and computer check."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from solo.app.device import recommend
from solo.app.jobs import JobRunner, build_args
from solo.app.server import create_app
from solo.app.settings import load_settings, save_settings


def _info(**kw):
    base = {
        "memory_total_gb": 32.0,
        "cores_physical": 16,
        "cores_logical": 32,
        "disk_free_gb": 1300.0,
        "disk_floor_gb": 50.0,
        "battery": None,
    }
    return {**base, **kw}


def test_recommend_picks_the_tightest_limit() -> None:
    a = recommend(_info())
    assert a["sectors_at_once"] == 5 and a["tightest"] == "memory"  # (32-4)//5 = 5
    small = recommend(_info(memory_total_gb=8.0, cores_physical=4))
    assert small["sectors_at_once"] == 0 and small["notes"]
    disk = recommend(_info(disk_free_gb=100.0))
    assert disk["sectors_at_once"] == 1 and disk["tightest"] == "disk"
    batt = recommend(_info(battery={"percent": 80, "plugged_in": False}))
    assert batt["sectors_at_once"] == 1


def test_build_args_only_lets_known_options_through(tmp_path: Path) -> None:
    args = build_args("search", {"sector": 12, "run_id": "s12_test", "workers": 4}, tmp_path)
    assert args[:5] == ["sector", "--sector", "12", "--run-id", "s12_test"]
    assert "--workers" in args and str(tmp_path) in args
    vet = build_args("vet", {"run_id": "s12_test"}, tmp_path)
    assert vet[vet.index("--max-tier") + 1] == "2" and "--network-workers" in vet
    with pytest.raises(ValueError):
        build_args("search", {"sector": 12, "run_id": "../evil"}, tmp_path)
    with pytest.raises(ValueError):
        build_args("rm", {}, tmp_path)


def test_settings_round_trip(tmp_path: Path) -> None:
    save_settings({"data_dir": "D:/x", "nonsense": 1}, tmp_path)
    s = load_settings(tmp_path)
    assert s["data_dir"] == "D:/x" and "nonsense" not in s


def _wait(runner: JobRunner, job_id: int, want: set[str], timeout: float = 20) -> dict:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        runner.tick()
        job = runner.get(job_id)
        if job["status"] in want:
            return job
        time.sleep(0.1)
    raise AssertionError(runner.get(job_id))


def test_runner_runs_chains_and_stops(tmp_path: Path) -> None:
    fake = tmp_path / "fake_solo.py"
    fake.write_text(
        "import os, sys, time, threading\n"
        "from pathlib import Path\n"
        "from solo.app.child import _watch\n"
        "threading.Thread(target=_watch, args=(Path(os.environ['SOLO_STOP_FILE']),), daemon=True).start()\n"
        "print('args', *sys.argv[1:], flush=True)\n"
        "if sys.argv[1] == 'sector':\n"
        "    try:\n        time.sleep(30)\n"
        "    except KeyboardInterrupt:\n        print('saved'); sys.exit(130)\n"
        "sys.exit(1 if sys.argv[1] == 'fetch' else 0)\n"
    )
    r = JobRunner(
        tmp_path / "home", lambda: tmp_path, lambda: 1, command=[sys.executable, str(fake)]
    )
    rep = r.add("report", {"run_id": "s1_a"})
    assert _wait(r, rep["id"], {"done"})["exit_code"] == 0
    assert "args report --run-id s1_a" in r.log_tail(rep["id"])
    # a failed download cancels the search waiting for it
    f = r.add("fetch", {"sector": 1})
    s = r.add("search", {"sector": 1, "run_id": "s1_a"}, after=f["id"])
    _wait(r, f["id"], {"failed"})
    r.tick()
    assert r.get(s["id"])["status"] == "cancelled"
    # stopping a running search is a gentle Ctrl+C
    s2 = r.add("search", {"sector": 2, "run_id": "s2_a"})
    _wait(r, s2["id"], {"running"})
    time.sleep(0.5)
    r.stop(s2["id"])
    job = _wait(r, s2["id"], {"stopped", "done", "failed"})
    assert job["status"] == "stopped"


def test_api_jobs_refused_in_demo_and_device_works(tmp_path: Path) -> None:
    c = TestClient(create_app(tmp_path, web_dir=tmp_path / "w", home=tmp_path / "h", demo=True))
    assert (
        c.post("/api/jobs", json={"kind": "report", "params": {"run_id": "x"}}).status_code == 409
    )
    d = c.get("/api/device").json()
    assert d["memory_total_gb"] > 0 and "sectors_at_once" in d["advice"]
    live = TestClient(
        create_app(tmp_path, web_dir=tmp_path / "w", home=tmp_path / "h2", run_jobs=False)
    )
    assert live.post("/api/settings", json={"data_dir": "relative/path"}).status_code == 422
    ok = live.post("/api/settings", json={"data_dir": str(tmp_path), "max_parallel": 2}).json()
    assert ok["data_root"] == str(tmp_path) and ok["max_parallel"] == 2
    bad = live.post("/api/jobs/pipeline", json={"sector": 3, "run_id": "bad id"})
    assert bad.status_code == 422
    made = live.post("/api/jobs/pipeline", json={"sector": 3, "run_id": "s3_test"}).json()
    assert [j["kind"] for j in made] == ["fetch", "search", "vet", "report"]
    assert made[1]["status"] == "waiting"


# ----- updates ------------------------------------------------------------------------

import io  # noqa: E402
import json  # noqa: E402
import zipfile  # noqa: E402

from solo.app.updater import UpdateManager, newer, parse_changelog  # noqa: E402


def test_changelog_and_versions() -> None:
    log = "# x\n\n## 0.3.0 (2026-11-02)\n- new thing\n  more words\n- second\n\n## 0.2.0\n- old\n"
    c = parse_changelog(log)
    assert [e["version"] for e in c] == ["0.3.0", "0.2.0"]
    assert c[0]["items"] == ["new thing more words", "second"] and c[0]["date"] == "2026-11-02"
    assert newer("0.10.0", "0.9.9") and not newer("0.2.0", "0.2.0")


class _Resp:
    def __init__(self, status: int, text: str = "", content: bytes = b"", js=None):
        self.status_code, self.text, self.content, self._js = status, text, content, js

    def json(self):
        return self._js

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class _Http:
    def __init__(self, routes):
        self.routes, self.seen = routes, []

    def get(self, url, headers=None, timeout=None):
        self.seen.append((url, dict(headers or {})))
        for key, resp in self.routes.items():
            if key in url:
                return resp
        return _Resp(404)


def _zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in files.items():
            z.writestr("Max-SOLO-abc123/" + k, v)
    return buf.getvalue()


_NEW_CODE = {"pyproject.toml": "x", "uv.lock": "x", "solo/__init__.py": ""}
_DL = "https://github.com/Max20141027/SOLO/releases/download/v99.0.0"


def _release(update_zip: bytes | None, sums: str | None) -> dict:
    """What GitHub answers for the latest release, with or without the update file."""
    assets = []
    if update_zip is not None:
        assets.append(
            {"name": "SOLO-99.0.0-update.zip", "browser_download_url": f"{_DL}/the-update-file"}
        )
    if sums is not None:
        assets.append({"name": "SHA256SUMS.txt", "browser_download_url": f"{_DL}/the-sums"})
    return {
        "tag_name": "v99.0.0",
        "body": "- big fix\n",
        "zipball_url": "https://api.github.com/repos/Max20141027/SOLO/zipball/v99.0.0",
        "assets": assets,
    }


def _update_http(update_zip: bytes | None, sums: str | None, code_zip: bytes) -> _Http:
    return _Http(
        {
            "/releases/latest": _Resp(200, js=_release(update_zip, sums)),
            "/the-update-file": _Resp(200, content=update_zip or b""),
            "/the-sums": _Resp(200, text=sums or ""),
            "/zipball/": _Resp(200, content=code_zip),
        }
    )


def _installed(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "inst"
    (root / "app").mkdir(parents=True)
    monkeypatch.setenv("SOLO_INSTALL_DIR", str(root))
    return root


def test_an_update_comes_from_the_release_and_needs_no_key(tmp_path: Path, monkeypatch) -> None:
    import hashlib

    root = _installed(tmp_path, monkeypatch)
    update = _zip({**_NEW_CODE, "from": "the update file"})
    sums = f"{hashlib.sha256(update).hexdigest()}  SOLO-99.0.0-update.zip\nabc  other.zip\n"
    http = _update_http(update, sums, _zip({**_NEW_CODE, "from": "the code zip"}))
    # A key left in the settings from the private days is not sent anywhere.
    um = UpdateManager(tmp_path / "home", lambda: {"github_token": "ghp_old"}, None, http=http)
    st = um.check()
    assert st["status"] == "available" and st["version"] == "99.0.0"
    assert [c["version"] for c in st["changes"]] == ["99.0.0"]
    assert "source" not in st and not any("url" in key for key in st)
    um._download(root)
    assert (root / "app.new" / "from").read_text() == "the update file"
    assert [url.rsplit("/", 1)[-1] for url, _ in http.seen] == [
        "latest",
        "the-update-file",
        "the-sums",
    ]
    assert not any("Authorization" in headers for _, headers in http.seen)


def test_a_damaged_update_file_is_not_installed(tmp_path: Path, monkeypatch) -> None:
    root = _installed(tmp_path, monkeypatch)
    update = _zip({**_NEW_CODE, "from": "the update file"})
    sums = f"{'0' * 64}  SOLO-99.0.0-update.zip\n"
    http = _update_http(update, sums, _zip({**_NEW_CODE, "from": "the code zip"}))
    um = UpdateManager(tmp_path / "home", dict, None, http=http)
    um.check()
    um._download(root)
    # SOLO took GitHub's own copy of the code instead, so the copy is not stuck.
    assert (root / "app.new" / "from").read_text() == "the code zip"


def test_a_release_without_an_update_file_still_updates(tmp_path: Path, monkeypatch) -> None:
    root = _installed(tmp_path, monkeypatch)
    http = _update_http(None, None, _zip({**_NEW_CODE, "from": "the code zip"}))
    um = UpdateManager(tmp_path / "home", dict, None, http=http)
    assert um.check()["status"] == "available"
    um._download(root)
    assert (root / "app.new" / "from").read_text() == "the code zip"
    assert [url.rsplit("/", 1)[-1] for url, _ in http.seen] == ["latest", "v99.0.0"]


def test_an_update_check_that_cannot_reach_a_release_explains_itself(tmp_path: Path) -> None:
    um = UpdateManager(tmp_path, dict, runner=None, http=_Http({}))
    st = um.check()
    assert st["status"] == "error" and "no release" in st["error"]
    busy = UpdateManager(tmp_path, dict, None, http=_Http({"/releases/latest": _Resp(403)}))
    assert "try again later" in busy.check()["error"]


def test_download_counts_tell_installs_from_updates(tmp_path: Path) -> None:
    rels = [
        {
            "tag_name": "v0.7.0",
            "published_at": "2026-12-01T00:00:00Z",
            "assets": [
                {"name": "get-solo.ps1", "download_count": 9},
                {"name": "SOLO-0.7.0-windows-files.zip", "download_count": 5},
                {"name": "SOLO-Setup-0.7.0-windows.zip", "download_count": 4},
                {"name": "SOLO-0.7.0-mac-linux.tar.gz", "download_count": 3},
                {"name": "SOLO-0.7.0-mac.dmg", "download_count": 2},
                {"name": "SOLO-0.7.0-x86_64.AppImage", "download_count": 1},
                {"name": "SOLO-0.7.0-update.zip", "download_count": 40},
                {"name": "SHA256SUMS.txt", "download_count": 41},
            ],
        },
        {"tag_name": "v0.6.9", "assets": []},
    ]
    um = UpdateManager(tmp_path, dict, runner=None, http=_Http({"/releases": _Resp(200, js=rels)}))
    d = um.downloads()
    first = d["releases"][0]
    assert (first["version"], first["date"], first["draft"]) == ("0.7.0", "2026-12-01", False)
    # Scripts and checksum lists are fetched along with a file that is already counted.
    assert first["installs"] == 5 + 4 + 3 + 2 + 1 and first["updates"] == 40
    assert d["releases"][1]["installs"] == 0 and d["releases"][1]["updates"] == 0
    assert d["installs"] == 2 + 15 and d["updates"] == 40
    assert {"name": "SOLO-0.7.0-update.zip", "count": 40} in first["files"]


def test_an_old_github_key_is_forgotten_and_cannot_be_saved_again(tmp_path: Path) -> None:
    from solo.app.settings import forget_old_keys

    home = tmp_path / "home"
    home.mkdir()
    old = {"github_token": "ghp_secret", "update_branch": "x", "gentle": True, "theme": "dark"}
    (home / "settings.json").write_text(json.dumps(old), encoding="utf-8")
    assert "github_token" not in load_settings(home)
    c = TestClient(create_app(tmp_path, web_dir=tmp_path / "w", home=home, run_jobs=False))
    on_disk = json.loads((home / "settings.json").read_text(encoding="utf-8"))
    assert "ghp_secret" not in json.dumps(on_disk)
    assert on_disk == {"gentle": True, "theme": "dark"}
    assert forget_old_keys(home) is False
    answer = c.get("/api/settings").json()
    assert "github_token" not in answer and "has_github_token" not in answer
    assert answer["gentle"] is True and answer["theme"] == "dark"
    c.post("/api/settings", json={"github_token": "ghp_again", "gentle": False})
    assert "ghp_again" not in (home / "settings.json").read_text(encoding="utf-8")
    assert load_settings(home)["gentle"] is False


def test_paused_jobs_continue_on_next_start(tmp_path: Path) -> None:
    fake = tmp_path / "fake_solo.py"
    fake.write_text(
        "import os, sys, time, threading\n"
        "from pathlib import Path\n"
        "from solo.app.child import _watch\n"
        "threading.Thread(target=_watch, args=(Path(os.environ['SOLO_STOP_FILE']),), daemon=True).start()\n"
        "print('args', *sys.argv[1:], flush=True)\n"
        "try:\n    time.sleep(30)\n"
        "except KeyboardInterrupt:\n    print('saved'); sys.exit(130)\n"
    )
    (tmp_path / "runs" / "s9_a").mkdir(parents=True)
    cmd = [sys.executable, str(fake)]
    r = JobRunner(tmp_path / "home", lambda: tmp_path, lambda: 2, command=cmd)
    s = r.add("search", {"sector": 9, "run_id": "s9_a"})
    v = r.add("vet", {"run_id": "s9_a"}, after=s["id"])
    _wait(r, s["id"], {"running"})
    time.sleep(0.5)
    r.pause_and_wait(20)
    assert r.get(s["id"])["status"] == "paused"
    assert r.get(v["id"])["status"] == "waiting"  # the chain is kept
    # SOLO opens again
    r2 = JobRunner(tmp_path / "home", lambda: tmp_path, lambda: 2, command=cmd)
    assert r2.resume_paused() == 1
    job = r2.get(s["id"])
    assert job["status"] == "queued" and job["params"]["resume"] is True
    assert "Continue search" in job["title"]
    r2.tick()
    assert "--resume" in r2.log_tail(s["id"]) or r2.get(s["id"])["status"] == "running"
    r2.stop(s["id"])
    _wait(r2, s["id"], {"stopped", "failed", "done"})


def _fake_install(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "SOLO"
    home = root / "python" / "cpython-3.12-windows-x86_64-none"
    home.mkdir(parents=True)
    for name in ("python.exe", "pythonw.exe"):
        (home / name).write_bytes(b"")
    (root / "env" / "Scripts").mkdir(parents=True)
    (root / "env" / "pyvenv.cfg").write_text(f"home = {home}\nversion_info = 3.12\n")
    return root, home


def test_windows_opens_solo_with_its_own_python_not_the_starter(
    tmp_path: Path, monkeypatch
) -> None:
    from solo.app import launcher

    root, home = _fake_install(tmp_path)
    monkeypatch.setattr(launcher, "_windows", lambda: True)
    cmd, extra = launcher.desktop_command(root, ["--demo"])
    assert cmd == [str(home / "pythonw.exe"), "-m", "solo.app.desktop", "--demo"]
    assert extra == {"__PYVENV_LAUNCHER__": str(root / "env" / "Scripts" / "pythonw.exe")}
    assert "solo-desktop.exe" not in " ".join(cmd)


def test_launcher_falls_back_to_the_starter_without_pyvenv_cfg(tmp_path: Path, monkeypatch) -> None:
    from solo.app import launcher

    monkeypatch.setattr(launcher, "_windows", lambda: True)
    cmd, extra = launcher.desktop_command(tmp_path, [])
    assert cmd == [str(tmp_path / "env" / "Scripts" / "solo-desktop.exe")]
    assert extra == {}


def test_jobs_start_the_real_python_on_windows(tmp_path: Path, monkeypatch) -> None:
    import solo.app.jobs as app_jobs
    import solo.jobs as core_jobs

    real = str(tmp_path / "python.exe")
    monkeypatch.setattr(app_jobs, "_windows", lambda: True)
    monkeypatch.setattr(core_jobs, "_real_python", lambda: real)
    monkeypatch.setattr(app_jobs, "_console_python", lambda: r"C:\SOLO\env\Scripts\python.exe")
    cmd, extra = app_jobs._job_command()
    assert cmd == [real, "-m", "solo.app.child"]
    assert extra == {"__PYVENV_LAUNCHER__": r"C:\SOLO\env\Scripts\python.exe"}


def test_update_helper_reopens_through_the_new_launcher(tmp_path: Path, monkeypatch) -> None:
    import shutil

    from solo.app import update_helper

    root, _ = _fake_install(tmp_path)
    app_dir = root / "app" / "solo" / "app"
    app_dir.mkdir(parents=True)
    shutil.copyfile(Path(update_helper.__file__).with_name("launcher.py"), app_dir / "launcher.py")
    mod = update_helper._load_launcher(root)
    opened: list[Path] = []
    monkeypatch.setattr(mod, "open_solo", lambda r, args=None: opened.append(r))
    monkeypatch.setattr(update_helper, "_load_launcher", lambda r: mod)
    update_helper._reopen(root, tmp_path)
    assert opened == [root]


def test_a_second_search_waits_for_memory(tmp_path: Path, monkeypatch) -> None:
    import solo.app.jobs as app_jobs

    runner = app_jobs.JobRunner(tmp_path, lambda: tmp_path, lambda: 2, command=["x"])
    running = [{"pid": 1}]
    monkeypatch.setattr(app_jobs, "_tree_bytes", lambda pid: 10_000_000_000)
    monkeypatch.setattr(app_jobs, "_available_bytes", lambda: (12_000_000_000, 32_000_000_000))
    assert runner._room_for_search(running) is False  # 12 - 10 GB leaves less than 6 GB
    monkeypatch.setattr(app_jobs, "_available_bytes", lambda: (17_000_000_000, 32_000_000_000))
    assert runner._room_for_search(running) is True
    runner._last_search_start = app_jobs.time.monotonic()
    assert runner._room_for_search(running) is False  # the first one is still growing


def test_the_download_size_check_uses_the_same_limit_as_the_download() -> None:
    from solo.app.jobs import build_args

    cmd = build_args("plan", {"sector": 37}, Path("/data"))
    assert "--dry-run" in cmd and "--yes" in cmd


def _plan_launches(
    tmp_path: Path, monkeypatch, jobs: list[dict], spinning: bool
) -> tuple[list[int], set[int]]:
    import solo.app.jobs as app_jobs

    runner = app_jobs.JobRunner(tmp_path, lambda: tmp_path, lambda: 4, command=["x"])
    runner.spinning_disk = spinning
    started: list[int] = []
    monkeypatch.setattr(app_jobs, "_alive", lambda pid: True)
    monkeypatch.setattr(runner, "list", lambda limit=200: [dict(j) for j in jobs])
    monkeypatch.setattr(runner, "_set", lambda *a, **k: None)
    monkeypatch.setattr(runner, "_launch", lambda j: started.append(j["id"]))
    runner.tick()
    return started, runner.drive_waiting


def _job(i: int, kind: str, status: str = "queued") -> dict:
    return {
        "id": i,
        "kind": kind,
        "status": status,
        "pid": 1 if status == "running" else None,
        "after": None,
    }


def test_on_a_spinning_drive_a_search_waits_for_downloads(tmp_path: Path, monkeypatch) -> None:
    jobs = [_job(1, "fetch", "running"), _job(2, "fetch"), _job(3, "search"), _job(4, "vet")]
    started, waiting = _plan_launches(tmp_path, monkeypatch, jobs, spinning=True)
    assert started == [2]  # another download is fine; reading the drive must wait
    assert waiting == {3, 4}


def test_on_a_spinning_drive_downloads_wait_for_a_search(tmp_path: Path, monkeypatch) -> None:
    jobs = [_job(1, "search", "running"), _job(2, "fetch"), _job(3, "report")]
    started, waiting = _plan_launches(tmp_path, monkeypatch, jobs, spinning=True)
    assert started == [3] and waiting == {2}


def test_on_an_ssd_downloads_and_a_search_run_together(tmp_path: Path, monkeypatch) -> None:
    jobs = [_job(1, "fetch", "running"), _job(2, "search")]
    started, waiting = _plan_launches(tmp_path, monkeypatch, jobs, spinning=False)
    assert started == [2] and waiting == set()


def test_only_one_set_of_checks_runs_at_a_time(tmp_path: Path, monkeypatch) -> None:
    jobs = [_job(1, "vet", "running"), _job(2, "vet"), _job(3, "report")]
    started, _ = _plan_launches(tmp_path, monkeypatch, jobs, spinning=False)
    assert started == [3]


def test_drive_kinds_are_read_from_windows_answers() -> None:
    from solo.app.drive import classify

    assert classify("HDD|USB") is True
    assert classify("SSD|USB") is False
    assert classify("Unspecified|NVMe") is False
    assert classify("Unspecified|USB") is True
    assert classify("Unspecified|SATA") is None
    assert classify("") is None
