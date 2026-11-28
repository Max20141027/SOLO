from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from solo.app import askmodel
from solo.app.askmodel import AskManager, build_prompt
from solo.app.assistant import dip_brief, job_status
from solo.app.demo import make_demo_run
from solo.app.server import create_app


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    make_demo_run(tmp_path)
    return TestClient(create_app(tmp_path, web_dir=tmp_path / "no_web", home=tmp_path / "home"))


def _cand(verdict: str, tests: list[tuple[str, str]], snr: float = 15.0) -> dict:
    return {
        "event": {"tic_id": 1, "sector": 9, "depth_ppm": 3000, "duration_h": 6, "snr_emp": snr},
        "star": {"tmag": 10.1, "teff_k": 5600, "radius_rsun": 1.0},
        "verdict": {"verdict": verdict},
        "tests": [{"test": t, "status": s} for t, s in tests],
    }


def test_review_rules_never_go_above_three() -> None:
    good = dip_brief(_cand("survivor", [("shape", "pass")]), {"m1_score": 0.99, "m2_score": 0.95})
    assert good["review"]["rating"] == 3 and any(
        "Earth" in line or "Jupiter" in line for line in good["brief"]
    )
    mixed = dip_brief(_cand("survivor", [("shape", "pass")]), {"m1_score": 0.7, "m2_score": 0.2})
    assert mixed["review"]["rating"] == 2
    faint = dip_brief(
        _cand("survivor", []),
        {"m1_score": 0.99, "m2_score": 0.99},
    )
    assert faint["review"]["rating"] == 3
    weak = dip_brief(_cand("survivor", [], snr=7.5), {"m1_score": 0.99, "m2_score": 0.99})
    assert weak["review"]["rating"] == 2
    bad = dip_brief(_cand("rejected", [("codip", "fail")]), None)
    assert (
        bad["review"]["rating"] == 1
        and "same dip in neighbouring stars" in bad["review"]["reasons"][0]
    )
    known = dip_brief(_cand("known", []), None)
    assert known["review"]["rating"] is None


def test_job_status_finds_the_plain_progress_line() -> None:
    log = (
        "Starting the vetting.\n"
        "2026-11-01T01:14:10Z [warning  ] clients.retry ...\n"
        "[18:14] Vetting stage 2 of 4: 0 of 14 stars done (0%). No problems so far.\n"
        "2026-11-01T01:14:27Z [warning  ] clients.retry ...\n"
    )
    assert job_status(log) == "Vetting stage 2 of 4: 0 of 14 stars done (0%). No problems so far."
    assert job_status("nothing useful\n") is None


def test_brief_endpoints(client: TestClient) -> None:
    run = client.get("/api/runs/demo_example/brief").json()
    assert run["brief"] and "searched" in run["brief"][0]
    eid = client.get("/api/runs/demo_example/candidates").json()[0]["event_id"]
    d = client.get(f"/api/runs/demo_example/candidates/{eid}/brief").json()
    assert d["brief"] and d["review"]["label"]
    assert client.get("/api/runs/demo_example/candidates/nope/brief").status_code == 404
    st = client.get("/api/ai").json()
    assert st["installed"] is False and "Phi-3.5" in st["model"]


class _Resp:
    def __init__(self, js=None, chunks=(), status=200):
        self._js, self._chunks, self.status_code = js, chunks, status

    def json(self):
        return self._js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def iter_content(self, chunk_size=0):
        yield from self._chunks

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Http:
    def __init__(self, files: dict[str, bytes], bad: str | None = None):
        self.files, self.bad = files, bad

    def get(self, url, **kw):
        if "/api/models/" in url:
            return _Resp(
                js=[
                    {
                        "type": "file",
                        "path": f"folder/{n}",
                        "size": len(b),
                        "lfs": {"oid": hashlib.sha256(b).hexdigest(), "size": len(b)}
                        if n.endswith(".data")
                        else None,
                    }
                    for n, b in self.files.items()
                ]
            )
        name = url.rsplit("/", 1)[-1]
        body = b"weights-XYZ" if name == self.bad else self.files[name]
        return _Resp(chunks=[body[:3], body[3:]])


def _wait(m: AskManager) -> None:
    for _ in range(200):
        if not m.status()["downloading"]:
            return
        time.sleep(0.02)


def test_download_checks_every_file(tmp_path: Path, monkeypatch) -> None:
    files = {"genai_config.json": b"{}", "model.onnx.data": b"weights-123"}
    m = AskManager(tmp_path, http=_Http(files))
    m.start_download()
    _wait(m)
    assert m.installed() and (m.root / "model.onnx.data").read_bytes() == b"weights-123"
    bad = AskManager(tmp_path / "b", http=_Http(files, bad="model.onnx.data"))
    bad.start_download()
    _wait(bad)
    assert not bad.installed() and "checksum" in bad.status()["error"]


def test_ask_streams_an_answer(tmp_path: Path, monkeypatch) -> None:
    m = AskManager(tmp_path)
    m.root.mkdir(parents=True)
    (m.root / ".complete").write_text("x")
    monkeypatch.setattr(askmodel, "supported", lambda: (True, ""))
    monkeypatch.setattr(m, "_load", lambda: None)
    seen = {}

    def fake(prompt, emit):
        seen["prompt"] = prompt
        for piece in ("It was ", "rejected."):
            emit(piece)

    monkeypatch.setattr(m, "_generate", fake)
    qid = m.ask("Why?", "SOLO verdict: rejected")
    for _ in range(100):
        if m.answer(qid)["done"]:
            break
        time.sleep(0.02)
    assert m.answer(qid)["text"] == "It was rejected."
    assert "SOLO verdict: rejected" in seen["prompt"] and seen["prompt"].endswith("<|assistant|>\n")
    assert "<|system|>" in build_prompt("q", "")


def test_progress_clock_reads_solo_estimate() -> None:
    from solo.app.assistant import ProgressClock

    clock = ProgressClock(clock=lambda: 0.0)
    log = "[10:02] Searching Sector 81: 500 of 9,000 stars done (5%). About 1 h 12 min left.\n"
    assert clock.minutes_left(1, log) == {"minutes_left": 72.0, "scope": None}
    vet = "Vetting stage 2 of 4: x.\n[10:05] Vetting stage 2 of 4: 9 of 90 stars done (10%). About 7 min left. No problems so far.\n"
    assert clock.minutes_left(2, vet) == {"minutes_left": 7.0, "scope": "stage 2 of 4"}
    soon = (
        "[10:05] Searching Sector 81: 8,999 of 9,000 stars done (99%). Less than a minute left.\n"
    )
    assert clock.minutes_left(3, soon)["minutes_left"] == 0.5
    unsure = "[10:05] Searching Sector 81: 3 of 9,000 stars done (0%). Still working out how long it will take.\n"
    assert clock.minutes_left(4, unsure)["working_out"] is True


def test_progress_clock_times_plain_counts() -> None:
    from solo.app.assistant import ProgressClock

    now = [0.0]
    clock = ProgressClock(clock=lambda: now[0])
    assert clock.minutes_left(5, "shape model: 10 of 110 stars done\n")["working_out"] is True
    now[0] = 60.0
    out = clock.minutes_left(5, "shape model: 20 of 110 stars done\n")
    assert out == {"minutes_left": 9.0, "scope": None}
    assert clock.minutes_left(6, "nothing useful here\n") is None
    clock.forget(set())
    assert clock.minutes_left(5, "shape model: 30 of 110 stars done\n")["working_out"] is True


def test_time_left_moves_steadily_instead_of_jumping() -> None:
    from solo.app.assistant import ProgressClock

    now = [0.0]
    clock = ProgressClock(clock=lambda: now[0])
    line = "Vetting stage 2 of 5: 10 of 100 stars done. About {} min left.\n"
    assert clock.minutes_left(9, line.format(60))["minutes_left"] == 60.0
    now[0] = 60.0  # one minute later SOLO suddenly says 3 hours
    jumped = clock.minutes_left(9, line.format(180))["minutes_left"]
    assert 59.0 < jumped < 90.0
    now[0] = 1200.0  # if it keeps saying so, the shown time follows
    for _ in range(20):
        now[0] += 60.0
        steady = clock.minutes_left(9, line.format(180))["minutes_left"]
    assert steady > 150.0
    other = "Vetting stage 3 of 5: 1 of 100 stars done. About 30 min left.\n"
    assert clock.minutes_left(9, other)["minutes_left"] == 30.0  # a new stage starts fresh
