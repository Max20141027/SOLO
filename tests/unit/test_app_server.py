from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from solo.app.demo import DEMO_RUN_ID, make_demo_run
from solo.app.server import create_app
from solo.app.store import downsample


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    make_demo_run(tmp_path)
    return TestClient(create_app(tmp_path, web_dir=tmp_path / "no_web", home=tmp_path / "home"))


def test_health_and_runs(client: TestClient) -> None:
    assert client.get("/api/health").json()["ok"] is True
    runs = client.get("/api/runs").json()
    assert [r["run_id"] for r in runs] == [DEMO_RUN_ID]
    assert runs[0]["n_survivors"] == 3
    assert client.get(f"/api/runs/{DEMO_RUN_ID}").json()["summary"]["demo"] is True


def test_candidates_sorted_and_detail(client: TestClient) -> None:
    rows = client.get(f"/api/runs/{DEMO_RUN_ID}/candidates").json()
    assert len(rows) == 6
    snr = [r["snr_emp"] for r in rows]
    assert snr == sorted(snr, reverse=True)
    assert {r["verdict"] for r in rows} == {"survivor", "rejected"}
    detail = client.get(f"/api/runs/{DEMO_RUN_ID}/candidates/{rows[0]['event_id']}").json()
    assert detail["event"]["event_id"] == rows[0]["event_id"]
    assert len(detail["tests"]) == 9
    assert detail["star"]["tic_id"] == rows[0]["tic_id"]


def test_unknown_things_are_404(client: TestClient) -> None:
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/runs/..%2F..%2Fetc").status_code == 404
    assert client.get(f"/api/runs/{DEMO_RUN_ID}/candidates/zzz").status_code == 404
    url = f"/api/runs/{DEMO_RUN_ID}/lightcurve?tic=123&sector=1"
    assert client.get(url).status_code == 404


def test_lightcurve_is_downsampled(client: TestClient) -> None:
    rows = client.get(f"/api/runs/{DEMO_RUN_ID}/candidates").json()
    tic = rows[0]["tic_id"]
    lc = client.get(f"/api/runs/{DEMO_RUN_ID}/lightcurve?tic={tic}&sector=1&max_points=1000").json()
    assert lc["n_shown"] <= 1000 < lc["n_points"]
    assert len(lc["time"]) == len(lc["flux"]) == lc["n_shown"]
    assert abs(sorted(lc["flux"])[len(lc["flux"]) // 2] - 1.0) < 0.01


def test_research_log_is_append_only(client: TestClient, tmp_path: Path) -> None:
    assert client.get("/api/log").json() == []
    first = client.post("/api/log", json={"message": "first note", "kind": "note"})
    assert first.status_code == 201
    client.post(
        "/api/log", json={"message": "a decision", "kind": "decision", "run_id": DEMO_RUN_ID}
    )
    entries = client.get("/api/log").json()
    assert [e["message"] for e in entries] == ["first note", "a decision"]
    assert client.post("/api/log", json={"message": "x", "kind": "bogus"}).status_code == 422
    assert client.post("/api/log", json={"message": "x", "run_id": "nope"}).status_code == 404
    assert client.delete("/api/log").status_code == 405
    md = client.get("/api/log/export.md")
    assert md.status_code == 200 and "first note" in md.text and md.text.startswith("# SOLO")
    assert (tmp_path / "research_log" / "entries.jsonl").read_text().count("\n") == 2


def test_downsample() -> None:
    assert downsample(10, 100) == slice(None, None, 1)
    assert downsample(1000, 100) == slice(None, None, 10)
    assert len(range(1001)[downsample(1001, 100)]) <= 100


def test_cutout_is_levelled_and_centred(client: TestClient) -> None:
    rows = client.get(f"/api/runs/{DEMO_RUN_ID}/candidates").json()
    deep = max(rows, key=lambda r: r["depth_ppm"])
    cut = client.get(f"/api/runs/{DEMO_RUN_ID}/cutout/{deep['event_id']}").json()
    assert abs(max(cut["bin_hours"]) + min(cut["bin_hours"])) < 1.0
    inside = [f for h, f in zip(cut["bin_hours"], cut["bin_flux"], strict=True) if abs(h) < 1]
    outside = [f for h, f in zip(cut["bin_hours"], cut["bin_flux"], strict=True) if abs(h) > 6]
    assert abs(sum(outside) / len(outside) - 1.0) < 5e-4
    assert 1.0 - sum(inside) / len(inside) > 0.5 * deep["depth_ppm"] * 1e-6
    assert client.get(f"/api/runs/{DEMO_RUN_ID}/cutout/nope").status_code == 404


def test_ratings_are_logged_and_latest_wins(client: TestClient) -> None:
    ev = client.get(f"/api/runs/{DEMO_RUN_ID}/candidates").json()[0]["event_id"]
    base = {"kind": "rating", "run_id": DEMO_RUN_ID, "event_id": ev}
    assert client.post("/api/log", json={**base, "rating": 3}).status_code == 201
    assert (
        client.post("/api/log", json={**base, "rating": 4, "message": "clean"}).status_code == 201
    )
    assert client.post("/api/log", json={**base, "rating": 9}).status_code == 422
    assert client.post("/api/log", json={"kind": "rating", "rating": 2}).status_code == 422
    assert client.post("/api/log", json={"kind": "note", "message": "  "}).status_code == 422
    got = client.get(f"/api/runs/{DEMO_RUN_ID}/ratings").json()
    assert got[ev]["rating"] == 4
    log = client.get("/api/log").json()
    assert log[-1]["message"].startswith(f"Rated {ev} 4/5 (strong). clean")
    assert log[-1]["payload"] == {"event_id": ev, "rating": 4}


def test_bug_report_hides_folders_and_only_opens_solo_links(
    client: TestClient, tmp_path: Path
) -> None:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    (home / "app.log").write_text(f"boom in {home}\\x\n", encoding="utf-8")
    r = client.get("/api/bugreport").json()
    assert "boom" in r["log"] and str(home) not in r["log"] and r["version"]
    assert client.post("/api/open", json={"url": "https://evil.example/"}).status_code == 422


def test_how_to_cite_gives_one_reference_everywhere(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from solo import __version__
    from solo.citation import DOI, DOI_URL, bibtex, citation

    c = client.get("/api/cite").json()
    assert c["text"] == citation() and c["bibtex"] == bibtex()
    assert c["doi"] == DOI and c["url"] == DOI_URL == f"https://doi.org/{DOI}"
    assert f"(Version {__version__})" in c["text"] and c["text"].endswith(DOI_URL)
    assert f"doi       = {{{DOI}}}" in c["bibtex"]
    # The page's link to the DOI opens in the normal browser; look-alikes do not.
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url) or True)
    assert client.post("/api/open", json={"url": DOI_URL}).json() == {"opened": True}
    assert client.post("/api/open", json={"url": DOI_URL + "x"}).status_code == 422
    assert client.post("/api/open", json={"url": "https://doi.org/10.1/evil"}).status_code == 422
    assert opened == [DOI_URL]


def test_planet_models_and_fake_planet_pages(client: TestClient, tmp_path: Path) -> None:
    import pandas as pd
    from solo.app.jobs import build_args

    assert build_args("ml", {"run_id": "demo_example"}, tmp_path)[:3] == [
        "ml-rank",
        "--run-id",
        "demo_example",
    ]
    assert "--model" not in build_args("ml", {"run_id": "demo_example"}, tmp_path)
    for kind in ("ml", "vet"):
        args = build_args(kind, {"run_id": "demo_example", "model": "new_1.0"}, tmp_path)
        assert args[args.index("--model") + 1] == "new_1.0"
        with pytest.raises(ValueError):
            build_args(kind, {"run_id": "demo_example", "model": "--config x"}, tmp_path)
    assert "--model" not in build_args(
        "search", {"run_id": "r", "sector": 1, "model": "new_1.0"}, tmp_path
    )
    assert client.get("/api/runs/demo_example/ml").json()["scored"] is False
    run = tmp_path / "runs" / "demo_example"
    pd.DataFrame(
        {
            "event_id": ["a", "b", "c"],
            "tic_id": [1, 2, 3],
            "m1_score": [0.9, 0.5, 0.1],
            "m1_rank": [1, 2, 3],
            "ml_verdict": ["KEEP", "KEEP", "DROP"],
            "ml_veto": ["", "", "codip"],
            "known": [True, False, False],
            "p2_verdict": ["known", "survivor", "rejected"],
        }
    ).to_parquet(run / "s4_ml.parquet")
    ml = client.get("/api/runs/demo_example/ml").json()
    assert ml["scored"] and ml["n_kept"] == 2 and [r["event_id"] for r in ml["new"]] == ["b"]
    assert ml["dropped_by"] == {"codip": 1}
    # With no model files in the data folder SOLO uses the ones it comes with.
    own = ml["models"]
    assert own["installed"] is True and own["bundled"] is True
    assert [(c["id"], c["ready"]) for c in own["choices"]] == [
        ("base", True),
        ("astrascout_1.0", True),
    ]
    assert ml["scored_with"] == {"id": "base", "name": "Base"}

    folder = tmp_path / "models" / "phase4"
    folder.mkdir(parents=True)
    block = {"file": "m1.txt", "cut_drop": 0.2, "cut95": 0.5, "min_coverage": 0.8}
    (folder / "ml_meta.json").write_text(
        json.dumps({"model1": {**block, "features": ["a", "b"]}, "model2": {"file": "m2.npz"}})
    )
    (folder / "m1.txt").write_text("tree")
    (folder / "ml_model_new_1.0.json").write_text(
        json.dumps(
            {
                "id": "new_1.0",
                "name": "New 1.0",
                "about": "A newer model.",
                "facts": ["Reads three numbers."],
                "model1": {**block, "file": "m1_new.txt", "features": ["a", "b", "c"]},
            }
        )
    )
    status = client.get("/api/models").json()
    assert status["installed"] and status["bundled"] is False
    base, new = status["choices"]
    assert (base["id"], base["name"], base["n_inputs"], base["ready"]) == ("base", "Base", 2, True)
    assert base["about"] and base["facts"]
    assert (new["id"], new["name"], new["n_inputs"], new["ready"]) == (
        "new_1.0",
        "New 1.0",
        3,
        False,
    )
    assert new["about"] == "A newer model." and new["facts"] == ["Reads three numbers."]
    (run / "ml_health.json").write_text(
        json.dumps({"models": {"model1": {"id": "new_1.0", "name": "New 1.0"}}})
    )
    assert client.get("/api/runs/demo_example/ml").json()["scored_with"]["name"] == "New 1.0"

    inj = tmp_path / "injections" / "grid1"
    inj.mkdir(parents=True)
    pd.DataFrame(
        {
            "injection_id": [1, 2, 3, 4],
            "rp_rearth": [2.0, 2.0, 8.0, 8.0],
            "t14_h": [5.0, 5.0, 5.0, 5.0],
            "tmag_bin": ["8-10"] * 4,
            "coverage": [1.0] * 4,
            "error": [""] * 4,
            "recovered": [False, True, True, True],
            "survives_lc_vetting": [False, False, True, True],
            "lc_lead": [False, False, True, False],
        }
    ).to_parquet(inj / "injections.parquet")
    assert client.get("/api/injections").json()[0]["n_fakes"] == 4
    d = client.get("/api/injections/grid1").json()
    assert d["overall"][0]["k_recovered"] == 3 and len(d["by_size"]) == 2
    assert client.get("/api/injections/..%2Fx").status_code == 404


def test_store_finds_files_in_big_folders(tmp_path) -> None:
    from solo.app.store import _BULK_NAME, _DETREND_NAME, RunStore

    store = RunStore(tmp_path)
    folder = tmp_path / "cache" / "bulk" / "s0096"
    folder.mkdir(parents=True)
    (folder / "tess2025-s0096-0000000355152640-0287-s_lc.fits").write_bytes(b"")
    (folder / "tess2025-s0096-0000000000000007-0287-s_lc.fits").write_bytes(b"")
    found = store._bulk_fits(355152640, 96)
    assert found is not None and found.name.endswith("0000000355152640-0287-s_lc.fits")
    assert store._bulk_fits(1, 96) is None
    assert store._bulk_fits(355152640, 97) is None
    det = tmp_path / "det"
    det.mkdir()
    for n in ("TIC5_S096_b0_i0.npz", "TIC5_S096_b0_i1.npz", "TIC55_S096_b0_i0.npz"):
        (det / n).write_bytes(b"")
    assert store._index(det, _DETREND_NAME)[5] == ["TIC5_S096_b0_i0.npz", "TIC5_S096_b0_i1.npz"]
    assert _BULK_NAME.match("notes.txt") is None


def test_tour_example_only_for_new_users(tmp_path: Path, client: TestClient) -> None:
    # Someone with runs of their own never gets the example.
    assert client.post("/api/tour/example", json={"on": True}).json() == {"active": False}
    new = TestClient(
        create_app(tmp_path / "empty", web_dir=tmp_path / "no_web", home=tmp_path / "home2")
    )
    assert new.post("/api/tour/example", json={"on": True}).json() == {"active": True}
    assert [r["run_id"] for r in new.get("/api/runs").json()] == [DEMO_RUN_ID]
    assert new.get("/api/health").json()["data_root"] == str(tmp_path / "empty")
    assert new.post("/api/tour/example", json={"on": False}).json() == {"active": False}
    assert new.get("/api/runs").json() == []
    assert not (tmp_path / "empty").exists()  # nothing was written to the data folder
    new.post("/api/settings", json={"tutorial_done": True})
    assert new.post("/api/tour/example", json={"on": True}).json() == {"active": False}


def test_new_copies_ask_before_updating_old_ones_keep_auto(tmp_path: Path) -> None:
    from solo.app.settings import load_settings, save_settings

    assert load_settings(tmp_path / "new")["auto_update"] is False
    old = tmp_path / "old"
    old.mkdir()
    (old / "settings.json").write_text('{"auto_update": true, "data_dir": null}', encoding="utf-8")
    assert load_settings(old)["auto_update"] is True
    save_settings({"gentle": True}, old)
    assert load_settings(old)["auto_update"] is True


def test_gentle_uses_two_cores_and_one_job_at_a_time(tmp_path: Path) -> None:
    app = create_app(
        tmp_path / "data", web_dir=tmp_path / "no_web", home=tmp_path / "home", run_jobs=False
    )
    c = TestClient(app)
    (tmp_path / "data").mkdir()
    c.post("/api/settings", json={"gentle": True, "intro_seen": True})
    s = c.get("/api/settings").json()
    assert s["gentle"] is True and s["intro_seen"] is True
    jobs = c.post("/api/jobs/pipeline", json={"sector": 61, "run_id": "s61_test"}).json()
    assert all(j["params"].get("workers") == 2 for j in jobs)
    assert all(j["params"].get("model") is None for j in jobs)
    assert c.get("/api/jobs").json()["max_parallel"] == 1
    wanted = {"sector": 62, "run_id": "s62_test", "model": "new_1.0"}
    assert c.post("/api/jobs/pipeline", json=wanted).status_code == 422
    folder = tmp_path / "data" / "models" / "phase4"
    folder.mkdir(parents=True)
    block = {"file": "m1.txt", "features": ["a"]}
    (folder / "ml_meta.json").write_text(json.dumps({"model1": block, "model2": {}}))
    (folder / "ml_model_new_1.0.json").write_text(
        json.dumps({"id": "new_1.0", "name": "New 1.0", "model1": {**block, "file": "m1_new.txt"}})
    )
    assert c.post("/api/jobs/pipeline", json=wanted).status_code == 422
    (folder / "m1_new.txt").write_text("tree")
    picked = c.post("/api/jobs/pipeline", json=wanted).json()
    assert all(j["params"]["model"] == "new_1.0" for j in picked)
    assert len(c.get("/api/jobs").json()["jobs"]) == len(jobs) + len(picked)


def test_dip_list_version_changes_only_when_the_tables_change(
    client: TestClient, tmp_path: Path
) -> None:
    url = f"/api/runs/{DEMO_RUN_ID}/candidates_version"
    first = client.get(url).json()["version"]
    assert first == client.get(url).json()["version"]
    verdicts = next((tmp_path / "runs" / DEMO_RUN_ID).glob("s4_verdicts.parquet"))
    verdicts.write_bytes(verdicts.read_bytes())  # same content, new time stamp
    import os

    st = verdicts.stat()
    os.utime(verdicts, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert client.get(url).json()["version"] != first
    assert client.get("/api/runs/nope/candidates_version").status_code == 404


def test_big_answers_are_compressed(client: TestClient) -> None:
    res = client.get(f"/api/runs/{DEMO_RUN_ID}/candidates", headers={"Accept-Encoding": "gzip"})
    assert res.status_code == 200 and len(res.json()) == 6
    if len(res.content) >= 2048:
        assert res.headers.get("content-encoding") == "gzip"


def test_only_this_computers_own_page_is_answered(client: TestClient) -> None:
    ok = {"host": "127.0.0.1:8765"}
    assert client.get("/api/health", headers=ok).status_code == 200
    assert client.get("/api/health", headers={"host": "localhost:8765"}).status_code == 200
    # a web page that points its own name at 127.0.0.1
    assert client.get("/api/health", headers={"host": "evil.example:8765"}).status_code == 403
    assert client.get("/api/log", headers={"host": "evil.example"}).status_code == 403
    # another site sending an order to SOLO
    note = {"message": "x", "kind": "note"}
    far = {**ok, "origin": "https://evil.example"}
    assert client.post("/api/log", json=note, headers=far).status_code == 403
    assert client.post("/api/update/later", headers=far).status_code == 403
    assert client.post("/api/log", json=note, headers={**ok, "origin": "null"}).status_code == 403
    # SOLO's own page
    near = {**ok, "origin": "http://127.0.0.1:8765"}
    assert client.post("/api/log", json=note, headers=near).status_code == 201
    assert client.post("/api/log", json=note, headers=ok).status_code == 201


def test_problem_report_hides_folders_and_star_numbers(tmp_path: Path) -> None:
    from solo.app.server import hide_stars

    home = tmp_path / "home"
    home.mkdir()
    (home / "app.log").write_text(
        f"reading {tmp_path}\\runs\\x\n"
        "New possible lead. TIC 123456789 (3.5-hour dip)\n"
        "event_id=123456789-S012-01 tic_id=123456789\n"
        "solo search --tic 261136679 --sectors 1\n"
        "Sector 12: 300 of 4000 stars done\n",
        encoding="utf-8",
    )
    c = TestClient(create_app(tmp_path, web_dir=tmp_path / "no_web", home=home))
    log = c.get("/api/bugreport").json()["log"]
    assert "123456789" not in log and "261136679" not in log
    assert str(tmp_path) not in log
    assert "TIC <hidden>" in log and "<dip>" in log
    assert "Sector 12: 300 of 4000 stars done" in log
    assert hide_stars("vetting stage 2 of 4, 7,755 of 8,792 events") == (
        "vetting stage 2 of 4, 7,755 of 8,792 events"
    )


def test_problem_report_drops_harmless_noise_and_every_spelling_of_a_folder(
    tmp_path: Path,
) -> None:
    from solo.app.server import quiet_lines

    home = tmp_path / "home"
    home.mkdir()
    doubled = str(tmp_path).replace("\\", "\\\\")
    noise = [
        "Exception in callback _ProactorBasePipeTransport._call_connection_lost(None)",
        "handle: <Handle _ProactorBasePipeTransport._call_connection_lost(None)>",
        "Traceback (most recent call last):",
        '  File "events.py", line 88, in _run',
        "    self._context.run(self._callback, *self._args)",
        "ConnectionResetError: [WinError 10054] An existing connection was forcibly closed",
        "WARNING: UnitsWarning: 'pixels' did not parse as fits unit",
    ]
    lines = [*noise, "error: MemoryError: ", *noise, f'Continue with: --data-dir "{doubled}"']
    assert quiet_lines(lines) == ["error: MemoryError: ", f'Continue with: --data-dir "{doubled}"']
    # a trace of some other kind is kept
    other = [noise[0], noise[2], "ValueError: something real"]
    assert quiet_lines(other) == ["ValueError: something real"]
    (home / "app.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    c = TestClient(create_app(tmp_path, web_dir=tmp_path / "no_web", home=home))
    log = c.get("/api/bugreport").json()["log"]
    assert "MemoryError" in log and "ConnectionResetError" not in log
    assert doubled not in log and str(tmp_path) not in log
    assert '--data-dir "<folder>"' in log
