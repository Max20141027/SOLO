from __future__ import annotations

import os
import pickle
import threading
from dataclasses import dataclass
from pathlib import Path

import pytest
from solo.config import SoloConfig
from solo.data import guard
from solo.data.cache import DataRootUnavailable
from solo.data.guard import (
    DownloadBlocked,
    DownloadSession,
    DriveNotConnected,
    announce_job_paused,
    as_drive_error,
    drive_status,
    ensure_dir,
    finish_implicit_sessions,
    implicit_session,
    require_drive,
    reset_implicit_sessions,
    resolve_guard,
)
from solo.notify import Notification, notifications_path, read_notifications

HINT = "uv run solo sector --sector 2 --resume"
GB = 1.0e9
MB = 1.0e6


@dataclass
class FakeDrive:
    mounted: bool = True
    label: str | None = "Elements"
    free: float | None = 500.0 * GB


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SOLO_NOTIFY_PATH", raising=False)
    monkeypatch.delenv("SOLO_NOTIFY_DESKTOP", raising=False)
    reset_implicit_sessions()
    yield
    reset_implicit_sessions()


@pytest.fixture
def drive(monkeypatch: pytest.MonkeyPatch) -> FakeDrive:
    state = FakeDrive()
    monkeypatch.setattr(guard, "_is_mounted", lambda anchor: state.mounted)
    monkeypatch.setattr(
        guard, "_volume_label", lambda anchor: state.label if state.mounted else None
    )
    monkeypatch.setattr(guard, "_supports_labels", lambda: True)
    monkeypatch.setattr(
        guard, "_free_bytes", lambda path: None if state.free is None else int(state.free)
    )
    return state


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(guard, "_clock", fake)
    return fake


@pytest.fixture
def gcfg(cfg: SoloConfig, tmp_path: Path, drive: FakeDrive, clock: Clock) -> SoloConfig:
    cfg.data.drive_label = "Elements"
    cfg.data.disk_floor_gb = 50.0
    cfg.data.max_auto_download_gb = 2.0
    cfg.notify.path = tmp_path / "state" / "notifications.jsonl"
    cfg.notify.desktop = False
    cfg.notify.progress_gb = 2.0
    return cfg


def kinds(cfg: SoloConfig) -> list[str]:
    return [n.kind for n in read_notifications(cfg)]


def notes(cfg: SoloConfig, kind: str) -> list[Notification]:
    return [n for n in read_notifications(cfg) if n.kind == kind]


def test_status_is_connected_when_the_label_matches(gcfg: SoloConfig) -> None:
    status = drive_status(gcfg)
    assert status.connected and status.reason == ""
    assert status.expected_label == "Elements" and status.found_label == "Elements"
    assert status.free_gb == pytest.approx(500.0)
    assert status.root == Path(gcfg.data.root).absolute()


def test_label_comparison_ignores_case_and_padding(gcfg: SoloConfig, drive: FakeDrive) -> None:
    gcfg.data.drive_label = "  elements "
    drive.label = "ELEMENTS"
    assert drive_status(gcfg).connected


def test_status_reports_an_unmounted_drive(gcfg: SoloConfig, drive: FakeDrive) -> None:
    drive.mounted = False
    status = drive_status(gcfg)
    assert not status.connected
    assert status.found_label is None and status.free_gb is None
    assert "not connected" in status.reason


def test_status_reports_a_data_root_on_the_wrong_drive(gcfg: SoloConfig, drive: FakeDrive) -> None:
    drive.label = "Local Disk"
    status = drive_status(gcfg)
    assert not status.connected
    assert status.found_label == "Local Disk"
    assert "not on the expected drive 'Elements'" in status.reason
    assert str(status.root) in status.reason


def test_status_reports_an_unreadable_label(
    gcfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guard, "_volume_label", lambda anchor: None)
    status = drive_status(gcfg)
    assert not status.connected and "cannot be read" in status.reason


def test_without_an_expected_label_only_the_mount_is_checked(
    gcfg: SoloConfig, drive: FakeDrive
) -> None:
    gcfg.data.drive_label = None
    drive.label = "Anything"
    assert drive_status(gcfg).connected
    drive.mounted = False
    assert not drive_status(gcfg).connected


def test_blank_expected_label_counts_as_not_set(gcfg: SoloConfig, drive: FakeDrive) -> None:
    gcfg.data.drive_label = "   "
    drive.label = "Other"
    status = drive_status(gcfg)
    assert status.connected and status.expected_label is None


def test_label_check_is_skipped_where_labels_are_unsupported(
    gcfg: SoloConfig, drive: FakeDrive, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guard, "_supports_labels", lambda: False)
    drive.label = "Local Disk"
    assert drive_status(gcfg).connected


def test_free_space_unknown_is_reported_as_none(gcfg: SoloConfig, drive: FakeDrive) -> None:
    drive.free = None
    status = drive_status(gcfg)
    assert status.connected and status.free_gb is None


def test_real_free_space_is_measured_for_a_missing_root(cfg: SoloConfig) -> None:
    cfg.data.drive_label = None
    status = drive_status(cfg)
    assert status.connected and status.free_gb is not None and status.free_gb > 0.0


def test_require_drive_returns_the_status_when_connected(gcfg: SoloConfig) -> None:
    status = require_drive(gcfg, action="download", resume_hint=HINT)
    assert status.connected
    assert read_notifications(gcfg) == []


def test_require_drive_refuses_with_plain_instructions(gcfg: SoloConfig, drive: FakeDrive) -> None:
    drive.mounted = False
    with pytest.raises(DriveNotConnected) as caught:
        require_drive(gcfg, action="download Sector 2 light curves", resume_hint=HINT)
    error = caught.value
    text = str(error)
    assert "Connect the drive 'Elements'" in text and f"run: {HINT}" in text
    assert "Cannot download Sector 2 light curves" in text
    assert error.label == "Elements" and error.resume_hint == HINT
    assert error.root == Path(gcfg.data.root).absolute()
    assert isinstance(error, DataRootUnavailable)


def test_require_drive_message_names_the_drive_letter(gcfg: SoloConfig, drive: FakeDrive) -> None:
    drive.mounted = False
    with pytest.raises(DriveNotConnected) as caught:
        require_drive(gcfg, action="x", resume_hint=HINT)
    root = Path(gcfg.data.root).absolute()
    letter = root.drive or root.anchor  # "D:" on Windows, "/" elsewhere
    assert f"({letter})" in str(caught.value)


def test_wrong_drive_message_says_to_point_the_data_directory_at_it(
    gcfg: SoloConfig, drive: FakeDrive
) -> None:
    drive.label = "Local Disk"
    with pytest.raises(DriveNotConnected) as caught:
        require_drive(gcfg, action="download", resume_hint=HINT)
    text = str(caught.value)
    assert "Local Disk" in text and "data_dir or --data-dir" in text and HINT in text


def test_require_drive_without_a_hint_says_to_try_again(gcfg: SoloConfig, drive: FakeDrive) -> None:
    drive.mounted = False
    with pytest.raises(DriveNotConnected, match="try again"):
        require_drive(gcfg, action="download")


def test_require_drive_without_a_label_names_the_data_drive(
    gcfg: SoloConfig, drive: FakeDrive
) -> None:
    gcfg.data.drive_label = None
    drive.mounted = False
    with pytest.raises(DriveNotConnected, match="Connect the data drive"):
        require_drive(gcfg, action="download", resume_hint=HINT)


def test_refusal_emits_one_action_needed_notification_per_minute(
    gcfg: SoloConfig, drive: FakeDrive, clock: Clock
) -> None:
    drive.mounted = False
    for _ in range(5):
        with pytest.raises(DriveNotConnected):
            require_drive(gcfg, action="download", resume_hint=HINT)
    (note,) = notes(gcfg, "drive_required")
    assert note.level == "action_needed"
    assert "Elements" in note.title and HINT in note.message
    assert note.payload["resume_hint"] == HINT and note.payload["expected_label"] == "Elements"
    clock.now += 59.0
    with pytest.raises(DriveNotConnected):
        require_drive(gcfg, action="download", resume_hint=HINT)
    assert len(notes(gcfg, "drive_required")) == 1
    clock.now += 2.0
    with pytest.raises(DriveNotConnected):
        require_drive(gcfg, action="download", resume_hint=HINT)
    assert len(notes(gcfg, "drive_required")) == 2


def test_quiet_refusal_writes_no_notification(gcfg: SoloConfig, drive: FakeDrive) -> None:
    drive.mounted = False
    with pytest.raises(DriveNotConnected):
        require_drive(gcfg, action="query", quiet=True)
    assert not notifications_path(gcfg).exists()


def test_errors_survive_pickling(gcfg: SoloConfig, drive: FakeDrive) -> None:
    drive.mounted = False
    with pytest.raises(DriveNotConnected) as caught:
        require_drive(gcfg, action="download", resume_hint=HINT)
    clone = pickle.loads(pickle.dumps(caught.value))
    assert isinstance(clone, DriveNotConnected)
    assert str(clone) == str(caught.value) and clone.label == "Elements"
    assert clone.resume_hint == HINT and clone.root == caught.value.root
    blocked = pickle.loads(pickle.dumps(DownloadBlocked("ceiling", "limit reached")))
    assert isinstance(blocked, DownloadBlocked)
    assert blocked.reason == "ceiling" and str(blocked) == "limit reached"


def test_as_drive_error_only_converts_when_the_drive_is_gone(
    gcfg: SoloConfig, drive: FakeDrive
) -> None:
    original = DataRootUnavailable("manifest is gone")
    assert as_drive_error(gcfg, original) is None
    drive.mounted = False
    converted = as_drive_error(gcfg, original, action="download", resume_hint=HINT)
    assert isinstance(converted, DriveNotConnected) and HINT in str(converted)
    already = DriveNotConnected("x", label="Elements")
    assert as_drive_error(gcfg, already) is already


def test_ensure_dir_creates_directories(gcfg: SoloConfig, tmp_path: Path) -> None:
    target = tmp_path / "a" / "b"
    assert ensure_dir(gcfg, target) == target and target.is_dir()
    assert ensure_dir(gcfg, target) == target


def test_ensure_dir_reports_a_missing_drive(
    gcfg: SoloConfig, drive: FakeDrive, tmp_path: Path
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    drive.mounted = False
    with pytest.raises(DriveNotConnected):
        ensure_dir(gcfg, blocker / "child")
    drive.mounted = True
    with pytest.raises(OSError, match=r"."):
        ensure_dir(gcfg, blocker / "child")


def test_session_allows_and_announces_the_start_once(gcfg: SoloConfig) -> None:
    session = DownloadSession(
        gcfg,
        "Sector 2 light curves",
        explicit=True,
        expected_bytes=32_000_000_000,
        resume_hint=HINT,
    )
    session.expect(32_000_000_000, 15994)
    for _ in range(4):
        session.allow(2_000_000)
    (start,) = notes(gcfg, "download_started")
    assert start.title == "Downloading Sector 2 light curves"
    assert start.message.startswith("15,994 files, about 32.0 GB, to ")
    assert "(drive Elements)" in start.message
    assert start.level == "info"


def test_start_message_without_an_estimate(gcfg: SoloConfig) -> None:
    session = DownloadSession(gcfg, "tables", explicit=False)
    session.allow(1000, what="toi.csv")
    (start,) = notes(gcfg, "download_started")
    assert start.message.startswith("toi.csv: Saving to ")


def test_expect_after_the_start_is_ignored(gcfg: SoloConfig) -> None:
    session = DownloadSession(gcfg, "x", explicit=True)
    session.allow(10)
    session.expect(10**12, 99)
    assert session.expected_bytes is None


def test_progress_is_announced_every_configured_step(gcfg: SoloConfig) -> None:
    gcfg.notify.progress_gb = 0.01
    session = DownloadSession(gcfg, "Sector 2 light curves", explicit=True)
    for _ in range(25):
        session.allow(2_000_000)
        session.record(2_000_000)
    progress = notes(gcfg, "download_progress")
    assert [n.payload["files"] for n in progress] == [5, 10, 15, 20, 25]
    assert session.bytes_recorded == 50_000_000 and session.files_recorded == 25


def test_a_large_record_announces_progress_once(gcfg: SoloConfig) -> None:
    gcfg.notify.progress_gb = 0.01
    session = DownloadSession(gcfg, "x", explicit=True)
    session.allow(1)
    session.record(95_000_000)
    assert len(notes(gcfg, "download_progress")) == 1
    session.record(1_000_000)
    assert len(notes(gcfg, "download_progress")) == 1
    session.record(5_000_000)
    assert len(notes(gcfg, "download_progress")) == 2


def test_finish_reports_files_size_duration_and_destination(gcfg: SoloConfig, clock: Clock) -> None:
    with DownloadSession(gcfg, "Sector 2 light curves", explicit=True) as session:
        session.allow(2_000_000)
        clock.now += 125.0
        session.record(2_000_000)
        session.record(3_000_000)
    (done,) = notes(gcfg, "download_finished")
    assert done.title == "Finished downloading Sector 2 light curves"
    assert "2 files, 5 MB, in 2 min 5 s, to " in done.message
    assert done.payload["files"] == 2 and done.payload["bytes"] == 5_000_000
    assert done.payload["stopped"] is False


def test_sessions_that_never_download_stay_silent(gcfg: SoloConfig) -> None:
    with DownloadSession(gcfg, "x", explicit=True):
        pass
    assert not notifications_path(gcfg).exists()


def test_leaving_through_another_exception_reports_an_early_end(gcfg: SoloConfig) -> None:
    with pytest.raises(KeyError), DownloadSession(gcfg, "x", explicit=True) as session:
        session.allow(10)
        session.record(10)
        raise KeyError("boom")
    (done,) = notes(gcfg, "download_finished")
    assert done.title.startswith("Stopped downloading") and "KeyError" in done.message


def test_close_is_idempotent(gcfg: SoloConfig) -> None:
    session = DownloadSession(gcfg, "x", explicit=True)
    session.allow(10)
    session.record(10)
    session.close()
    session.close()
    assert len(notes(gcfg, "download_finished")) == 1


def test_every_allow_requires_the_drive(gcfg: SoloConfig, drive: FakeDrive) -> None:
    session = DownloadSession(gcfg, "Sector 2 light curves", explicit=True, resume_hint=HINT)
    session.allow(10)
    drive.mounted = False
    with pytest.raises(DriveNotConnected) as caught:
        session.allow(10)
    assert HINT in str(caught.value)
    assert len(notes(gcfg, "drive_required")) == 1


def test_leaving_through_a_missing_drive_reports_stopped_with_the_text(
    gcfg: SoloConfig, drive: FakeDrive
) -> None:
    with (
        pytest.raises(DriveNotConnected),
        DownloadSession(gcfg, "Sector 2 light curves", explicit=True, resume_hint=HINT) as session,
    ):
        session.allow(10)
        session.record(10)
        drive.mounted = False
        session.allow(10)
    (done,) = notes(gcfg, "download_finished")
    assert done.title.startswith("Stopped downloading")
    assert "Stopped early" in done.message and "Connect the drive 'Elements'" in done.message
    assert done.payload["stopped"] is True
    assert len(notes(gcfg, "drive_required")) == 1


def test_a_drive_error_raised_elsewhere_is_announced_on_exit(
    gcfg: SoloConfig, drive: FakeDrive
) -> None:
    error = DriveNotConnected("Connect it", label="Elements", root=Path("D:/x"), resume_hint=HINT)
    with pytest.raises(DriveNotConnected), DownloadSession(gcfg, "x", explicit=True):
        raise error
    assert len(notes(gcfg, "drive_required")) == 1


def test_disk_floor_blocks_and_notifies(gcfg: SoloConfig, drive: FakeDrive) -> None:
    drive.free = 51.0 * GB
    session = DownloadSession(gcfg, "Sector 2 light curves", explicit=True, resume_hint=HINT)
    session.allow(500_000_000)
    with pytest.raises(DownloadBlocked) as caught:
        session.allow(2_000_000_000)
    assert caught.value.reason == "disk_floor"
    assert "50 GB" in str(caught.value) and HINT in str(caught.value)
    (note,) = notes(gcfg, "disk_low")
    assert note.level == "action_needed" and note.payload["reason"] == "disk_floor"


def test_disk_floor_applies_to_implicit_sessions_and_notifies_once(
    gcfg: SoloConfig, drive: FakeDrive
) -> None:
    drive.free = 40.0 * GB
    session = DownloadSession(gcfg, "x", explicit=False)
    for _ in range(5):
        with pytest.raises(DownloadBlocked) as caught:
            session.allow(1)
        assert caught.value.reason == "disk_floor"
    assert len(notes(gcfg, "disk_low")) == 1
    assert notes(gcfg, "download_started") == []


def test_disk_floor_notification_returns_after_recovery(gcfg: SoloConfig, drive: FakeDrive) -> None:
    session = DownloadSession(gcfg, "x", explicit=True)
    drive.free = 10.0 * GB
    with pytest.raises(DownloadBlocked):
        session.allow(1)
    drive.free = 500.0 * GB
    session.allow(1)
    drive.free = 10.0 * GB
    with pytest.raises(DownloadBlocked):
        session.allow(1)
    assert len(notes(gcfg, "disk_low")) == 2


def test_unknown_free_space_blocks_conservatively(gcfg: SoloConfig, drive: FakeDrive) -> None:
    drive.free = None
    session = DownloadSession(gcfg, "x", explicit=True)
    with pytest.raises(DownloadBlocked, match="cannot be determined") as caught:
        session.allow(1)
    assert caught.value.reason == "disk_floor"


def test_zero_floor_disables_the_free_space_check(gcfg: SoloConfig, drive: FakeDrive) -> None:
    gcfg.data.disk_floor_gb = 0.0
    drive.free = None
    DownloadSession(gcfg, "x", explicit=True).allow(10**12)


def test_floor_counts_the_size_about_to_be_written(gcfg: SoloConfig, drive: FakeDrive) -> None:
    drive.free = 60.0 * GB
    session = DownloadSession(gcfg, "x", explicit=True)
    session.allow(9_000_000_000)
    with pytest.raises(DownloadBlocked):
        session.allow(11_000_000_000)


def test_implicit_ceiling_is_cumulative(gcfg: SoloConfig) -> None:
    gcfg.data.max_auto_download_gb = 0.01
    session = DownloadSession(gcfg, "Sector 2 light curves", explicit=False, resume_hint=HINT)
    for _ in range(5):
        session.allow(2_000_000)
        session.record(2_000_000)
    with pytest.raises(DownloadBlocked) as caught:
        session.allow(2_000_000)
    assert caught.value.reason == "ceiling"
    assert "limit of 10 MB" in str(caught.value)
    assert HINT in str(caught.value) and "data.max_auto_download_gb" in str(caught.value)
    (note,) = notes(gcfg, "download_blocked")
    assert note.level == "action_needed" and note.payload["reason"] == "ceiling"
    with pytest.raises(DownloadBlocked):
        session.allow(1)
    assert len(notes(gcfg, "download_blocked")) == 1


def test_implicit_ceiling_blocks_a_single_oversized_request(gcfg: SoloConfig) -> None:
    gcfg.data.max_auto_download_gb = 0.01
    session = DownloadSession(gcfg, "x", explicit=False)
    with pytest.raises(DownloadBlocked) as caught:
        session.allow(50_000_000)
    assert caught.value.reason == "ceiling"
    assert session.bytes_recorded == 0


def test_implicit_ceiling_blocks_an_oversized_plan_before_any_download(
    gcfg: SoloConfig,
) -> None:
    gcfg.data.max_auto_download_gb = 2.0
    session = DownloadSession(
        gcfg, "Sector 2 light curves", explicit=False, expected_bytes=32_000_000_000
    )
    with pytest.raises(DownloadBlocked) as caught:
        session.allow(2_000_000)
    assert caught.value.reason == "ceiling"
    assert notes(gcfg, "download_started") == []


def test_zero_ceiling_blocks_every_implicit_download(gcfg: SoloConfig) -> None:
    gcfg.data.max_auto_download_gb = 0.0
    with pytest.raises(DownloadBlocked):
        DownloadSession(gcfg, "x", explicit=False).allow(0)


def test_explicit_sessions_ignore_the_ceiling(gcfg: SoloConfig) -> None:
    gcfg.data.max_auto_download_gb = 0.0
    session = DownloadSession(gcfg, "x", explicit=True, expected_bytes=10**12)
    for _ in range(3):
        session.allow(5_000_000_000)
        session.record(5_000_000_000)
    assert notes(gcfg, "download_blocked") == []


def test_blocked_exit_reports_stopped_and_does_not_duplicate_the_block(
    gcfg: SoloConfig,
) -> None:
    gcfg.data.max_auto_download_gb = 0.001
    with pytest.raises(DownloadBlocked), DownloadSession(gcfg, "x", explicit=False) as session:
        session.allow(100)
        session.record(1_000_000)
        session.allow(100)
    assert len(notes(gcfg, "download_blocked")) == 1
    (done,) = notes(gcfg, "download_finished")
    assert done.title.startswith("Stopped") and "Stopped early" in done.message


def test_blocked_error_raised_outside_allow_is_announced_on_exit(gcfg: SoloConfig) -> None:
    with pytest.raises(DownloadBlocked), DownloadSession(gcfg, "x", explicit=False):
        raise DownloadBlocked("ceiling", "limit reached elsewhere")
    assert len(notes(gcfg, "download_blocked")) == 1


def test_accounting_is_exact_under_threads(gcfg: SoloConfig) -> None:
    gcfg.notify.progress_gb = 1.0
    session = DownloadSession(gcfg, "Sector 2 light curves", explicit=True)
    n_threads, per_thread, size = 8, 50, 1_000_000

    def work() -> None:
        for _ in range(per_thread):
            session.allow(size)
            session.record(size)

    threads = [threading.Thread(target=work) for _ in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert session.files_recorded == n_threads * per_thread
    assert session.bytes_recorded == n_threads * per_thread * size
    assert len(notes(gcfg, "download_started")) == 1


def test_ceiling_holds_under_threads_within_one_file_per_thread(gcfg: SoloConfig) -> None:
    gcfg.data.max_auto_download_gb = 0.02
    session = DownloadSession(gcfg, "x", explicit=False)
    n_threads, size = 8, 1_000_000
    allowed: list[int] = []
    lock = threading.Lock()

    def work() -> None:
        for _ in range(100):
            try:
                session.allow(size)
            except DownloadBlocked:
                return
            session.record(size)
            with lock:
                allowed.append(size)

    threads = [threading.Thread(target=work) for _ in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    total = sum(allowed)
    assert 20_000_000 <= total <= 20_000_000 + (n_threads - 1) * size
    assert len(notes(gcfg, "download_blocked")) == 1


def test_implicit_session_is_shared_per_data_root(gcfg: SoloConfig, tmp_path: Path) -> None:
    first = implicit_session(gcfg)
    assert implicit_session(gcfg) is first
    assert not first.explicit and first.purpose == guard.IMPLICIT_PURPOSE
    assert resolve_guard(gcfg) is first
    explicit = DownloadSession(gcfg, "x", explicit=True)
    assert resolve_guard(gcfg, explicit) is explicit
    gcfg.data.data_dir = tmp_path / "elsewhere"
    assert implicit_session(gcfg) is not first


def test_finishing_implicit_sessions_announces_each_started_one(gcfg: SoloConfig) -> None:
    session = implicit_session(gcfg)
    session.allow(1_000_000, what="toi table")
    session.record(1_000_000)
    finish_implicit_sessions()
    finish_implicit_sessions()
    (done,) = notes(gcfg, "download_finished")
    assert done.title == "Finished downloading data on demand"
    assert guard._IMPLICIT == {}


def test_reset_drops_implicit_sessions_without_announcing(gcfg: SoloConfig) -> None:
    session = implicit_session(gcfg)
    session.allow(1_000_000)
    reset_implicit_sessions()
    finish_implicit_sessions()
    assert notes(gcfg, "download_finished") == []
    assert implicit_session(gcfg) is not session


def test_job_paused_announcement_is_action_needed(gcfg: SoloConfig) -> None:
    note = announce_job_paused(
        gcfg,
        "sector",
        "Connect the drive 'Elements' (D:) and run: uv run solo sector",
        resume_hint="uv run solo sector",
    )
    assert note.kind == "job_paused" and note.level == "action_needed"
    assert note.message.count("uv run solo sector") == 1
    plain = announce_job_paused(gcfg, "vet_t2", "Gaia is down", resume_hint=HINT)
    assert plain.message == f"Gaia is down Resume with: {HINT}"
    assert [n.kind for n in read_notifications(gcfg)] == ["job_paused", "job_paused"]
    assert read_notifications(gcfg)[1].payload["job_id"] == "vet_t2"


def test_notifications_are_skipped_when_disabled_but_errors_still_raise(
    gcfg: SoloConfig, drive: FakeDrive
) -> None:
    gcfg.notify.enabled = False
    drive.mounted = False
    with pytest.raises(DriveNotConnected):
        require_drive(gcfg, action="download", resume_hint=HINT)
    assert not notifications_path(gcfg).exists()


def test_real_drive_layer_reports_this_machines_drive(cfg: SoloConfig) -> None:
    cfg.data.drive_label = None
    status = drive_status(cfg)
    assert status.connected
    assert status.root.drive.upper() == Path(cfg.data.root).absolute().drive.upper()
    cfg.data.drive_label = "A label that no drive carries"
    assert drive_status(cfg).connected is (not guard._supports_labels())


def test_refusals_the_caller_handled_do_not_make_the_session_look_stopped(
    gcfg: SoloConfig, drive: FakeDrive
) -> None:
    session = DownloadSession(gcfg, "x", explicit=True)
    session.allow(10)
    session.record(10)
    drive.free = 10.0 * GB
    with pytest.raises(DownloadBlocked):
        session.allow(10)
    drive.free = 500.0 * GB
    session.allow(10)
    session.record(10)
    session.close()
    (done,) = notes(gcfg, "download_finished")
    assert done.title == "Finished downloading x"
    assert "Stopped early" not in done.message
    assert "1 download(s) were refused" in done.message
    assert done.payload["refused"] == 1 and done.payload["stopped"] is False


def test_halting_a_session_explicitly_marks_it_stopped(gcfg: SoloConfig, drive: FakeDrive) -> None:
    session = DownloadSession(gcfg, "x", explicit=True, resume_hint=HINT)
    session.allow(10)
    session.record(10)
    drive.mounted = False
    with pytest.raises(DriveNotConnected) as caught:
        session.allow(10)
    session.stopped(caught.value)
    session.close()
    (done,) = notes(gcfg, "download_finished")
    assert done.title == "Stopped downloading x" and "Stopped early" in done.message
    assert len(notes(gcfg, "drive_required")) == 1


def test_helpers_share_one_download_limit(
    gcfg: SoloConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug #8: the 8 GB limit was split 4 + 4 between two helpers, so one helper given
    # the big files stopped the stage at 4 GB with only 6.3 GB planned in total.
    from solo.data import guard

    ledger = tmp_path / "ledger"
    monkeypatch.setenv(guard.LEDGER_ENV, str(ledger))
    ledger.mkdir()
    (ledger / "99999999.bytes").write_text(str(500_000_000), encoding="ascii")  # other helper
    session = DownloadSession(gcfg, "pixels", explicit=False)
    session.allow(1_200_000_000)  # this helper alone may take more than half of 2 GB
    session.record(1_200_000_000)
    assert (ledger / f"{os.getpid()}.bytes").read_text(encoding="ascii") == "1200000000"
    with pytest.raises(DownloadBlocked):
        session.allow(400_000_000)  # 0.5 + 1.2 + 0.4 > 2 GB in total
