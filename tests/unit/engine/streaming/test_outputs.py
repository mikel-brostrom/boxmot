"""Crash replay, synchronization errors, rotation, and safe retention."""

import json
import os
import time
from pathlib import Path

import pytest
from boxmot_platform.engine.streaming.health import StreamHealth
from boxmot_platform.engine.streaming.outputs import AttributeEventWriter, RotatingJsonl, export_events, prune_outputs


class Journal:
    def __init__(self):
        self.events = [{"session_id": "session", "event_id": "session:1", "status": "completed"}]
        self.crash = False

    def read(self, limit):
        return self.events[:limit]

    def acknowledge(self, events):
        if self.crash:
            raise RuntimeError("crash before acknowledgment")
        assert events == self.events
        self.events = []


def records(directory):
    return [json.loads(line) for path in directory.rglob("*.jsonl*") for line in path.read_text().splitlines()]


def test_crash_after_sync_replays_stable_duplicate_ids(tmp_path):
    journal = Journal()
    health = StreamHealth()
    writer = AttributeEventWriter(tmp_path, max_bytes=1000, max_seconds=3600)
    journal.crash = True
    with pytest.raises(RuntimeError, match="acknowledgment"):
        export_events(journal, writer, on_export=health.observe_attribute_event)
    assert health.attribute_events["completed"] == 0
    writer.close()
    assert records(tmp_path)[0]["event_id"] == "session:1"
    journal.crash = False
    replay = AttributeEventWriter(tmp_path, max_bytes=1000, max_seconds=3600)
    assert export_events(journal, replay, on_export=health.observe_attribute_event) == 1
    assert health.attribute_events["completed"] == 1
    replay.close()
    assert [e["event_id"] for e in records(tmp_path)] == ["session:1", "session:1"]
    assert export_events(journal, replay, on_export=health.observe_attribute_event) == 0
    assert health.attribute_events["completed"] == 1
    assert all(path.parent.name == "session" for path in tmp_path.rglob("*.jsonl"))


def test_sync_failure_leaves_event_unacknowledged(tmp_path, monkeypatch):
    writer = RotatingJsonl(tmp_path, "attributes")
    journal = Journal()

    def fail():
        raise OSError("storage unavailable")

    monkeypatch.setattr(writer, "sync", fail)
    with pytest.raises(OSError, match="storage"):
        export_events(journal, writer)
    assert journal.read(100)
    monkeypatch.undo()
    writer.close()


def test_rotation_size_time_nonfinite_and_retention(tmp_path):
    directory = tmp_path / "session"
    writer = RotatingJsonl(directory, "tracks", max_bytes=16, max_seconds=1)
    writer.write({"a": 1})
    writer.write({"b": 2})
    writer.write({"c": 3})  # Size rotation.
    writer._opened -= 2
    writer.write({"d": 4})  # Time rotation.
    writer.sync()
    paths = list(directory.glob("*.jsonl*"))
    assert len(paths) == 3
    old = time.time() - 8 * 86400
    for path in paths:
        os.utime(path, (old, old))
    assert prune_outputs(tmp_path, active=(writer.path,)) == 2
    assert writer.path.exists()
    assert prune_outputs(tmp_path, live_sessions=frozenset({"session"})) == 0
    writer.close()
    os.utime(writer.path, (old, old))
    assert prune_outputs(tmp_path) == 1


def test_partial_write_is_fatal_even_if_cleanup_attempts_export_again(tmp_path):
    writer = RotatingJsonl(tmp_path, "attributes")
    writer.write({"earlier": "committed"})
    writer.sync()
    original = writer._handle

    class PartialWrite:
        def write(self, data):
            original.write(data[:10])
            original.flush()
            raise OSError("disk full after partial write")

        def __getattr__(self, name):
            return getattr(original, name)

    writer._handle = PartialWrite()
    journal = Journal()
    with pytest.raises(OSError, match="partial write"):
        export_events(journal, writer)
    with pytest.raises(OSError, match="unusable"):
        export_events(journal, writer)
    with pytest.raises(OSError, match="unusable"):
        writer.close()
    assert journal.read(100) and original.closed
    replay = RotatingJsonl(tmp_path, "attributes")
    assert export_events(journal, replay) == 1
    replay.close()
    assert not journal.read(100)


def test_nonfinite_record_fails_before_persistence(tmp_path):
    writer = RotatingJsonl(tmp_path, "tracks")
    with pytest.raises(ValueError):
        writer.write({"invalid": float("inf")})
    assert not list(tmp_path.iterdir())


def segment(directory: Path, number: int, *, size: int = 10, age_days: float = 0, opened: bool = False) -> Path:
    """Create a recognized segment with deterministic size and modification age."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"tracks-{number}-1234abcd.jsonl{'.open' if opened else ''}"
    path.write_bytes(b"x" * size)
    modified = time.time() - age_days * 86400
    os.utime(path, (modified, modified))
    return path


def test_size_retention_removes_oldest_segments_across_sessions(tmp_path):
    oldest = segment(tmp_path / "session-b", 1, age_days=3)
    middle = segment(tmp_path / "session-a", 2, age_days=2)
    newest = segment(tmp_path / "session-b", 3, age_days=1)

    assert prune_outputs(tmp_path, max_bytes=20) == 1
    assert not oldest.exists()
    assert middle.exists() and newest.exists()


def test_age_and_size_retention_both_apply(tmp_path):
    expired = segment(tmp_path / "session", 1, age_days=8)
    excess = segment(tmp_path / "session", 2, age_days=3)
    retained = segment(tmp_path / "session", 3, age_days=1)

    assert prune_outputs(tmp_path, max_bytes=10) == 2
    assert not expired.exists() and not excess.exists()
    assert retained.exists()
    os.utime(retained, (time.time() - 8 * 86400,) * 2)
    assert prune_outputs(tmp_path, max_bytes=100) == 1


def test_size_budget_counts_protected_segments_without_deleting_them(tmp_path):
    active = segment(tmp_path / "live", 1, age_days=9)
    # A live worker can replay events into an older session, so every open
    # segment remains protected while any camera session is alive.
    opened = segment(tmp_path / "older", 2, age_days=10, opened=True)
    eligible = segment(tmp_path / "live", 3, age_days=1)

    assert prune_outputs(tmp_path, max_bytes=15, active=(active,), live_sessions=frozenset({"live"})) == 1
    assert active.exists() and opened.exists()
    assert not eligible.exists()
    assert prune_outputs(tmp_path, max_bytes=15, active=(active,)) == 1
    assert active.exists() and not opened.exists()


def test_retention_ignores_unrelated_files_and_symlinks(tmp_path):
    session = tmp_path / "session"
    eligible = segment(session, 1, age_days=1)
    unrelated = [session / "notes.jsonl", session / "tracks-2-1234abcd.jsonl.backup", session / "notes.txt"]
    for path in unrelated:
        path.write_bytes(b"x" * 100)
        os.utime(path, (time.time() - 8 * 86400,) * 2)
    target = tmp_path / "original.txt"
    target.write_bytes(b"x" * 100)
    linked_file = session / "attributes-3-1234abcd.jsonl"
    linked_file.symlink_to(target)
    linked_directory = tmp_path / "linked-session"
    linked_directory.symlink_to(session, target_is_directory=True)

    assert prune_outputs(tmp_path, max_bytes=10) == 0
    assert prune_outputs(linked_directory, max_bytes=0) == 0
    assert eligible.exists() and target.exists()
    assert linked_file.is_symlink() and linked_directory.is_symlink()
    assert all(path.exists() for path in unrelated)
    assert prune_outputs(tmp_path, max_bytes=0) == 1
    assert linked_file.is_symlink() and target.exists()


def test_concurrent_cleanup_does_not_remove_extra_segments(tmp_path, monkeypatch):
    raced = segment(tmp_path / "session", 1, age_days=2)
    retained = segment(tmp_path / "session", 2, age_days=1)
    original_unlink = Path.unlink

    def concurrent_unlink(path: Path, *args, **kwargs) -> None:
        """Simulate another cleaner removing the oldest segment first."""
        original_unlink(path, *args, **kwargs)
        if path == raced:
            raise FileNotFoundError(path)

    monkeypatch.setattr(Path, "unlink", concurrent_unlink)
    assert prune_outputs(tmp_path, max_bytes=10) == 0
    assert not raced.exists() and retained.exists()
