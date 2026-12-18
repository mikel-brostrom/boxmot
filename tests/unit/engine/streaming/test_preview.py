"""PostgreSQL evidence stays scoped, bounded, and available without workers."""

import base64
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
import pytest
from boxmot_platform.engine.config.monitor import PreviewConfig
from boxmot_platform.engine.monitoring.archive import EvidenceReader
from boxmot_platform.engine.streaming.preview import PreviewArchive, configure_archive

from boxmot.utils.config import ConfigurationError


@pytest.fixture
def archive(attribute_database):
    """Own distinct camera/run identities, safe alongside unrelated DB tests."""
    camera = "pv-" + uuid4().hex[:10]
    config = PreviewConfig(enabled=True)
    writer = PreviewArchive("BOXMOT_ATTRIBUTES_DATABASE_URL", config, camera)
    reader = EvidenceReader()
    state = SimpleNamespace(writer=writer, reader=reader, camera=camera, db=attribute_database, config=config)
    yield state
    writer.close()
    reader.close()
    for table in ("frames", "retained_crops", "archive_policies", "runs"):
        attribute_database.execute(f"DELETE FROM boxmot_attributes.{table} WHERE camera_id=%s", (camera,))


def frame(archive, *, source=10, session=None, generation=1, seen=None, track=42):
    """Keep source clocks and wall clocks explicitly separate."""
    return {
        "camera_id": archive.camera,
        "session_id": session or archive.camera + "-run",
        "generation": generation,
        "frame_index": source,
        "sample_id": f"sample/{source}",
        "timestamp_s": float(source),
        "captured_at_unix_s": time.time() if seen is None else seen,
        "timestamp_source": "capture",
        "width": 100,
        "height": 60,
        "tracks": [
            {
                "track_id": track,
                "class_id": 0,
                "class_name": "person",
                "geometry_mode": "aabb",
                "geometry": [1, 2, 30, 40],
                "score": 0.9,
            }
        ],
    }


def event(archive, *, source=10, session=None, generation=1, track=42, value="blue", samples=None):
    """Insert the real canonical result; no parallel preview event index exists."""
    from psycopg.types.json import Jsonb

    session = session or archive.camera + "-run"
    archive.db.execute(
        """INSERT INTO boxmot_attributes.runs(run_id,camera_id,model,backend) VALUES(%s,%s,'fixture','fixture')
        ON CONFLICT DO NOTHING""",
        (session, archive.camera),
    )
    payload = {
        "run_id": session,
        "generation": generation,
        "track_id": track,
        "samples": samples
        if samples is not None
        else [{"sample_id": f"sample/{source}", "timestamp_s": float(source), "frame_index": source}],
        "values": {"color": value, "helmet": False, "bag": None},
        "status": "completed",
        "error": "private",
    }
    archive.db.execute("INSERT INTO boxmot_attributes.events(run_id,payload) VALUES(%s,%s)", (session, Jsonb(payload)))


def read(archive, path):
    return archive.reader.read(archive.camera, path)


def test_attributes_come_from_canonical_events_and_never_from_future(archive):
    early = archive.writer.add_frame(frame(archive, source=5), b"early")
    later = archive.writer.add_frame(frame(archive, source=15), b"later")
    event(archive, source=10)
    assert read(archive, f"/viewer/frame?id={early}")["frame"]["tracks"][0]["attributes"] is None
    attributes = read(archive, f"/viewer/frame?id={later}")["frame"]["tracks"][0]["attributes"]
    assert attributes["values"]["color"] == "blue" and "error" not in attributes
    assert attributes["event_id"].startswith(archive.camera + "-run:")
    event(archive, source=12, value="red")
    assert read(archive, f"/viewer/frame?id={later}")["frame"]["tracks"][0]["attributes"]["values"]["color"] == "red"
    event(archive, source=8, value="late older result")
    assert read(archive, f"/viewer/frame?id={later}")["frame"]["tracks"][0]["attributes"]["values"]["color"] == "red"
    event(archive, samples=[{"timestamp_s": 11}, {"timestamp_s": 16}], value="batch contains future")
    assert read(archive, f"/viewer/frame?id={later}")["frame"]["tracks"][0]["attributes"]["values"]["color"] == "red"
    after_batch = archive.writer.add_frame(frame(archive, source=17), b"after batch")
    assert (
        read(archive, f"/viewer/frame?id={after_batch}")["frame"]["tracks"][0]["attributes"]["values"]["color"]
        == "batch contains future"
    )


def test_identity_never_crosses_session_generation_or_camera(archive):
    event(archive)
    for values in ({"session": "different"}, {"generation": 2}, {"track": 7}):
        identity = archive.writer.add_frame(frame(archive, source=15, **values), b"image")
        assert read(archive, f"/viewer/frame?id={identity}")["frame"]["tracks"][0]["attributes"] is None
        assert archive.reader.read("another-camera", f"/viewer/frame?id={identity}") == {"frame": None}


def test_search_filters_and_history_preserve_values_and_source_identity(archive):
    event(archive)
    for index in (12, 15):
        archive.writer.add_frame(frame(archive, source=index), b"image")
    rows = read(archive, "/viewer/search?attribute=color&value=blue")["observations"]
    assert len(rows) == 1
    assert rows[0]["sample_id"] == "sample/15"
    assert rows[0]["attributes"]["values"] == {"color": "blue", "helmet": False, "bag": None}
    assert read(archive, "/viewer/search?q=person")["observations"]
    assert not read(archive, "/viewer/search?class=2")["observations"]
    query = f"/viewer/search?session={archive.camera}-run&generation=1&track=42"
    assert len(read(archive, query)["observations"]) == 2


def test_frame_retention_deletes_expired_then_oldest_to_both_caps(archive):
    archive.writer.close()
    config = replace(archive.config, max_frames=2, max_bytes=1700)
    archive.writer = PreviewArchive("BOXMOT_ATTRIBUTES_DATABASE_URL", config, archive.camera)
    ids = [archive.writer.add_frame(frame(archive, seen=time.time() - age), b"x" * 500) for age in (4000, 3, 2, 1)]
    assert read(archive, f"/viewer/frame?id={ids[0]}")["frame"] is None
    assert read(archive, f"/viewer/frame?id={ids[1]}")["frame"] is None
    status = read(archive, "/viewer/status")
    assert status["frames"] <= 2 and status["bytes"] <= 1700


def test_history_is_available_after_writer_shutdown_and_reader_restart(archive):
    identity = archive.writer.add_frame(frame(archive), b"retained")
    archive.writer.close()
    archive.reader.close()
    archive.reader = EvidenceReader()
    assert read(archive, f"/viewer/frame?id={identity}")["frame"]["sample_id"] == "sample/10"


def test_cleanup_between_image_and_overlay_reads_preserves_exact_frame(archive, monkeypatch):
    identity = archive.writer.add_frame(frame(archive), b"image")
    original = archive.reader.connection

    class ConcurrentCleanup:
        def __init__(self, db):
            self.db = db

        def execute(self, sql, params=None):
            cursor = self.db.execute(sql, params)
            if "SELECT id,metadata,image" in sql:
                archive.db.execute("DELETE FROM boxmot_attributes.frames WHERE id=%s", (identity,))
            return cursor

    @contextmanager
    def connection():
        with original() as db:
            yield ConcurrentCleanup(db)

    monkeypatch.setattr(archive.reader, "connection", connection)
    saved = read(archive, f"/viewer/frame?id={identity}")["frame"]
    assert saved["tracks"][0]["geometry"] == [1, 2, 30, 40]
    assert read(archive, f"/viewer/frame?id={identity}")["frame"] is None


def test_expired_frames_hidden_without_worker_or_maintenance(archive):
    identity = archive.writer.add_frame(frame(archive), b"image")
    archive.writer.close()
    archive.db.execute("UPDATE boxmot_attributes.frames SET seen=0 WHERE id=%s", (identity,))
    assert read(archive, f"/viewer/frame?id={identity}") == {"frame": None}
    assert read(archive, "/viewer/status")["frames"] == 0
    assert read(archive, "/viewer/search")["observations"] == []


def test_background_copy_survives_tracker_mutation(archive, monkeypatch):
    archive.writer.close()
    ready = threading.Event()
    original = PreviewArchive._run

    def delayed(self):
        ready.wait(3)
        original(self)

    monkeypatch.setattr(PreviewArchive, "_run", delayed)
    archive.writer = PreviewArchive("BOXMOT_ATTRIBUTES_DATABASE_URL", archive.config, archive.camera)
    metadata = frame(archive)
    pixels = np.zeros((60, 100, 3), dtype=np.uint8)
    archive.writer.submit(pixels, metadata)
    metadata["tracks"][0]["geometry"][0] = 99
    pixels[:] = 255
    ready.set()
    assert archive.writer.flush()
    saved = read(archive, "/viewer/frame")["frame"]
    assert saved["tracks"][0]["geometry"][0] == 1
    encoded = base64.b64decode(saved["image"].split(",")[1])
    assert cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR).max() == 0
    assert archive.writer.committed == 1


def test_failed_background_write_does_not_block_submission(archive, monkeypatch):
    def fail(*_args):
        raise OSError("injected storage outage")

    monkeypatch.setattr(archive.writer, "add_frame", fail)
    started = time.monotonic()
    archive.writer.submit(np.zeros((60, 100, 3), np.uint8), frame(archive))
    assert time.monotonic() - started < 0.1
    assert archive.writer.flush() and archive.writer.failures == 1
    assert read(archive, "/viewer/status")["frames"] == 0


def test_policy_disable_is_persisted_for_atomic_completion(archive):
    configure_archive("BOXMOT_ATTRIBUTES_DATABASE_URL", replace(archive.config, enabled=False), archive.camera)
    row = archive.db.execute(
        "SELECT config FROM boxmot_attributes.archive_policies WHERE camera_id=%s", (archive.camera,)
    ).fetchone()
    assert row["config"]["enabled"] is False


@pytest.mark.parametrize(
    "path",
    [
        "/viewer/frame?at=nan",
        "/viewer/search?q=" + "x" * 129,
        "/viewer/crops",
        "/viewer/status?at=1&at=2",
        "/viewer/frame?unknown=x",
    ],
)
def test_invalid_reads_are_rejected(archive, path):
    with pytest.raises(ValueError):
        read(archive, path)


def test_reader_connections_are_read_only_and_recover_after_error(archive):
    import psycopg

    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        with archive.reader.connection() as db:
            db.execute("DELETE FROM boxmot_attributes.frames WHERE camera_id=%s", (archive.camera,))
    assert read(archive, "/viewer/status")["frames"] == 0


@pytest.mark.parametrize("kwargs", [{"crop_max_bytes": 0}, {"crop_retention_seconds": True}, {"fps": float("nan")}])
def test_invalid_archive_policies(kwargs):
    with pytest.raises(ConfigurationError):
        PreviewConfig(**kwargs)
