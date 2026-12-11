"""Local extraction storage contracts independent of PostgreSQL and platform."""

from __future__ import annotations

import asyncio
import sqlite3
import threading

import pytest

from boxmot.attributes.config import AttributeConfig
from boxmot.attributes.local import LocalAttributeStorage
from boxmot.attributes.models import AttributeSample
from boxmot.attributes.session import AttributeEnricher


def _storage() -> LocalAttributeStorage:
    """Use small deterministic batches without model or HTTP dependencies."""
    return LocalAttributeStorage(
        AttributeConfig(model="fake", prompt="Describe clothing.", schema={"type": "object"}, batch_size=2),
        "local-run",
    )


def _append(storage: LocalAttributeStorage, track_id: int, step: int, generation: int = 0) -> None:
    """Submit one small observation under a single frame transaction."""
    sample = AttributeSample(f"{generation}/{step}", step, step / 30)
    with storage.transaction():
        storage.observe(generation, f"video-{generation}", track_id, 0, step, sample)
        storage.append(generation, track_id, step, sample, f"jpeg-{step}".encode())


def test_large_backlog_coalesces_on_disk_and_close_removes_database() -> None:
    """Queue every short-lived track without holding all JPEGs in Python memory."""
    storage = _storage()
    try:
        with storage.transaction():
            for step in range(4):
                for track_id in range(2000):
                    _append(storage, track_id, step)
        assert storage.path.is_file()
        assert storage.pending_count == 2000
        assert storage.queue_metrics["queued_crop_bytes"] == 2000 * 2 * len(b"jpeg-3")
        assert storage._db.execute("SELECT count(*) FROM crops").fetchone()[0] == 4000
        job = storage.claim()
        assert job.track_id == 0
        assert [sample.frame_index for sample in job.samples] == [2, 3]
        assert job.images == (b"jpeg-2", b"jpeg-3")
    finally:
        storage.close()
    assert storage._closed
    assert not storage.path.parent.exists()


def test_failed_frame_transaction_rolls_back_observations_and_crops() -> None:
    """A disk/write failure cannot leave a partial frame or leak the transaction."""
    storage = _storage()
    try:
        with pytest.raises(RuntimeError, match="Attribute local storage operation failed"):
            with storage.transaction():
                _append(storage, 1, 0)
                storage._db.execute("SELECT * FROM missing_table")
        assert storage.pending_count == 0
        assert storage.stats == {"tracks": 0, "analyzed_tracks": 0}
        _append(storage, 2, 1)
        storage.flush()
        assert storage.claim().track_id == 2
    finally:
        storage.close()


def test_retry_freezes_samples_and_blocks_only_the_same_track() -> None:
    """Other identities can proceed while a retry keeps its exact batch."""
    storage = _storage()
    try:
        _append(storage, 1, 0)
        storage.flush()
        first = storage.claim()
        _append(storage, 1, 1)
        _append(storage, 2, 1)
        storage.flush()
        storage.retry(first, delay=60)
        other = storage.claim()
        assert other.track_id == 2
        storage.complete(other, values={"color": "blue"})
        assert storage.claim() is None
        storage.retry(first, delay=0)
        retried = storage.claim()
        assert retried.track_id == 1 and retried.attempts == 2
        assert retried.samples == first.samples
        assert retried.images == first.images
        storage.complete(retried, values={"color": "red"})
        refresh = storage.claim()
        assert refresh.track_id == 1 and refresh.samples[0].frame_index == 1
        storage.complete(refresh, error="Invalid response")
        assert storage.latest(0, [1])[1].values == {"color": "red"}
        assert [result.status for result in storage.poll(10)] == ["completed", "completed", "failed"]
        assert storage._db.execute("SELECT count(*) FROM events").fetchone()[0] == 0
        assert storage._db.execute("SELECT count(*) FROM crops").fetchone()[0] == 0
        assert storage.stats == {"completed": 2, "failed": 1, "tracks": 2, "analyzed_tracks": 2}
    finally:
        storage.close()


def test_close_releases_sqlite_connection() -> None:
    """Cleanup is idempotent and no usable connection remains after close."""
    storage = _storage()
    storage.close()
    storage.close()
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        storage._db.execute("SELECT 1")


def test_external_storage_owns_pending_outcomes_when_session_closes() -> None:
    """Stopping an adapter must not cancel work owned by an external journal."""
    entered = threading.Event()
    backend_closed = threading.Event()
    captured = {}

    class Backend:
        async def extract(self, *_args):
            """Keep one immutable batch active until session shutdown."""
            entered.set()
            await asyncio.sleep(120)
            return {}

        async def aclose(self):
            """Record cleanup independently of terminal event publication."""
            backend_closed.set()

    class Storage(LocalAttributeStorage):
        def close(self):
            """Capture journal state at handoff before removing test resources."""
            captured.update(pending=self.pending_count, stats=self.stats)
            super().close()

    config = AttributeConfig(model="fake", prompt="Describe clothing.", schema={"type": "object"})
    session = AttributeEnricher(config, backend=Backend(), storage_factory=Storage, preserve_on_close=True)
    try:
        _append(session._spool, 1, 0)
        session._spool.flush()
        session._notify()
        assert entered.wait(2)
    finally:
        session.close()
    assert backend_closed.is_set()
    assert captured == {"pending": 1, "stats": {"tracks": 1, "analyzed_tracks": 0}}
    assert not session._thread.is_alive()
