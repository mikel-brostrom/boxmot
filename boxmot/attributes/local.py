"""Temporary disk-backed attribute storage requiring only the standard library."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from boxmot.attributes.config import AttributeConfig
from boxmot.attributes.models import AttributeResult, AttributeSample
from boxmot.attributes.storage import AttributeJob

_SCHEMA = """
CREATE TABLE tracks (
    generation INTEGER NOT NULL, track_id INTEGER NOT NULL, sequence_id TEXT,
    class_id INTEGER NOT NULL, last_seen INTEGER NOT NULL, observation TEXT NOT NULL,
    last_sample INTEGER, ever_sampled INTEGER NOT NULL DEFAULT 0,
    unavailable_reported INTEGER NOT NULL DEFAULT 0, latest TEXT,
    PRIMARY KEY (generation, track_id)
);
CREATE INDEX track_departure ON tracks (generation, last_seen);
CREATE TABLE jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ticket INTEGER NOT NULL,
    generation INTEGER NOT NULL, track_id INTEGER NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending', ready INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0, available REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX job_identity ON jobs (generation, track_id, state);
CREATE INDEX job_order ON jobs (ticket);
CREATE TABLE crops (
    id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    sample TEXT NOT NULL, image BLOB NOT NULL
);
CREATE INDEX crop_job ON crops (job_id, id);
CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL);
CREATE TABLE counters (status TEXT PRIMARY KEY, count INTEGER NOT NULL);
"""


class LocalAttributeStorage:
    """Keep queued JPEGs and result pages on temporary disk instead of in RAM.

    A batch contains at most ``batch_size`` crops. One in-flight batch and one
    coalesced pending batch can exist per track. The database is private to one
    session and is removed at close; callers retain outcomes through ``poll``
    or ``finish``. PostgreSQL and camera ownership belong to platform adapters.
    """

    def __init__(self, config: AttributeConfig, run_id: str) -> None:
        """Create a private database and serialize access by caller and worker."""
        self.config = config
        self.run_id = run_id
        self._lock = threading.RLock()
        self._transaction_depth = 0
        self._ticket_number = 0
        self._closed = False
        self._directory = TemporaryDirectory(prefix="boxmot-attributes-")
        self.path = Path(self._directory.name) / "attributes.sqlite3"
        self._db: sqlite3.Connection | None = None
        try:
            self._db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.execute("PRAGMA cache_size=-2048")
            self._db.executescript(_SCHEMA)
        except BaseException:
            if self._db is not None:
                self._db.close()
            self._directory.cleanup()
            raise

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Commit each frame atomically and surface disk failures to the caller."""
        with self._lock:
            outermost = self._transaction_depth == 0
            self._transaction_depth += 1
            try:
                if outermost:
                    self._db.execute("BEGIN")
                yield
                if outermost:
                    self._db.execute("COMMIT")
            except BaseException as exc:
                if outermost and self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                if isinstance(exc, sqlite3.Error):
                    raise RuntimeError(f"Attribute local storage operation failed ({type(exc).__name__}).") from exc
                raise
            finally:
                self._transaction_depth -= 1

    def _ticket(self) -> int:
        """Allocate monotonically increasing request order under the lock."""
        self._ticket_number += 1
        return self._ticket_number

    def observe(
        self, generation: int, sequence_id: str | None, track_id: int,
        class_id: int, step: int, sample: AttributeSample,
    ) -> int | None:
        """Record an identity and retrieve its last successfully sampled step."""
        with self.transaction():
            self._db.execute(
                """INSERT INTO tracks(generation,track_id,sequence_id,class_id,last_seen,observation)
                VALUES (?,?,?,?,?,?) ON CONFLICT(generation,track_id) DO UPDATE SET
                class_id=excluded.class_id,last_seen=excluded.last_seen,observation=excluded.observation""",
                (generation, track_id, sequence_id, class_id, step, json.dumps(sample.to_dict())),
            )
            return self._db.execute(
                "SELECT last_sample FROM tracks WHERE generation=? AND track_id=?", (generation, track_id),
            ).fetchone()["last_sample"]

    def append(self, generation: int, track_id: int, step: int, sample: AttributeSample, image: bytes) -> None:
        """Coalesce pending samples while retaining that track's original rank."""
        with self.transaction():
            row = self._db.execute(
                "SELECT id FROM jobs WHERE generation=? AND track_id=? AND state='pending'",
                (generation, track_id),
            ).fetchone()
            job_id = row["id"] if row is not None else self._db.execute(
                "INSERT INTO jobs(ticket,generation,track_id,created_at) VALUES (?,?,?,?)",
                (self._ticket(), generation, track_id, time.monotonic()),
            ).lastrowid
            self._db.execute(
                "INSERT INTO crops(job_id,sample,image) VALUES (?,?,?)",
                (job_id, json.dumps(sample.to_dict()), image),
            )
            self._db.execute(
                """DELETE FROM crops WHERE job_id=? AND id NOT IN
                (SELECT id FROM crops WHERE job_id=? ORDER BY id DESC LIMIT ?)""",
                (job_id, job_id, self.config.batch_size),
            )
            self._db.execute(
                """UPDATE jobs SET ready=1 WHERE id=? AND
                (SELECT count(*) FROM crops WHERE job_id=?) >= ?""",
                (job_id, job_id, self.config.batch_size),
            )
            self._db.execute(
                "UPDATE tracks SET last_sample=?,ever_sampled=1 WHERE generation=? AND track_id=?",
                (step, generation, track_id),
            )

    def _publish(self, result: AttributeResult) -> None:
        """Retain an event and only replace the latest value on success."""
        payload = json.dumps(result.to_dict(), allow_nan=False)
        self._db.execute("INSERT INTO events(payload) VALUES (?)", (payload,))
        self._db.execute(
            """INSERT INTO counters(status,count) VALUES (?,1)
            ON CONFLICT(status) DO UPDATE SET count=count+1""", (result.status,),
        )
        if result.status == "completed":
            self._db.execute(
                "UPDATE tracks SET latest=? WHERE generation=? AND track_id=?",
                (payload, result.generation, result.track_id),
            )

    def flush(self, generation: int | None = None, *, departed_at: int | None = None) -> None:
        """Make partial batches ready and report tracks with no usable crop."""
        predicates, params = ["1=1"], []
        if generation is not None:
            predicates.append("generation=?")
            params.append(generation)
        if departed_at is not None:
            predicates.append("last_seen=?")
            params.append(departed_at)
        where = " AND ".join(predicates)
        with self.transaction():
            self._db.execute(
                f"""UPDATE jobs SET ready=1 WHERE state='pending' AND ready=0 AND
                (generation,track_id) IN (SELECT generation,track_id FROM tracks WHERE {where})""", params,
            )
            while True:
                rows = self._db.execute(
                    f"SELECT * FROM tracks WHERE {where} AND ever_sampled=0 AND unavailable_reported=0 LIMIT 100",
                    params,
                ).fetchall()
                if not rows:
                    break
                for row in rows:
                    self._publish(AttributeResult(
                        self.run_id, row["sequence_id"], row["generation"], row["track_id"], row["class_id"],
                        self.config.model, (AttributeSample.from_dict(json.loads(row["observation"])),),
                        "ineligible", error="No nonempty crop with a current detection or mask was available.",
                        display_fields=self.config.display_fields,
                    ))
                    self._db.execute(
                        "UPDATE tracks SET unavailable_reported=1 WHERE generation=? AND track_id=?",
                        (row["generation"], row["track_id"]),
                    )

    def _read_job(self, row: sqlite3.Row, *, attempts: int | None = None) -> AttributeJob:
        """Detach one immutable batch while its transaction holds the lock."""
        crops = self._db.execute("SELECT sample,image FROM crops WHERE job_id=? ORDER BY id", (row["id"],))
        samples, images = [], []
        for crop in crops:
            samples.append(AttributeSample.from_dict(json.loads(crop["sample"])))
            images.append(bytes(crop["image"]))
        return AttributeJob(
            row["id"], row["generation"], row["track_id"], row["sequence_id"], row["class_id"],
            row["attempts"] if attempts is None else attempts, tuple(samples), tuple(images),
        )

    def claim(self) -> AttributeJob | None:
        """Freeze the oldest eligible batch, respecting per-track retry ordering."""
        with self.transaction():
            row = self._db.execute(
                """SELECT j.*,t.sequence_id,t.class_id FROM jobs j JOIN tracks t USING (generation,track_id)
                WHERE j.available<=? AND (j.state='retry' OR (j.state='pending' AND j.ready=1 AND NOT EXISTS
                (SELECT 1 FROM jobs frozen WHERE frozen.generation=j.generation AND frozen.track_id=j.track_id
                AND frozen.state IN ('running','retry')))) ORDER BY j.ticket LIMIT 1""", (time.monotonic(),),
            ).fetchone()
            if row is None:
                return None
            self._db.execute("UPDATE jobs SET state='running',attempts=attempts+1 WHERE id=?", (row["id"],))
            return self._read_job(row, attempts=row["attempts"] + 1)

    def retry(self, job: AttributeJob, delay: float) -> None:
        """Release the worker for other tracks while retaining this batch's crops."""
        with self.transaction():
            self._db.execute(
                "UPDATE jobs SET state='retry',available=?,ticket=? WHERE id=?",
                (time.monotonic() + delay, self._ticket(), job.id),
            )

    def _result(
        self, job: AttributeJob, status: str, *, values: dict[str, Any] | None = None, error: str | None = None,
    ) -> AttributeResult:
        """Build an outcome using storage-owned identity and provenance."""
        return AttributeResult(
            self.run_id, job.sequence_id, job.generation, job.track_id, job.class_id, self.config.model,
            job.samples, status, values=values, error=error, display_fields=self.config.display_fields,
        )

    def complete(
        self, job: AttributeJob, *, values: dict[str, Any] | None = None, error: str | None = None,
    ) -> AttributeResult | None:
        """Publish exactly one outcome, then free the batch's crop storage."""
        with self.transaction():
            if self._db.execute("SELECT id FROM jobs WHERE id=? AND state='running'", (job.id,)).fetchone() is None:
                return None
            result = self._result(job, "completed" if error is None else "failed", values=values, error=error)
            self._publish(result)
            self._db.execute("DELETE FROM jobs WHERE id=?", (job.id,))
            return result

    def cancel(self) -> None:
        """Emit explicit cancellation outcomes for pending and running batches."""
        with self.transaction():
            while True:
                row = self._db.execute(
                    """SELECT j.*,t.sequence_id,t.class_id FROM jobs j JOIN tracks t USING (generation,track_id)
                    ORDER BY j.ticket LIMIT 1""",
                ).fetchone()
                if row is None:
                    break
                self._publish(self._result(
                    self._read_job(row), "cancelled", error="Attribute analysis was interrupted.",
                ))
                self._db.execute("DELETE FROM jobs WHERE id=?", (row["id"],))

    def poll(self, limit: int) -> list[AttributeResult]:
        """Consume a bounded page of outcomes, releasing delivered event storage."""
        with self.transaction():
            rows = self._db.execute("SELECT id,payload FROM events ORDER BY id LIMIT ?", (limit,)).fetchall()
            results = [AttributeResult.from_dict(json.loads(row["payload"])) for row in rows]
            if rows:
                self._db.execute("DELETE FROM events WHERE id<=?", (rows[-1]["id"],))
            return results

    def latest(self, generation: int, track_ids: list[int]) -> dict[int, AttributeResult]:
        """Return detached values for only the requested generation and tracks."""
        result = {}
        with self.transaction():
            for offset in range(0, len(track_ids), 500):
                ids = track_ids[offset:offset + 500]
                placeholders = ",".join("?" for _ in ids)
                rows = self._db.execute(
                    f"SELECT track_id,latest FROM tracks WHERE generation=? AND track_id IN ({placeholders}) "
                    "AND latest IS NOT NULL", [generation, *ids],
                )
                for row in rows:
                    result[row["track_id"]] = AttributeResult.from_dict(json.loads(row["latest"]))
        return result

    @property
    def pending_count(self) -> int:
        """Count all queued, running, and retrying batches."""
        with self.transaction():
            return self._db.execute("SELECT count(*) FROM jobs").fetchone()[0]

    @property
    def queue_metrics(self) -> dict[str, int | float]:
        """Inspect queue size and age without loading JPEGs into memory."""
        with self.transaction():
            row = self._db.execute(
                """SELECT count(*) AS pending_batches,min(created_at) AS oldest,
                (SELECT COALESCE(sum(length(image)),0) FROM crops) AS queued_crop_bytes FROM jobs""",
            ).fetchone()
            return {
                "pending_batches": row["pending_batches"], "queued_crop_bytes": row["queued_crop_bytes"],
                "oldest_batch_age_s": 0.0 if row["oldest"] is None else max(0.0, time.monotonic() - row["oldest"]),
            }

    @property
    def stats(self) -> dict[str, int]:
        """Return outcome totals and counts of observed and analyzed identities."""
        with self.transaction():
            result = {row["status"]: row["count"] for row in self._db.execute("SELECT status,count FROM counters")}
            row = self._db.execute(
                "SELECT count(*) AS tracks,COALESCE(sum(latest IS NOT NULL),0) AS analyzed_tracks FROM tracks",
            ).fetchone()
            result.update(tracks=row["tracks"], analyzed_tracks=row["analyzed_tracks"])
            return result

    def close(self) -> None:
        """Close and remove the private database after the worker has stopped."""
        with self._lock:
            if not self._closed:
                self._db.close()
                self._directory.cleanup()
                self._closed = True
