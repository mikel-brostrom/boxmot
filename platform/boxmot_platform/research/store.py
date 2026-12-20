"""Scoped PostgreSQL research catalog and a durable, fenced single-worker queue."""

from __future__ import annotations

import re
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

from boxmot.utils.config import ConfigurationError
from boxmot_platform.attributes.database import connect
from boxmot_platform.engine.config.cameras import dns_label
from boxmot_platform.engine.config.research import ResearchConfig
from boxmot_platform.recordings.store import RecordingStore
from boxmot_platform.research.datasets import canonical_json, digest, prepare_dataset, text

_LOCK_NAMESPACE = 1380275026
_SCHEMA_VERSION = "boxmot_research:1"
_TERMINAL = frozenset({"succeeded", "failed", "cancelled", "interrupted"})
_SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS boxmot_research;
COMMENT ON SCHEMA boxmot_research IS 'boxmot_research:1';
CREATE TABLE IF NOT EXISTS boxmot_research.datasets (
    scope TEXT NOT NULL, id TEXT NOT NULL, name TEXT NOT NULL, version INTEGER NOT NULL,
    manifest JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (scope,id), UNIQUE (scope,name,version)
);
CREATE TABLE IF NOT EXISTS boxmot_research.jobs (
    scope TEXT NOT NULL, id TEXT NOT NULL, dataset_id TEXT NOT NULL, kind TEXT NOT NULL,
    settings JSONB NOT NULL, fingerprint TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'queued',
    progress JSONB NOT NULL DEFAULT '{}', result JSONB NOT NULL DEFAULT '{}', error TEXT,
    worker_id TEXT, heartbeat_at TIMESTAMPTZ, started_at TIMESTAMPTZ, finished_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    ticket BIGINT GENERATED ALWAYS AS IDENTITY,
    PRIMARY KEY (scope,id), FOREIGN KEY (scope,dataset_id) REFERENCES boxmot_research.datasets(scope,id)
);
CREATE INDEX IF NOT EXISTS research_queue ON boxmot_research.jobs(scope,state,ticket);
CREATE TABLE IF NOT EXISTS boxmot_research.profiles (
    scope TEXT NOT NULL, id TEXT NOT NULL, name TEXT NOT NULL, version INTEGER NOT NULL,
    job_id TEXT NOT NULL, settings JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (scope,id), UNIQUE (scope,name,version),
    FOREIGN KEY (scope,job_id) REFERENCES boxmot_research.jobs(scope,id)
);
CREATE TABLE IF NOT EXISTS boxmot_research.requests (
    scope TEXT NOT NULL, operation TEXT NOT NULL, request_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL, resource_id TEXT NOT NULL,
    PRIMARY KEY (scope,operation,request_id)
);
"""


class ResearchConflict(RuntimeError):
    """The request conflicts with immutable data or a configured capacity limit."""


def _json(value: Any) -> Any:
    from psycopg.types.json import Jsonb

    return Jsonb(value)


def _row(value: dict[str, Any]) -> dict[str, Any]:
    """Serialize timestamps and omit database-only scheduling details."""
    return {
        key: item.isoformat() if hasattr(item, "isoformat") else item
        for key, item in value.items() if key not in {"scope", "worker_id", "fingerprint", "ticket", "heartbeat_at"}
    }


def _identity(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{32}|[a-f0-9]{64}", value) is None:
        raise KeyError("Unknown research resource.")
    return value


def _request_id(body: dict[str, Any]) -> str | None:
    value = body.get("request_id")
    if value is not None and (
        not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value) is None
    ):
        raise ValueError("request_id must contain 1 to 128 letters, digits, underscores or hyphens.")
    return value


def _ensure_schema(db: Any) -> None:
    row = db.execute("SELECT obj_description(oid, 'pg_namespace') AS version FROM pg_namespace "
                     "WHERE nspname='boxmot_research'").fetchone()
    if row is None or row["version"] != _SCHEMA_VERSION:
        raise ConfigurationError("Research storage requires explicit initialization with research init.")


def initialize_schema(database_url_env: str) -> None:
    """Explicitly install the independent research schema without camera migrations."""
    with connect(database_url_env) as db, db.transaction():
        db.execute("SELECT pg_advisory_xact_lock(%s,0)", (_LOCK_NAMESPACE,))
        row = db.execute("SELECT obj_description(oid, 'pg_namespace') AS version FROM pg_namespace "
                         "WHERE nspname='boxmot_research'").fetchone()
        if row is not None and row["version"] != _SCHEMA_VERSION:
            raise ConfigurationError("Unsupported research database schema; refusing to overwrite it.")
        db.execute(_SCHEMA_SQL)


def supported_trackers() -> tuple[str, ...]:
    """Return reusable box trackers whose inputs this MOT17 workspace can provide."""
    from boxmot.structures import GeometryKind
    from boxmot.trackers.common.registry import TRACKER_DEFINITIONS
    from boxmot.trackers.common.specs import TrackerFamily

    return tuple(
        name for name, definition in TRACKER_DEFINITIONS.items()
        if definition.capabilities.family == TrackerFamily.BOX
        and GeometryKind.AABB in definition.capabilities.geometry_kinds
    )


class ResearchStore:
    """Keep every dataset, job and profile isolated by administrator-owned scope.

    Construction opens no database connection. A missing optional research schema
    must not interrupt monitor startup or any production camera workflow.
    """

    def __init__(
        self, config: ResearchConfig, recordings: RecordingStore, scope: str, database_url_env: str,
    ) -> None:
        if not dns_label(scope, 63):
            raise ValueError("Research scope must be a DNS label of 1 to 63 characters.")
        self.config, self.recordings, self.scope = config, recordings, scope
        self.database_url_env = database_url_env
        self.root = recordings.root / ".research" / scope
        self._slots = threading.BoundedSemaphore(4)
        self._closed = threading.Event()

    def close(self) -> None:
        """Prevent new operations during monitor shutdown."""
        self._closed.set()

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[Any]:
        if self._closed.is_set() or not self._slots.acquire(blocking=False):
            raise ResearchConflict("Research storage is busy; retry shortly.")
        try:
            with connect(self.database_url_env) as db, db.transaction():
                _ensure_schema(db)
                if write:
                    db.execute("SELECT pg_advisory_xact_lock(%s,hashtext(%s))", (_LOCK_NAMESPACE, self.scope))
                yield db
        finally:
            self._slots.release()

    def _directories(self) -> None:
        for path in (self.recordings.root / ".research", self.root, self.root / "datasets", self.root / "jobs"):
            if path.is_symlink():
                raise ValueError("Research storage cannot contain symbolic links.")
            path.mkdir(exist_ok=True)

    def status(self) -> dict[str, Any]:
        """Expose UI capabilities without server endpoints, tokens or local paths."""
        return {
            "enabled": self.config.enabled, "mlflow_ui_url": self.config.mlflow_public_url,
            "experiments": list(self.config.allowed_experiments), "trackers": list(supported_trackers()),
            "max_ground_truth_bytes": self.config.max_ground_truth_bytes,
            "max_dataset_sequences": self.config.max_sequences, "max_trials": self.config.max_trials,
        }

    def _get(self, db: Any, table: str, identity: str) -> dict[str, Any]:
        # Table names come only from the fixed internal call sites below.
        row = db.execute(f"SELECT * FROM boxmot_research.{table} WHERE scope=%s AND id=%s",
                         (self.scope, _identity(identity))).fetchone()
        if row is None:
            raise KeyError("Unknown research resource.")
        return row

    def _replay(self, db: Any, operation: str, body: dict[str, Any]) -> str | None:
        key = _request_id(body)
        if key is None:
            return None
        row = db.execute(
            "SELECT fingerprint,resource_id FROM boxmot_research.requests "
            "WHERE scope=%s AND operation=%s AND request_id=%s", (self.scope, operation, key),
        ).fetchone()
        if row is None:
            count = db.execute("SELECT count(*) AS count FROM boxmot_research.requests WHERE scope=%s",
                               (self.scope,)).fetchone()["count"]
            if count >= 4 * (self.config.max_jobs + self.config.max_datasets):
                raise ResearchConflict("Research request history capacity is full.")
            return None
        if row["fingerprint"] != digest({key: value for key, value in body.items() if key != "request_id"}):
            raise ResearchConflict("This request_id was already used with different settings.")
        return row["resource_id"]

    def _remember(self, db: Any, operation: str, body: dict[str, Any], identity: str) -> None:
        key = _request_id(body)
        if key is not None:
            count = db.execute("SELECT count(*) AS count FROM boxmot_research.requests WHERE scope=%s",
                               (self.scope,)).fetchone()["count"]
            if count >= 4 * (self.config.max_jobs + self.config.max_datasets):
                raise ResearchConflict("Research request history capacity is full.")
            db.execute(
                "INSERT INTO boxmot_research.requests(scope,operation,request_id,fingerprint,resource_id) "
                "VALUES (%s,%s,%s,%s,%s)",
                (self.scope, operation, key,
                 digest({key: value for key, value in body.items() if key != "request_id"}), identity),
            )

    @staticmethod
    def _dataset(row: dict[str, Any]) -> dict[str, Any]:
        return {**row["manifest"], "version": row["version"], "created_at": row["created_at"].isoformat()}

    def list_datasets(self) -> list[dict[str, Any]]:
        """List immutable versions without filesystem paths or annotations."""
        with self._connection() as db:
            return [self._dataset(row) for row in db.execute(
                "SELECT * FROM boxmot_research.datasets WHERE scope=%s ORDER BY created_at DESC LIMIT %s",
                (self.scope, self.config.max_datasets),
            ).fetchall()]

    def get_dataset(self, identity: str, *, internal: bool = False) -> dict[str, Any]:
        """Resolve a version, optionally including its trusted worker filesystem root."""
        with self._connection() as db:
            result = self._dataset(self._get(db, "datasets", identity))
        if internal:
            result["path"] = str(self.root / "datasets" / result["id"])
        return result

    def references_recording(self, recording_id: str) -> bool:
        """Prevent deleting a source while it is referenced by a research version."""
        with self._connection() as db:
            return db.execute(
                "SELECT 1 FROM boxmot_research.datasets WHERE scope=%s "
                "AND manifest->'sequences' @> %s LIMIT 1",
                (self.scope, _json([{"recording_id": recording_id}])),
            ).fetchone() is not None

    def create_dataset(self, body: dict[str, Any]) -> dict[str, Any]:
        """Atomically register one immutable content version and its validated files."""
        if not isinstance(body, dict):
            raise ValueError("Dataset registration requires a JSON object.")
        _request_id(body)
        with self.recordings.lock, self._connection(write=True) as db:
            previous = self._replay(db, "dataset", body)
            if previous:
                return self._dataset(self._get(db, "datasets", previous))
            self._directories()
            staging = self.root / "datasets" / (".tmp-" + uuid4().hex)
            staging.mkdir()
            try:
                manifest = prepare_dataset(body, self.config, self.recordings, staging)
                existing = db.execute("SELECT * FROM boxmot_research.datasets WHERE scope=%s AND id=%s",
                                      (self.scope, manifest["id"])).fetchone()
                if existing:
                    self._remember(db, "dataset", body, existing["id"])
                    return self._dataset(existing)
                count = db.execute("SELECT count(*) AS count FROM boxmot_research.datasets WHERE scope=%s",
                                   (self.scope,)).fetchone()["count"]
                if count >= self.config.max_datasets:
                    raise ResearchConflict("Research dataset capacity is full.")
                version = db.execute(
                    "SELECT coalesce(max(version),0)+1 AS version FROM boxmot_research.datasets "
                    "WHERE scope=%s AND name=%s", (self.scope, manifest["name"]),
                ).fetchone()["version"]
                destination = self.root / "datasets" / manifest["id"]
                if destination.exists():
                    # A process can die after atomic publication and before DB commit.
                    # Reuse only an exact manifest; never trust an unrelated orphan.
                    if (destination.is_symlink()
                        or (destination / "manifest.json").read_bytes() != canonical_json(manifest)):

                        raise ResearchConflict("An inconsistent dataset directory requires administrator inspection.")
                else:
                    staging.rename(destination)
                row = db.execute(
                    "INSERT INTO boxmot_research.datasets(scope,id,name,version,manifest) VALUES (%s,%s,%s,%s,%s) "
                    "RETURNING *", (self.scope, manifest["id"], manifest["name"], version, _json(manifest)),
                ).fetchone()
                self._remember(db, "dataset", body, manifest["id"])
                return self._dataset(row)
            finally:
                shutil.rmtree(staging, ignore_errors=True)

    def list_jobs(self) -> list[dict[str, Any]]:
        """List bounded job history, including durable progress and saved results."""
        with self._connection() as db:
            return [_row(row) for row in db.execute(
                "SELECT * FROM boxmot_research.jobs WHERE scope=%s ORDER BY ticket DESC LIMIT %s",
                (self.scope, self.config.max_jobs),
            ).fetchall()]

    def get_job(self, identity: str) -> dict[str, Any]:
        """Read a scoped job for workers, cancellation or detailed inspection."""
        with self._connection() as db:
            return _row(self._get(db, "jobs", identity))

    def create_job(self, body: dict[str, Any]) -> dict[str, Any]:
        """Queue validated work once; successful materializations are reused."""
        fields = {"request_id", "dataset_id", "kind", "experiment", "tracker", "split",
                  "materialization_job_id", "n_trials", "seed"}
        if not isinstance(body, dict) or set(body) - fields:
            raise ValueError("Research job contains unsupported settings.")
        _request_id(body)
        kind = body.get("kind")
        if not isinstance(kind, str) or kind not in {"materialize", "evaluate", "tune"}:
            raise ValueError("Choose materialize, evaluate or tune.")
        experiment = body.get("experiment", self.config.allowed_experiments[0])
        if experiment not in self.config.allowed_experiments:
            raise ValueError("Choose an administrator-enabled experiment.")
        tracker = body.get("tracker", "bytetrack")
        if tracker not in supported_trackers():
            raise ValueError("Choose a supported box tracker.")
        split = body.get("split")
        trials = body.get("n_trials", min(10, self.config.max_trials))
        seed = body.get("seed", 0)
        if not isinstance(split, str) or split not in {"train", "val", "test"}:
            raise ValueError("Choose a dataset split.")
        if kind == "tune" and split == "test":
            raise ValueError("Tuning on the test split is not allowed; use train or val.")
        if type(trials) is not int or not 1 <= trials <= self.config.max_trials:
            raise ValueError(f"n_trials must be between 1 and {self.config.max_trials}.")
        if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
            raise ValueError("seed must be an integer between 0 and 2147483647.")
        settings = {"experiment": experiment, "tracker": tracker, "split": split, "seed": seed}
        if kind == "tune":
            settings["n_trials"] = trials
        dependency = body.get("materialization_job_id")
        if kind == "materialize" and dependency is not None:
            raise ValueError("Materialization jobs cannot depend on another materialization.")
        with self._connection(write=True) as db:
            previous = self._replay(db, "job", body)
            if previous:
                return _row(self._get(db, "jobs", previous))
            dataset = self._get(db, "datasets", body.get("dataset_id"))
            sequences = [item for item in dataset["manifest"]["sequences"] if item["split"] == split]
            if not sequences:
                raise ValueError("The dataset does not contain this split.")
            if kind != "materialize":
                if not all(item["has_ground_truth"] for item in sequences):
                    raise ValueError("Evaluation and tuning require ground truth for every selected sequence.")
                if dependency is None:
                    raise ValueError("Choose a completed materialization before evaluation or tuning.")
                cached = self._get(db, "jobs", dependency)
                if (
                    cached["kind"] != "materialize" or cached["state"] != "succeeded"
                    or cached["dataset_id"] != dataset["id"] or cached["settings"]["split"] != split
                    or cached["settings"]["experiment"] != experiment
                ):
                    raise ValueError("Choose a completed materialization for this dataset, experiment and split.")
                settings["materialization_job_id"] = dependency
            identity_settings = settings
            if kind == "materialize":
                # Detection/embedding bytes do not depend on the downstream
                # tracker or tuning seed. Reuse that build across experiments.
                identity_settings = {"experiment": experiment, "split": split}
            fingerprint = digest({"dataset_id": dataset["id"], "kind": kind, "settings": identity_settings})
            existing = db.execute(
                "SELECT * FROM boxmot_research.jobs WHERE scope=%s AND fingerprint=%s "
                "AND state IN ('queued','running','cancelling','succeeded') ORDER BY ticket DESC LIMIT 1",
                (self.scope, fingerprint),
            ).fetchone()
            if existing:
                self._remember(db, "job", body, existing["id"])
                return _row(existing)
            counts = db.execute(
                "SELECT count(*) AS total,count(*) FILTER "
                "(WHERE state IN ('queued','running','cancelling')) AS pending "
                "FROM boxmot_research.jobs WHERE scope=%s", (self.scope,),
            ).fetchone()
            if counts["total"] >= self.config.max_jobs or counts["pending"] >= self.config.max_pending_jobs:
                raise ResearchConflict("Research job capacity is full.")
            identity = uuid4().hex
            row = db.execute(
                "INSERT INTO boxmot_research.jobs(scope,id,dataset_id,kind,settings,fingerprint) "
                "VALUES (%s,%s,%s,%s,%s,%s) RETURNING *",
                (self.scope, identity, dataset["id"], kind, _json(settings), fingerprint),
            ).fetchone()
            self._remember(db, "job", body, identity)
            return _row(row)

    def cancel_job(self, identity: str) -> dict[str, Any]:
        """Cancel queued work immediately or request fenced running-child termination."""
        with self._connection(write=True) as db:
            current = self._get(db, "jobs", identity)
            if current["state"] in _TERMINAL:
                return _row(current)
            row = db.execute(
                "UPDATE boxmot_research.jobs SET state=CASE WHEN state='queued' "
                "THEN 'cancelled' ELSE 'cancelling' END, "
                "finished_at=CASE WHEN state='queued' THEN CURRENT_TIMESTAMP ELSE finished_at END "
                "WHERE scope=%s AND id=%s RETURNING *", (self.scope, identity),
            ).fetchone()
            return _row(row)

    def claim(self, worker_id: str) -> dict[str, Any] | None:
        """Claim FIFO work with one active job per scope, surviving worker restarts."""
        worker_id = text(worker_id, "Worker identity", 128)
        with self._connection(write=True) as db:
            db.execute(
                "UPDATE boxmot_research.jobs SET state=CASE WHEN state='cancelling' "
                "THEN 'cancelled' ELSE 'interrupted' END, "
                "finished_at=CURRENT_TIMESTAMP,error='Worker heartbeat expired; submit an explicit retry.' "
                "WHERE scope=%s AND state IN ('running','cancelling') "
                "AND heartbeat_at < CURRENT_TIMESTAMP - make_interval(secs => %s)",
                (self.scope, self.config.heartbeat_timeout_seconds),
            )
            if db.execute("SELECT 1 FROM boxmot_research.jobs WHERE scope=%s AND state IN ('running','cancelling')",
                          (self.scope,)).fetchone():
                return None
            current = db.execute("SELECT id FROM boxmot_research.jobs WHERE scope=%s AND state='queued' "
                                 "ORDER BY ticket LIMIT 1 FOR UPDATE", (self.scope,)).fetchone()
            if current is None:
                return None
            row = db.execute(
                "UPDATE boxmot_research.jobs SET state='running',worker_id=%s,heartbeat_at=CURRENT_TIMESTAMP, "
                "started_at=CURRENT_TIMESTAMP WHERE scope=%s AND id=%s RETURNING *",
                (worker_id, self.scope, current["id"]),
            ).fetchone()
            return _row(row)

    def heartbeat(self, identity: str, worker_id: str, progress: dict[str, Any] | None = None) -> bool:
        """Renew only the current owner's lease; false asks the child to stop."""
        if progress is not None and (not isinstance(progress, dict) or len(canonical_json(progress)) > 16384):
            raise ValueError("Job progress exceeds its JSON budget.")
        with self._connection() as db:
            return db.execute(
                "UPDATE boxmot_research.jobs SET heartbeat_at=CURRENT_TIMESTAMP,progress=coalesce(%s,progress) "
                "WHERE scope=%s AND id=%s AND worker_id=%s AND state='running' RETURNING id",
                (_json(progress) if progress is not None else None, self.scope, _identity(identity), worker_id),
            ).fetchone() is not None

    def finish(
        self, identity: str, worker_id: str, *, state: str = "succeeded",
        result: dict[str, Any] | None = None, error: str | None = None,
    ) -> bool:
        """Publish bounded results only while still owning the running job."""
        if not isinstance(state, str) or state not in {"succeeded", "failed", "cancelled"}:
            raise ValueError("Invalid terminal research state.")
        result = {} if result is None else result
        if not isinstance(result, dict) or len(canonical_json(result)) > 1024 * 1024:
            raise ValueError("Research result exceeds its JSON budget.")
        if error is not None:
            if not isinstance(error, str):
                raise ValueError("Job error must be a string.")
            error = "".join(char if ord(char) >= 32 and ord(char) != 127 else " " for char in error)
            error = " ".join(error.split())[:1000] or "Research worker failed."
        with self._connection() as db:
            return db.execute(
                "UPDATE boxmot_research.jobs SET state=CASE WHEN state='cancelling' THEN 'cancelled' ELSE %s END, "
                "result=CASE WHEN state='cancelling' THEN '{}'::jsonb ELSE %s END, "
                "error=%s,finished_at=CURRENT_TIMESTAMP "
                "WHERE scope=%s AND id=%s AND worker_id=%s AND state IN ('running','cancelling') RETURNING id",
                (state, _json(result), error, self.scope, _identity(identity), worker_id),
            ).fetchone() is not None

    def list_profiles(self) -> list[dict[str, Any]]:
        """List explicit versioned processing profiles; never apply them to cameras."""
        with self._connection() as db:
            return [_row(row) for row in db.execute(
                "SELECT * FROM boxmot_research.profiles WHERE scope=%s ORDER BY created_at DESC LIMIT %s",
                (self.scope, self.config.max_jobs),
            ).fetchall()]

    def create_profile(self, body: dict[str, Any]) -> dict[str, Any]:
        """Save a successful evaluated/tuned profile once with its full provenance."""
        if not isinstance(body, dict) or set(body) - {"job_id", "name", "request_id"}:
            raise ValueError("Profile creation requires job_id and name.")
        name = text(body.get("name"), "Profile name")
        with self._connection(write=True) as db:
            previous = self._replay(db, "profile", body)
            if previous:
                return _row(self._get(db, "profiles", previous))
            job = self._get(db, "jobs", body.get("job_id"))
            profile = job["result"].get("profile")
            if job["state"] != "succeeded" or job["kind"] not in {"evaluate", "tune"} or not isinstance(profile, dict):
                raise ValueError("Choose a successful evaluation or tuning job with a saved processing profile.")
            identity = digest({"name": name, "job_id": job["id"], "settings": profile})
            existing = db.execute("SELECT * FROM boxmot_research.profiles WHERE scope=%s AND id=%s",
                                  (self.scope, identity)).fetchone()
            if existing:
                self._remember(db, "profile", body, identity)
                return _row(existing)
            count = db.execute("SELECT count(*) AS count FROM boxmot_research.profiles WHERE scope=%s",
                               (self.scope,)).fetchone()["count"]
            if count >= self.config.max_jobs:
                raise ResearchConflict("Research profile capacity is full.")
            version = db.execute(
                "SELECT coalesce(max(version),0)+1 AS version FROM boxmot_research.profiles WHERE scope=%s AND name=%s",
                (self.scope, name),
            ).fetchone()["version"]
            row = db.execute(
                "INSERT INTO boxmot_research.profiles(scope,id,name,version,job_id,settings) "
                "VALUES (%s,%s,%s,%s,%s,%s) RETURNING *",
                (self.scope, identity, name, version, job["id"], _json(profile)),
            ).fetchone()
            self._remember(db, "profile", body, identity)
            return _row(row)

    def pending_mlflow_jobs(self, limit: int = 10) -> list[dict[str, Any]]:
        """Find durable logging retries independently of completed compute."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("MLflow retry batch must contain 1 to 100 jobs.")
        with self._connection() as db:
            return [_row(row) for row in db.execute(
                "SELECT * FROM boxmot_research.jobs WHERE scope=%s AND state='succeeded' "
                "AND result->'mlflow'->>'state'='pending' "
                "ORDER BY CASE WHEN jsonb_typeof(result->'mlflow'->'last_attempt_at')='number' "
                "THEN (result->'mlflow'->>'last_attempt_at')::numeric ELSE 0 END,ticket LIMIT %s",
                (self.scope, limit),
            ).fetchall()]

    def update_mlflow(self, identity: str, payload: dict[str, Any]) -> None:
        """Persist a remote logging outcome without mutating experiment results."""
        if not isinstance(payload, dict) or len(canonical_json(payload)) > 16384:
            raise ValueError("MLflow status exceeds its JSON budget.")
        with self._connection() as db:
            db.execute("UPDATE boxmot_research.jobs SET result=jsonb_set(result,'{mlflow}',%s) "
                       "WHERE scope=%s AND id=%s AND state='succeeded'",
                       (_json(payload), self.scope, _identity(identity)))
