"""Versioned PostgreSQL storage and explicit, additive schema upgrades."""

from __future__ import annotations

import os
from typing import Any

from boxmot.utils.config import ConfigurationError

_SCHEMA_VERSION = "boxmot_attributes:1"

_SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS boxmot_attributes;
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:1';
CREATE TABLE IF NOT EXISTS boxmot_attributes.runs (
    run_id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    backend TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    ticket BIGINT NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS boxmot_attributes.tracks (
    run_id TEXT NOT NULL REFERENCES boxmot_attributes.runs(run_id) ON DELETE CASCADE,
    generation BIGINT NOT NULL,
    track_id BIGINT NOT NULL,
    sequence_id TEXT,
    class_id BIGINT NOT NULL,
    last_seen BIGINT NOT NULL,
    last_sample BIGINT,
    observation JSONB NOT NULL,
    ever_sampled BOOLEAN NOT NULL DEFAULT FALSE,
    unavailable_reported BOOLEAN NOT NULL DEFAULT FALSE,
    latest JSONB,
    last_status TEXT,
    PRIMARY KEY (run_id, generation, track_id)
);
CREATE INDEX IF NOT EXISTS tracks_seen ON boxmot_attributes.tracks(run_id, generation, last_seen);
CREATE TABLE IF NOT EXISTS boxmot_attributes.jobs (
    run_id TEXT NOT NULL,
    id BIGINT GENERATED ALWAYS AS IDENTITY,
    ticket BIGINT NOT NULL,
    generation BIGINT NOT NULL,
    track_id BIGINT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending',
    ready BOOLEAN NOT NULL DEFAULT FALSE,
    attempts INTEGER NOT NULL DEFAULT 0,
    available TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (run_id, id),
    FOREIGN KEY (run_id, generation, track_id)
        REFERENCES boxmot_attributes.tracks(run_id, generation, track_id) ON DELETE CASCADE
);
CREATE UNIQUE INDEX IF NOT EXISTS one_pending
    ON boxmot_attributes.jobs(run_id, generation, track_id) WHERE state = 'pending';
CREATE UNIQUE INDEX IF NOT EXISTS one_frozen
    ON boxmot_attributes.jobs(run_id, generation, track_id) WHERE state IN ('running', 'retry');
CREATE INDEX IF NOT EXISTS ready_jobs ON boxmot_attributes.jobs(run_id, state, ready, ticket);
CREATE TABLE IF NOT EXISTS boxmot_attributes.crops (
    run_id TEXT NOT NULL,
    id BIGINT GENERATED ALWAYS AS IDENTITY,
    job_id BIGINT NOT NULL,
    sample JSONB NOT NULL,
    image BYTEA NOT NULL,
    PRIMARY KEY (run_id, id),
    FOREIGN KEY (run_id, job_id) REFERENCES boxmot_attributes.jobs(run_id, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS job_crops ON boxmot_attributes.crops(run_id, job_id, id);
CREATE TABLE IF NOT EXISTS boxmot_attributes.events (
    run_id TEXT NOT NULL REFERENCES boxmot_attributes.runs(run_id) ON DELETE CASCADE,
    id BIGINT GENERATED ALWAYS AS IDENTITY,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    delivered_at TIMESTAMPTZ,
    PRIMARY KEY (run_id, id)
);
CREATE INDEX IF NOT EXISTS undelivered_events
    ON boxmot_attributes.events(run_id, id) WHERE delivered_at IS NULL;
CREATE TABLE IF NOT EXISTS boxmot_attributes.counters (
    run_id TEXT NOT NULL REFERENCES boxmot_attributes.runs(run_id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    count BIGINT NOT NULL,
    PRIMARY KEY (run_id, status)
);
"""


_UPGRADE_SQL = """
ALTER TABLE boxmot_attributes.runs ADD COLUMN camera_id TEXT;
ALTER TABLE boxmot_attributes.runs ADD COLUMN owner_id TEXT;
ALTER TABLE boxmot_attributes.runs ADD COLUMN epoch BIGINT;
ALTER TABLE boxmot_attributes.runs ADD COLUMN state TEXT NOT NULL DEFAULT 'active';
ALTER TABLE boxmot_attributes.runs ADD COLUMN ended_at TIMESTAMPTZ;
ALTER TABLE boxmot_attributes.runs ADD COLUMN display_fields JSONB NOT NULL DEFAULT '[]';
ALTER TABLE boxmot_attributes.tracks ADD COLUMN observed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP;
ALTER TABLE boxmot_attributes.tracks ADD COLUMN active BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE boxmot_attributes.jobs ADD COLUMN created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP;
CREATE INDEX runs_camera ON boxmot_attributes.runs(camera_id, state);
CREATE INDEX tracks_observed ON boxmot_attributes.tracks(observed_at);
CREATE INDEX events_created ON boxmot_attributes.events(created_at);
CREATE TABLE boxmot_attributes.camera_leases (
    camera_id TEXT PRIMARY KEY,
    owner_id TEXT,
    epoch BIGINT NOT NULL DEFAULT 0,
    expires_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:2';
"""
_EVIDENCE_UPGRADE_SQL = """
CREATE TABLE boxmot_attributes.archive_policies (
    camera_id TEXT PRIMARY KEY,
    config JSONB NOT NULL
);
CREATE TABLE boxmot_attributes.frames (
    id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    seen DOUBLE PRECISION NOT NULL,
    session TEXT NOT NULL,
    generation BIGINT NOT NULL,
    observed DOUBLE PRECISION NOT NULL,
    metadata JSONB NOT NULL,
    image BYTEA NOT NULL,
    size BIGINT NOT NULL CHECK (size >= 0)
);
CREATE INDEX frames_camera_seen ON boxmot_attributes.frames(camera_id,seen,id);
CREATE TABLE boxmot_attributes.retained_crops (
    camera_id TEXT NOT NULL,
    session TEXT NOT NULL,
    generation BIGINT NOT NULL,
    track BIGINT NOT NULL,
    sample TEXT NOT NULL,
    retained DOUBLE PRECISION NOT NULL,
    metadata JSONB NOT NULL,
    image BYTEA NOT NULL,
    size BIGINT NOT NULL CHECK (size >= 0),
    PRIMARY KEY (camera_id,session,generation,track,sample)
);
CREATE INDEX retained_crops_camera_time ON boxmot_attributes.retained_crops(camera_id,retained);
CREATE FUNCTION boxmot_attributes.event_observed(payload JSONB)
RETURNS DOUBLE PRECISION LANGUAGE SQL IMMUTABLE PARALLEL SAFE AS $$
    SELECT max((sample->>'timestamp_s')::double precision)
    FROM jsonb_array_elements(payload->'samples') sample
$$;
CREATE INDEX events_track_history ON boxmot_attributes.events
    (run_id,(payload->>'generation'),(payload->>'track_id'),
     boxmot_attributes.event_observed(payload) DESC,created_at DESC,id DESC);
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:3';
"""
_CALIBRATION_UPGRADE_SQL = """
CREATE TABLE boxmot_attributes.calibration_groups (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    camera_ids JSONB NOT NULL,
    active_version TEXT,
    invalidated_reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE boxmot_attributes.calibration_versions (
    id TEXT PRIMARY KEY,
    group_id TEXT NOT NULL REFERENCES boxmot_attributes.calibration_groups(id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued','validating','valid','rejected','failed')),
    document JSONB NOT NULL,
    report JSONB,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (group_id,id)
);
CREATE INDEX calibration_versions_group ON boxmot_attributes.calibration_versions(group_id,created_at DESC);
CREATE INDEX calibration_pending ON boxmot_attributes.calibration_versions(created_at)
    WHERE status IN ('queued','validating');
ALTER TABLE boxmot_attributes.calibration_groups ADD CONSTRAINT calibration_active_group
    FOREIGN KEY (id,active_version) REFERENCES boxmot_attributes.calibration_versions(group_id,id)
    DEFERRABLE INITIALLY DEFERRED;
CREATE TABLE boxmot_attributes.calibration_captures (
    id TEXT PRIMARY KEY,
    group_id TEXT NOT NULL REFERENCES boxmot_attributes.calibration_groups(id) ON DELETE CASCADE,
    camera_id TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    encoded_width INTEGER NOT NULL,
    encoded_height INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    frame_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    expires_at TIMESTAMPTZ NOT NULL,
    image BYTEA NOT NULL,
    size BIGINT NOT NULL CHECK (size >= 0)
);
CREATE INDEX calibration_capture_age ON boxmot_attributes.calibration_captures(created_at,id);
CREATE INDEX calibration_capture_group ON boxmot_attributes.calibration_captures(group_id,created_at DESC);
CREATE TABLE boxmot_attributes.calibration_history (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    group_id TEXT NOT NULL REFERENCES boxmot_attributes.calibration_groups(id) ON DELETE CASCADE,
    version_id TEXT REFERENCES boxmot_attributes.calibration_versions(id) ON DELETE CASCADE,
    previous_version TEXT,
    action TEXT NOT NULL CHECK (action IN ('activate','invalidate')),
    reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX calibration_history_group ON boxmot_attributes.calibration_history(group_id,created_at DESC);
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:4';
"""
_ASSOCIATION_UPGRADE_SQL = """
CREATE TABLE boxmot_attributes.association_publishers (
    camera_id TEXT NOT NULL,
    session_id TEXT NOT NULL REFERENCES boxmot_attributes.runs(run_id) ON DELETE CASCADE,
    generation BIGINT NOT NULL,
    sequence BIGINT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY(camera_id,session_id,generation)
);
CREATE TABLE boxmot_attributes.association_observations (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    group_id TEXT NOT NULL REFERENCES boxmot_attributes.calibration_groups(id) ON DELETE CASCADE,
    calibration_version TEXT NOT NULL,
    calibration_epoch BIGINT NOT NULL,
    camera_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    generation BIGINT NOT NULL,
    sequence BIGINT NOT NULL,
    observed_at DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    payload JSONB NOT NULL,
    size BIGINT NOT NULL CHECK(size>=0),
    UNIQUE(group_id,calibration_epoch,camera_id,session_id,generation,sequence)
);
CREATE INDEX association_queue_group_time ON boxmot_attributes.association_observations
    (group_id,calibration_epoch,observed_at,id);
CREATE INDEX association_queue_camera ON boxmot_attributes.association_observations(camera_id,id);
CREATE INDEX association_queue_age ON boxmot_attributes.association_observations(created_at,id);
CREATE TABLE boxmot_attributes.association_states (
    group_id TEXT PRIMARY KEY REFERENCES boxmot_attributes.calibration_groups(id) ON DELETE CASCADE,
    calibration_version TEXT NOT NULL,
    calibration_epoch BIGINT NOT NULL,
    state JSONB NOT NULL DEFAULT '{}',
    metrics JSONB NOT NULL DEFAULT '{}',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE boxmot_attributes.association_assignments (
    group_id TEXT NOT NULL REFERENCES boxmot_attributes.calibration_groups(id) ON DELETE CASCADE,
    calibration_version TEXT NOT NULL,
    calibration_epoch BIGINT NOT NULL,
    camera_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    generation BIGINT NOT NULL,
    track_id BIGINT NOT NULL,
    global_id TEXT NOT NULL,
    first_seen DOUBLE PRECISION NOT NULL,
    last_seen DOUBLE PRECISION NOT NULL,
    confirmed_at DOUBLE PRECISION NOT NULL,
    first_timestamp_s DOUBLE PRECISION NOT NULL,
    last_timestamp_s DOUBLE PRECISION NOT NULL,
    confirmed_timestamp_s DOUBLE PRECISION NOT NULL,
    PRIMARY KEY(group_id,calibration_epoch,camera_id,session_id,generation,track_id)
);
CREATE INDEX association_assignment_local ON boxmot_attributes.association_assignments
    (camera_id,session_id,generation,track_id,last_timestamp_s);
CREATE INDEX association_assignment_global ON boxmot_attributes.association_assignments(global_id,last_seen);
CREATE INDEX association_assignment_age ON boxmot_attributes.association_assignments(last_seen);
CREATE TABLE boxmot_attributes.association_service (
    id INTEGER PRIMARY KEY CHECK(id=1),
    owner_id TEXT NOT NULL,
    heartbeat TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    status TEXT NOT NULL,
    metrics JSONB NOT NULL DEFAULT '{}',
    policy JSONB NOT NULL DEFAULT '{}'
);
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:5';
"""
_CAMERA_REGISTRY_UPGRADE_SQL = """
CREATE TABLE boxmot_attributes.camera_registry_scopes (
    scope TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    resource_prefix TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (namespace,resource_prefix)
);
CREATE TABLE boxmot_attributes.camera_registry (
    scope TEXT NOT NULL,
    id TEXT NOT NULL,
    name TEXT NOT NULL,
    location TEXT NOT NULL DEFAULT '',
    source_secret JSONB NOT NULL,
    enabled BOOLEAN NOT NULL DEFAULT FALSE,
    revision BIGINT NOT NULL DEFAULT 1 CHECK (revision > 0),
    status JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (scope,id),
    UNIQUE (id)
);
ALTER TABLE boxmot_attributes.calibration_groups
    ADD COLUMN mode TEXT NOT NULL DEFAULT 'overlapping'
    CHECK (mode IN ('independent','overlapping'));
ALTER TABLE boxmot_attributes.calibration_groups
    ADD CONSTRAINT calibration_group_mode CHECK (mode='overlapping' OR active_version IS NULL);
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:6';
"""
_INCIDENTS_UPGRADE_SQL = """
CREATE SEQUENCE boxmot_attributes.incident_zone_revision;
CREATE TABLE boxmot_attributes.incident_zones (
    camera_id TEXT NOT NULL,
    id TEXT NOT NULL,
    revision BIGINT NOT NULL DEFAULT nextval('boxmot_attributes.incident_zone_revision'),
    spec JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (camera_id,id)
);
CREATE TABLE boxmot_attributes.incident_policies (
    camera_id TEXT PRIMARY KEY,
    config JSONB NOT NULL
);
CREATE TABLE boxmot_attributes.incidents (
    camera_id TEXT NOT NULL,
    id TEXT NOT NULL,
    payload JSONB NOT NULL,
    image BYTEA NOT NULL,
    size BIGINT NOT NULL CHECK (size >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    acknowledged_at TIMESTAMPTZ,
    PRIMARY KEY (camera_id,id)
);
CREATE INDEX incidents_camera_time ON boxmot_attributes.incidents(camera_id,created_at DESC,id);
CREATE INDEX incidents_open ON boxmot_attributes.incidents(camera_id,created_at DESC,id)
    WHERE acknowledged_at IS NULL;
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:7';
"""
_CAPTURE_BACKEND_UPGRADE_SQL = """
ALTER TABLE boxmot_attributes.camera_registry
    ADD COLUMN capture_backend TEXT NOT NULL DEFAULT 'ffmpeg'
    CHECK (capture_backend IN ('ffmpeg','gstreamer'));
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:8';
"""
_RECORDINGS_UPGRADE_SQL = """
ALTER TABLE boxmot_attributes.camera_registry
    ALTER COLUMN source_secret DROP NOT NULL,
    ADD COLUMN source_type TEXT NOT NULL DEFAULT 'network' CHECK (source_type IN ('network','recording')),
    ADD COLUMN recording_id TEXT,
    ADD CONSTRAINT camera_source CHECK (
        (source_type='network' AND source_secret IS NOT NULL AND recording_id IS NULL)
        OR (source_type='recording' AND source_secret IS NULL AND recording_id IS NOT NULL
            AND recording_id ~ '^[a-f0-9]{32}$')
    );
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:9';
"""
_RECORDING_RESULTS_UPGRADE_SQL = """
ALTER TABLE boxmot_attributes.camera_registry
    ADD COLUMN processing_generation BIGINT NOT NULL DEFAULT 0 CHECK (processing_generation >= 0);
CREATE TABLE boxmot_attributes.recording_runs (
    id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    recording_id TEXT NOT NULL CHECK (recording_id ~ '^[a-f0-9]{32}$'),
    state TEXT NOT NULL DEFAULT 'processing' CHECK (state IN ('processing','completed','interrupted','failed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    finished_at TIMESTAMPTZ,
    frame_count INTEGER NOT NULL CHECK (frame_count BETWEEN 1 AND 100000),
    processed_frames INTEGER NOT NULL DEFAULT 0 CHECK (processed_frames >= 0 AND processed_frames <= frame_count),
    fps DOUBLE PRECISION NOT NULL CHECK (fps > 0 AND fps <= 240),
    width INTEGER NOT NULL CHECK (width BETWEEN 1 AND 8192),
    height INTEGER NOT NULL CHECK (height BETWEEN 1 AND 8192),
    duration_s DOUBLE PRECISION NOT NULL CHECK (duration_s > 0),
    settings JSONB NOT NULL,
    result_bytes BIGINT NOT NULL DEFAULT 0 CHECK (result_bytes >= 0),
    error TEXT
);
CREATE INDEX recording_runs_camera ON boxmot_attributes.recording_runs(camera_id,created_at DESC,id);
CREATE TABLE boxmot_attributes.recording_frames (
    run_id TEXT NOT NULL REFERENCES boxmot_attributes.recording_runs(id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL CHECK (frame_index >= 0),
    timestamp_s DOUBLE PRECISION NOT NULL CHECK (timestamp_s >= 0),
    captured_at_unix_s DOUBLE PRECISION NOT NULL,
    tracks JSONB NOT NULL,
    size INTEGER NOT NULL CHECK (size >= 0),
    PRIMARY KEY (run_id,frame_index)
);
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:10';
"""
_MATERIALIZATIONS_UPGRADE_SQL = """
CREATE TABLE IF NOT EXISTS boxmot_attributes.materializations (
    build_id TEXT PRIMARY KEY CHECK (build_id ~ '^[a-f0-9]{64}$'),
    manifest_sha256 TEXT NOT NULL CHECK (manifest_sha256 ~ '^[a-f0-9]{64}$'),
    metadata JSONB NOT NULL,
    validated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE IF NOT EXISTS boxmot_attributes.materialization_recordings (
    recording_id TEXT PRIMARY KEY CHECK (recording_id ~ '^[a-f0-9]{32}$'),
    build_id TEXT NOT NULL REFERENCES boxmot_attributes.materializations(build_id),
    sequence_id TEXT NOT NULL,
    split TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS materialization_recordings_build
    ON boxmot_attributes.materialization_recordings(build_id);
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:11';
"""
_CAMERA_DETECTOR_UPGRADE_SQL = """
ALTER TABLE boxmot_attributes.camera_registry
    ADD COLUMN detector TEXT
    CHECK (detector IS NULL OR (source_type='network' AND char_length(detector) BETWEEN 1 AND 200));
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:12';
"""
_ASSOCIATION_INTERVALS_UPGRADE_SQL = """
ALTER TABLE boxmot_attributes.association_assignments
    ADD COLUMN IF NOT EXISTS ended_timestamp_s DOUBLE PRECISION;
ALTER TABLE boxmot_attributes.association_assignments
    DROP CONSTRAINT association_assignments_pkey,
    ADD PRIMARY KEY(group_id,calibration_epoch,camera_id,session_id,generation,track_id,confirmed_timestamp_s);
CREATE UNIQUE INDEX IF NOT EXISTS association_assignment_open
    ON boxmot_attributes.association_assignments
    (group_id,calibration_epoch,camera_id,session_id,generation,track_id)
    WHERE ended_timestamp_s IS NULL;
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:13';
"""
_GROUND_INCIDENTS_UPGRADE_SQL = """
CREATE TABLE boxmot_attributes.ground_incident_zones (
    group_id TEXT NOT NULL REFERENCES boxmot_attributes.calibration_groups(id) ON DELETE CASCADE,
    id TEXT NOT NULL,
    revision BIGINT NOT NULL DEFAULT nextval('boxmot_attributes.incident_zone_revision'),
    spec JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (group_id,id)
);
CREATE TABLE boxmot_attributes.ground_incident_states (
    group_id TEXT PRIMARY KEY REFERENCES boxmot_attributes.calibration_groups(id) ON DELETE CASCADE,
    state JSONB NOT NULL,
    analytics JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE boxmot_attributes.ground_incidents (
    group_id TEXT NOT NULL REFERENCES boxmot_attributes.calibration_groups(id) ON DELETE CASCADE,
    id TEXT NOT NULL,
    payload JSONB NOT NULL,
    size BIGINT NOT NULL CHECK(size >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    acknowledged_at TIMESTAMPTZ,
    PRIMARY KEY(group_id,id)
);
CREATE INDEX ground_incidents_group_time ON boxmot_attributes.ground_incidents(group_id,created_at DESC,id);
CREATE INDEX ground_incidents_open ON boxmot_attributes.ground_incidents(group_id,created_at DESC,id)
    WHERE acknowledged_at IS NULL;
COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:14';
"""
SCHEMA_VERSION = "boxmot_attributes:14"


def lock_incidents(db: Any, camera_id: str) -> None:
    """Serialize rules and evidence admission within one camera."""
    db.execute("SELECT pg_advisory_xact_lock(%s,hashtext(%s))", (1229865796, camera_id))


def prune_incidents(db: Any, camera_id: str) -> int:
    """Enforce one camera's logical row/byte/age limits, including stopped streams.

    Call within a transaction. The payload and JPEG count toward the byte
    budget; indexes, WAL and PostgreSQL page allocation do not. Maintenance
    processes cameras in separate transactions to avoid holding many locks.
    """
    from boxmot_platform.incidents.config import IncidentConfig

    lock_incidents(db, camera_id)
    row = db.execute(
        "SELECT config FROM boxmot_attributes.incident_policies WHERE camera_id=%s", (camera_id,)
    ).fetchone()
    policy = IncidentConfig(**row["config"]) if row else IncidentConfig()
    return db.execute(
        """DELETE FROM boxmot_attributes.incidents WHERE camera_id=%s AND id IN (
        SELECT id FROM (SELECT id,created_at,row_number() OVER(ORDER BY created_at DESC,id DESC) AS position,
        sum(size) OVER(ORDER BY created_at DESC,id DESC) AS bytes
        FROM boxmot_attributes.incidents WHERE camera_id=%s) retained
        WHERE position>%s OR bytes>%s OR created_at<clock_timestamp()-%s*interval '1 second')""",
        (camera_id, camera_id, policy.max_events, policy.max_bytes, policy.retention_seconds),
    ).rowcount


def prune_association(connection: Any) -> int:
    """Prune a bounded page using the last worker policy, even when it is stopped.

    Size limits count serialized assignment records, not PostgreSQL relation,
    index or WAL allocation. Queue publishers additionally enforce per-camera
    byte and row limits inside the admission transaction.
    """
    locked = connection.execute("SELECT pg_try_advisory_xact_lock(1095979855,2) AS owned").fetchone()
    if not locked["owned"]:
        return 0
    row = connection.execute("SELECT policy FROM boxmot_attributes.association_service WHERE id=1").fetchone()
    policy = row["policy"] if row else {}
    retention_days = int(policy.get("retention_days", 7))
    max_assignments = int(policy.get("max_assignments", 100000))
    max_bytes = int(policy.get("max_assignment_bytes", 67108864))
    max_lag_s = float(policy.get("max_lag_s", 30))
    deleted = connection.execute(
        "DELETE FROM boxmot_attributes.association_observations WHERE id IN "
        "(SELECT id FROM boxmot_attributes.association_observations "
        "WHERE created_at<clock_timestamp()-%s*interval '1 second' ORDER BY created_at,id LIMIT 1000)",
        (max_lag_s,),
    ).rowcount
    deleted += connection.execute(
        "DELETE FROM boxmot_attributes.association_assignments WHERE ctid IN "
        "(SELECT ctid FROM boxmot_attributes.association_assignments "
        "WHERE last_seen<extract(epoch FROM clock_timestamp())-%s*86400 ORDER BY last_seen LIMIT 1000)",
        (retention_days,),
    ).rowcount
    totals = connection.execute(
        "SELECT count(*) AS rows,COALESCE(sum(octet_length(row_to_json(a)::text)),0) AS bytes "
        "FROM boxmot_attributes.association_assignments a"
    ).fetchone()
    excess_rows, excess_bytes = totals["rows"] - max_assignments, totals["bytes"] - max_bytes
    if excess_rows > 0 or excess_bytes > 0:
        rows = connection.execute(
            "SELECT ctid::text AS location,octet_length(row_to_json(a)::text) AS size "
            "FROM boxmot_attributes.association_assignments a ORDER BY last_seen LIMIT 1000"
        ).fetchall()
        locations = []
        for item in rows:
            locations.append(item["location"])
            excess_rows -= 1
            excess_bytes -= item["size"]
            if excess_rows <= 0 and excess_bytes <= 0:
                break
        deleted += connection.execute(
            "DELETE FROM boxmot_attributes.association_assignments WHERE ctid=ANY(%s::tid[])", (locations,)
        ).rowcount
    deleted += connection.execute(
        "DELETE FROM boxmot_attributes.association_states WHERE updated_at<clock_timestamp()-%s*interval '1 day'",
        (retention_days,),
    ).rowcount
    return deleted


def prune_calibration_captures(connection: Any) -> int:
    """Remove one bounded page of expired calibration images, preserving versions."""
    return connection.execute(
        "DELETE FROM boxmot_attributes.calibration_captures WHERE id IN "
        "(SELECT id FROM boxmot_attributes.calibration_captures WHERE expires_at<=clock_timestamp() "
        "ORDER BY expires_at,id LIMIT 1000)"
    ).rowcount


def connect(database_url_env: str) -> Any:
    """Open a bounded connection without exposing credentials in driver errors."""
    url = os.environ.get(database_url_env, "").strip()
    if not url:
        raise ConfigurationError(
            f"Attribute database environment variable {database_url_env!r} must be set and nonempty."
        )
    import psycopg
    from psycopg.rows import dict_row

    try:
        return psycopg.connect(
            url,
            autocommit=True,
            row_factory=dict_row,
            connect_timeout=3,
            options="-c statement_timeout=3000 -c lock_timeout=2000",
            application_name="boxmot-stream",
            keepalives=1,
            keepalives_idle=2,
            keepalives_interval=1,
            keepalives_count=3,
            tcp_user_timeout=3000,
        )
    except psycopg.Error as exc:
        raise ConfigurationError(f"Attribute PostgreSQL connection failed ({type(exc).__name__}).") from None


def ensure_schema(connection: Any, *, upgrade: bool = False) -> None:
    """Create a new schema or explicitly upgrade supported versions under a DDL lock."""
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(1112496205, 1096045650)")
        row = connection.execute(
            "SELECT pg_catalog.obj_description(oid, 'pg_namespace') AS version "
            "FROM pg_catalog.pg_namespace WHERE nspname = 'boxmot_attributes'"
        ).fetchone()
        if row is None:
            connection.execute(_SCHEMA_SQL, prepare=False)
            connection.execute(_UPGRADE_SQL, prepare=False)
            connection.execute(_EVIDENCE_UPGRADE_SQL, prepare=False)
            connection.execute(_CALIBRATION_UPGRADE_SQL, prepare=False)
            connection.execute(_ASSOCIATION_UPGRADE_SQL, prepare=False)
            connection.execute(_CAMERA_REGISTRY_UPGRADE_SQL, prepare=False)
            connection.execute(_INCIDENTS_UPGRADE_SQL, prepare=False)
            connection.execute(_CAPTURE_BACKEND_UPGRADE_SQL, prepare=False)
            connection.execute(_RECORDINGS_UPGRADE_SQL, prepare=False)
            connection.execute(_RECORDING_RESULTS_UPGRADE_SQL, prepare=False)
            connection.execute(_MATERIALIZATIONS_UPGRADE_SQL, prepare=False)
            connection.execute(_CAMERA_DETECTOR_UPGRADE_SQL, prepare=False)
            connection.execute(_ASSOCIATION_INTERVALS_UPGRADE_SQL, prepare=False)
            connection.execute(_GROUND_INCIDENTS_UPGRADE_SQL, prepare=False)
        elif upgrade and row["version"] in {
            _SCHEMA_VERSION,
            "boxmot_attributes:2",
            "boxmot_attributes:3",
            "boxmot_attributes:4",
            "boxmot_attributes:5",
            "boxmot_attributes:6",
            "boxmot_attributes:7",
            "boxmot_attributes:8",
            "boxmot_attributes:9",
            "boxmot_attributes:10",
            "boxmot_attributes:11",
            "boxmot_attributes:12",
        }:
            if row["version"] == _SCHEMA_VERSION:
                connection.execute(_UPGRADE_SQL, prepare=False)
            if row["version"] in {_SCHEMA_VERSION, "boxmot_attributes:2"}:
                connection.execute(_EVIDENCE_UPGRADE_SQL, prepare=False)
            if row["version"] in {_SCHEMA_VERSION, "boxmot_attributes:2", "boxmot_attributes:3"}:
                connection.execute(_CALIBRATION_UPGRADE_SQL, prepare=False)
            if row["version"] not in {
                "boxmot_attributes:5", "boxmot_attributes:6", "boxmot_attributes:7", "boxmot_attributes:8",
                "boxmot_attributes:9", "boxmot_attributes:10", "boxmot_attributes:11", "boxmot_attributes:12",
            }:
                connection.execute(_ASSOCIATION_UPGRADE_SQL, prepare=False)
            if row["version"] not in {
                "boxmot_attributes:6", "boxmot_attributes:7", "boxmot_attributes:8", "boxmot_attributes:9",
                "boxmot_attributes:10", "boxmot_attributes:11", "boxmot_attributes:12",
            }:
                connection.execute(_CAMERA_REGISTRY_UPGRADE_SQL, prepare=False)
            if row["version"] not in {
                "boxmot_attributes:7", "boxmot_attributes:8", "boxmot_attributes:9", "boxmot_attributes:10",
                "boxmot_attributes:11", "boxmot_attributes:12",
            }:
                connection.execute(_INCIDENTS_UPGRADE_SQL, prepare=False)
            if row["version"] not in {
                "boxmot_attributes:8", "boxmot_attributes:9", "boxmot_attributes:10", "boxmot_attributes:11",
                "boxmot_attributes:12",
            }:
                connection.execute(_CAPTURE_BACKEND_UPGRADE_SQL, prepare=False)
            if row["version"] not in {
                "boxmot_attributes:9", "boxmot_attributes:10", "boxmot_attributes:11", "boxmot_attributes:12",
            }:
                connection.execute(_RECORDINGS_UPGRADE_SQL, prepare=False)
            if row["version"] not in {"boxmot_attributes:10", "boxmot_attributes:11", "boxmot_attributes:12"}:
                connection.execute(_RECORDING_RESULTS_UPGRADE_SQL, prepare=False)
            if row["version"] not in {"boxmot_attributes:11", "boxmot_attributes:12"}:
                connection.execute(_MATERIALIZATIONS_UPGRADE_SQL, prepare=False)
            if row["version"] != "boxmot_attributes:12":
                connection.execute(_CAMERA_DETECTOR_UPGRADE_SQL, prepare=False)
            connection.execute(_ASSOCIATION_INTERVALS_UPGRADE_SQL, prepare=False)
            connection.execute(_GROUND_INCIDENTS_UPGRADE_SQL, prepare=False)
        elif upgrade and row["version"] == "boxmot_attributes:13":
            connection.execute(_GROUND_INCIDENTS_UPGRADE_SQL, prepare=False)
        elif row["version"] != SCHEMA_VERSION:
            raise ConfigurationError(
                "Attribute PostgreSQL schema version is unsupported. "
                "Stop existing clients and run 'boxmot-platform stream-db upgrade' before restarting them."
            )


def upgrade_database(database_url_env: str = "BOXMOT_ATTRIBUTES_DATABASE_URL") -> None:
    """Upgrade without deleting existing runs, results, or crops."""
    with connect(database_url_env) as connection:
        with connection.transaction():
            # Index construction on existing history needs more time than a
            # live stream transaction. These settings expire with this upgrade.
            connection.execute("SET LOCAL statement_timeout = '10min'")
            connection.execute("SET LOCAL lock_timeout = '30s'")
            ensure_schema(connection, upgrade=True)
