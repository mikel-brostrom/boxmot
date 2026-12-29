"""Camera desired-state, ownership, revision and calibration safety contracts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from boxmot_platform.attributes.database import ensure_schema
from boxmot_platform.engine.cameras import store as registry_storage
from boxmot_platform.engine.cameras.store import RegistryConflict, RegistryStore, _spec
from boxmot_platform.engine.config.cameras import RegistryConfig

from boxmot.utils.config import ConfigurationError


@pytest.fixture
def registry(attribute_database):
    """Use isolated registry scopes and remove only this fixture's records."""
    ensure_schema(attribute_database)
    stores = []

    def create():
        store = RegistryStore("BOXMOT_ATTRIBUTES_DATABASE_URL", "test-" + uuid4().hex)
        stores.append(store)
        return store

    yield create, attribute_database
    for store in stores:
        store.close()
        attribute_database.execute("DELETE FROM boxmot_attributes.camera_registry WHERE scope=%s", (store.scope,))
        attribute_database.execute(
            "DELETE FROM boxmot_attributes.camera_registry_scopes WHERE scope=%s", (store.scope,)
        )


def camera_body(**updates):
    """Return a camera referencing a fixture Secret without any source credentials."""
    return {
        "id": "cam-" + uuid4().hex[:12],
        "name": "North entrance",
        "location": "Ground floor",
        "source_secret": {"name": "camera-streams", "key": "NORTH_URL"},
        **updates,
    }


@pytest.fixture
def materialization_bindings(registry):
    """Catalog only this test's cached sequence bindings, without source files."""
    _create, db = registry
    builds = set()

    def bind(*, build_id=None, split="ablation", sequence_id="sequence-1", recording_id=None):
        build_id = build_id or uuid4().hex + uuid4().hex
        recording_id = recording_id or uuid4().hex
        builds.add(build_id)
        db.execute(
            "INSERT INTO boxmot_attributes.materializations(build_id,manifest_sha256,metadata) "
            "VALUES (%s,%s,'{}') ON CONFLICT DO NOTHING", (build_id, "a" * 64),
        )
        db.execute(
            "INSERT INTO boxmot_attributes.materialization_recordings(recording_id,build_id,split,sequence_id) "
            "VALUES (%s,%s,%s,%s)", (recording_id, build_id, split, sequence_id),
        )
        return {"build_id": build_id, "split": split, "sequence_id": sequence_id, "recording_id": recording_id}

    yield bind
    for build_id in builds:
        db.execute("DELETE FROM boxmot_attributes.materialization_recordings WHERE build_id=%s", (build_id,))
        db.execute("DELETE FROM boxmot_attributes.materializations WHERE build_id=%s", (build_id,))


@pytest.mark.parametrize(
    "change",
    [
        {"id": "trailing-"},
        {"id": "-leading"},
        {"id": "Uppercase"},
        {"id": "a" * 21},
        {"id": "monitor"},
        {"id": "postgres"},
        {"id": "vllm"},
        {"id": "maintenance"},
        {"id": "association"},
        {"id": "camera-registry"},
        {"id": "media"},
        {"id": "media-udp"},
        {"name": ""},
        {"name": "a" * 101},
        {"location": "a" * 201},
        {"enabled": 1},
        {"capture_backend": "opencv"},
        {"capture_backend": "GStreamer"},
        {"capture_backend": None},
        {"capture_backend": True},
        {"capture_backend": ["ffmpeg"]},
        {"detector": "yolo26n"},
        {"detector": "yolo26n/unknown"},
        {"detector": "../yolo26n/default"},
        {"detector": "https://example.com/model.pt"},
        {"detector": " yolo26n/default"},
        {"detector": ""},
        {"detector": True},
        {"detector": ["yolo26n/default"]},
        {"source_secret": {"name": "secret-", "key": "SOURCE"}},
        {"source_secret": {"name": "secret", "key": "SOURCE", "value": "rtsp://private"}},
        {"source_secret": {"name": "secret", "key": "bad/key"}},
        {"source_url": "rtsp://private"},
    ],
)
def test_invalid_camera_configuration_is_rejected_without_database(change):
    with pytest.raises(ValueError):
        _spec(camera_body(**change))


@pytest.mark.parametrize("detector", [None, "yolo26n/default", "yolox-x-mot17/ablation"])
def test_detector_selection_is_canonical_and_survives_partial_configuration(detector):
    """An omitted field inherits the saved selection; explicit null restores defaults."""
    current = _spec(camera_body(detector=detector, enabled=True))
    assert current["detector"] == detector
    assert _spec({"name": "Renamed"}, current)["detector"] == detector
    assert _spec({"detector": None}, current)["detector"] is None
    assert _spec(camera_body())["detector"] is None


def test_recorded_sources_cannot_select_a_live_detector():
    body = camera_body(source_type="recording", source_secret=None, recording_id="a" * 32)
    current = _spec(body)
    assert current["detector"] is None
    for payload, previous in (({**body, "detector": "yolo26n/default"}, None),
                              ({"detector": "yolo26n/default"}, current)):
        with pytest.raises(ValueError, match="Only live network cameras"):
            _spec(payload, previous)


@pytest.mark.parametrize(
    "values",
    [
        {"enabled": True},
        {"enabled": "true"},
        {"scope": "bad-"},
        {"scope": "a" * 64},
        {"resource_prefix": "a" * 25},
    ],
)
def test_registry_configuration_is_bounded(values):
    with pytest.raises(ConfigurationError):
        RegistryConfig(**values)
    assert RegistryConfig().enabled is False
    assert RegistryConfig(enabled=True, resource_prefix="boxmot-ui").scope == "default"
    assert RegistryConfig(enabled=True, resource_prefix="a" * 24).resource_prefix == "a" * 24


def test_registration_persists_disabled_and_restricts_scope(registry):
    create, _ = registry
    store, other = create(), create()
    payload = camera_body()
    camera = store.request("POST", "/api/registry/cameras", payload)["camera"]
    assert camera["enabled"] is False
    assert camera["capture_backend"] == "ffmpeg"
    assert camera["detector"] is None
    assert camera["source_type"] == "network"
    assert camera["recording_id"] is None
    assert camera["revision"] == 1
    assert camera["status"]["observed_revision"] == 0
    assert camera["source_secret"] == payload["source_secret"]
    assert other.list() == []
    with pytest.raises(KeyError):
        other.request("GET", "/api/registry/cameras/" + camera["id"])
    with pytest.raises(RegistryConflict, match="already registered"):
        other.request("POST", "/api/registry/cameras", payload)
    restarted = RegistryStore(store.database_url_env, store.scope)
    try:
        assert restarted.list() == [camera]
    finally:
        restarted.close()


@pytest.mark.parametrize("update", [
    {"source_type": "file"},
    {"source_type": "recording", "recording_id": "../secret", "source_secret": None},
    {"source_type": "recording", "recording_id": "a" * 32},
    {"source_type": "recording", "source_secret": None},
    {"recording_id": "a" * 32},
])
def test_recorded_source_validation_rejects_mixed_or_invalid_inputs(update):
    with pytest.raises(ValueError):
        _spec(camera_body(**update))


def test_recorded_source_persists_without_network_secret(registry):
    create, db = registry
    store = create()
    record = store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", recording_id="a" * 32, source_secret=None,
    ))["camera"]
    assert record["source_secret"] is None
    assert record["source_type"] == "recording" and record["recording_id"] == "a" * 32
    path = "/api/registry/cameras/" + record["id"]
    enabled = store.request("POST", path, {"revision": 1, "enabled": True})["camera"]
    assert enabled["enabled"] and enabled["recording_id"] == record["recording_id"]
    with pytest.raises(RegistryConflict, match="different recording"):
        store.request("POST", path, {"revision": 2, "recording_id": "b" * 32})
    with pytest.raises(ValueError, match="Source type cannot"):
        store.request("POST", path, {"revision": 2, "source_type": "network"})
    assert db.execute(
        "SELECT source_secret IS NULL AS absent FROM boxmot_attributes.camera_registry WHERE id=%s",
        (record["id"],),
    ).fetchone()["absent"]


def test_materialized_camera_retry_preserves_settings_rules_and_results(registry, materialization_bindings):
    """Creating an existing source is observational, even with different requested settings."""
    create, db = registry
    store = create()
    binding = materialization_bindings()
    response = store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", recording_id=binding["recording_id"], source_secret=None,
    ))
    assert response["reused"] is False
    camera = response["camera"]
    path = "/api/registry/cameras/" + camera["id"]
    camera = store.request("POST", path, {"action": "process", "revision": 1})["camera"]
    camera = store.request("POST", path, {"name": "Saved name", "revision": camera["revision"]})["camera"]
    store.set_status(camera["id"], camera["revision"], {"phase": "ready", "message": "Saved results available."})
    camera = store.request("GET", path)["camera"]
    run_id = uuid4().hex
    try:
        db.execute(
            "INSERT INTO boxmot_attributes.incident_zones(camera_id,id,spec) VALUES (%s,'saved-rule',%s)",
            (camera["id"], registry_storage._json({"name": "Keep this rule", "enabled": True})),
        )
        db.execute(
            "INSERT INTO boxmot_attributes.recording_runs"
            "(id,camera_id,recording_id,state,frame_count,processed_frames,fps,width,height,duration_s,settings) "
            "VALUES (%s,%s,%s,'completed',2,2,2,8,6,1,'{\"tracker\":\"bytetrack\"}')",
            (run_id, camera["id"], binding["recording_id"]),
        )
        rule = db.execute(
            "SELECT * FROM boxmot_attributes.incident_zones WHERE camera_id=%s", (camera["id"],),
        ).fetchone()
        run = db.execute("SELECT * FROM boxmot_attributes.recording_runs WHERE id=%s", (run_id,)).fetchone()
        retry = store.request("POST", "/api/registry/cameras", camera_body(
            source_type="recording", recording_id=binding["recording_id"], source_secret=None,
            name="Do not overwrite", location="Elsewhere", enabled=False, capture_backend="gstreamer",
        ))
        assert retry == {"camera": camera, "reused": True}
        assert store.list() == [camera]
        assert db.execute(
            "SELECT * FROM boxmot_attributes.incident_zones WHERE camera_id=%s", (camera["id"],),
        ).fetchone() == rule
        assert db.execute("SELECT * FROM boxmot_attributes.recording_runs WHERE id=%s", (run_id,)).fetchone() == run
        assert store.materialization_cameras() == [{**binding, "camera_id": camera["id"]}]
    finally:
        db.execute("DELETE FROM boxmot_attributes.incident_zones WHERE camera_id=%s", (camera["id"],))
        db.execute("DELETE FROM boxmot_attributes.recording_runs WHERE id=%s", (run_id,))


def test_materialized_camera_creation_is_atomic_across_registry_stores(registry, materialization_bindings):
    """Two monitor connections registering old duplicate imports produce one camera."""
    create, _db = registry
    first = create()
    second = RegistryStore(first.database_url_env, first.scope)
    binding = materialization_bindings()
    duplicate = materialization_bindings(build_id=binding["build_id"])
    barrier = Barrier(2)

    def register(item):
        store, recording = item
        barrier.wait(timeout=5)
        return store.request("POST", "/api/registry/cameras", camera_body(
            source_type="recording", source_secret=None, recording_id=recording["recording_id"],
        ))

    try:
        with ThreadPoolExecutor(2) as executor:
            results = list(executor.map(register, [(first, binding), (second, duplicate)]))
        assert results[0]["camera"] == results[1]["camera"]
        assert sorted(result["reused"] for result in results) == [False, True]
        assert first.list() == second.list() == [results[0]["camera"]]
    finally:
        second.close()


def test_materialized_camera_identity_includes_build_split_sequence_and_scope(registry, materialization_bindings):
    create, _db = registry
    store, other = create(), create()
    first = materialization_bindings()
    bindings = [first,
                materialization_bindings(build_id=first["build_id"], split="test"),
                materialization_bindings(build_id=first["build_id"], sequence_id="sequence-2"),
                materialization_bindings()]
    cameras = []
    for binding in bindings:
        response = store.request("POST", "/api/registry/cameras", camera_body(
            source_type="recording", source_secret=None, recording_id=binding["recording_id"],
        ))
        assert response["reused"] is False
        cameras.append(response["camera"])
    assert len({camera["id"] for camera in cameras}) == 4
    elsewhere = other.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", source_secret=None, recording_id=first["recording_id"],
    ))
    assert elsewhere["reused"] is False and elsewhere["camera"]["id"] != cameras[0]["id"]
    assert other.materialization_cameras() == [{**first, "camera_id": elsewhere["camera"]["id"]}]
    indexed = {row["camera_id"]: row for row in store.materialization_cameras()}
    assert indexed == {camera["id"]: {**binding, "camera_id": camera["id"]}
                       for camera, binding in zip(cameras, bindings)}


def test_old_duplicate_materialized_cameras_reuse_the_oldest_without_removal(registry, materialization_bindings):
    """Existing duplicates remain intact and retries select a stable camera."""
    create, db = registry
    store = create()
    # Register before adding bindings to model records created before deduplication.
    cameras = [store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", source_secret=None, recording_id=uuid4().hex,
    ))["camera"] for _ in range(2)]
    first = materialization_bindings(recording_id=cameras[0]["recording_id"])
    second = materialization_bindings(build_id=first["build_id"], recording_id=cameras[1]["recording_id"])
    third = materialization_bindings(build_id=first["build_id"])
    db.execute("UPDATE boxmot_attributes.camera_registry SET created_at='2020-01-01' WHERE id=%s", (cameras[0]["id"],))
    before = store.list()
    canonical = next(camera for camera in before if camera["id"] == cameras[0]["id"])
    for binding in (second, third, first):
        assert store.request("POST", "/api/registry/cameras", camera_body(
            source_type="recording", source_secret=None, recording_id=binding["recording_id"],
        )) == {"camera": canonical, "reused": True}
    assert store.list() == before
    assert [row["camera_id"] for row in store.materialization_cameras()] == [camera["id"] for camera in cameras]


def test_materialized_camera_retry_succeeds_at_registry_capacity(registry, materialization_bindings):
    create, db = registry
    store = create()
    binding = materialization_bindings()
    camera = store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", source_secret=None, recording_id=binding["recording_id"],
    ))["camera"]
    db.execute(
        "INSERT INTO boxmot_attributes.camera_registry(scope,id,name,source_secret) "
        "SELECT %s,%s || n,'fixture','{}' FROM generate_series(1,63) n", (store.scope, uuid4().hex[:8]),
    )
    assert store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", source_secret=None, recording_id=binding["recording_id"],
    )) == {"camera": camera, "reused": True}
    with pytest.raises(RegistryConflict, match="64-camera"):
        store.request("POST", "/api/registry/cameras", camera_body())
    assert len(store.list()) == 64


def test_ordinary_uploaded_recordings_keep_independent_camera_registration(registry):
    create, _db = registry
    store = create()
    recording_id = uuid4().hex
    results = [store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", source_secret=None, recording_id=recording_id,
    )) for _ in range(2)]
    assert results[0]["camera"]["id"] != results[1]["camera"]["id"]
    assert all(result["reused"] is False for result in results)
    assert store.materialization_cameras() == []


@pytest.mark.parametrize("backend", ["ffmpeg", "gstreamer"])
def test_capture_backend_persists_and_only_changes_after_disabling(registry, backend):
    """Saved decoder choices survive partial edits and cannot change while enabled."""
    create, _ = registry
    store = create()
    camera = store.request("POST", "/api/registry/cameras", camera_body(capture_backend=backend))["camera"]
    path = "/api/registry/cameras/" + camera["id"]
    assert store.request("GET", path)["camera"]["capture_backend"] == backend
    assert store.list()[0]["capture_backend"] == backend
    renamed = store.request("POST", path, {"revision": 1, "name": "Renamed"})["camera"]
    assert renamed["capture_backend"] == backend
    active = store.request("POST", path, {"revision": 2, "enabled": True})["camera"]
    other = "gstreamer" if backend == "ffmpeg" else "ffmpeg"
    with pytest.raises(RegistryConflict, match="Stop tracking"):
        store.request("POST", path, {"revision": 3, "enabled": False, "capture_backend": other})
    assert store.request("GET", path)["camera"] == active
    stopped = store.request("POST", path, {"revision": 3, "enabled": False})["camera"]
    assert stopped["capture_backend"] == backend
    updated = store.request("POST", path, {"revision": 4, "capture_backend": other})["camera"]
    assert updated["capture_backend"] == other and updated["revision"] == 5
    assert updated["status"]["phase"] == "pending"
    restarted = RegistryStore(store.database_url_env, store.scope)
    try:
        assert restarted.request("GET", path)["camera"] == updated
    finally:
        restarted.close()


def test_live_detector_changes_persist_without_disabling_or_changing_other_cameras(registry):
    """A revisioned detector edit schedules one active camera's new desired state."""
    create, _ = registry
    store = create()
    camera = store.request("POST", "/api/registry/cameras", camera_body(enabled=True))["camera"]
    other = store.request("POST", "/api/registry/cameras", camera_body(
        enabled=True, detector="yolox-x-mot17/ablation",
    ))["camera"]
    path = "/api/registry/cameras/" + camera["id"]
    changed = store.request("POST", path, {"revision": 1, "detector": "yolo26n/default"})["camera"]
    assert changed["enabled"] is True and changed["revision"] == 2
    assert changed["detector"] == "yolo26n/default" and changed["status"]["phase"] == "pending"
    assert changed["processing_generation"] == camera["processing_generation"]
    assert store.request("GET", "/api/registry/cameras/" + other["id"])["camera"] == other
    with pytest.raises(RegistryConflict, match="changed"):
        store.request("POST", path, {"revision": 1, "detector": None})
    renamed = store.request("POST", path, {"revision": 2, "name": "Renamed"})["camera"]
    assert renamed["detector"] == "yolo26n/default"
    restarted = RegistryStore(store.database_url_env, store.scope)
    try:
        assert restarted.request("GET", path)["camera"] == renamed
        assert next(row for row in restarted.list() if row["id"] == camera["id"])["detector"] == "yolo26n/default"
        restored = restarted.request("POST", path, {"revision": 3, "detector": None})["camera"]
        assert restored["detector"] is None and restored["enabled"] is True
        assert restored["revision"] == 4 and restored["status"]["phase"] == "pending"
    finally:
        restarted.close()


def test_recorded_detector_update_fails_without_mutating_the_camera(registry):
    create, _ = registry
    store = create()
    camera = store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", source_secret=None, recording_id="a" * 32, enabled=True,
    ))["camera"]
    path = "/api/registry/cameras/" + camera["id"]
    with pytest.raises(ValueError, match="Only live network cameras"):
        store.request("POST", path, {"revision": 1, "detector": "yolo26n/default"})
    assert store.request("GET", path)["camera"] == camera


def test_competing_edits_have_one_winner_and_stale_status_cannot_overwrite(registry):
    create, _ = registry
    store = create()
    camera = store.request("POST", "/api/registry/cameras", camera_body())["camera"]
    path = "/api/registry/cameras/" + camera["id"]

    def edit(enabled):
        try:
            return store.request("POST", path, {"revision": 1, "enabled": enabled})["camera"]
        except RegistryConflict:
            return None

    with ThreadPoolExecutor(2) as executor:
        results = list(executor.map(edit, [True, False]))
    assert results.count(None) == 1
    current = store.request("GET", path)["camera"]
    assert current["revision"] == 2
    assert store.set_status(camera["id"], 1, {"phase": "ready"}) is False
    assert store.set_status(camera["id"], 2, {"phase": "ready", "message": "Tracking started."}) is True
    assert store.request("GET", path)["camera"]["status"] == {
        "phase": "ready",
        "message": "Tracking started.",
        "observed_revision": 2,
    }
    assert store.set_status(camera["id"], 2, {"phase": "stopping", "available_replicas": 1, "code": "waiting"})
    status = store.request("GET", path)["camera"]["status"]
    assert status["phase"] == "stopping" and status["available_replicas"] == 1 and status["code"] == "waiting"
    for status in (
        {"phase": "ready", "available_replicas": True},
        {"phase": "ready", "available_replicas": 1025},
        {"phase": "error", "code": "x" * 65},
        {"phase": "error", "debug": "private"},
    ):
        with pytest.raises(ValueError):
            store.set_status(camera["id"], 2, status)
    for invalid in ({}, {"revision": True}, {"revision": 0}):
        with pytest.raises(ValueError, match="revision"):
            store.request("POST", path, invalid)
    with pytest.raises(ValueError, match="cannot be changed"):
        store.request("POST", path, {"revision": 2, "id": "different"})


def test_registry_limit_counts_disabled_cameras_and_is_scope_local(registry):
    create, db = registry
    store, other = create(), create()
    prefix = uuid4().hex[:8]
    db.execute(
        "INSERT INTO boxmot_attributes.camera_registry(scope,id,name,source_secret) "
        "SELECT %s,%s || n,'fixture','{}' FROM generate_series(1,64) n",
        (store.scope, prefix),
    )
    with pytest.raises(RegistryConflict, match="64-camera"):
        store.request("POST", "/api/registry/cameras", camera_body())
    assert other.request("POST", "/api/registry/cameras", camera_body())["camera"]["revision"] == 1


def test_scope_binding_is_immutable_and_resource_prefix_cannot_be_reclaimed(registry):
    create, _ = registry
    store, other = create(), create()
    namespace = "test-" + uuid4().hex
    with pytest.raises(ValueError, match="prefix"):
        store.bind(namespace, "a" * 25)
    store.bind(namespace, "boxmot")
    store.bind(namespace, "boxmot")
    for selected, ns, prefix in (
        (store, namespace, "different"),
        (store, "different", "boxmot"),
        (other, namespace, "boxmot"),
    ):
        with pytest.raises(RegistryConflict, match="already bound"):
            selected.bind(ns, prefix)
    other.bind(namespace, "second")


def test_source_reference_cannot_change_while_calibration_is_active(registry):
    from psycopg.types.json import Jsonb

    create, db = registry
    store = create()
    camera = store.request("POST", "/api/registry/cameras", camera_body())["camera"]
    group, version = "group-" + uuid4().hex, uuid4().hex
    try:
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_groups(id,name,camera_ids) VALUES (%s,'test',%s)",
            (group, Jsonb([camera["id"]])),
        )
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_versions(id,group_id,label,status,document) "
            "VALUES (%s,%s,'test','valid','{}')",
            (version, group),
        )
        db.execute("UPDATE boxmot_attributes.calibration_groups SET active_version=%s WHERE id=%s", (version, group))
        path = "/api/registry/cameras/" + camera["id"]
        change = {"revision": 1, "source_secret": {"name": "new-stream", "key": "URL"}}
        with pytest.raises(RegistryConflict, match="Invalidate"):
            store.request("POST", path, change)
        assert store.request("POST", path, {"revision": 1, "name": "Renamed"})["camera"]["revision"] == 2
        db.execute("UPDATE boxmot_attributes.calibration_groups SET active_version=NULL WHERE id=%s", (group,))
        assert (
            store.request("POST", path, {**change, "revision": 2})["camera"]["source_secret"] == change["source_secret"]
        )
    finally:
        db.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id=%s", (group,))


def test_schema_upgrade_preserves_existing_active_calibration(attribute_database):
    from boxmot_platform.attributes.database import (
        _ASSOCIATION_UPGRADE_SQL,
        _CALIBRATION_UPGRADE_SQL,
        _EVIDENCE_UPGRADE_SQL,
        _SCHEMA_SQL,
        _UPGRADE_SQL,
        SCHEMA_VERSION,
    )
    from psycopg import Rollback, sql

    db = attribute_database
    ensure_schema(db)
    with db.transaction():
        db.execute(
            sql.SQL("ALTER SCHEMA boxmot_attributes RENAME TO {}").format(sql.Identifier("saved_" + uuid4().hex))
        )
        for definition in (
            _SCHEMA_SQL,
            _UPGRADE_SQL,
            _EVIDENCE_UPGRADE_SQL,
            _CALIBRATION_UPGRADE_SQL,
            _ASSOCIATION_UPGRADE_SQL,
        ):
            db.execute(definition, prepare=False)
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_groups(id,name,camera_ids) VALUES ('old','Old floor','[\"a\"]')"
        )
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_versions(id,group_id,label,status,document) "
            "VALUES ('saved','old','Measured floor','valid','{}')"
        )
        db.execute("UPDATE boxmot_attributes.calibration_groups SET active_version='saved' WHERE id='old'")
        # A real pre-upgrade database has committed its deferred active-version
        # foreign key. Flush the fixture's trigger events before ALTER TABLE.
        db.execute("SET CONSTRAINTS ALL IMMEDIATE")
        with pytest.raises(ConfigurationError, match="upgrade"):
            ensure_schema(db)
        ensure_schema(db, upgrade=True)
        assert db.execute(
            "SELECT mode,active_version FROM boxmot_attributes.calibration_groups WHERE id='old'"
        ).fetchone() == {
            "mode": "overlapping",
            "active_version": "saved",
        }
        assert (
            db.execute(
                "SELECT obj_description(oid,'pg_namespace') AS version FROM pg_namespace "
                "WHERE nspname='boxmot_attributes'"
            ).fetchone()["version"]
            == SCHEMA_VERSION
        )
        assert db.execute("SELECT count(*) AS n FROM boxmot_attributes.camera_registry").fetchone()["n"] == 0
        raise Rollback


@pytest.mark.parametrize("version", [7, 8])
def test_recording_upgrade_preserves_network_camera_and_incident(attribute_database, version):
    """New source metadata retains old desired state and saved evidence."""
    from boxmot_platform.attributes.database import (
        _ASSOCIATION_UPGRADE_SQL,
        _CALIBRATION_UPGRADE_SQL,
        _CAMERA_REGISTRY_UPGRADE_SQL,
        _CAPTURE_BACKEND_UPGRADE_SQL,
        _EVIDENCE_UPGRADE_SQL,
        _INCIDENTS_UPGRADE_SQL,
        _SCHEMA_SQL,
        _UPGRADE_SQL,
        SCHEMA_VERSION,
    )
    from psycopg import Rollback, errors, sql

    db = attribute_database
    ensure_schema(db)
    with db.transaction():
        db.execute(
            sql.SQL("ALTER SCHEMA boxmot_attributes RENAME TO {}").format(sql.Identifier("saved_" + uuid4().hex))
        )
        for definition in (
            _SCHEMA_SQL,
            _UPGRADE_SQL,
            _EVIDENCE_UPGRADE_SQL,
            _CALIBRATION_UPGRADE_SQL,
            _ASSOCIATION_UPGRADE_SQL,
            _CAMERA_REGISTRY_UPGRADE_SQL,
            _INCIDENTS_UPGRADE_SQL,
        ):
            db.execute(definition, prepare=False)
        if version == 8:
            db.execute(_CAPTURE_BACKEND_UPGRADE_SQL, prepare=False)
        db.execute(
            "INSERT INTO boxmot_attributes.camera_registry(scope,id,name,source_secret,enabled,revision,status) "
            "VALUES ('old','door','Door','{}',TRUE,12,'{\"phase\":\"ready\"}')"
        )
        db.execute(
            "INSERT INTO boxmot_attributes.incidents(camera_id,id,payload,image,size) "
            "VALUES ('door','saved','{}',%s,3)",
            (b"jpg",),
        )
        before = db.execute("SELECT * FROM boxmot_attributes.camera_registry WHERE id='door'").fetchone()
        with pytest.raises(ConfigurationError, match="upgrade"):
            ensure_schema(db)
        ensure_schema(db, upgrade=True)
        ensure_schema(db, upgrade=True)
        ensure_schema(db)
        assert db.execute("SELECT * FROM boxmot_attributes.camera_registry WHERE id='door'").fetchone() == {
            **before,
            "capture_backend": "ffmpeg",
            "source_type": "network",
            "recording_id": None,
            "processing_generation": 0,
            "detector": None,
        }
        assert (
            db.execute("SELECT image FROM boxmot_attributes.incidents WHERE id='saved'").fetchone()["image"] == b"jpg"
        )
        assert (
            db.execute(
                "SELECT obj_description(oid,'pg_namespace') AS version FROM pg_namespace "
                "WHERE nspname='boxmot_attributes'"
            ).fetchone()["version"]
            == SCHEMA_VERSION
        )
        with pytest.raises(errors.CheckViolation), db.transaction():
            db.execute("UPDATE boxmot_attributes.camera_registry SET capture_backend='other' WHERE id='door'")
        raise Rollback


def test_schema_eleven_upgrade_preserves_cameras_and_limits_detectors_to_network_sources(attribute_database):
    """A real v11 upgrade adds an inheriting selector without altering source state."""
    from boxmot_platform.attributes.database import SCHEMA_VERSION
    from psycopg import errors

    db = attribute_database
    ensure_schema(db)
    with db.transaction(force_rollback=True):
        db.execute("ALTER TABLE boxmot_attributes.camera_registry DROP COLUMN detector")
        # These tables did not exist in the simulated historical schema.
        for table in ("ground_incident_states", "ground_incidents", "ground_incident_zones"):
            db.execute(f"DROP TABLE boxmot_attributes.{table}")
        db.execute("COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:11'")
        for identity, source_type, source_secret, recording_id in (
            ("detector-live", "network", '{"name":"camera-streams","key":"SOURCE"}', None),
            ("detector-recorded", "recording", None, "a" * 32),
        ):
            db.execute(
                "INSERT INTO boxmot_attributes.camera_registry "
                "(scope,id,name,source_type,source_secret,recording_id,enabled,revision,status) "
                "VALUES ('detector-upgrade',%s,'Existing camera',%s,%s,%s,TRUE,9,'{\"phase\":\"ready\"}')",
                (identity, source_type, source_secret, recording_id),
            )
        before = db.execute(
            "SELECT * FROM boxmot_attributes.camera_registry WHERE scope='detector-upgrade' ORDER BY id"
        ).fetchall()
        with pytest.raises(ConfigurationError, match="upgrade"):
            ensure_schema(db)
        ensure_schema(db, upgrade=True)
        ensure_schema(db, upgrade=True)
        after = db.execute(
            "SELECT * FROM boxmot_attributes.camera_registry WHERE scope='detector-upgrade' ORDER BY id"
        ).fetchall()
        assert after == [{**row, "detector": None} for row in before]
        assert db.execute(
            "SELECT obj_description(oid,'pg_namespace') AS version FROM pg_namespace "
            "WHERE nspname='boxmot_attributes'"
        ).fetchone()["version"] == SCHEMA_VERSION
        assert db.execute(
            "SELECT to_regclass('boxmot_attributes.recording_frames') AS frames, "
            "to_regclass('boxmot_attributes.materializations') AS materializations"
        ).fetchone() == {
            "frames": "boxmot_attributes.recording_frames", "materializations": "boxmot_attributes.materializations",
        }
        db.execute("UPDATE boxmot_attributes.camera_registry SET detector='yolo26n/default' WHERE id='detector-live'")
        for identity, detector in (("detector-recorded", "yolo26n/default"),
                                   ("detector-live", ""), ("detector-live", "x" * 201)):
            with pytest.raises(errors.CheckViolation), db.transaction():
                db.execute("UPDATE boxmot_attributes.camera_registry SET detector=%s WHERE id=%s", (detector, identity))


def test_process_recording_is_atomic_and_repeated_runs_have_distinct_generations(registry):
    """Starting another run changes workload identity without a stop/start race."""
    create, _ = registry
    store = create()
    record = store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", recording_id="a" * 32, source_secret=None,
    ))["camera"]
    path = "/api/registry/cameras/" + record["id"]
    assert record["processing_generation"] == 0
    first = store.request("POST", path, {"action": "process", "revision": 1})["camera"]
    assert first["enabled"] and first["processing_generation"] == 1 and first["revision"] == 2
    with pytest.raises(RegistryConflict, match="changed"):
        store.request("POST", path, {"action": "process", "revision": 1})
    second = store.request("POST", path, {"action": "process", "revision": 2})["camera"]
    assert second["enabled"] and second["processing_generation"] == 2 and second["revision"] == 3
    renamed = store.request("POST", path, {"name": "New label", "revision": 3})["camera"]
    assert renamed["processing_generation"] == 2
    stopped = store.request("POST", path, {"enabled": False, "revision": 4})["camera"]
    assert not stopped["enabled"] and stopped["processing_generation"] == 2
    with pytest.raises(ValueError, match="only action and revision"):
        store.request("POST", path, {"action": "process", "revision": 5, "enabled": False})
    assert store.request("GET", path)["camera"] == stopped


def test_recording_queue_arrival_survives_rename_and_status_updates(registry):
    create, _ = registry
    store = create()
    record = store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", recording_id="a" * 32, source_secret=None,
    ))["camera"]
    path = "/api/registry/cameras/" + record["id"]
    first = store.request("POST", path, {"action": "process", "revision": 1})["camera"]
    assert first["status"]["phase"] == "queued" and first["status"]["processing_generation"] == 1
    arrival = first["status"]["requested_at"]
    renamed = store.request("POST", path, {"revision": 2, "name": "Renamed"})["camera"]
    assert renamed["status"]["requested_at"] == arrival
    assert store.set_status(first["id"], 3, {"phase": "queued", "queue_position": 2, "processing_generation": 1})
    assert store.request("GET", path)["camera"]["status"]["requested_at"] == arrival
    assert not store.set_status(first["id"], 3, {"phase": "completed", "processing_generation": 0})
    rerun = store.request("POST", path, {"action": "process", "revision": 3})["camera"]
    assert rerun["status"]["requested_at"] > arrival and rerun["processing_generation"] == 2
    assert not store.set_status(first["id"], 3, {"phase": "completed", "processing_generation": 1})
    for bad in ({"queue_position": 0}, {"queue_position": True}, {"queue_position": 65},
                {"processing_generation": -1}, {"processing_generation": True}, {"terminal_state": "failed"}):
        with pytest.raises(ValueError):
            store.set_status(first["id"], 4, {"phase": "queued", **bad})


def test_recording_startup_failure_marker_requires_new_generation_to_retry(registry):
    create, _ = registry
    store = create()
    record = store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", recording_id="a" * 32, source_secret=None, enabled=True,
    ))["camera"]
    path = "/api/registry/cameras/" + record["id"]
    assert store.set_status(record["id"], 1, {
        "phase": "failed", "terminal_state": "failed", "processing_generation": 0,
    })
    stopped = store.request("POST", path, {"revision": 1, "enabled": False})["camera"]
    assert stopped["status"]["terminal_state"] == "failed"
    enabled = store.request("POST", path, {"revision": 2, "enabled": True})["camera"]
    assert enabled["status"]["terminal_state"] == "failed"
    rerun = store.request("POST", path, {"revision": 3, "action": "process"})["camera"]
    assert "terminal_state" not in rerun["status"] and rerun["processing_generation"] == 1


def test_reconciliation_fence_serializes_process_requests_and_rejects_stale_revision(registry):
    from threading import Event

    create, _ = registry
    store = create()
    record = store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", recording_id="a" * 32, source_secret=None,
    ))["camera"]
    path = "/api/registry/cameras/" + record["id"]
    entered, finished = Event(), Event()
    def process():
        entered.set()
        result = store.request("POST", path, {"revision": 1, "action": "process"})["camera"]
        finished.set()
        return result
    with ThreadPoolExecutor(1) as executor:
        with store.reconciliation(record["id"], 1) as locked:
            assert locked["processing_generation"] == 0
            future = executor.submit(process)
            assert entered.wait(1)
            assert not finished.wait(0.1)
        assert future.result(timeout=3)["processing_generation"] == 1
    with store.reconciliation(record["id"], 1) as stale:
        assert stale is None


def test_scheduler_reads_exact_generation_results_and_trusted_cache_binding(registry, materialization_bindings):
    from psycopg.types.json import Jsonb

    create, db = registry
    store = create()
    binding = materialization_bindings()
    record = store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", recording_id=binding["recording_id"], source_secret=None,
    ))["camera"]
    other = store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", recording_id="b" * 32, source_secret=None,
    ))["camera"]
    expected = {record["id"]: {"state": None, "materialized": True, "processing_generation": 0},
                other["id"]: {"state": None, "materialized": False, "processing_generation": 0}}
    assert store.recording_states() == expected
    run_ids = []
    def run(state, generation):
        run_id = "scheduler-" + uuid4().hex
        run_ids.append(run_id)
        db.execute(
            "INSERT INTO boxmot_attributes.recording_runs"
            "(id,camera_id,recording_id,state,frame_count,processed_frames,fps,width,height,duration_s,settings) "
            "VALUES (%s,%s,%s,%s,1,1,1,10,10,1,%s)",
            (run_id, record["id"], record["recording_id"], state,
             Jsonb({} if generation is None else {"processing_generation": generation})),
        )
    try:
        run("completed", None)
        expected[record["id"]]["state"] = "completed"
        assert store.recording_states() == expected
        path = "/api/registry/cameras/" + record["id"]
        store.request("POST", path, {"revision": 1, "action": "process"})
        expected[record["id"]].update(state=None, processing_generation=1)
        assert store.recording_states() == expected
        run("processing", 1)
        # A run without an active worker lease is durably observable as interrupted.
        expected[record["id"]]["state"] = "interrupted"
        assert store.recording_states() == expected
        run("completed", 1)
        run("failed", 1)
        expected[record["id"]]["state"] = "completed"
        assert store.recording_states() == expected
    finally:
        db.execute("DELETE FROM boxmot_attributes.recording_runs WHERE id=ANY(%s)", (run_ids,))


def test_process_recording_rejects_live_camera_without_mutation(registry):
    """The recording action cannot restart a live camera accidentally."""
    create, _ = registry
    store = create()
    record = store.request("POST", "/api/registry/cameras", camera_body())["camera"]
    path = "/api/registry/cameras/" + record["id"]
    with pytest.raises(ValueError, match="Only recorded"):
        store.request("POST", path, {"action": "process", "revision": 1})
    assert store.request("GET", path)["camera"] == record


def test_recording_reference_lookup_is_scoped_and_changes_immediately(registry):
    """Frame access never depends on a stale cache of source authorization."""
    create, db = registry
    first, other = create(), create()
    source = "a" * 32
    assert not first.has_recording(source)
    record = first.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", recording_id=source, source_secret=None,
    ))["camera"]
    assert first.has_recording(source)
    assert not other.has_recording(source)
    db.execute("DELETE FROM boxmot_attributes.camera_registry WHERE scope=%s AND id=%s",
               (first.scope, record["id"]))
    assert not first.has_recording(source)


def test_recording_reader_reuses_one_read_only_connection_for_concurrent_requests(registry, monkeypatch):
    """Parallel image requests share a reader without caching access decisions."""
    create, db = registry
    store = create()
    source = "a" * 32
    record = store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", recording_id=source, source_secret=None,
    ))["camera"]
    opened = []
    connect = registry_storage.connect

    def open_connection(environment):
        connection = connect(environment)
        opened.append(connection)
        return connection

    monkeypatch.setattr(registry_storage, "connect", open_connection)
    barrier = Barrier(8)

    def read(index):
        barrier.wait(timeout=3)
        return store.has_recording(source if index % 2 == 0 else "b" * 32)

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(read, range(16))) == [index % 2 == 0 for index in range(16)]
    assert len(opened) == 1
    connection = opened[0]
    assert connection.execute("SHOW default_transaction_read_only").fetchone() == {
        "default_transaction_read_only": "on",
    }
    db.execute("DELETE FROM boxmot_attributes.camera_registry WHERE scope=%s AND id=%s",
               (store.scope, record["id"]))
    assert not store.has_recording(source)
    assert len(opened) == 1
    store.close()
    assert connection.closed
    with pytest.raises(RuntimeError, match="closed"):
        store.has_recording(source)
    assert len(opened) == 1


def test_failed_recording_reader_denies_request_and_reconnects_on_the_next_request(registry):
    """A broken reader cannot turn a previous successful authorization into access."""
    import psycopg

    create, db = registry
    store = create()
    source = "a" * 32
    store.request("POST", "/api/registry/cameras", camera_body(
        source_type="recording", recording_id=source, source_secret=None,
    ))
    assert store.has_recording(source)
    connection = store._recording_db
    db.execute("SELECT pg_terminate_backend(%s)", (connection.info.backend_pid,))
    with pytest.raises(psycopg.Error):
        store.has_recording(source)
    assert connection.closed and store._recording_db is None
    assert store.has_recording(source)
    assert store._recording_db is not connection


def test_recording_reader_wait_is_bounded(registry):
    """Requests reject a busy reader instead of occupying threads indefinitely."""
    create, _ = registry
    store = create()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with store._recording_lock:
            future = pool.submit(store.has_recording, "a" * 32)
            with pytest.raises(RegistryConflict, match="source access is busy"):
                future.result(timeout=3)
