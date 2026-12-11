"""Real PostgreSQL calibration version, ownership and retention contracts."""

from __future__ import annotations

import base64
import hashlib
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from uuid import uuid4

import pytest
from boxmot_platform.attributes.database import ensure_schema, prune_calibration_captures
from boxmot_platform.engine.calibration.site_store import CalibrationConflict, CalibrationStore
from PIL import Image


@pytest.fixture
def setup(attribute_database):
    ensure_schema(attribute_database)
    stores, groups = [], []

    def create(*, cameras=None, **kwargs):
        store = CalibrationStore("BOXMOT_ATTRIBUTES_DATABASE_URL", ["a", "b"], **kwargs)
        stores.append(store)
        group = "test-" + uuid4().hex
        store.request(
            "POST",
            "/api/calibration/groups",
            {"id": group, "name": "Test floor", "camera_ids": cameras or ["a"], "mode": "overlapping"},
        )
        groups.append(group)
        return store, group

    yield create, attribute_database
    for store in stores:
        store.close()
    attribute_database.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id=ANY(%s)", (groups,))


def snapshot(store, group, camera="a", **overrides):
    image = io.BytesIO()
    Image.new("RGB", (320, 240), "white").save(image, format="JPEG")
    raw = image.getvalue()
    payload = {
        "camera_id": camera,
        "image": "data:image/jpeg;base64," + base64.b64encode(raw).decode(),
        "width": 640,
        "height": 480,
        "frame_id": "source-frame",
    }
    return store.request("POST", f"/api/calibration/groups/{group}/captures", {**payload, **overrides})["capture"], raw


def version_body(captures):
    coordinates = [[50, 50], [550, 50], [550, 400], [50, 400], [150, 150], [400, 300]]
    return {
        "label": "Measured floor",
        "thresholds": {"max_error_m": 0.1, "max_error_px": 2},
        "cameras": [
            {
                "camera_id": capture["camera_id"],
                "capture_id": capture["id"],
                "lens": None,
                "points": [
                    {"image": p, "world": [v / 100 for v in p], "role": "fit" if i < 4 else "check"}
                    for i, p in enumerate(coordinates)
                ],
                "region": [[40, 40], [560, 40], [560, 410], [40, 410]],
            }
            for capture in captures
        ],
    }


def submit(store, group, body):
    return store.request("POST", f"/api/calibration/groups/{group}/versions", body)["version"]


def completed(store, group, version_id):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = store.request("GET", f"/api/calibration/groups/{group}/versions/{version_id}")["version"]
        if result["status"] not in {"queued", "validating"}:
            return result
        time.sleep(0.02)
    pytest.fail("Calibration job did not complete.")


def test_group_activation_preserves_geometry_after_capture_expiry(setup):
    create, db = setup
    store, group = create(cameras=["a", "b"])
    captures = [snapshot(store, group, camera)[0] for camera in ("a", "b")]
    version = submit(store, group, version_body(captures))
    result = completed(store, group, version["id"])
    assert result["status"] == "valid"
    activated = store.request(
        "POST",
        f"/api/calibration/groups/{group}/activate",
        {"version_id": version["id"], "expected_active_version": None},
    )
    assert activated["group"]["active_version"] == version["id"]
    db.execute(
        "UPDATE boxmot_attributes.calibration_captures SET expires_at=clock_timestamp()-interval '1 second' "
        "WHERE group_id=%s",
        (group,),
    )
    with pytest.raises(KeyError, match="expired"):
        store.request("GET", f"/api/calibration/captures/{captures[0]['id']}")
    assert prune_calibration_captures(db) == 2
    retained = store.request("GET", f"/api/calibration/groups/{group}")
    assert retained["captures"] == []
    assert "document" not in retained["versions"][0] and "report" not in retained["versions"][0]
    detail = store.request("GET", f"/api/calibration/groups/{group}/versions/{version['id']}")["version"]
    assert detail["document"] == result["document"]
    assert detail["report"] == result["report"]
    assert retained["group"]["active_version"] == version["id"]
    assert retained["activation_history"][0]["action"] == "activate"


def test_bad_check_points_cannot_activate(setup):
    create, _ = setup
    store, group = create()
    capture, _ = snapshot(store, group)
    body = version_body([capture])
    body["cameras"][0]["points"][-1]["world"][0] += 1
    version = submit(store, group, body)
    assert completed(store, group, version["id"])["status"] == "rejected"
    with pytest.raises(CalibrationConflict, match="held-out"):
        store.request(
            "POST",
            f"/api/calibration/groups/{group}/activate",
            {"version_id": version["id"], "expected_active_version": None},
        )


def test_atomic_activation_conflict_invalidation_and_rollback(setup):
    create, _ = setup
    store, group = create()
    capture, _ = snapshot(store, group)
    versions = [submit(store, group, version_body([capture])) for _ in range(2)]
    for version in versions:
        assert completed(store, group, version["id"])["status"] == "valid"

    def activate(version):
        try:
            return store.request(
                "POST",
                f"/api/calibration/groups/{group}/activate",
                {"version_id": version["id"], "expected_active_version": None},
            )["group"]["active_version"]
        except CalibrationConflict:
            return None

    with ThreadPoolExecutor(2) as executor:
        winners = list(executor.map(activate, versions))
    active = next(v for v in winners if v is not None)
    assert winners.count(None) == 1
    changed = store.request(
        "POST",
        f"/api/calibration/groups/{group}/invalidate",
        {"reason": "Camera moved", "expected_active_version": active},
    )["group"]
    assert changed["active_version"] is None and changed["invalidated_reason"] == "Camera moved"
    rollback = versions[0]["id"]
    final = store.request(
        "POST", f"/api/calibration/groups/{group}/activate", {"version_id": rollback, "expected_active_version": None}
    )["group"]
    assert final["active_version"] == rollback and final["invalidated_reason"] is None
    with pytest.raises(CalibrationConflict, match="changed"):
        store.request(
            "POST", f"/api/calibration/groups/{group}/invalidate", {"reason": "stale", "expected_active_version": None}
        )
    assert len(store.request("GET", f"/api/calibration/groups/{group}")["activation_history"]) == 3


def test_bundle_requires_group_members_and_matching_capture_resolution(setup):
    create, _ = setup
    store, group = create(cameras=["a", "b"])
    captures = [snapshot(store, group, camera)[0] for camera in ("a", "b")]
    with pytest.raises(ValueError, match="every camera"):
        submit(store, group, version_body(captures[:1]))
    body = version_body(captures)
    body["cameras"][1]["capture_id"] = captures[0]["id"]
    with pytest.raises(ValueError, match="retained capture"):
        submit(store, group, body)
    body = version_body(captures)
    body["cameras"][0]["lens"] = {"width": 320, "height": 240}
    with pytest.raises(ValueError, match="resolution"):
        submit(store, group, body)


def test_capture_size_quota_is_per_group_and_preserves_exact_bytes(setup):
    create, _ = setup
    store, group = create()
    first, raw = snapshot(store, group)
    store.capture_max_bytes = len(raw) * 2 - 1
    second, _ = snapshot(store, group)
    with pytest.raises(KeyError):
        store.request("GET", f"/api/calibration/captures/{first['id']}")
    returned = store.request("GET", f"/api/calibration/captures/{second['id']}")["capture"]
    assert base64.b64decode(returned["image"].split(",")[1]) == raw
    assert returned["sha256"] == hashlib.sha256(raw).hexdigest()
    assert (returned["width"], returned["encoded_width"]) == (640, 320)
    _, other_group = create()
    snapshot(store, other_group)
    assert store.request("GET", f"/api/calibration/captures/{second['id']}")["capture"]["id"] == second["id"]


@pytest.mark.parametrize(
    "override",
    [
        {"image": "data:image/jpeg;base64,%%%"},
        {"width": 500},
        {"width": 0},
        {"image": "data:image/jpeg;base64," + base64.b64encode(b"not a JPEG").decode()},
    ],
)
def test_invalid_images_are_rejected_before_persistence(setup, override):
    create, _ = setup
    store, group = create()
    with pytest.raises(ValueError):
        snapshot(store, group, **override)
    assert store.request("GET", f"/api/calibration/groups/{group}")["captures"] == []


def test_restart_recovers_persisted_validating_job(setup):
    create, db = setup
    store, group = create()
    capture, _ = snapshot(store, group)
    version = submit(store, group, version_body([capture]))
    assert completed(store, group, version["id"])["status"] == "valid"
    store.close()
    db.execute(
        "UPDATE boxmot_attributes.calibration_versions SET status='validating',report=NULL WHERE id=%s",
        (version["id"],),
    )
    recovered, _ = create()
    assert completed(recovered, group, version["id"])["status"] == "valid"


def test_multiple_workers_do_not_estimate_one_job_twice(setup, monkeypatch):
    from boxmot_platform.engine.calibration import site_store

    create, _ = setup
    entered, release = threading.Event(), threading.Event()
    original, calls = site_store.calibrate_group, []

    def blocked(document):
        calls.append(deepcopy(document))
        entered.set()
        assert release.wait(5)
        return original(document)

    monkeypatch.setattr(site_store, "calibrate_group", blocked)
    store, group = create()
    capture, _ = snapshot(store, group)
    version = submit(store, group, version_body([capture]))
    assert entered.wait(5)
    other, _ = create()
    assert other._run_one() is False
    release.set()
    assert completed(store, group, version["id"])["status"] == "valid"
    assert len(calls) == 1


def test_rotated_exif_is_rejected_without_changing_jpeg(setup):
    create, _ = setup
    store, group = create()
    stream = io.BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (320, 240)).save(stream, format="JPEG", exif=exif)
    with pytest.raises(ValueError, match="EXIF orientation"):
        snapshot(store, group, image="data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode())


def test_disjoint_monitor_cannot_apply_its_capture_policy(setup):
    create, db = setup
    store, group = create(cameras=["a"])
    first, _ = snapshot(store, group)
    db.execute(
        "UPDATE boxmot_attributes.calibration_captures SET created_at=clock_timestamp()-interval '10 seconds' "
        "WHERE id=%s",
        (first["id"],),
    )
    limited = CalibrationStore(
        "BOXMOT_ATTRIBUTES_DATABASE_URL", ["b"], capture_retention_seconds=1, capture_max_bytes=1
    )
    try:
        limited.prune()
        assert store.request("GET", f"/api/calibration/captures/{first['id']}")["capture"]["id"] == first["id"]
    finally:
        limited.close()


def test_maintenance_purges_expired_calibration_capture_without_monitor(setup):
    from boxmot_platform.attributes.streams import maintain_database

    create, db = setup
    store, group = create()
    capture, _ = snapshot(store, group)
    store.close()
    db.execute(
        "UPDATE boxmot_attributes.calibration_captures SET expires_at=clock_timestamp()-interval '1 second' "
        "WHERE id=%s",
        (capture["id"],),
    )
    maintain_database("BOXMOT_ATTRIBUTES_DATABASE_URL")
    assert (
        db.execute(
            "SELECT count(*) AS n FROM boxmot_attributes.calibration_captures WHERE group_id=%s", (group,)
        ).fetchone()["n"]
        == 0
    )


def test_persisted_job_queue_refuses_overflow(setup):
    from boxmot_platform.engine.calibration.site_store import _LOCK_NAMESPACE

    create, db = setup
    store, group = create()
    capture, _ = snapshot(store, group)
    # Hold the consumer's session-lock key from another session to model a busy
    # estimator without racing the test against a fast background completion.
    db.execute("SELECT pg_advisory_lock(%s,1)", (_LOCK_NAMESPACE,))
    try:
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_versions(id,group_id,label,status,document) "
            "SELECT %s || n,%s,'queued fixture','queued','{}' FROM generate_series(1,16) n",
            (uuid4().hex, group),
        )
        # Committed rows are visible to the API while the consumer is paused.
        with pytest.raises(CalibrationConflict, match="job or version limit"):
            submit(store, group, version_body([capture]))
        store.close()
    finally:
        db.execute("SELECT pg_advisory_unlock(%s,1)", (_LOCK_NAMESPACE,))


def test_jpeg_header_bound_rejects_before_pixel_decode(setup, monkeypatch):
    from boxmot_platform.engine.calibration import site_store

    create, _ = setup
    store, group = create()
    _, raw = snapshot(store, group)

    class OversizedHeader:
        size = (8192, 8192)
        format = "JPEG"

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def getexif(self):
            return {}

        def load(self):
            raise AssertionError("Oversized JPEG must not allocate decoded pixels.")

    monkeypatch.setattr(site_store.Image, "open", lambda _stream: OversizedHeader())
    with pytest.raises(ValueError, match="8 megapixels"):
        store.request(
            "POST",
            f"/api/calibration/groups/{group}/captures",
            {
                "camera_id": "a",
                "image": "data:image/jpeg;base64," + base64.b64encode(raw).decode(),
                "width": 8192,
                "height": 8192,
            },
        )


def test_independent_group_skips_calibration_until_mode_is_changed(setup):
    create, db = setup
    store, _ = create()
    group = "test-independent-" + uuid4().hex
    try:
        response = store.request(
            "POST", "/api/calibration/groups", {"id": group, "name": "Independent", "camera_ids": ["a"]}
        )
        assert response["group"]["mode"] == "independent"
        assert response["group"]["active_version"] is None
        for action in ("captures", "versions", "activate", "invalidate"):
            with pytest.raises(CalibrationConflict, match="do not require calibration"):
                store.request("POST", f"/api/calibration/groups/{group}/{action}", {})
        store.request("POST", f"/api/calibration/groups/{group}/mode", {"mode": "overlapping"})
        capture, _ = snapshot(store, group)
        version = submit(store, group, version_body([capture]))
        assert completed(store, group, version["id"])["status"] == "valid"
        store.request(
            "POST",
            f"/api/calibration/groups/{group}/activate",
            {"version_id": version["id"], "expected_active_version": None},
        )
        with pytest.raises(CalibrationConflict, match="Invalidate"):
            store.request(
                "POST",
                f"/api/calibration/groups/{group}/mode",
                {"mode": "independent", "expected_active_version": version["id"]},
            )
        store.request(
            "POST",
            f"/api/calibration/groups/{group}/invalidate",
            {"reason": "Independent operation", "expected_active_version": version["id"]},
        )
        store.request("POST", f"/api/calibration/groups/{group}/mode", {"mode": "independent"})
        detail = store.request("GET", f"/api/calibration/groups/{group}")
        assert detail["group"]["mode"] == "independent"
        assert detail["group"]["active_version"] is None
        assert detail["versions"][0]["id"] == version["id"]
        assert len(detail["activation_history"]) == 2
    finally:
        db.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id=%s", (group,))


def test_calibration_scope_can_start_empty_and_refresh_after_registration(attribute_database):
    ensure_schema(attribute_database)
    store = CalibrationStore("BOXMOT_ATTRIBUTES_DATABASE_URL", [])
    group = "test-refresh-" + uuid4().hex
    try:
        assert store.request("GET", "/api/calibration/groups") == {"groups": []}
        payload = {"id": group, "name": "Registered camera", "camera_ids": ["new-camera"]}
        with pytest.raises(ValueError, match="configured cameras"):
            store.request("POST", "/api/calibration/groups", payload)
        store.set_cameras(["new-camera"])
        assert store.request("POST", "/api/calibration/groups", payload)["group"]["mode"] == "independent"
        store.set_cameras([])
        with pytest.raises(KeyError):
            store.request("GET", f"/api/calibration/groups/{group}")
    finally:
        store.close()
        attribute_database.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id=%s", (group,))
