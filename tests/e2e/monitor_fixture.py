"""Local browser-test fixture using real archive, worker HTTP and gateway code.

This creates synthetic imagery only for tests. Production has no demo-data mode.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from boxmot_platform.attributes.database import connect, ensure_schema
from boxmot_platform.attributes.evidence import retain_crops
from boxmot_platform.calibration.geometry import calibrate_camera
from boxmot_platform.engine.config.cameras import RegistryConfig
from boxmot_platform.engine.config.monitor import CalibrationConfig, IncidentMonitorConfig, PreviewConfig
from boxmot_platform.engine.monitoring.server import MonitorGateway, create_server
from boxmot_platform.engine.streaming.health import HealthServer, StreamHealth
from boxmot_platform.engine.streaming.preview import PreviewArchive


def clear_fixture(db: Any, cameras: tuple[str, ...]) -> None:
    """Remove only the reserved synthetic fixture identities and their evidence."""
    with db.transaction():
        db.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id LIKE 'fixture-cal-%'")
        db.execute("DELETE FROM boxmot_attributes.association_service WHERE owner_id='fixture-association'")
        for table in ("retained_crops", "frames", "archive_policies"):
            db.execute(f"DELETE FROM boxmot_attributes.{table} WHERE camera_id = ANY(%s)", (list(cameras),))
        db.execute(
            "DELETE FROM boxmot_attributes.runs WHERE run_id = ANY(%s)",
            ([f"fixture-{camera}" for camera in cameras],),
        )


def seed_association(db: Any, cameras: tuple[str, ...], started: float) -> None:
    """Seed synthetic retained links; matching is covered by algorithm/store tests."""
    group_id, version_id = "fixture-cal-association", "fixture-association-version"
    positions = [[50, 50], [750, 50], [750, 400], [50, 400], [150, 150], [400, 300]]
    documents = [
        {
            "camera_id": camera,
            "capture": {"width": 800, "height": 450},
            "lens": None,
            "points": [
                {"image": point, "world": [value / 100 for value in point], "role": "fit" if index < 4 else "check"}
                for index, point in enumerate(positions)
            ],
            "region": [[0, 0], [799, 0], [799, 449], [0, 449]],
        }
        for camera in cameras
    ]
    thresholds = {"max_error_m": 0.1, "max_error_px": 2}
    reports = [calibrate_camera(camera, thresholds) for camera in documents]
    assert all(report["accepted"] for report in reports)
    with db.transaction():
        if db.execute("SELECT id FROM boxmot_attributes.association_service").fetchone():
            raise RuntimeError("Association service already exists; use an isolated browser-test database.")
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_groups(id,name,camera_ids) VALUES (%s,%s,%s::jsonb)",
            (group_id, "Synthetic linked cameras", json.dumps(cameras)),
        )
        db.execute(
            """INSERT INTO boxmot_attributes.calibration_versions(id,group_id,label,status,document,report)
            VALUES (%s,%s,'Synthetic floor','valid',%s::jsonb,%s::jsonb)""",
            (version_id, group_id, json.dumps({"cameras": documents, "thresholds": thresholds}),
             json.dumps({"accepted": True, "cameras": reports})),
        )
        db.execute(
            "UPDATE boxmot_attributes.calibration_groups SET active_version=%s WHERE id=%s", (version_id, group_id)
        )
        epoch = db.execute(
            """INSERT INTO boxmot_attributes.calibration_history(group_id,version_id,action)
            VALUES (%s,%s,'activate') RETURNING id""", (group_id, version_id),
        ).fetchone()["id"]
        for camera in cameras:
            db.execute(
                """INSERT INTO boxmot_attributes.association_assignments
                (group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,track_id,
                 global_id,first_seen,last_seen,confirmed_at,first_timestamp_s,last_timestamp_s,confirmed_timestamp_s)
                VALUES (%s,%s,%s,%s,%s,1,42,'fixture-global-person-1',%s,%s,%s,0,20,15)""",
                (group_id, version_id, epoch, camera, f"fixture-{camera}", started, started + 20, started + 15),
            )
        db.execute(
            """INSERT INTO boxmot_attributes.association_service(id,owner_id,heartbeat,status,policy)
            VALUES (1,'fixture-association',clock_timestamp()-interval '60 seconds','running',
            '{"retention_days":7,"max_assignments":100000,"max_assignment_bytes":67108864}')"""
        )


def seed_ground_incident(db: Any, started: float) -> None:
    """Retain synthetic metric evidence; evaluator behavior has separate unit tests."""
    group_id = "fixture-cal-association"
    epoch = db.execute(
        "SELECT max(id) AS epoch FROM boxmot_attributes.calibration_history WHERE group_id=%s", (group_id,),
    ).fetchone()["epoch"]
    zone = {
        "id": "f" * 32, "group_id": group_id, "name": "Synthetic shared floor", "type": "dwell",
        "calibration_version": "fixture-association-version", "calibration_epoch": epoch,
        "coordinate_space": "ground_m", "polygon": [[1, 1], [4, 1], [4, 3], [1, 3]],
        "class_ids": [0], "dwell_seconds": 3, "enabled": True, "notification_sound": False, "revision": 1,
    }
    event = {
        "id": "a" * 32, "group_id": group_id, "calibration_version": zone["calibration_version"],
        "calibration_epoch": epoch, "coordinate_space": "ground_m", "evidence_kind": "ground", "type": "dwell",
        "zone_id": zone["id"], "zone_revision": 1, "zone": zone, "global_id": "fixture-global-person-1",
        "class_id": 0, "support_point": [2, 2], "camera_ids": ["north-gate", "loading-bay"],
        "members": [{"camera_id": camera, "session_id": f"fixture-{camera}", "generation": 1, "track_id": 42}
                    for camera in ("north-gate", "loading-bay")],
        "captured_at_unix_s": started + 3, "started_at_unix_s": started, "timestamp_s": started + 3,
        "dwell_seconds": 3, "visit_dwell_seconds": 7, "visit_last_seen_at_unix_s": started + 7,
        "visit_status": "ended",
    }
    payload = json.dumps(event)
    db.execute(
        "INSERT INTO boxmot_attributes.ground_incidents(group_id,id,payload,size) "
        "VALUES(%s,%s,%s::jsonb,octet_length(%s::jsonb::text))",
        (group_id, event["id"], payload, payload),
    )


def serve_registry_fixture(db: Any, database_env: str, port: int, stop: threading.Event) -> None:
    """Serve real registry APIs without a Kubernetes worker for registration contracts."""
    scope = "fixture-registration"
    if db.execute("SELECT id FROM boxmot_attributes.camera_registry WHERE scope=%s", (scope,)).fetchone():
        raise RuntimeError("Registration fixture already exists; use an isolated test database.")
    with ExitStack() as resources:
        gateway = MonitorGateway(
            {}, database_url_env=database_env,
            registry=RegistryConfig(enabled=True, scope=scope, resource_prefix="fixture"),
        )
        resources.callback(gateway.close)
        # This test does not run camera pods. Keep health deterministic and local.
        gateway.fetch = lambda *_args: {"ready": False, "initialized": False, "connected": False}
        server = create_server(gateway, "127.0.0.1", port, Path("platform/boxmot_platform/engine/monitoring/static"))
        resources.callback(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        resources.callback(server.shutdown)
        try:
            while not stop.wait(1):
                pass
        finally:
            db.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id LIKE 'fixture-reg-%'")
            db.execute("DELETE FROM boxmot_attributes.camera_registry WHERE scope=%s", (scope,))


def main() -> None:
    """Serve fixture cameras until the test runner terminates the process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.environ.get("BOXMOT_MONITOR_TEST_PORT", "8090")))
    args = parser.parse_args()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_args: stop.set())
    signal.signal(signal.SIGINT, lambda *_args: stop.set())
    database_env = "BOXMOT_TEST_POSTGRES_URL"
    if not os.environ.get(database_env):
        raise RuntimeError("Set BOXMOT_TEST_POSTGRES_URL to an isolated browser-test PostgreSQL database.")
    cameras = ("north-gate", "loading-bay", "west-lane")
    incidents_enabled = os.environ.get("BOXMOT_MONITOR_TEST_INCIDENTS", "1") != "0"
    with ExitStack() as resources:
        db = resources.enter_context(connect(database_env))
        ensure_schema(db)
        if os.environ.get("BOXMOT_MONITOR_TEST_REGISTRY") == "1":
            serve_registry_fixture(db, database_env, args.port, stop)
            return
        with db.transaction():
            if db.execute(
                "SELECT camera_id FROM boxmot_attributes.archive_policies WHERE camera_id = ANY(%s)", (list(cameras),)
            ).fetchone():
                raise RuntimeError("Browser fixture camera IDs already exist; use an isolated test database.")
            for camera in cameras:
                db.execute(
                    """INSERT INTO boxmot_attributes.runs (run_id,model,backend,camera_id,display_fields)
                    VALUES (%s,'fixture-model','fixture',%s,%s::jsonb)""",
                    (f"fixture-{camera}", camera, json.dumps(["upper_color", "backpack", "headwear"])),
                )
        resources.callback(clear_fixture, db, cameras)
        archives, workers, states, endpoints = [], [], [], {}
        camera_resources = []
        for camera in cameras:
            owned = resources.enter_context(ExitStack())
            camera_resources.append(owned)
            archive = PreviewArchive(database_env, PreviewConfig(enabled=True), camera)
            owned.callback(archive.close)
            state = StreamHealth()
            state.initialized = state.owned = state.connected = True
            state.preview = archive
            worker = HealthServer(state, 0)
            owned.callback(worker.close)
            endpoints[camera] = f"http://127.0.0.1:{worker.server.server_port}"
            archives.append(archive)
            states.append(state)
            workers.append(worker)
        endpoints["east-door"] = "http://127.0.0.1:1"
        started = time.time() - 20
        attribute_events: dict[str, dict] = {}

        def sample(step: int) -> None:
            for index, (camera, archive, state) in enumerate(zip(endpoints, archives, states)):
                if camera == "west-lane" and step > 20:
                    continue
                image = np.full((450, 800, 3), (62, 72, 68), np.uint8)
                cv2.rectangle(image, (0, 0), (800, 230), (100, 110, 102), -1)
                for x in range(0, 800, 100):
                    cv2.line(image, (x, 0), (x, 230), (80, 90, 82), 2)
                cv2.rectangle(image, (480, 50), (720, 230), (42, 54, 47), -1)
                cv2.line(image, (0, 350), (800, 290), (135, 150, 120), 3)
                x = 200 + index * 40 + step % 12
                cv2.circle(image, (x + 28, 168), 20, (164, 190, 204), -1)
                cv2.rectangle(image, (x, 190), (x + 55, 285), (160, 105, 65), -1)
                cv2.rectangle(image, (x, 285), (x + 22, 365), (52, 55, 48), -1)
                cv2.rectangle(image, (x + 33, 285), (x + 55, 365), (52, 55, 48), -1)
                cv2.putText(
                    image, "SYNTHETIC TEST FIXTURE", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (225, 235, 225), 1
                )
                _, jpeg = cv2.imencode(".jpg", image)
                session = f"fixture-{camera}"
                if step == 10:
                    # Seed canonical results and matching crops atomically.
                    with db.transaction():
                        db.execute(
                            "INSERT INTO boxmot_attributes.events (run_id,payload) VALUES (%s,%s::jsonb)",
                            (session, json.dumps(attribute_events[camera])),
                        )
                        if camera == "north-gate":
                            _, crop_jpeg = cv2.imencode(".jpg", image[140:370, x - 8 : x + 65])
                            retain_crops(db, camera, attribute_events[camera], (crop_jpeg.tobytes(),))
                    if camera == "north-gate":
                        # Keep its crop while omitting the corresponding full frame.
                        continue
                archive.add_frame(
                    {
                        "camera_id": camera,
                        "session_id": session,
                        "generation": 1,
                        "frame_index": step,
                        "sample_id": f"{camera}:{step}",
                        "timestamp_s": float(step),
                        "captured_at_unix_s": started + step,
                        "timestamp_source": "capture",
                        "width": 800,
                        "height": 450,
                        "tracks": [
                            {
                                "track_id": 42,
                                "class_id": 0,
                                "class_name": "Person",
                                "geometry_mode": "aabb",
                                "geometry": [x - 8, 140, x + 65, 370],
                                "score": 0.94,
                            }
                        ],
                    },
                    jpeg.tobytes(),
                )
                state.last_frame = state.heartbeat = time.monotonic()
                state.frames += 1

        sample(0)
        for camera, archive in zip(endpoints, archives):
            attribute_events[camera] = {
                "event_id": f"{camera}:1",
                "run_id": f"fixture-{camera}",
                "session_id": f"fixture-{camera}",
                "generation": 1,
                "track_id": 42,
                "class_id": 0,
                "status": "completed",
                "model": "fixture-model",
                "created_at": "2026-11-24T12:00:00Z",
                "samples": [{"frame_index": 10, "timestamp_s": 10, "sample_id": f"{camera}:10"}],
                "display_fields": ["upper_color", "backpack", "headwear"],
                "values": {
                    "upper_color": "blue",
                    "upper_color_confidence": 0.91,
                    "backpack": False,
                    "headwear": None,
                },
            }
        sample(10)
        sample(20)
        seed_association(db, (*cameras, "east-door"), started)
        if incidents_enabled:
            seed_ground_incident(db, started)
        with db.transaction():
            for group_id, name, members in (
                ("fixture-cal-north", "North entrance", ["north-gate"]),
                ("fixture-cal-loading", "Loading area", ["loading-bay", "west-lane"]),
            ):
                db.execute(
                    "INSERT INTO boxmot_attributes.calibration_groups(id,name,camera_ids) VALUES (%s,%s,%s::jsonb)",
                    (group_id, name, json.dumps(members)),
                )
        # Shut down both the archive writer and worker HTTP server. The gateway
        # must still serve west-lane's history directly from PostgreSQL.
        camera_resources[2].close()
        gateway = MonitorGateway(
            endpoints,
            database_url_env=database_env,
            calibration=CalibrationConfig(enabled=True),
            incidents=IncidentMonitorConfig(enabled=incidents_enabled),
        )
        resources.callback(gateway.close)
        server = create_server(
            gateway, "127.0.0.1", args.port, Path("platform/boxmot_platform/engine/monitoring/static"),
        )
        resources.callback(server.server_close)
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        resources.callback(server.shutdown)
        while not stop.wait(1):
            step = int(time.time() - started)
            sample(step)
            db.execute(
                """UPDATE boxmot_attributes.association_assignments SET last_seen=%s,last_timestamp_s=%s
                WHERE group_id='fixture-cal-association' AND camera_id=ANY(%s)""",
                (started + step, step, ["north-gate", "loading-bay"]),
            )


if __name__ == "__main__":
    main()
