"""Reproducible metadata-only cross-camera throughput and identity checks.

Run as ``python -m tests.benchmarks.association --help`` from the repository.
PostgreSQL mode requires an isolated database named ``boxmot_association_*``.
It publishes each synthetic time step concurrently across camera connections,
then drains the real worker before the next step; it is an accelerated batch
capacity measurement, not a real-time video or camera synchronization test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import psutil

from boxmot_platform.association.engine import AssociationEngine


def scene(camera_count: int, token: str) -> dict[str, Any]:
    """Create known metre mappings for shifted views of the same flat floor."""
    cameras, reports = [], []
    for index in range(camera_count):
        name = f"bench-{token}-{index:02d}"
        offset = index * 0.5
        cameras.append(
            {
                "camera_id": name,
                "capture": {"width": 1600, "height": 1200},
                "region": [[0, 0], [1599, 0], [1599, 1199], [0, 1199]],
                "lens": None,
            }
        )
        reports.append(
            {"camera_id": name, "accepted": True, "image_to_ground": [[0.1, 0, -offset], [0, 0.1, 0], [0, 0, 1]]}
        )
    return {
        "group_id": f"bench-{token}",
        "version_id": f"bench-version-{token}",
        "epoch": 1,
        "document": {"cameras": cameras},
        "report": {"accepted": True, "cameras": reports},
    }


def observations(calibration: dict[str, Any], people: int, fps: int, seconds: int, seed: int) -> list[list[dict]]:
    """Generate separated moving people with controlled spatial and clock jitter."""
    rng = np.random.default_rng(seed)
    origin = time.time() - seconds - 2
    batches = []
    for sequence in range(seconds * fps):
        relative = sequence / fps
        batch = []
        for index, camera in enumerate(calibration["document"]["cameras"]):
            tracks = []
            for person in range(people):
                # Four metre separation makes truth unambiguous. Per-view
                # noise is 3 cm; common speed is at most 0.3 m/s.
                x = 10 + (person % 10) * 4 + relative * 0.2 + rng.normal(0, 0.03)
                y = 10 + (person // 10) * 4 + 0.1 * np.sin(relative) + rng.normal(0, 0.03)
                px, py = float((x + index * 0.5) * 10), float(y * 10)
                tracks.append(
                    {
                        "track_id": person + 1,
                        "class_id": 0,
                        "confidence": 0.95,
                        "geometry_mode": "aabb",
                        "geometry": [px - 4, py - 20, px + 4, py],
                    }
                )
            batch.append(
                {
                    "camera_id": camera["camera_id"],
                    "session_id": f"session-{camera['camera_id']}",
                    "generation": 1,
                    "sequence": sequence,
                    "observed_at": origin + relative + rng.normal(0, 0.005),
                    "timestamp_s": relative,
                    "clock_source": "decoder_receipt",
                    "timing_uncertainty_s": 0.02,
                    "width": 1600,
                    "height": 1200,
                    "tracks": tracks,
                }
            )
        batches.append(batch)
    return batches


def distribution(values: list[float]) -> dict[str, float | int]:
    """Compact measured latency distribution, in milliseconds."""
    if not values:
        return {"count": 0}
    quantiles = np.percentile(values, [50, 95, 99])
    return {
        "count": len(values),
        "p50_ms": float(quantiles[0]),
        "p95_ms": float(quantiles[1]),
        "p99_ms": float(quantiles[2]),
        "max_ms": max(values),
    }


def correctness(assignments: list[dict], cameras: int, people: int) -> dict[str, Any]:
    """Count fragmentation and false merges against the authored person IDs."""
    by_person: dict[int, set[str]] = defaultdict(set)
    by_global: dict[str, set[int]] = defaultdict(set)
    by_camera: dict[tuple[str, str], set[int]] = defaultdict(set)
    for assignment in assignments:
        identity, global_id = assignment["track_id"], assignment["global_id"]
        by_person[identity].add(global_id)
        by_global[global_id].add(identity)
        by_camera[(assignment["camera_id"], global_id)].add(identity)
    return {
        "expected_local_assignments": cameras * people,
        "local_assignments": len(assignments),
        "expected_global_ids": people,
        "global_ids": len(by_global),
        "fragmented_people": sum(len(ids) != 1 for ids in by_person.values()),
        "false_merged_global_ids": sum(len(ids) > 1 for ids in by_global.values()),
        "same_camera_conflicts": sum(len(ids) > 1 for ids in by_camera.values()),
        "passed": len(assignments) == cameras * people
        and len(by_person) == people
        and all(len(ids) == 1 for ids in by_person.values())
        and all(len(ids) == 1 for ids in by_global.values()),
    }


def algorithm_case(calibration: dict, batches: list[list[dict]]) -> dict[str, Any]:
    """Measure pure association, duplicates, state serialization and restart."""
    state: dict = {}
    engine = AssociationEngine()
    latest = {}
    totals: Counter = Counter()
    latencies = []
    for index, batch in enumerate(batches):
        if index == len(batches) // 2:
            state = json.loads(json.dumps(state, allow_nan=False))
            engine = AssociationEngine()
        # Retrying an already seen frame exercises deduplication before and
        # after restart without changing the unique workload.
        inputs = [*batch, batch[0]]
        if index == len(batches) // 2:
            inputs.append(batches[index - 1][0])
        started = time.perf_counter()
        state, assignments, metrics = engine.process(state, inputs, calibration)
        latencies.append((time.perf_counter() - started) * 1000)
        totals.update({key: value for key, value in metrics.items() if key not in {"active_locals", "pending_locals"}})
        for item in assignments:
            latest[(item["camera_id"], item["track_id"])] = item
    return {
        "batch": distribution(latencies),
        "timed_seconds": sum(latencies) / 1000,
        "metrics": dict(totals),
        "state_bytes": len(json.dumps(state).encode()),
        "restart_performed": True,
        "assignments": list(latest.values()),
    }


def postgres_case(calibration: dict, batches: list[list[dict]], env_name: str) -> dict[str, Any]:
    """Publish and drain the production fenced queue in a dedicated database."""
    from boxmot_platform.attributes.database import connect, ensure_schema
    from boxmot_platform.attributes.streams import CameraLease
    from boxmot_platform.engine.association.store import AssociationStore, AssociationWorker
    from boxmot_platform.engine.config.association import AssociationConfig

    db = connect(env_name)
    database = db.execute("SELECT current_database() AS name").fetchone()["name"]
    if not database.startswith("boxmot_association_"):
        db.close()
        raise ValueError("PostgreSQL benchmark requires an isolated boxmot_association_* database.")
    ensure_schema(db)
    if db.execute("SELECT count(*) AS n FROM boxmot_attributes.calibration_groups").fetchone()["n"]:
        db.close()
        raise ValueError("The benchmark database must have no existing calibration groups.")
    config = AssociationConfig(database_url_env=env_name, reorder_delay_s=0, max_lag_s=3600, batch_size=128)
    group, version = calibration["group_id"], calibration["version_id"]
    cameras = [camera["camera_id"] for camera in calibration["document"]["cameras"]]
    stores, leases = {}, {}
    worker = None
    publish_latencies, worker_latencies, round_latencies = [], [], []
    totals: Counter = Counter()
    queue_peak = 0
    limits = {"max_queue_rows": 10000, "max_queue_bytes": 16 * 1024 * 1024, "max_lag_s": 3600}
    assignments = []
    queue_remaining = -1
    before_size = int(db.execute("SELECT pg_database_size(current_database()) AS n").fetchone()["n"])
    try:
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_groups(id,name,camera_ids) VALUES (%s,'benchmark',%s::jsonb)",
            (group, json.dumps(cameras)),
        )
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_versions(id,group_id,label,status,document,report) "
            "VALUES (%s,%s,'synthetic benchmark','valid',%s::jsonb,%s::jsonb)",
            (version, group, json.dumps(calibration["document"]), json.dumps(calibration["report"])),
        )
        db.execute("UPDATE boxmot_attributes.calibration_groups SET active_version=%s WHERE id=%s", (version, group))
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_history(group_id,version_id,action) VALUES (%s,%s,'activate')",
            (group, version),
        )
        for camera in cameras:
            leases[camera] = CameraLease(camera, env_name)
            db.execute(
                "INSERT INTO boxmot_attributes.runs(run_id,model,backend,camera_id,owner_id,epoch) "
                "VALUES (%s,'benchmark','vllm',%s,%s,%s)",
                (f"session-{camera}", camera, leases[camera].owner_id, leases[camera].epoch),
            )
            stores[camera] = AssociationStore(env_name)
        worker = AssociationWorker(config)

        def publish(item: dict) -> tuple[dict, float]:
            started = time.perf_counter()
            outcome = stores[item["camera_id"]].publish(item, ownership=leases[item["camera_id"]], limits=limits)
            return outcome, (time.perf_counter() - started) * 1000

        with ThreadPoolExecutor(max_workers=len(cameras)) as pool:
            for index, batch in enumerate(batches):
                if index == len(batches) // 2:
                    worker.close()
                    worker = AssociationWorker(config)
                    replay, _ = publish(batches[index - 1][0])
                    totals[f"restart_replay_{replay['reason']}"] += 1
                started_round = time.perf_counter()
                for outcome, elapsed in pool.map(publish, batch):
                    publish_latencies.append(elapsed)
                    totals["queued"] += outcome["queued"]
                    totals["publication_dropped"] += outcome["dropped"]
                duplicate, _ = publish(batch[0])
                totals[f"retry_{duplicate['reason']}"] += 1
                queue_peak = max(
                    queue_peak,
                    db.execute("SELECT count(*) AS n FROM boxmot_attributes.association_observations").fetchone()["n"],
                )
                while True:
                    started = time.perf_counter()
                    metrics = worker.step()
                    worker_latencies.append((time.perf_counter() - started) * 1000)
                    totals.update(
                        {
                            key: value
                            for key, value in metrics.items()
                            if type(value) in (int, float) and key not in {"groups", "active_locals", "pending_locals"}
                        }
                    )
                    remaining = db.execute(
                        "SELECT count(*) AS n FROM boxmot_attributes.association_observations"
                    ).fetchone()["n"]
                    if not remaining:
                        break
                    if metrics.get("processed", 0) == 0:
                        raise RuntimeError("Benchmark worker made no progress while metadata remained queued.")
                round_latencies.append((time.perf_counter() - started_round) * 1000)
        assignments = db.execute(
            "SELECT * FROM boxmot_attributes.association_assignments WHERE group_id=%s", (group,)
        ).fetchall()
        queue_remaining = db.execute("SELECT count(*) AS n FROM boxmot_attributes.association_observations").fetchone()[
            "n"
        ]
        state_bytes = db.execute(
            "SELECT octet_length(state::text) AS n FROM boxmot_attributes.association_states WHERE group_id=%s",
            (group,),
        ).fetchone()["n"]
        after_size = int(db.execute("SELECT pg_database_size(current_database()) AS n").fetchone()["n"])
    finally:
        if worker is not None:
            worker.close()
        for store in stores.values():
            store.close()
        for lease in leases.values():
            lease.close()
        db.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id=%s", (group,))
        db.execute("DELETE FROM boxmot_attributes.runs WHERE camera_id=ANY(%s)", (cameras,))
        db.execute("DELETE FROM boxmot_attributes.camera_leases WHERE camera_id=ANY(%s)", (cameras,))
        db.execute("DELETE FROM boxmot_attributes.association_service")
        db.close()
    return {
        "batch": distribution(round_latencies),
        "publish": distribution(publish_latencies),
        "worker_step": distribution(worker_latencies),
        "timed_seconds": sum(round_latencies) / 1000,
        "metrics": dict(totals),
        "queue_peak": queue_peak,
        "queue_remaining": queue_remaining,
        "state_bytes": state_bytes,
        "database_growth_bytes": after_size - before_size,
        "restart_performed": True,
        "assignments": assignments,
    }


def main() -> None:
    """Write sanitized measurements and fail if authored identities are wrong."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("algorithm", "postgres"), default="algorithm")
    parser.add_argument("--cameras", default="2,8,16")
    parser.add_argument("--people", default="10,50")
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--seconds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.env_file:
        os.environ.update(json.loads(args.env_file.read_text()))
    camera_counts, person_counts = [int(x) for x in args.cameras.split(",")], [int(x) for x in args.people.split(",")]
    if not all(1 <= value <= 16 for value in camera_counts) or not all(1 <= value <= 100 for value in person_counts):
        parser.error("Use 1..16 cameras and 1..100 people.")
    if not 1 <= args.fps <= 30 or not 3 <= args.seconds <= 20:
        parser.error("Use 1..30 FPS and 3..20 seconds of synthetic input.")
    report: dict[str, Any] = {
        "mode": args.mode,
        "seed": args.seed,
        "python": platform.python_version(),
        "measurement": "accelerated metadata batches; camera publishers concurrent within each PostgreSQL batch",
        "postgres_overrides": {"reorder_delay_s": 0, "max_lag_s": 3600, "batch_size": 128},
        "timing_note": "Synthetic timestamps cover a recent past interval; max_lag_s allows accelerated replay.",
        "excludes": ["video capture", "detector", "local tracker", "JPEG archive", "physical calibration accuracy"],
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in (
                "platform/boxmot_platform/association/engine.py",
                "platform/boxmot_platform/calibration/geometry.py",
                "platform/boxmot_platform/engine/association/store.py",
                "tests/benchmarks/association.py",
            )
        },
        "scenarios": [],
    }
    for cameras in camera_counts:
        for people in person_counts:
            calibration = scene(cameras, uuid4().hex[:8])
            batches = observations(calibration, people, args.fps, args.seconds, args.seed)
            measured = (
                algorithm_case(calibration, batches)
                if args.mode == "algorithm"
                else postgres_case(calibration, batches, "BOXMOT_ATTRIBUTES_DATABASE_URL")
            )
            quality = correctness(measured.pop("assignments"), cameras, people)
            frame_count = cameras * len(batches)
            row = {
                "cameras": cameras,
                "people_per_camera": people,
                "input_fps_per_camera": args.fps,
                "synthetic_seconds": args.seconds,
                "frames": frame_count,
                "track_observations": frame_count * people,
                "measured_frames_per_second": frame_count / measured["timed_seconds"],
                "batch_budget_ms": 1000 / args.fps,
                "p95_within_batch_budget": measured["batch"]["p95_ms"] <= 1000 / args.fps,
                "correctness": quality,
                **measured,
            }
            report["scenarios"].append(row)
            print(
                json.dumps(
                    {
                        "mode": args.mode,
                        "cameras": cameras,
                        "people": people,
                        "batch_p95_ms": row["batch"]["p95_ms"],
                        "correctness": quality["passed"],
                    }
                ),
                flush=True,
            )
    report["client_process_rss_bytes"] = psutil.Process().memory_info().rss
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not all(item["correctness"]["passed"] for item in report["scenarios"]):
        raise SystemExit("Synthetic identity correctness check failed; inspect the benchmark artifact.")


if __name__ == "__main__":
    main()
