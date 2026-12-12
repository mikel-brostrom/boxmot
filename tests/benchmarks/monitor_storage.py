"""Measure monitor storage with real ByteTrack updates and synthetic camera pixels.

Run as ``uv run --no-sync python -m tests.benchmarks.monitor_storage --help``.
Use an isolated PostgreSQL database whose name starts with ``boxmot_bench_``.
The optional SQLite comparison loads a separately saved source snapshot; no
legacy storage implementation is bundled with the product or this harness.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import platform
import re
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from uuid import uuid4

import cv2
import numpy as np
import psutil
from boxmot_platform.attributes.database import connect, upgrade_database
from boxmot_platform.attributes.spool import AttributeSpool
from boxmot_platform.attributes.streams import CameraLease
from boxmot_platform.engine.config.monitor import PreviewConfig

from boxmot.attributes.config import AttributeConfig
from boxmot.attributes.models import AttributeSample
from boxmot.trackers.bytetrack.tracker import ByteTrack


class Measurements:
    """Collect bounded timing series and sanitized failure counts across threads."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.times: dict[str, list[float]] = defaultdict(list)
        self.counts: Counter = Counter()
        self.errors: Counter = Counter()
        self.window_started = 0.0

    def record(self, name: str, started: float) -> None:
        """Record elapsed milliseconds without logging payloads or credentials."""
        with self.lock:
            if started >= self.window_started:
                self.times[name].append((time.perf_counter() - started) * 1000)

    def reset(self) -> None:
        """Begin the measured window after both backends receive identical warmup."""
        with self.lock:
            self.times.clear()
            self.counts.clear()
            self.errors.clear()
            self.window_started = time.perf_counter()

    def count(self, name: str, value: int = 1) -> None:
        """Increment one shared operation counter."""
        with self.lock:
            self.counts[name] += value

    def error(self, phase: str, error: Exception) -> None:
        """Keep exception types only; database messages can expose credentials."""
        with self.lock:
            self.errors[f"{phase}:{type(error).__name__}"] += 1

    def summary(self) -> dict[str, Any]:
        """Return distributions while keeping the artifact compact."""
        with self.lock:
            latencies = {}
            for name, values in self.times.items():
                percentiles = np.percentile(values, [50, 95, 99])
                latencies[name] = {
                    "count": len(values),
                    "p50": float(percentiles[0]),
                    "p95": float(percentiles[1]),
                    "p99": float(percentiles[2]),
                    "max": max(values),
                }
            return {"counts": dict(self.counts), "errors": dict(self.errors), "latency_ms": latencies}


def scenario_config(name: str) -> tuple[int, PreviewConfig]:
    """Use realistic sampling and a separate scenario that forces both expiry caps."""
    if name == "normal":
        return 2, PreviewConfig(enabled=True, fps=1, width=640, crop_max_bytes=1024**2)
    if name == "pressure":
        return 8, PreviewConfig(
            enabled=True, fps=5, width=640, max_frames=120, max_bytes=8 * 1024**2, crop_max_bytes=1024**2
        )
    return 2, PreviewConfig(
        enabled=True,
        fps=5,
        width=640,
        retention_seconds=3,
        max_frames=8,
        max_bytes=256 * 1024,
        crop_retention_seconds=2,
        crop_max_bytes=24 * 1024,
    )


def synthetic_inputs() -> tuple[np.ndarray, np.ndarray]:
    """Create deterministic textured pixels and twenty disjoint person detections."""
    y, x = np.indices((480, 640))
    rng = np.random.default_rng(20261124)
    channels = np.stack((x // 3 + y // 4, y // 2, x // 2), axis=2)
    image = ((channels + rng.integers(0, 24, (480, 640, 3))) % 256).astype(np.uint8)
    detections = []
    for index in range(20):
        left, top = 20 + index % 5 * 120, 12 + index // 5 * 112
        detections.append([left, top, left + 65, top + 90, 0.95, 0])
    return image, np.array(detections, dtype=np.float64)


def load_sqlite_archive(path: Path) -> type:
    """Load an explicitly supplied prior implementation only for comparison."""
    spec = importlib.util.spec_from_file_location("boxmot_sqlite_benchmark_snapshot", path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load the SQLite comparison snapshot.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PreviewArchive


def database_snapshot(db: Any, cameras: list[str]) -> dict[str, Any]:
    """Read isolated database storage plus explicitly cluster-wide WAL counters."""
    size = db.execute(
        "SELECT pg_database_size(current_database()) AS bytes,pg_current_wal_lsn()::text AS lsn"
    ).fetchone()
    logical = db.execute(
        """SELECT
        (SELECT COALESCE(sum(size),0) FROM boxmot_attributes.frames WHERE camera_id=ANY(%s)) AS frame_bytes,
        (SELECT COALESCE(sum(size),0) FROM boxmot_attributes.retained_crops WHERE camera_id=ANY(%s)) AS crop_bytes,
        (SELECT count(*) FROM boxmot_attributes.events e JOIN boxmot_attributes.runs r USING(run_id)
          WHERE r.camera_id=ANY(%s)) AS events""",
        (cameras, cameras, cameras),
    ).fetchone()
    counters = db.execute(
        """SELECT tup_inserted,tup_updated,tup_deleted,xact_commit,deadlocks,temp_bytes
        FROM pg_stat_database WHERE datname=current_database()"""
    ).fetchone()
    return {
        "database_bytes": int(size["bytes"]),
        "wal_lsn": size["lsn"],
        **{key: int(value) for key, value in logical.items()},
        "database_counters": {key: int(value) for key, value in counters.items()},
    }


def memory_snapshot() -> dict[str, int | float]:
    """Measure client process resources and host pressure; no server CPU is inferred."""
    process = psutil.Process()
    cpu, swap = process.cpu_times(), psutil.swap_memory()
    own_swap = 0
    if Path("/proc/self/status").exists():
        match = re.search(r"^VmSwap:\s+(\d+)\s+kB$", Path("/proc/self/status").read_text(), re.MULTILINE)
        own_swap = int(match[1]) * 1024 if match else 0
    return {
        "process_rss_bytes": process.memory_info().rss,
        "process_swap_bytes": own_swap,
        "process_cpu_seconds": cpu.user + cpu.system,
        "host_available_bytes": psutil.virtual_memory().available,
        "host_swap_used_bytes": swap.used,
        "host_swap_in_bytes": swap.sin,
        "host_swap_out_bytes": swap.sout,
    }


def source_hashes() -> dict[str, str]:
    """Record exact measured source versions even when the workspace is uncommitted."""
    paths = [
        Path(__file__),
        Path("platform/boxmot_platform/engine/streaming/preview.py"),
        Path("platform/boxmot_platform/engine/monitoring/archive.py"),
        Path("platform/boxmot_platform/attributes/evidence.py"),
        Path("platform/boxmot_platform/attributes/spool.py"),
    ]
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths if path.exists()}


class CameraWorkload:
    """Run tracking, archive reads, and actual durable crop jobs concurrently."""

    def __init__(self, camera: str, archive: Any, reader: Any, spool: AttributeSpool, metrics: Measurements) -> None:
        self.camera, self.archive, self.reader, self.spool, self.metrics = camera, archive, reader, spool, metrics
        self.latest_lock = threading.Lock()
        self.latest: dict[str, Any] | None = None
        self.last_crop: dict[str, Any] | None = None
        self.track = ByteTrack()
        self.active_writes = 0
        self.successful_writes = 0
        original = archive.add_frame

        def timed_write(metadata: dict[str, Any], image: bytes) -> str | None:
            self.active_writes += 1
            started = time.perf_counter()
            try:
                identity = original(metadata, image)
                self.metrics.record("frame_write", started)
                # The old SQLite writer returns an ID even when an oversized
                # payload is rejected. Count only payloads inside its byte cap.
                size = len(json.dumps({**metadata, "id": identity}, separators=(",", ":")).encode()) + len(image)
                if identity is not None and size <= min(archive.config.max_bytes, 4 * 1024**2):
                    self.successful_writes += 1
                    self.metrics.count("frame_commits")
                return identity
            except Exception as error:
                self.metrics.error("frame_write", error)
                raise
            finally:
                self.active_writes -= 1

        archive.add_frame = timed_write

    def produce(self, stop: threading.Event, image: np.ndarray, template: np.ndarray) -> None:
        """Drive actual ByteTrack at ten updates/second without a detector or VLM."""
        index, deadline = 0, time.monotonic()
        while not stop.is_set():
            started = time.perf_counter()
            try:
                detections = template.copy()
                detections[:, [0, 2]] += index % 10
                tracked = self.track.update(detections, image)
                self.metrics.record("tracker_update", started)
                self.metrics.count("tracker_updates")
                metadata = {
                    "camera_id": self.camera,
                    "session_id": self.spool.run_id,
                    "generation": 0,
                    "frame_index": index,
                    "sample_id": f"{self.spool.run_id}:{index}",
                    "timestamp_s": index / 10,
                    "captured_at_unix_s": time.time(),
                    "timestamp_source": "capture",
                    "width": image.shape[1],
                    "height": image.shape[0],
                    "tracks": [
                        {
                            "track_id": int(row[4]),
                            "class_id": 0,
                            "class_name": "person",
                            "geometry_mode": "aabb",
                            "geometry": row[:4].tolist(),
                            "score": float(row[5]),
                        }
                        for row in tracked
                    ],
                }
                with self.latest_lock:
                    self.latest = metadata
                eligible = time.monotonic() >= self.archive._next
                submit_start = time.perf_counter()
                self.archive.submit(image, metadata)
                self.metrics.record("frame_submit", submit_start)
                self.metrics.count("frame_submissions")
                if eligible:
                    self.metrics.record("sampled_frame_submit", submit_start)
                    self.metrics.count("sampled_frame_submissions")
            except Exception as error:
                self.metrics.error("producer", error)
            index += 1
            deadline += 0.1
            if deadline < time.monotonic():
                self.metrics.count("tracker_deadline_misses")
                deadline = time.monotonic()
            stop.wait(max(0, deadline - time.monotonic()))

    def crop_jobs(self, stop: threading.Event, image: np.ndarray, *, sqlite: bool) -> None:
        """Commit one real attribute job per second, substituting model output only."""
        step, deadline = 0, time.monotonic()
        while not stop.is_set():
            with self.latest_lock:
                metadata = self.latest
            if metadata is not None and metadata["tracks"]:
                started = time.perf_counter()
                try:
                    track = metadata["tracks"][0]
                    x1, y1, x2, y2 = np.round(track["geometry"]).astype(int)
                    ok, encoded = cv2.imencode(".jpg", image[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if not ok:
                        raise ValueError("Synthetic crop encoding failed.")
                    jpeg = encoded.tobytes()
                    sample = AttributeSample(metadata["sample_id"], metadata["frame_index"], metadata["timestamp_s"])
                    with self.spool.transaction():
                        self.spool.observe(0, self.camera, track["track_id"], 0, step, sample)
                        self.spool.append(0, track["track_id"], step, sample, jpeg)
                    job = self.spool.claim()
                    if job is None:
                        raise RuntimeError("Benchmark job was not claimable.")
                    commit_start = time.perf_counter()
                    result = self.spool.complete(job, values={"upper_body_clothing": "blue shirt"})
                    self.metrics.record("crop_completion", commit_start)
                    if result is None:
                        raise RuntimeError("Benchmark crop job was cancelled.")
                    self.metrics.count("crop_completions")
                    if sqlite:
                        self.archive.observe_crops(result, job.images)
                        self.archive.observe_event(
                            {**result.to_dict(), "session_id": result.run_id, "event_id": f"{result.run_id}:{step}"}
                        )
                    self.spool.poll(10)
                    with self.latest_lock:
                        self.last_crop = {
                            "session": result.run_id,
                            "generation": 0,
                            "track": result.track_id,
                            "sample": sample.sample_id,
                            "jpeg": jpeg,
                        }
                    self.metrics.record("crop_job", started)
                except Exception as error:
                    self.metrics.error("crop_job", error)
            step += 1
            deadline += 1
            stop.wait(max(0, deadline - time.monotonic()))

    def read(self, path: str) -> dict[str, Any]:
        """Use each backend's real viewer read path."""
        return self.archive.read(path) if self.reader is None else self.reader.read(self.camera, path)

    def view(self, stop: threading.Event) -> None:
        """Issue five viewer reads/second/camera, including scoped evidence queries."""
        index, deadline = 0, time.monotonic()
        while not stop.is_set():
            with self.latest_lock:
                crop = self.last_crop
                metadata = self.latest
            route = "frame" if index % 10 < 6 else "status" if index % 10 == 6 else "search"
            query = ""
            if route == "search":
                track_id = metadata["tracks"][0]["track_id"] if metadata and metadata["tracks"] else 0
                query = urlencode({"session": self.spool.run_id, "generation": 0, "track": track_id})
            if index % 10 == 9 and crop is not None:
                route, query = "crops", urlencode({key: value for key, value in crop.items() if key != "jpeg"})
            started = time.perf_counter()
            try:
                response = self.read(f"/viewer/{route}?{query}")
                self.metrics.record(f"read_{route}", started)
                self.metrics.record("read_all", started)
                self.metrics.count("viewer_reads")
                if route == "crops" and response["crops"]:
                    actual = base64.b64decode(response["crops"][0]["image"].split(",", 1)[1])
                    if actual != crop["jpeg"]:
                        raise ValueError("Retained JPEG does not match the completed job.")
                    self.metrics.count("exact_crop_checks")
            except Exception as error:
                self.metrics.error(f"read_{route}", error)
            index += 1
            deadline += 0.2
            if deadline < time.monotonic():
                self.metrics.count("viewer_deadline_misses")
                deadline = time.monotonic()
            stop.wait(max(0, deadline - time.monotonic()))

    def flush(self) -> bool:
        """Drain writes after producers stop, including the saved SQLite writer."""
        if hasattr(self.archive, "flush"):
            return self.archive.flush(timeout=15)
        deadline, quiet = time.monotonic() + 15, None
        while time.monotonic() < deadline:
            empty = all(getattr(self.archive, name).empty() for name in ("_frames", "_events", "_crops"))
            if empty and self.active_writes == 0:
                quiet = quiet or time.monotonic()
                if time.monotonic() - quiet >= 0.3:
                    return True
            else:
                quiet = None
            time.sleep(0.02)
        return False


def run(options: argparse.Namespace) -> dict[str, Any]:
    """Run one scenario with isolated identities, real transactions, and bounded files."""
    from threadpoolctl import threadpool_limits

    count, config = scenario_config(options.scenario)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"bench-{uuid4().hex[:6]}"
    cameras = [f"{prefix}-{index}" for index in range(count)]
    db = connect(options.database_url_env)
    database = db.execute("SELECT current_database() AS name").fetchone()["name"]
    if not database.startswith("boxmot_bench_") and not re.fullmatch(r"boxmot_consolidation_load_[0-9a-f]+", database):
        db.close()
        raise ValueError("Use an explicitly named isolated BoxMOT benchmark database.")
    upgrade_database(options.database_url_env)
    if options.backend == "sqlite":
        archive_class = load_sqlite_archive(options.sqlite_baseline)
        reader = None
    else:
        from boxmot_platform.engine.monitoring.archive import EvidenceReader
        from boxmot_platform.engine.streaming.preview import PreviewArchive

        archive_class = PreviewArchive
        reader = EvidenceReader(options.database_url_env)
    metrics, stop = Measurements(), threading.Event()
    leases, workloads, threads = [], [], []
    image, detections = synthetic_inputs()
    memory_samples = []
    started = time.perf_counter()
    try:
        for camera in cameras:
            archive = archive_class(
                options.output.parent / f"{camera}.sqlite3" if reader is None else options.database_url_env,
                config,
                camera,
            )
            lease = CameraLease(camera, options.database_url_env)
            leases.append(lease)
            attributes = AttributeConfig(
                model="benchmark-no-model",
                prompt="Synthetic attributes.",
                schema={"type": "object"},
                batch_size=1,
            )
            spool = AttributeSpool(
                attributes, uuid4().hex, ownership=lease, database_url_env=options.database_url_env,
            )
            workloads.append(CameraWorkload(camera, archive, reader, spool, metrics))
        code_before = source_hashes()
        with threadpool_limits(limits=1):
            for workload in workloads:
                targets = [
                    (workload.produce, (stop, image, detections), {}),
                    (workload.crop_jobs, (stop, image), {"sqlite": reader is None}),
                    (workload.view, (stop,), {}),
                ]
                for target, args, kwargs in targets:
                    thread = threading.Thread(target=target, args=args, kwargs=kwargs, daemon=True)
                    threads.append(thread)
                    thread.start()
            warmup_started = time.perf_counter()
            while time.perf_counter() - warmup_started < options.warmup:
                stop.wait(min(0.5, max(0, options.warmup - (time.perf_counter() - warmup_started))))
            warmup = metrics.summary()
            before = {"database": database_snapshot(db, cameras), "resources": memory_snapshot()}
            memory_samples.append(before["resources"])
            writer_before = {
                w.camera: {
                    "committed": getattr(w.archive, "committed", w.successful_writes),
                    "dropped": w.archive.dropped,
                    "failures": w.archive.failures,
                }
                for w in workloads
            }
            metrics.reset()
            started = time.perf_counter()
            while time.perf_counter() - started < options.duration:
                memory_samples.append(memory_snapshot())
                stop.wait(min(0.5, max(0, options.duration - (time.perf_counter() - started))))
            stop.set()
            for thread in threads:
                thread.join(timeout=20)
            running = sum(thread.is_alive() for thread in threads)
            if running:
                raise RuntimeError(f"{running} benchmark threads did not stop.")
            drained = all([workload.flush() for workload in workloads])
        elapsed = time.perf_counter() - started
        statuses = {workload.camera: workload.read("/viewer/status") for workload in workloads}
        after = {"database": database_snapshot(db, cameras), "resources": memory_snapshot()}
        wal = db.execute(
            "SELECT pg_wal_lsn_diff(%s::pg_lsn,%s::pg_lsn) AS bytes",
            (after["database"]["wal_lsn"], before["database"]["wal_lsn"]),
        ).fetchone()["bytes"]
        result = {
            "schema_version": 1,
            "backend": options.backend,
            "scenario": options.scenario,
            "started_unix_s": time.time() - elapsed,
            "duration_requested_s": options.duration,
            "warmup_seconds": options.warmup,
            "warmup": warmup,
            "duration_with_drain_s": elapsed,
            "camera_count": count,
            "tracker_input_fps_per_camera": 10,
            "viewer_reads_per_second_per_camera": 5,
            "crop_jobs_per_second_per_camera": 1,
            "detections_per_frame": len(detections),
            "config": asdict(config),
            "pixels_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "topology": options.topology,
            "database_server_version": db.info.server_version,
            "source_sha256": code_before,
            "source_changed_during_run": source_hashes() != code_before,
            "database_name": database,
            "before": before,
            "after": after,
            "wal_bytes_delta_cluster_wide": int(wal),
            "database_growth_bytes": after["database"]["database_bytes"] - before["database"]["database_bytes"],
            "database_counter_deltas": {
                key: after["database"]["database_counters"][key] - value
                for key, value in before["database"]["database_counters"].items()
            },
            "peak_client_rss_bytes": max(row["process_rss_bytes"] for row in memory_samples),
            "peak_client_swap_bytes": max(row["process_swap_bytes"] for row in memory_samples),
            "minimum_host_available_bytes": min(row["host_available_bytes"] for row in memory_samples),
            "client_cpu_percent_one_core": 100
            * (after["resources"]["process_cpu_seconds"] - before["resources"]["process_cpu_seconds"])
            / elapsed,
            "drained": drained,
            "camera_status": statuses,
            "writer_counters": {
                w.camera: {
                    "committed": getattr(w.archive, "committed", w.successful_writes)
                    - writer_before[w.camera]["committed"],
                    "dropped": w.archive.dropped - writer_before[w.camera]["dropped"],
                    "failures": w.archive.failures - writer_before[w.camera]["failures"],
                }
                for w in workloads
            },
            **metrics.summary(),
            "limits": [
                "Synthetic images and detections; no detector or VLM inference is included.",
                "Tracker latency covers real Python ByteTrack; this is not end-to-end model FPS.",
                "PostgreSQL WAL counters are cluster-wide and may include concurrent databases.",
                "RSS and CPU describe this benchmark client; PostgreSQL server resources are separate.",
            ],
        }
        commits = result["counts"].get("frame_commits", 0)
        result["frame_commits_per_second"] = commits / options.duration
        if reader is None:
            result["sqlite_snapshot_sha256"] = hashlib.sha256(options.sqlite_baseline.read_bytes()).hexdigest()
            result["sqlite_disk_bytes"] = sum(path.stat().st_size for path in options.output.parent.glob(f"{prefix}*"))
        return result
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=5)
        for workload in workloads:
            workload.archive.close()
            workload.spool.close()
        for lease in leases:
            lease.close()
        if reader is not None:
            reader.close()
        db.close()


def main() -> None:
    """Expose reproducible scenarios without loading models or reading a camera."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("sqlite", "postgres"), required=True)
    parser.add_argument("--scenario", choices=("normal", "pressure", "retention"), required=True)
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--warmup", type=float, default=5)
    parser.add_argument("--database-url-env", default="BOXMOT_BENCH_DATABASE_URL")
    parser.add_argument("--sqlite-baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--topology", default="host client to Minikube PostgreSQL through kubectl port-forward")
    options = parser.parse_args()
    if not 1 <= options.duration <= 3600:
        parser.error("--duration must be between 1 and 3600 seconds.")
    if not 0 <= options.warmup <= 120:
        parser.error("--warmup must be between 0 and 120 seconds.")
    if options.backend == "sqlite" and (options.sqlite_baseline is None or not options.sqlite_baseline.is_file()):
        parser.error("--backend sqlite requires an existing --sqlite-baseline snapshot.")
    result = run(options)
    options.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "output": str(options.output),
                "errors": result["errors"],
                "frames_per_second": result["frame_commits_per_second"],
                "drained": result["drained"],
            }
        )
    )
    if result["errors"] or not result["drained"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
