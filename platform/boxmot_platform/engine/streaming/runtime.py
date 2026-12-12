"""Supervise one camera or recording with fenced tracking and attribute output."""

from __future__ import annotations

import os
import random
import signal
import threading
import time
from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

from boxmot.attributes.config import resolve_attribute_config
from boxmot.engine.tracking.profiling import RuntimeProfiler
from boxmot.engine.tracking.sinks import _json_tracks
from boxmot.engine.tracking.sources import frame_from_bgr
from boxmot.engine.tracking.workflow import build_tracking_pipeline
from boxmot.utils import logger as LOGGER
from boxmot.utils.config import ConfigurationError
from boxmot_platform.attributes.session import create_stream_attribute_enricher
from boxmot_platform.attributes.streams import CameraJournal, CameraLease
from boxmot_platform.engine.config.streams import StreamConfig
from boxmot_platform.engine.streaming.capture import CaptureDisconnected, NetworkCapture, validate_capture_backend
from boxmot_platform.engine.streaming.health import HealthServer, StreamHealth
from boxmot_platform.engine.streaming.outputs import AttributeEventWriter, RotatingJsonl, export_events, prune_outputs
from boxmot_platform.engine.streaming.recordings import CaptureFinished, RecordingCapture
from boxmot_platform.recordings.results import RecordingResults


@contextmanager
def termination(stop: threading.Event) -> Iterator[None]:
    """Signals request cooperative cleanup with a hard twenty-second ceiling."""
    watchdog: threading.Timer | None = None

    def request_stop(_number: int, _frame: Any) -> None:
        nonlocal watchdog
        stop.set()
        if watchdog is None:
            watchdog = threading.Timer(20, os._exit, args=(1,))
            watchdog.daemon = True
            watchdog.start()

    previous = {number: signal.signal(number, request_stop) for number in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        if watchdog is not None:
            watchdog.cancel()
        for number, handler in previous.items():
            signal.signal(number, handler)


def _wait(stop: threading.Event, lease: CameraLease, health: StreamHealth, seconds: float) -> None:
    until = time.monotonic() + seconds
    while not stop.is_set() and time.monotonic() < until:
        lease.check()
        health.heartbeat = time.monotonic()
        stop.wait(min(0.1, max(0, until - time.monotonic())))


def _recording_settings(args: Any, pipeline: Any) -> dict[str, Any]:
    """Retain resolved inference settings without source URLs, credentials or paths."""
    def safe_value(value: Any) -> Any:
        if isinstance(value, (str, Path)):
            # Model identifiers may be local paths or authenticated download URLs.
            text = str(value)
            return (urlsplit(text).path if "://" in text else text).rsplit("/", 1)[-1]
        if isinstance(value, dict):
            return {key: safe_value(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [safe_value(item) for item in value]
        if value is None or type(value) in (bool, int, float):
            return value
        return None

    fields = (
        "detector", "tracker", "reid", "device", "half", "conf", "iou", "imgsz",
        "classes", "geometry", "tracker_backend", "per_class", "variable_dt",
    )
    settings = {key: safe_value(getattr(args, key)) for key in fields if hasattr(args, key)}
    for component in ("detector", "reid"):
        profile = getattr(args, f"{component}_profile", None)
        if profile is not None:
            settings[component] = safe_value(profile)
    for source, target in (
        ("experiment_id", "experiment"),
        ("detector_checkpoint", "detector_checkpoint"),
        ("tracker_config", "tracker_config"),
    ):
        value = getattr(args, source, None)
        if value is not None:
            settings[target] = safe_value(value)
    detector_spec = getattr(getattr(pipeline, "detector", None), "spec", None)
    if detector_spec is not None:
        if getattr(args, "detector_profile", None) is None and detector_spec.artifact is not None:
            settings["detector"] = safe_value(detector_spec.artifact)
        # Capture the component's effective profile values, including values
        # inherited when the corresponding runtime option was left unset.
        options = detector_spec.option_values()
        for source, target in (
            ("confidence", "conf"), ("image_size", "imgsz"), ("classes", "classes"), ("iou", "iou"),
        ):
            if source in options:
                settings[target] = safe_value(options[source])
        settings["device"] = safe_value(detector_spec.device)
    tracker = getattr(pipeline, "tracker", None)
    config = getattr(tracker, "config", None)
    if is_dataclass(config) and not isinstance(config, type):
        settings["tracker_parameters"] = safe_value(asdict(config))
    kalman = getattr(tracker, "kalman_config", None)
    if is_dataclass(kalman) and not isinstance(kalman, type):
        settings["kalman"] = safe_value(kalman.to_dict())
        settings["variable_dt"] = kalman.variable_dt
    return settings


@contextmanager
def _recording_finalization(
    journal: CameraJournal,
    run_id: str | None,
    *,
    completed: bool,
    failure: BaseException | None,
) -> Iterator[None]:
    """Publish completion after cleanup, preserving the original processing error."""
    if run_id is None:
        yield
        return
    try:
        yield
        with journal.transaction() as db:
            RecordingResults.finish(
                db,
                run_id=run_id,
                state="failed" if failure is not None else "completed" if completed else "interrupted",
                error=f"Processing failed ({type(failure).__name__})." if failure is not None else None,
            )
    except BaseException as error:
        try:
            with journal.transaction() as db:
                RecordingResults.finish(
                    db, run_id=run_id, state="failed",
                    error=f"Processing failed ({type(failure or error).__name__}).",
                )
        except Exception:
            # A lost lease forbids writes. The reader reports an orphaned run as
            # interrupted once the lease/session is no longer active.
            LOGGER.warning("Could not finalize recording results after processing stopped.")
        if failure is None:
            raise
        LOGGER.warning("Recording cleanup failed; preserving the original processing error.")


def run_stream(config: StreamConfig) -> None:
    """Own model setup, capture recovery, metadata, and bounded shutdown."""
    recorded = config.source_type == "recording"
    recording_capture = None
    url = ""
    if recorded:
        recording_capture = RecordingCapture(
            config.recordings_root, config.recording_id, max_frame_bytes=config.max_frame_bytes
        )
    else:
        validate_capture_backend(config.capture_backend)
        url = os.environ.get(config.source_url_env, "").strip()
        try:
            parts = urlsplit(url)
            valid = parts.scheme in {"rtsp", "rtsps", "http", "https", "rtmp", "udp", "tcp"} and bool(parts.netloc)
        except ValueError:
            valid = False
        if not valid:
            raise ConfigurationError(f"{config.source_url_env} must contain a network camera URL.")
    attributes = resolve_attribute_config(config.attributes)
    if config.attributes_host is not None:
        attributes = replace(attributes, host=config.attributes_host)
    stop = threading.Event()
    health = StreamHealth(config.ready_timeout_s)
    health.source_type = config.source_type
    if recording_capture is not None:
        health.recording_id = config.recording_id
        health.recording_frame_count = recording_capture.frame_count
        health.recording_duration_s = recording_capture.duration_s
    timings: deque[dict[str, float]] = deque(maxlen=300)
    with termination(stop), ExitStack() as resources:
        server = HealthServer(health, config.health_port)
        resources.callback(server.close)
        lease = CameraLease(config.camera_id, config.database_url_env)
        resources.callback(lease.close)
        live = None
        if config.live.enabled:
            from boxmot_platform.engine.streaming.live import LivePreview

            live = LivePreview(config.live)
            health.live_preview = live
            resources.callback(live.close)
        media = None
        from boxmot_platform.engine.streaming.preview import PreviewArchive, configure_archive

        preview = None
        if config.preview.enabled:
            preview = PreviewArchive(config.database_url_env, config.preview, config.camera_id)
            health.preview = preview
            resources.callback(preview.close)
        else:
            configure_archive(config.database_url_env, config.preview, config.camera_id)

        association = None
        if config.association.enabled:
            from boxmot_platform.engine.streaming.association import AssociationPublisher

            association = AssociationPublisher(config.database_url_env, config.association, lease)
            health.association = association
            resources.callback(association.close)

        incidents = None
        if config.incidents.enabled:
            from boxmot_platform.engine.incidents.runtime import IncidentRecorder

            incidents = IncidentRecorder(
                config.database_url_env, config.incidents, lease, **({"recording": True} if recorded else {})
            )
            health.incidents = incidents
            resources.callback(incidents.close)
        else:
            from boxmot_platform.engine.incidents.store import IncidentStore

            incident_store = IncidentStore(config.database_url_env)
            try:
                incident_store.configure(config.camera_id, config.incidents, ownership=lease)
            finally:
                incident_store.close()

        def observe_event(event: dict[str, Any]) -> None:
            """Keep monitoring evidence separate from durable export acknowledgment."""
            health.observe_attribute_event(event)

        journal = CameraJournal(lease)
        resources.callback(journal.close)
        if config.media.enabled:
            from boxmot_platform.engine.streaming.media import MediaSource

            media = MediaSource(config.media, config.camera_id, url, lease, transaction=journal.transaction)
            resources.callback(media.close)
        health.owned = True
        health.ownership_lost = lease.lost
        if recorded and config.processing_generation is not None:
            # A Kubernetes restart is not a new processing request. Retained
            # results remain authoritative even after attribute history expires.
            with journal.transaction() as db:
                saved = RecordingResults.completed(
                    db, camera_id=config.camera_id, recording_id=config.recording_id,
                    processing_generation=config.processing_generation,
                )
            if saved is not None:
                health.initialized = True
                health.source_state = "completed"
                health.frames = health.received_frames = saved["processed_frames"]
                health.recording_position_s = (saved["processed_frames"] - 1) / saved["fps"]
                try:
                    while not stop.is_set():
                        _wait(stop, lease, health, 0.5)
                finally:
                    recording_capture.close()
                    health.stopping = True
                    health.owned = False
                return
        profiler = RuntimeProfiler()
        pipeline_options = {}
        if config.association.enabled and config.association.include_embeddings:
            from boxmot.pipelines.perception import PipelineOutputs

            pipeline_options["outputs"] = PipelineOutputs(embeddings=True)
        tracking_args = config.tracking_args()
        materialized = None
        if recording_capture is not None and recording_capture.materialization is not None:
            from boxmot_platform.engine.streaming.materializations import MaterializedReplay

            materialized = MaterializedReplay(
                config.materializations_root, recording_capture, tracking_args,
                profiler=profiler, **pipeline_options,
            )
            resources.callback(materialized.close)
            pipeline = materialized.pipeline
        else:
            pipeline = build_tracking_pipeline(tracking_args, profiler=profiler, **pipeline_options)
        health.initialized = True
        delay = min(1.0, config.reconnect_max_s)
        last_maintenance = last_report = last_metrics = 0.0
        camera_directory = config.output_dir / config.camera_id
        replay = AttributeEventWriter(
            camera_directory, max_bytes=config.rotation_bytes, max_seconds=config.rotation_seconds
        )
        resources.callback(replay.close)
        try:
            while not stop.is_set():
                lease.check()
                health.heartbeat = time.monotonic()
                export_events(journal, replay, on_export=observe_event)
                capture_url = url
                if media is not None:
                    try:
                        capture_url = media.prepare()
                    except ConnectionError:
                        health.connected = False
                        stop.wait(delay)
                        delay = min(config.reconnect_max_s, delay * 2)
                        continue
                capture = recording_capture if recorded else NetworkCapture(
                    capture_url,
                    config.capture_timeout_s,
                    max_frame_bytes=config.max_frame_bytes,
                    timestamp_source=config.timestamp_source,
                    rtsp_transport=config.rtsp_transport,
                    decoder_buffering=config.decoder_buffering,
                    backend=config.capture_backend,
                )
                enricher = None
                tracks = None
                previous_index = -1
                previous_processed_at = None
                healthy_since = time.monotonic()
                finished = False
                result_run_id = None
                failure = None
                try:
                    while not stop.is_set():
                        lease.check()
                        health.heartbeat = time.monotonic()
                        if recorded and incidents is not None:
                            while not stop.is_set() and not incidents.snapshot()["rules_ready"]:
                                health.source_state = "waiting_for_rules"
                                _wait(stop, lease, health, 0.1)
                            if stop.is_set():
                                break
                        captured = capture.next()
                        if stop.is_set():
                            break
                        if captured is None:
                            export_events(journal, replay, on_export=observe_event)
                            continue
                        health.connected = True
                        health.source_state = "processing" if recorded else "live"
                        health.received_frames += max(1, captured.index - previous_index)
                        health.dropped_frames += max(0, captured.index - previous_index - 1)
                        previous_index = captured.index
                        if enricher is None:
                            enricher = create_stream_attribute_enricher(
                                attributes,
                                ownership=lease,
                                max_pending_jobs=config.max_pending_jobs,
                                max_crop_bytes=config.max_crop_bytes,
                            )
                            pipeline.attributes = enricher
                            pipeline.reset()
                            if recorded:
                                settings = _recording_settings(tracking_args, pipeline)
                                if materialized is not None:
                                    if "experiment" in settings:
                                        settings["tracker_experiment"] = settings.pop("experiment")
                                    settings.update(materialized.settings())
                                    settings.pop("detector_checkpoint", None)
                                    settings.pop("half", None)
                                if config.processing_generation is not None:
                                    settings["processing_generation"] = config.processing_generation
                                with journal.transaction() as db:
                                    RecordingResults.begin(
                                        db, run_id=enricher.run_id, camera_id=config.camera_id,
                                        recording_id=config.recording_id,
                                        manifest={
                                            "frame_count": capture.frame_count, "fps": capture.fps,
                                            "width": capture.width, "height": capture.height,
                                            "duration_s": capture.duration_s,
                                        },
                                        settings=settings,
                                    )
                                result_run_id = enricher.run_id
                            directory = camera_directory / enricher.run_id
                            tracks = RotatingJsonl(
                                directory,
                                "tracks",
                                max_bytes=config.rotation_bytes,
                                max_seconds=config.rotation_seconds,
                            )
                        if stop.is_set():
                            break
                        # Session setup can itself take time. Check freshness after
                        # setup so an old first frame is never sent into inference.
                        receipt_age = max(0, time.monotonic() - captured.captured_at)
                        if not recorded and config.max_frame_age_s and receipt_age > config.max_frame_age_s:
                            health.stale_frames += 1
                            export_events(journal, replay, on_export=observe_event)
                            continue
                        sequence_id = f"{config.camera_id}:{enricher.run_id}"
                        frame = frame_from_bgr(
                            captured.image,
                            sample_id=f"{sequence_id}:{captured.index}",
                            sequence_id=sequence_id,
                            frame_index=captured.index,
                            timestamp_s=captured.timestamp_s,
                            source_uri=f"camera:{config.camera_id}",
                        )
                        started = time.monotonic()
                        # RGB/tensor conversion can also consume the age budget,
                        # especially under CPU contention with large frames.
                        if (
                            not recorded
                            and config.max_frame_age_s
                            and started - captured.captured_at > config.max_frame_age_s
                        ):
                            health.stale_frames += 1
                            export_events(journal, replay, on_export=observe_event)
                            continue
                        health.observe_latency("receipt_to_start", max(0, started - captured.captured_at))
                        try:
                            with profiler.activate((frame.sample_id,)):
                                profiler.begin_pipeline(frame.sample_id)
                                try:
                                    result = (
                                        pipeline.step_detections(frame, materialized.detections(frame))
                                        if materialized is not None else pipeline.step(frame)
                                    )
                                finally:
                                    profiler.end_pipeline(frame.sample_id)
                            result_at = time.monotonic()
                            health.observe_latency("pipeline", result_at - started)
                            health.observe_latency("receipt_to_result", max(0, result_at - captured.captured_at))
                            lease.check()
                            names = (
                                materialized.names if materialized is not None
                                else getattr(getattr(pipeline, "detector", None), "names", {})
                            )
                            # Publish transient imagery after the ownership fence,
                            # before durable output I/O. It is never history evidence.
                            if live is not None and live.wants_frame():
                                live_tracks = _json_tracks(result, include_attributes=False)
                                for row in live_tracks:
                                    if isinstance(names, dict) and row["class_id"] in names:
                                        row["class_name"] = str(names[row["class_id"]])
                                live.submit(captured.image, {
                                    "camera_id": config.camera_id,
                                    "session_id": enricher.run_id,
                                    "generation": 1,
                                    "frame_index": frame.frame_index,
                                    "sample_id": frame.sample_id,
                                    "timestamp_s": frame.timestamp_s,
                                    "timestamp_source": config.timestamp_source,
                                    "captured_at_unix_s": captured.captured_wall_time,
                                    "tracks": live_tracks,
                                }, captured_at=captured.captured_at)
                            # The DB fence in update precedes publication; session IDs
                            # distinguish any physical file writes by an obsolete owner.
                            persistence_started = time.monotonic()
                            if recorded:
                                result_tracks = _json_tracks(result, include_attributes=False)
                                for row in result_tracks:
                                    if isinstance(names, dict) and row["class_id"] in names:
                                        row["class_name"] = str(names[row["class_id"]])
                                # Synchronous fenced writes apply backpressure: no
                                # recorded frame, including an empty one, is sampled.
                                with journal.transaction() as db:
                                    RecordingResults.append(
                                        db, run_id=enricher.run_id, frame_index=frame.frame_index,
                                        timestamp_s=frame.timestamp_s,
                                        captured_at_unix_s=captured.captured_wall_time, tracks=result_tracks,
                                    )
                            tracks.write(
                                {
                                    "camera_id": config.camera_id,
                                    "session_id": enricher.run_id,
                                    "generation": 1,
                                    "sample_id": frame.sample_id,
                                    "frame_index": frame.frame_index,
                                    "timestamp_s": frame.timestamp_s,
                                    "tracks": _json_tracks(result, include_attributes=False),
                                    "captured_at_unix_s": captured.captured_wall_time,
                                }
                            )
                            tracks.sync()
                            health.observe_latency("persistence", time.monotonic() - persistence_started)
                            if association is not None:
                                association.submit(
                                    result,
                                    session_id=enricher.run_id,
                                    generation=1,
                                    sequence=captured.index,
                                    timestamp_s=captured.timestamp_s,
                                    captured_at=captured.captured_wall_time,
                                    width=captured.image.shape[1],
                                    height=captured.image.shape[0],
                                )
                            if incidents is not None:
                                while not stop.is_set():
                                    accepted = incidents.submit(
                                        captured.image,
                                        _json_tracks(result, include_attributes=False),
                                        session_id=enricher.run_id,
                                        generation=1,
                                        frame_index=frame.frame_index,
                                        sample_id=frame.sample_id,
                                        timestamp_s=frame.timestamp_s,
                                        captured_at_unix_s=captured.captured_wall_time,
                                        observed_monotonic=captured.timestamp_s if recorded else captured.captured_at,
                                        timing_source="recording_media" if recorded else "capture_monotonic",
                                    )
                                    if not recorded or accepted:
                                        break
                                    # Inference may outlast a rule refresh. Retry this
                                    # observation after recovery without advancing media time.
                                    health.source_state = "waiting_for_rules"
                                    _wait(stop, lease, health, 0.1)
                                if recorded:
                                    # Backpressure keeps the bounded evidence queue from
                                    # dropping frames when replay outruns persistence.
                                    while not incidents.flush(timeout=0.1) and not stop.is_set():
                                        lease.check()
                                        health.heartbeat = time.monotonic()
                                    health.source_state = "processing"
                            if preview is not None:
                                preview_tracks = _json_tracks(result, include_attributes=False)
                                for row in preview_tracks:
                                    if isinstance(names, dict) and row["class_id"] in names:
                                        row["class_name"] = str(names[row["class_id"]])
                                preview.submit(
                                    captured.image,
                                    {
                                        "camera_id": config.camera_id,
                                        "session_id": enricher.run_id,
                                        "generation": 1,
                                        "frame_index": frame.frame_index,
                                        "sample_id": frame.sample_id,
                                        "timestamp_s": frame.timestamp_s,
                                        "timestamp_source": config.timestamp_source,
                                        "captured_at_unix_s": captured.captured_wall_time,
                                        "tracks": preview_tracks,
                                    },
                                )
                            export_events(journal, replay, on_export=observe_event)
                        finally:
                            profiler.finish_sample(frame.sample_id, (time.monotonic() - started) * 1000)
                            timings.append(profiler.release_sample(frame.sample_id))
                        completed_at = time.monotonic()
                        health.observe_latency("receipt_to_completion", max(0, completed_at - captured.captured_at))
                        if previous_processed_at is not None:
                            health.observe_latency(
                                "processed_interval", max(0, captured.captured_at - previous_processed_at)
                            )
                        previous_processed_at = captured.captured_at
                        health.last_frame = completed_at
                        health.frames += 1
                        if recorded:
                            health.recording_position_s = captured.timestamp_s
                        health.processing_seconds += completed_at - started
                        health.mean_frame_ms = sum(row["overall"] for row in timings) / len(timings)
                        health.heartbeat = time.monotonic()
                        if time.monotonic() - healthy_since > 30:
                            delay = min(1.0, config.reconnect_max_s)
                        if time.monotonic() - last_metrics > 5:
                            health.observe_queue(enricher.queue_metrics)
                            last_metrics = time.monotonic()
                        if time.monotonic() - last_report > 30:
                            LOGGER.info(f"Stream {config.camera_id} status: {health.snapshot()}")
                            last_report = time.monotonic()
                        if time.monotonic() - last_maintenance > 60:
                            replay.close()
                            if not journal.read(1):
                                prune_outputs(
                                    camera_directory,
                                    config.retention_days,
                                    max_bytes=config.max_output_bytes,
                                    active=(tracks.path, replay.path),
                                )
                            last_maintenance = time.monotonic()
                except CaptureFinished:
                    finished = True
                    health.source_state = "finishing"
                except CaptureDisconnected:
                    health.reconnects += 1
                    LOGGER.warning(f"Camera {config.camera_id} disconnected; starting a new session after reconnect.")
                except BaseException as error:
                    failure = error
                    raise
                finally:
                    with _recording_finalization(
                        journal, result_run_id, completed=finished, failure=failure,
                    ):
                        health.connected = False
                        if incidents is not None:
                            if finished:
                                incidents.finish()
                            else:
                                incidents.reset()
                        health.observe_queue({"pending_batches": 0, "queued_crop_bytes": 0, "oldest_batch_age_s": 0.0})
                        last_metrics = 0.0
                        capture.close()
                        # Cleanup also has a ceiling during ordinary reconnections.
                        cleanup = threading.Timer(20, os._exit, args=(1,))
                        cleanup.daemon = True
                        cleanup.start()
                        try:
                            with ExitStack() as closing:
                                if tracks is not None:
                                    closing.callback(tracks.close)
                                if enricher is not None:
                                    enricher.close()
                                    pipeline.attributes = None
                                    if incidents is not None:
                                        # Evidence writes require an active session fence.
                                        flushed = incidents.flush(timeout=5.0)
                                        if finished and not flushed:
                                            raise RuntimeError("Recording evidence did not finish writing.")
                                    journal.end_session(enricher.run_id)
                                    # Bounded pages; later pages remain durable for replay.
                                    export_events(journal, replay, on_export=observe_event)
                        finally:
                            cleanup.cancel()

                if finished:
                    health.source_state = "completed"
                    while not stop.is_set():
                        export_events(journal, replay, on_export=observe_event)
                        _wait(stop, lease, health, 0.5)
                    break
                _wait(stop, lease, health, delay * random.uniform(0.8, 1.0))
                delay = min(config.reconnect_max_s, delay * 2)
        finally:
            health.stopping = True
            health.owned = False
