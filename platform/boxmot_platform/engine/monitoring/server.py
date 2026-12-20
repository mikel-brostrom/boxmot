"""Serve persisted camera evidence independently of live worker availability."""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

from boxmot.utils.config import ConfigurationError
from boxmot_platform.engine.config.cameras import RegistryConfig
from boxmot_platform.engine.config.live import LiveConfig, MediaConfig
from boxmot_platform.engine.config.monitor import CalibrationConfig, IncidentMonitorConfig
from boxmot_platform.engine.config.recordings import RecordingsConfig
from boxmot_platform.engine.config.research import ResearchConfig
from boxmot_platform.engine.monitoring.auth import OIDCAuth
from boxmot_platform.incidents.rules import INCIDENT_TYPES


class NoRedirect(HTTPRedirectHandler):
    """Never follow a camera response to a different upstream destination."""

    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _recording_status(record: dict[str, Any], current_state: str | None = None) -> str:
    """Resolve requested work independently of workers that may already be stopped."""
    if not record["enabled"]:
        return "completed" if current_state == "completed" else "disabled"
    status = record["status"]
    generation = record.get("processing_generation", 0)
    phase = status.get("phase") if status.get("processing_generation") == generation else None
    if current_state in {"completed", "failed", "interrupted"}:
        return "failed" if current_state == "interrupted" else current_state
    if phase in {"error", "failed", "stopping", "disabled"}:
        return phase
    if current_state == "processing":
        return "processing"
    return phase if phase in {"queued", "starting", "processing", "completed", "failed"} else "queued"


class MonitorGateway:
    """Read evidence from PostgreSQL and health from configured camera services."""

    def __init__(
        self,
        cameras: dict[str, str],
        *,
        database_url_env: str = "BOXMOT_ATTRIBUTES_DATABASE_URL",
        reader: Any | None = None,
        calibration: CalibrationConfig | None = None,
        calibration_store: Any | None = None,
        registry: RegistryConfig | None = None,
        registry_store: Any | None = None,
        live: LiveConfig | None = None,
        media: MediaConfig | None = None,
        incidents: IncidentMonitorConfig | None = None,
        incident_store: Any | None = None,
        recordings: RecordingsConfig | None = None,
        recording_results: Any | None = None,
        research: ResearchConfig | None = None,
        research_store: Any | None = None,
    ) -> None:
        registry = registry or RegistryConfig()
        recording_settings = recordings or RecordingsConfig()
        self._research_config = research or ResearchConfig()
        self._research = None
        if self._research_config.enabled and not (recording_settings.enabled and registry.enabled):
            raise ValueError("Research requires recordings and the camera registry.")
        if recording_settings.enabled and not registry.enabled:
            raise ValueError("Folder uploads require the camera registry.")
        self._recordings_config = recording_settings
        self._materializations = None
        self._recording_results = recording_results
        self._recordings = None
        if recording_settings.enabled:
            from boxmot_platform.recordings.results import RecordingResults
            from boxmot_platform.recordings.store import RecordingStore

            self._recordings = RecordingStore(recording_settings)
            if recording_settings.materializations_root is not None:
                from boxmot_platform.recordings.materializations import MaterializationStore

                self._materializations = MaterializationStore(
                    recording_settings, self._recordings, database_url_env=database_url_env,
                )
            if self._recording_results is None:
                self._recording_results = RecordingResults(database_url_env)
        if registry.enabled and cameras:
            raise ValueError("Registry cameras and deployment-managed cameras are mutually exclusive.")
        if not isinstance(cameras, dict) or (not cameras and not registry.enabled) or len(cameras) > 64:
            raise ValueError("Configure between 1 and 64 cameras.")
        for camera, endpoint in cameras.items():
            if not isinstance(camera, str) or not isinstance(endpoint, str):
                raise ValueError("Camera IDs and origins must be strings.")
            parts = urlsplit(endpoint)
            if parts.port is not None and not 1 <= parts.port <= 65535:
                raise ValueError("Invalid camera service port.")
            if (
                not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,19}", camera)
                or parts.scheme != "http"
                or not parts.hostname
                or parts.username
                or parts.password
                or parts.query
                or parts.fragment
                or parts.path not in ("", "/")
            ):
                raise ValueError("Camera services require DNS camera IDs and credential-free HTTP origins.")
        self.cameras = {key: value.rstrip("/") for key, value in cameras.items()}
        incident_settings = incidents or IncidentMonitorConfig()
        self._incidents = None
        from boxmot_platform.engine.monitoring.live import LiveFrames, WhepProxy

        self._live_config = live or LiveConfig()
        self._live_policies: dict[str, LiveConfig] = {}
        self._live_frames = LiveFrames(self._live_config)
        self._media = WhepProxy(media) if media is not None and media.enabled else None
        self._registry_config = registry
        self._registry = None
        self._camera_records: dict[str, dict[str, Any]] = {}
        self._calibration = None
        self._groups = None
        if registry.enabled:
            if registry_store is None:
                from boxmot_platform.engine.cameras.store import RegistryStore

                registry_store = RegistryStore(database_url_env, registry.scope)
            self._registry = registry_store
        if (calibration is not None and calibration.enabled) or registry.enabled:
            settings = calibration or CalibrationConfig()
            if calibration_store is None:
                from boxmot_platform.engine.calibration.site_store import CalibrationStore

                calibration_store = CalibrationStore(
                    database_url_env,
                    list(self.cameras),
                    capture_retention_seconds=settings.capture_retention_seconds,
                    capture_max_bytes=settings.capture_max_bytes,
                    process_jobs=settings.enabled,
                )
            self._groups = calibration_store
            if settings.enabled:
                self._calibration = calibration_store
        if reader is None:
            from boxmot_platform.engine.monitoring.archive import EvidenceReader

            try:
                reader = EvidenceReader(database_url_env, cameras=list(self.cameras))
            except Exception:
                if self._groups is not None:
                    self._groups.close()
                if self._registry is not None:
                    self._registry.close()
                raise
        self._reader = reader
        if incident_settings.enabled:
            try:
                if incident_store is None:
                    from boxmot_platform.engine.incidents.store import IncidentStore

                    incident_store = IncidentStore(database_url_env)
                self._incidents = incident_store
            except BaseException:
                self._reader.close()
                if self._groups is not None:
                    self._groups.close()
                if self._registry is not None:
                    self._registry.close()
                raise
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="monitor-upstream")
        self._status_lock = threading.Lock()
        self._status_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._status_jobs: dict[str, Any] = {}
        if self._research_config.enabled:
            from boxmot_platform.research.store import ResearchStore

            self._research = research_store or ResearchStore(
                self._research_config, self._recordings, scope=registry.scope,
                database_url_env=database_url_env,
            )

    def _refresh_registry(self) -> None:
        """Discover registered cameras without restarting the viewer or trusting URLs from clients."""
        if self._registry is None:
            return
        records = self._registry.list()
        self._camera_records = {record["id"]: record for record in records}
        self.cameras = {
            record["id"]: f"http://{self._registry_config.resource_prefix}-{record['id']}:8080"
            for record in records
        }
        self._reader.cameras = list(self.cameras)
        self._groups.set_cameras(list(self.cameras))

    def registry_request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Manage camera records and groups without exposing calibration editing routes."""
        parsed = urlsplit(path)
        if parsed.query or parsed.fragment or len(path) > 512:
            raise ValueError("Camera management does not accept query parameters.")
        if method == "GET" and parsed.path == "/api/registry/status":
            return {"enabled": self._registry is not None}
        if self._registry is None:
            raise KeyError("Camera registration is not enabled.")
        if method == "GET" and parsed.path == "/api/registry/detectors":
            from boxmot_platform.engine.cameras.detectors import camera_detector_catalog

            return {"detectors": camera_detector_catalog()}
        self._refresh_registry()
        if re.fullmatch(r"/api/registry/groups(?:/[a-z0-9-]+/mode)?", parsed.path):
            result = self._groups.request(
                method, parsed.path.replace("/api/registry/", "/api/calibration/", 1), payload
            )
            for group in result.get("groups", []) + ([result["group"]] if "group" in result else []):
                group["status"] = (
                    "not_required" if group["mode"] == "independent" else
                    "calibrated" if group["active_version"] is not None else
                    "invalidated" if group["invalidated_reason"] is not None else "uncalibrated"
                )
        elif re.fullmatch(r"/api/registry/cameras(?:/[a-z0-9-]+)?", parsed.path):
            with self._recordings.lock if self._recordings is not None else nullcontext():
                if method == "POST":
                    camera_id = parsed.path.removeprefix("/api/registry/cameras/")
                    desired = {**self._camera_records.get(camera_id, {}), **(payload or {})}
                    if desired.get("source_type") == "recording":
                        if self._recordings is None:
                            raise ValueError("Recorded sources are not enabled for this installation.")
                        self._recordings.ready(desired.get("recording_id"))
                result = self._registry.request(method, parsed.path, payload)
        else:
            raise KeyError("Unknown camera management route.")
        return result

    def recording_request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Manage persisted uploads while protecting camera source references."""
        from boxmot_platform.recordings.store import RecordingConflict

        parsed = urlsplit(path)
        if parsed.query or parsed.fragment or len(path) > 256:
            raise ValueError("Recordings do not accept query parameters.")
        if method == "GET" and parsed.path == "/api/recordings/status":
            return {
                **{key: value for key, value in asdict(self._recordings_config).items()
                   if key not in {"root", "materializations_root", "materialization_data_root"}},
                "materializations_enabled": self._materializations is not None,
            }
        if self._recordings is None:
            raise KeyError("Folder uploads are not enabled.")
        if parsed.path == "/api/recordings":
            if method == "GET":
                with self._recordings.lock:
                    referenced = {record.get("recording_id") for record in self._registry.list()}
                    return {"recordings": [
                        {**recording, "referenced": recording["id"] in referenced}
                        for recording in self._recordings.list()
                    ]}
            if method == "POST":
                return {"recording": self._recordings.create(payload or {})}
        match = re.fullmatch(r"/api/recordings/([a-f0-9]{32})(/complete)?", parsed.path)
        if match and method == "POST" and match[2]:
            if payload:
                raise ValueError("Completing an upload accepts an empty JSON object.")
            return {"recording": self._recordings.complete(match[1])}
        if match and method == "DELETE" and not match[2]:
            with self._recordings.lock:
                if any(record.get("recording_id") == match[1] for record in self._registry.list()):
                    raise RecordingConflict("A registered camera references this recording; it cannot be deleted.")
                if self._research is not None and self._research.references_recording(match[1]):
                    raise RecordingConflict("A research dataset references this recording; it cannot be deleted.")
                self._recordings.delete(match[1])
            return {"deleted": True}
        raise KeyError("Unknown recording route.")

    def materialization_request(
        self, method: str, path: str, payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Select administrator-mounted builds without accepting filesystem paths."""
        parsed = urlsplit(path)
        if parsed.query or parsed.fragment or len(path) > 256:
            raise ValueError("Materializations do not accept query parameters.")
        if self._materializations is None:
            raise KeyError("Materialized inputs are not enabled.")
        if method == "GET" and parsed.path == "/api/materializations":
            builds = self._materializations.list()
            cameras: dict[tuple[str, str, str], list[str]] = {}
            for binding in self._registry.materialization_cameras():
                key = (binding["build_id"], binding["split"], binding["sequence_id"])
                cameras.setdefault(key, []).append(binding["camera_id"])
            for build in builds:
                for sequence in build["sequences"]:
                    key = (build["build_id"], sequence["split"], sequence["sequence_id"])
                    sequence["camera_ids"] = cameras.get(key, [])
            return {"builds": builds}
        statistics_match = re.fullmatch(r"/api/materializations/([a-f0-9]{64})/statistics", parsed.path)
        if method == "GET" and statistics_match:
            return {"statistics": self._materializations.statistics(statistics_match[1])}
        match = re.fullmatch(r"/api/materializations/([a-f0-9]{64})/recordings", parsed.path)
        if method == "POST" and match:
            if not isinstance(payload, dict) or set(payload) != {"sequence_id", "split"}:
                raise ValueError("Choose a sequence and split from the materialization.")
            if any(not isinstance(value, str) or not 1 <= len(value) <= 256 for value in payload.values()):
                raise ValueError("Invalid materialization sequence or split.")
            return {"recording": self._materializations.import_sequence(
                match[1], sequence_id=payload["sequence_id"], split=payload["split"],
            )}
        raise KeyError("Unknown materialization route.")

    def recording_results_request(self, path: str) -> dict[str, Any]:
        """Read saved tracking independently of a camera worker's availability."""
        parsed = urlsplit(path)
        if parsed.fragment or len(path) > 512:
            raise ValueError("Invalid saved recording request.")
        match = re.fullmatch(
            r"/api/cameras/([a-z0-9-]+)/recording-runs(?:/([A-Za-z0-9_-]{1,128})/frames)?", parsed.path,
        )
        if match is None or self._recordings is None or self._recording_results is None:
            raise KeyError("Saved recording results are unavailable.")
        self._refresh_registry()
        record = self._camera_records.get(match[1], {})
        if record.get("source_type") != "recording":
            raise KeyError("Unknown recorded camera.")
        params = parse_qs(parsed.query, max_num_fields=2, keep_blank_values=True)
        if any(key not in {"start", "limit"} or len(values) != 1 for key, values in params.items()):
            raise ValueError("Invalid saved recording query.")
        if match[2] is None:
            if params:
                raise ValueError("Run history does not accept query parameters.")
            return self._recording_results.list(match[1], record["recording_id"])
        if any(not re.fullmatch(r"[0-9]{1,6}", values[0]) for values in params.values()):
            raise ValueError("Saved frame positions must be nonnegative integers.")
        start, limit = int(params.get("start", ["0"])[0]), int(params.get("limit", ["120"])[0])
        if not 0 <= start <= 100000 or not 1 <= limit <= 120:
            raise ValueError("Read up to 120 frames from a valid recording position.")
        return self._recording_results.frames(
            match[1], record["recording_id"], match[2],
            start=start, limit=limit,
        )

    def recording_frame(self, recording_id: str, index: int) -> tuple[bytes, str]:
        """Serve source pixels only for a recorded camera in this viewer's scope."""
        if self._recordings is None or self._registry is None:
            raise KeyError("Recorded sources are unavailable.")
        # Recheck scope on every request, but allow independent image reads and
        # uploads to proceed without a shared storage lock or full registry scan.
        if not self._registry.has_recording(recording_id):
            raise KeyError("Unknown recorded camera source.")
        return self._recordings.frame(recording_id, index)

    def _live_status(self, camera: str) -> dict[str, Any]:
        """Discover tiles immediately while shared health/archive refreshes run asynchronously."""
        with self._status_lock:
            future = self._status_jobs.get(camera)
            if future is not None and future.done():
                try:
                    result = future.result()
                except Exception:
                    result = {"id": camera, "status": "offline", "health": None, "archive": None}
                self._status_cache[camera] = (time.monotonic(), result)
                del self._status_jobs[camera]
            cached_at, result = self._status_cache.get(camera, (0, {
                "id": camera, "status": "connecting", "health": None, "archive": None,
            }))
            if camera not in self._status_jobs and time.monotonic() - cached_at > 2:
                self._status_jobs[camera] = self._pool.submit(self._status, camera)
            result = {**result, "live": asdict(self._live_policies.get(camera, self._live_config))}
            if self._media is not None:
                result["live"]["whep_url"] = f"/api/cameras/{camera}/whep"
            if camera in self._camera_records:
                record = self._camera_records[camera]
                result.update({key: record[key] for key in ("name", "location", "enabled", "revision")})
                result.update(source_type=record.get("source_type", "network"), recording_id=record.get("recording_id"))
                result["provisioning"] = record["status"]
                if record.get("source_type") == "recording":
                    generation = record.get("processing_generation", 0)
                    current = result["status"] if result.get("processing_generation") == generation else None
                    result["status"] = _recording_status(record, current)
                    result["processing_generation"] = generation
                elif not record["enabled"]:
                    result["status"] = "offline"
            return result

    def incident_request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Scope incident summaries, rules and evidence to configured cameras."""
        parsed = urlsplit(path)
        if len(path) > 2048 or parsed.fragment:
            raise ValueError("Invalid incident route.")
        if method == "GET" and parsed.path == "/api/incidents/status" and not parsed.query:
            return {"enabled": self._incidents is not None}
        if self._incidents is None:
            raise KeyError("Incidents are not enabled.")
        self._refresh_registry()
        if method == "GET" and parsed.path == "/api/incidents/summary":
            if parsed.query:
                raise ValueError("Incident summaries do not accept query parameters.")
            counts = self._incidents.needs_review_counts(list(self.cameras))
            return {"needs_review": sum(counts.values()), "cameras": counts}
        params = parse_qs(parsed.query, max_num_fields=4, keep_blank_values=True)
        if any(len(values) != 1 for values in params.values()):
            raise ValueError("Repeated incident query parameters are not supported.")
        body = dict(payload or {})
        if method == "GET":
            allowed = {"camera", "state", "type"} if parsed.path == "/api/incidents/events" else {"camera"}
            if set(params) - allowed:
                raise ValueError("Invalid incident query parameters.")
            camera = params.get("camera", [None])[0]
        else:
            if parsed.query:
                raise ValueError("Incident changes do not accept query parameters.")
            camera = body.pop("camera_id", None)
        if not isinstance(camera, str) or not camera:
            raise ValueError("Select a camera for incident operations.")
        if camera not in self.cameras:
            raise KeyError("The selected camera is unavailable.")
        if parsed.path == "/api/incidents/zones":
            if method == "GET":
                return {"zones": self._incidents.list_zones(camera)}
            if method == "POST":
                return {"zone": self._incidents.save_zone(camera, body)}
        if method == "GET" and parsed.path == "/api/incidents/events":
            state = params.get("state", ["open"])[0]
            if state not in {"open", "reviewed", "all"}:
                raise ValueError("Incident state must be open, reviewed or all.")
            incident_type = params.get("type", [None])[0]
            if incident_type is not None and incident_type not in INCIDENT_TYPES:
                raise ValueError("Incident type must identify a supported alert rule.")
            return {"events": self._incidents.list_events(camera, state=state, limit=100, incident_type=incident_type)}
        match = re.fullmatch(r"/api/incidents/zones/([a-z0-9_-]{1,64})/delete", parsed.path)
        if method == "POST" and match:
            if set(body) != {"revision"}:
                raise ValueError("Deleting a zone requires its revision.")
            self._incidents.delete_zone(camera, match[1], body["revision"])
            return {"deleted": True}
        match = re.fullmatch(r"/api/incidents/events/([a-z0-9_-]{1,64})(/ack)?", parsed.path)
        if match:
            identity, action = match.groups()
            if method == "POST" and action == "/ack":
                if body:
                    raise ValueError("Acknowledgement accepts only camera_id.")
                return {"event": self._incidents.acknowledge(camera, identity)}
            if method == "GET" and action is None:
                jpeg, event = self._incidents.evidence(camera, identity)
                return {"event": {**event, "image": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}}
        raise KeyError("Unknown incident route.")

    def calibration_request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Dispatch calibration operations and resolve scoped archive captures."""
        parsed = urlsplit(path)
        if parsed.query or parsed.fragment or len(path) > 512:
            raise ValueError("Calibration requests do not accept query parameters.")
        if method == "GET" and parsed.path == "/api/calibration/status":
            return {"enabled": self._calibration is not None}
        if self._calibration is None:
            raise KeyError("Calibration is not enabled.")
        self._refresh_registry()
        if method == "POST" and re.fullmatch(r"/api/calibration/groups/[a-z0-9-]+/captures", parsed.path):
            if payload is not None and "frame_id" in payload:
                if set(payload) != {"camera_id", "frame_id"}:
                    raise ValueError("A retained-frame capture requires only camera_id and frame_id.")
                camera, identity = payload["camera_id"], payload["frame_id"]
                if not isinstance(camera, str) or camera not in self.cameras or not isinstance(identity, str):
                    raise ValueError("Select a configured camera and retained frame.")
                frame = self.evidence(camera, "frame", urlencode({"id": identity})).get("frame")
                if frame is None:
                    raise KeyError("The selected frame has expired.")
                payload = {
                    "camera_id": camera,
                    "frame_id": frame["id"],
                    "image": frame["image"],
                    "width": frame["width"],
                    "height": frame["height"],
                }
        return self._calibration.request(method, parsed.path, payload)

    def fetch(self, camera: str, route: str, query: str = "") -> dict[str, Any]:
        """Read a bounded upstream JSON response without exposing transport details."""
        if camera not in self.cameras or route != "healthz" or query:
            raise ValueError("Unknown camera or route.")
        opener = build_opener(ProxyHandler({}), NoRedirect())
        try:
            response = opener.open(f"{self.cameras[camera]}/{route}" + (f"?{query}" if query else ""), timeout=2)
        except HTTPError as exc:
            # Health errors still carry the same useful JSON state.
            if route != "healthz" or exc.code != 503:
                raise
            response = exc
        with response:
            raw = response.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024:
                raise ValueError("Camera response exceeded the viewer limit.")
            return json.loads(raw)

    def evidence(self, camera: str, route: str, query: str = "") -> dict[str, Any]:
        """Read scoped storage without requiring a running camera worker."""
        if camera not in self.cameras or route not in {"status", "frame", "search", "crops"}:
            raise ValueError("Unknown camera or route.")
        try:
            return self._reader.read(camera, f"/viewer/{route}" + (f"?{query}" if query else ""))
        except ConfigurationError:
            raise ConnectionError("Observation storage is unavailable.") from None

    def camera_groups(self) -> dict[str, Any]:
        """Read viewer-scoped group metadata with the same storage error boundary."""
        try:
            return self._reader.camera_groups(list(self.cameras))
        except ConfigurationError:
            raise ConnectionError("Camera group storage is unavailable.") from None

    def _status(self, camera: str) -> dict[str, Any]:
        record = self._camera_records.get(camera)
        recording_status = None
        if record is not None and record.get("source_type") == "recording":
            state = None
            if self._recording_results is not None:
                try:
                    runs = self._recording_results.list(camera, record["recording_id"])["runs"]
                    matching = [run for run in runs if run.get("settings", {}).get("processing_generation", 0)
                                == record.get("processing_generation", 0)]
                    current = next((run for run in matching if run["state"] == "completed"),
                                   next(iter(matching), None))
                    state = current["state"] if current is not None else None
                except Exception:
                    # Durable provisioning remains useful during a saved-results outage.
                    pass
            recording_status = _recording_status(record, state)
        health = None
        if recording_status is None or recording_status in {"starting", "processing"}:
            try:
                health = self.fetch(camera, "healthz")
            except Exception:
                pass
        try:
            archive = self.evidence(camera, "status")
        except Exception:
            archive = None
        if archive is not None and health is not None:
            archive = {
                **archive,
                **{
                    key: value
                    for key, value in (health.get("preview") or {}).items()
                    if key in {"dropped", "failures", "crop_dropped", "crop_failures"}
                },
            }
        status = "offline"
        if health is not None:
            status = "live" if health.get("ready") else "connecting" if not health.get("initialized") else "stale"
            if health.get("initialized") and not health.get("connected"):
                status = "offline"
            if health.get("source_state") == "completed":
                status = "completed"
        result = {"id": camera, "status": recording_status or status, "health": health, "archive": archive}
        policy = self._live_config
        if health is not None and policy.enabled:
            settings = health.get("live_preview")
            if isinstance(settings, dict):
                try:
                    policy = LiveConfig(**{key: settings[key] for key in ("enabled", "fps", "width", "max_age_s")})
                except (KeyError, ConfigurationError):
                    policy = LiveConfig()
            else:
                policy = LiveConfig()
        self._live_policies[camera] = policy
        result["live"] = asdict(policy)
        if self._media is not None:
            result["live"]["whep_url"] = f"/api/cameras/{camera}/whep"
        if record is not None:
            result.update({key: record[key] for key in ("name", "location", "enabled", "revision")})
            result.update(source_type=record.get("source_type", "network"), recording_id=record.get("recording_id"))
            result["provisioning"] = record["status"]
            if record.get("source_type") == "recording":
                result["processing_generation"] = record.get("processing_generation", 0)
        return result

    def live_camera(self, camera: str) -> str:
        """Use discovered, trusted endpoints without database work per frame."""
        if camera not in self.cameras:
            raise KeyError("Unknown camera.")
        if camera in self._camera_records and not self._camera_records[camera]["enabled"]:
            raise KeyError("Camera is disabled.")
        return self.cameras[camera]

    def live_frame(self, path: str) -> bytes | None:
        """Read an immutable live frame; retained evidence uses its existing API."""
        parsed = urlsplit(path)
        match = re.fullmatch(r"/api/cameras/([a-z0-9-]+)/live", parsed.path)
        if not self._live_config.enabled or match is None:
            raise KeyError("Live preview is disabled.")
        params = parse_qs(parsed.query, max_num_fields=1, keep_blank_values=True)
        if set(params) - {"after"} or any(len(value) != 1 for value in params.values()):
            raise ValueError("Invalid live preview query.")
        after = params.get("after", [""])[0]
        if after and not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", after):
            raise ValueError("Invalid live frame identity.")
        camera = match[1]
        policy = self._live_policies.get(camera, self._live_config)
        if not policy.enabled:
            raise KeyError("Live preview is disabled for this camera.")
        return self._live_frames.read(camera, self.live_camera(camera), after, policy=policy)

    def read(self, path: str) -> dict[str, Any]:
        """Expose camera status, synchronized snapshots and scoped observation search."""
        self._refresh_registry()
        parsed = urlsplit(path)
        params = parse_qs(parsed.query, max_num_fields=12, keep_blank_values=True)
        allowed = {
            "at",
            "id",
            "from",
            "to",
            "q",
            "class",
            "session",
            "track",
            "generation",
            "attribute",
            "value",
            "sample",
        }
        if any(key not in allowed | {"camera", "group", "ungrouped"} for key in params) or any(
            len(v) != 1 for v in params.values()
        ):
            raise ValueError("Invalid query parameters.")
        if len(parsed.query) > 2048:
            raise ValueError("Query is too long.")
        if parsed.path != "/api/search" and {"group", "ungrouped"}.intersection(params):
            raise ValueError("Camera group filters are only supported for search.")
        if parsed.path == "/api/camera-groups":
            if parsed.query or parsed.fragment:
                raise ValueError("Camera groups do not accept query parameters.")
            return self.camera_groups()
        if parsed.path == "/api/association/status":
            if params:
                raise ValueError("Association status does not accept query parameters.")
            return self._reader.association_status(list(self.cameras))
        match = re.fullmatch(r"/api/association/identities/([A-Za-z0-9_-]{1,128})", parsed.path)
        if match:
            if params:
                raise ValueError("Global identity reads do not accept query parameters.")
            return self._reader.association_identity(list(self.cameras), match[1])
        if parsed.path == "/api/cameras":
            cameras = (
                [self._live_status(camera) for camera in self.cameras] if self._live_config.enabled
                else list(self._pool.map(self._status, self.cameras))
            )
            if cameras and all(camera["archive"] is None for camera in cameras) and not self._live_config.enabled:
                raise ConnectionError("Observation storage is unavailable.")
            return {"cameras": cameras}
        if parsed.path == "/api/search":
            selected = params.pop("camera", [""])[0]
            group_id = params.pop("group", [None])[0]
            ungrouped = params.pop("ungrouped", [None])[0]
            if group_id is not None and ungrouped is not None:
                raise ValueError("Select one camera group filter.")
            cameras = list(self.cameras)
            if group_id is not None or ungrouped is not None:
                if ungrouped is not None and ungrouped != "1":
                    raise ValueError("Ungrouped search requires ungrouped=1.")
                if group_id is not None and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", group_id):
                    raise ValueError("Invalid camera group.")
                groups = self.camera_groups()["groups"]
                if group_id is not None:
                    group = next((item for item in groups if item["id"] == group_id), None)
                    if group is None:
                        raise ValueError("Unknown camera group.")
                    cameras = [camera for camera in cameras if camera in group["camera_ids"]]
                else:
                    grouped = {camera for group in groups for camera in group["camera_ids"]}
                    cameras = [camera for camera in cameras if camera not in grouped]
            if selected:
                if selected not in cameras:
                    raise ValueError("Unknown camera in the selected group.")
                cameras = [selected]
            if not cameras:
                return {"observations": [], "truncated": False, "unavailable": []}
            query = urlencode({key: values[0] for key, values in params.items()})

            def search(camera: str) -> dict[str, Any]:
                try:
                    return {"camera": camera, **self.evidence(camera, "search", query)}
                except ValueError:
                    raise
                except Exception:
                    return {"camera": camera, "unavailable": True, "observations": []}

            results = list(self._pool.map(search, cameras))
            if all(result.get("unavailable") for result in results):
                raise ConnectionError("Observation storage is unavailable.")
            observations = sorted(
                [row for result in results for row in result["observations"]], key=lambda row: row["seen"], reverse=True
            )
            return {
                "observations": observations[:500],
                "truncated": len(observations) > 500 or any(result.get("truncated") for result in results),
                "unavailable": [result["camera"] for result in results if result.get("unavailable")],
            }
        match = re.fullmatch(r"/api/cameras/([a-z0-9-]+)/(frame|search|crops)", parsed.path)
        if match:
            result = self.evidence(match[1], match[2], parsed.query)
            record = self._camera_records.get(match[1], {})
            if (
                match[2] == "frame" and not parsed.query and not result.get("frame")
                and record.get("source_type") == "recording" and self._recordings is not None
            ):
                manifest = self._recordings.ready(record["recording_id"])
                result = {"frame": {
                    "id": f"recording-{manifest['id']}", "camera_id": match[1], "session_id": "",
                    "generation": 0, "frame_index": 0, "sample_id": "", "timestamp_s": 0,
                    "captured_at_unix_s": manifest["created_at_unix_s"], "timestamp_source": "recording_preview",
                    "width": manifest["width"], "height": manifest["height"], "tracks": [], "retained": False,
                    "image": f"/api/recordings/{manifest['id']}/preview",
                }}
            return result
        raise ValueError("Unknown endpoint.")

    def close(self) -> None:
        if self._media is not None:
            self._media.close()
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._reader.close()
        if self._groups is not None:
            self._groups.close()
        if self._registry is not None:
            self._registry.close()
        if self._incidents is not None:
            self._incidents.close()
        if self._recording_results is not None:
            self._recording_results.close()
        if self._materializations is not None:
            self._materializations.close()
        if self._research is not None:
            self._research.close()


def create_server(
    gateway: MonitorGateway, host: str, port: int, static_dir: Path, *, auth: OIDCAuth | None = None
) -> ThreadingHTTPServer:
    """Serve one same-origin app; the chart exposes a ClusterIP service only."""
    static_dir = static_dir.resolve()
    auth = auth or OIDCAuth()
    if auth.enabled and gateway._media is not None:
        gateway._media.set_owner_validator(auth.is_session_active)

    class Handler(BaseHTTPRequestHandler):
        def authorized(self, method: str) -> bool:
            """Apply one access boundary before every data or management dispatch."""
            status = auth.authorize(
                self.headers.get("Cookie", ""), method=method,
                csrf_token=self.headers.get("X-CSRF-Token", ""), origin=self.headers.get("Origin"),
            )
            if status:
                error = "Authentication required" if status == 401 else "Invalid request authorization"
                self.respond(status, json.dumps({"error": error}).encode(), "application/json")
                return False
            return True

        def auth_redirect(self, location: str, headers: list[tuple[str, str]]) -> None:
            """Return only controlled redirects and opaque cookies from authentication routes."""
            self.respond(303, b"", "text/plain", [("Location", location), *headers])

        def management_response(self, method: str, *, registry: bool = False, incidents: bool = False) -> None:
            """Bound management input and sanitize storage errors."""
            from boxmot_platform.engine.calibration.site_store import CalibrationConflict
            from boxmot_platform.engine.cameras.store import RegistryConflict
            from boxmot_platform.engine.incidents.store import IncidentConflict
            from boxmot_platform.recordings.store import RecordingConflict

            status, payload = 200, None
            label = "Incidents" if incidents else "Camera management" if registry else "Calibration"
            try:
                if method == "POST":
                    if self.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
                        raise ValueError("Send changes as application/json.")
                    if self.headers.get("Transfer-Encoding"):
                        raise ValueError("Chunked requests are not supported.")
                    length = int(self.headers.get("Content-Length", "0"))
                    maximum = 64 * 1024 if registry or incidents else 6 * 1024 * 1024
                    if not 1 <= length <= maximum:
                        raise ValueError(f"{label} request exceeds the JSON size limit.")
                    self.connection.settimeout(10)
                    raw = self.rfile.read(length)
                    if len(raw) != length:
                        raise ValueError("Incomplete request.")
                    try:
                        payload = json.loads(raw)
                    except (ValueError, UnicodeError, RecursionError):
                        raise ValueError("Invalid JSON.") from None
                    if not isinstance(payload, dict):
                        raise ValueError("Request must be a JSON object.")
                dispatch = (
                    gateway.incident_request if incidents else
                    gateway.registry_request if registry else gateway.calibration_request
                )
                response = dispatch(method, self.path, payload)
            except KeyError:
                status, response = 404, {"error": f"{label} or selected resource was not found."}
            except (CalibrationConflict, RegistryConflict, IncidentConflict, RecordingConflict) as exc:
                status, response = 409, {"error": str(exc)}
            except ConfigurationError:
                status, response = 503, {"error": f"{label} storage or processing is unavailable."}
            except ValueError as exc:
                status, response = 400, {"error": str(exc)}
            except Exception:
                status, response = 503, {"error": f"{label} storage or processing is unavailable."}
            self.respond(status, json.dumps(response, allow_nan=False).encode(), "application/json")

        def recording_response(self, method: str) -> None:
            """Receive bounded file streams separately from JSON management metadata."""
            from boxmot_platform.recordings.store import MANIFEST_MAX_BYTES, RecordingConflict

            try:
                parsed = urlsplit(self.path)
                if parsed.query or parsed.fragment:
                    raise ValueError("Recordings do not accept query parameters.")
                upload = re.fullmatch(r"/api/recordings/([a-f0-9]{32})/files/([0-9]{1,6})", parsed.path)
                preview = re.fullmatch(r"/api/recordings/([a-f0-9]{32})/preview", parsed.path)
                frame = re.fullmatch(r"/api/recordings/([a-f0-9]{32})/frames/([0-9]{1,6})", parsed.path)
                if frame and method == "GET":
                    data, content_type = gateway.recording_frame(frame[1], int(frame[2]))
                    self.respond(200, data, content_type)
                    return
                if preview and method == "GET":
                    if gateway._recordings is None:
                        raise KeyError("Folder uploads are not enabled.")
                    data, content_type = gateway._recordings.preview(preview[1])
                    self.respond(200, data, content_type)
                    return
                payload = None
                if method == "POST":
                    if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                        raise ValueError("Send one bounded Content-Length without chunked transfer encoding.")
                    length = int(self.headers.get("Content-Length", "0"))
                    content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip()
                    self.connection.settimeout(30)
                    if upload:
                        if gateway._recordings is None:
                            raise KeyError("Folder uploads are not enabled.")
                        if content_type != "application/octet-stream":
                            raise ValueError("Upload file bytes as application/octet-stream.")
                        response = {
                            "recording": gateway._recordings.upload(upload[1], int(upload[2]), self.rfile, length)
                        }
                        self.respond(200, json.dumps(response, allow_nan=False).encode(), "application/json")
                        return
                    if content_type != "application/json" or not 1 <= length <= MANIFEST_MAX_BYTES:
                        raise ValueError("Send a JSON upload manifest of at most 4 MiB.")
                    raw = self.rfile.read(length)
                    if len(raw) != length:
                        raise ValueError("Incomplete upload request.")
                    try:
                        payload = json.loads(raw)
                    except (ValueError, UnicodeError, RecursionError):
                        raise ValueError("Invalid upload JSON.") from None
                    if not isinstance(payload, dict):
                        raise ValueError("Upload metadata must be a JSON object.")
                if parsed.path == "/api/materializations" or parsed.path.startswith("/api/materializations/"):
                    response = gateway.materialization_request(method, self.path, payload)
                else:
                    response = gateway.recording_request(method, self.path, payload)
                status = 200
            except KeyError:
                status, response = 404, {"error": "Recording or upload is unavailable."}
            except RecordingConflict as exc:
                status, response = 409, {"error": str(exc)}
            except ValueError as exc:
                status, response = 400, {"error": str(exc)}
            except Exception:
                status, response = 503, {"error": "Recording storage is unavailable."}
            self.respond(status, json.dumps(response, allow_nan=False).encode(), "application/json")

        def research_response(self, method: str) -> None:
            """Apply the same session boundary to bounded research requests."""
            from boxmot_platform.engine.monitoring.research import research_request
            from boxmot_platform.research.store import ResearchConflict

            payload = None
            try:
                if method == "POST":
                    if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                        raise ValueError("Send one bounded Content-Length without chunked transfer encoding.")
                    length = int(self.headers.get("Content-Length", "0"))
                    content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip()
                    maximum = gateway._research_config.max_ground_truth_bytes + 1024 * 1024
                    if content_type != "application/json" or not 1 <= length <= maximum:
                        raise ValueError("Research request exceeds the JSON size limit or is not application/json.")
                    self.connection.settimeout(30)
                    raw = self.rfile.read(length)
                    if len(raw) != length:
                        raise ValueError("Incomplete research request.")
                    try:
                        payload = json.loads(raw)
                    except (ValueError, UnicodeError, RecursionError):
                        raise ValueError("Invalid research JSON.") from None
                    if not isinstance(payload, dict):
                        raise ValueError("Research metadata must be a JSON object.")
                response = research_request(gateway._research, gateway._registry, method, self.path, payload)
                status = 200
            except KeyError:
                status, response = 404, {"error": "Research or the selected resource is unavailable."}
            except ResearchConflict as exc:
                status, response = 409, {"error": str(exc)}
            except ConfigurationError:
                status, response = 503, {"error": "Research storage is unavailable. Check the research worker."}
            except ValueError as exc:
                status, response = 400, {"error": str(exc)}
            except Exception:
                status, response = 503, {"error": "Research storage is unavailable. Check the research worker."}
            self.respond(status, json.dumps(response, allow_nan=False).encode(), "application/json")

        def do_POST(self) -> None:
            """Accept writes through the management and media APIs."""
            path = urlsplit(self.path).path
            if not self.authorized("POST"):
                return
            if path == "/auth/logout":
                cookie = self.headers.get("Cookie", "")
                binding = auth.session_binding(cookie)
                headers = auth.logout(cookie)
                if binding is not None and gateway._media is not None:
                    gateway._media.revoke_owner(binding[0])
                self.respond(204, b"", "application/json", headers)
                return
            if path in {"/api/recordings", "/api/materializations"} or path.startswith(
                ("/api/recordings/", "/api/materializations/")
            ):
                self.recording_response("POST")
            elif path.startswith("/api/research/"):
                self.research_response("POST")
            elif re.fullmatch(r"/api/cameras/[a-z0-9-]+/whep", path):
                self.media_response("POST")
            elif path.startswith("/api/calibration/"):
                self.management_response("POST")
            elif path.startswith("/api/registry/"):
                self.management_response("POST", registry=True)
            elif path.startswith("/api/incidents/"):
                self.management_response("POST", incidents=True)
            else:
                self.respond(405, b'{"error":"This endpoint is read-only"}', "application/json")

        def do_DELETE(self) -> None:
            """Release a browser's opaque, scoped media session."""
            if self.authorized("DELETE"):
                if urlsplit(self.path).path.startswith("/api/recordings/"):
                    self.recording_response("DELETE")
                else:
                    self.media_response("DELETE")

        def media_response(self, method: str) -> None:
            """Proxy bounded SDP only to the administrator-configured relay."""
            try:
                parsed = urlsplit(self.path)
                match = re.fullmatch(r"/api/cameras/([a-z0-9-]+)/whep(?:/([a-f0-9]{32}))?", parsed.path)
                if match is None or parsed.query or gateway._media is None:
                    raise KeyError("Unknown media route.")
                camera, identity = match.groups()
                origin = self.headers.get("Origin")
                if not auth.enabled and origin and urlsplit(origin).netloc != self.headers.get("Host"):
                    self.respond(403, b'{"error":"Cross-origin signaling is not allowed"}', "application/json")
                    return
                binding = auth.session_binding(self.headers.get("Cookie", ""))
                if auth.enabled and binding is None:
                    self.respond(401, b'{"error":"Authentication required"}', "application/json")
                    return
                if method == "DELETE" and identity:
                    gateway._media.delete(camera, identity, **({"owner": binding[0]} if binding else {}))
                    self.respond(204, b"", "application/sdp")
                    return
                gateway.live_camera(camera)
                if method != "POST" or identity:
                    raise ValueError("Invalid media signaling method.")
                content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip()
                if self.headers.get("Transfer-Encoding") or content_type != "application/sdp":
                    raise ValueError("Send a bounded SDP offer.")
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 128 * 1024:
                    raise ValueError("Invalid SDP length.")
                self.connection.settimeout(10)
                offer = self.rfile.read(length)
                if len(offer) != length or not offer.startswith(b"v=0"):
                    raise ValueError("Invalid SDP offer.")
                answer, location = gateway._media.create(
                    camera, offer, **({"owner": binding[0], "expires_at": binding[1]} if binding else {})
                )
                self.respond(201, answer, "application/sdp", {"Location": location})
            except KeyError:
                self.respond(404, b'{"error":"Camera or video session unavailable"}', "application/json")
            except ValueError:
                self.respond(400, b'{"error":"Invalid video signaling request"}', "application/json")
            except Exception:
                self.respond(503, b'{"error":"Camera live video unavailable"}', "application/json")

        def do_GET(self) -> None:
            """Return controlled errors without camera URLs or driver messages."""
            path = urlsplit(self.path).path
            if path == "/api/auth/session":
                self.respond(
                    200, json.dumps(auth.session_info(self.headers.get("Cookie", ""))).encode(), "application/json"
                )
                return
            if path == "/auth/login":
                try:
                    self.auth_redirect(*auth.begin_login(self.headers.get("Cookie", "")))
                except Exception:
                    self.auth_redirect("/?auth_error=login_failed", [])
                return
            if path == "/auth/callback":
                cookie = self.headers.get("Cookie", "")
                binding = auth.session_binding(cookie)
                location, headers = auth.complete_login(self.path, cookie)
                if location == "/" and binding is not None and gateway._media is not None:
                    gateway._media.revoke_owner(binding[0])
                self.auth_redirect(location, headers)
                return
            if path.startswith("/api/") and not self.authorized("GET"):
                return
            if path.startswith("/api/research/"):
                self.research_response("GET")
                return
            if path in {"/api/recordings", "/api/materializations"} or path.startswith(
                ("/api/recordings/", "/api/materializations/")
            ):
                self.recording_response("GET")
                return
            if re.fullmatch(r"/api/cameras/[a-z0-9-]+/recording-runs(?:/.*)?", path):
                try:
                    response = gateway.recording_results_request(self.path)
                    status = 200
                except KeyError:
                    status, response = 404, {"error": "Saved recording results are unavailable."}
                except ValueError as exc:
                    status, response = 400, {"error": str(exc)}
                except Exception:
                    status, response = 503, {"error": "Saved recording storage is unavailable."}
                self.respond(status, json.dumps(response, allow_nan=False).encode(), "application/json")
                return
            if path.startswith("/api/calibration/"):
                self.management_response("GET")
                return
            if path.startswith("/api/registry/"):
                self.management_response("GET", registry=True)
                return
            if path.startswith("/api/incidents/"):
                self.management_response("GET", incidents=True)
                return
            status = 200
            content_type = "application/json"
            if re.fullmatch(r"/api/cameras/[a-z0-9-]+/live", path):
                try:
                    packet = gateway.live_frame(self.path)
                    self.respond(200 if packet else 204, packet or b"", "application/octet-stream")
                except KeyError:
                    self.respond(404, b'{"error":"Camera live preview unavailable"}', "application/json")
                except ValueError:
                    self.respond(400, b'{"error":"Invalid live preview request"}', "application/json")
                except Exception:
                    self.respond(503, b'{"error":"Camera live preview unavailable"}', "application/json")
                return
            if path == "/healthz":
                body = b'{"status":"ok"}'
            elif path.startswith("/api/"):
                try:
                    body = json.dumps(gateway.read(self.path), allow_nan=False).encode()
                except ValueError:
                    status, body = 400, b'{"error":"Invalid camera or query"}'
                except Exception:
                    status, body = 503, b'{"error":"Observation storage unavailable"}'
            else:
                file = (static_dir / ("index.html" if path == "/" else path.lstrip("/"))).resolve()
                if file.is_relative_to(static_dir) and file.is_file():
                    content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                    body = file.read_bytes()
                else:
                    status, body = 404, b'{"error":"UI asset not found; build the monitor frontend"}'
            self.respond(status, body, content_type)

        def respond(
            self, status: int, body: bytes, content_type: str,
            headers: dict[str, str] | list[tuple[str, str]] | None = None,
        ) -> None:
            """Use the same no-cache and browser isolation headers for every response."""
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            for name, value in (headers.items() if isinstance(headers, dict) else headers or []):
                self.send_header(name, value)
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
                "style-src 'self' 'unsafe-inline'; "
                "frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server
