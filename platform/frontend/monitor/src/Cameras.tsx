import { useEffect, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { Camera, Frame } from "./domain";
import { timeLabel } from "./domain";
import type { CameraGroup } from "./groups";
import { groupStatusLabel } from "./groups";
import { FolderUpload } from "./FolderUpload";
import { MaterializationImport } from "./MaterializationImport";
import type { RecordingLimits } from "./recordings";
import { RecordingProgress } from "./RecordingProgress";
import type { RecordingRun } from "./recordingPlayback";
import { CameraDetectorSettings } from "./CameraDetectorSettings";

export type RegisteredCamera = {
  id: string;
  name: string;
  location: string;
  source_type?: "network" | "recording";
  recording_id?: string | null;
  source_secret: { name: string; key: string } | null;
  capture_backend: "ffmpeg" | "gstreamer";
  enabled: boolean;
  revision: number;
  processing_generation?: number;
  detector?: string | null;
  status: { phase: string; message: string; observed_revision: number };
};
type CameraDraft = Pick<
  RegisteredCamera,
  "id" | "name" | "location" | "capture_backend"
> & { source_secret: { name: string; key: string } };
const emptyDraft = (): CameraDraft => ({
  id: "",
  name: "",
  location: "",
  source_secret: { name: "", key: "" },
  capture_backend: "ffmpeg",
});
const cameraDraft = (camera: RegisteredCamera): CameraDraft => ({
  id: camera.id,
  name: camera.name,
  location: camera.location,
  source_secret: camera.source_secret
    ? { ...camera.source_secret }
    : { name: "", key: "" },
  capture_backend: camera.capture_backend,
});

async function request<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await apiFetch(path, {
    method: body === undefined ? "GET" : "POST",
    cache: "no-store",
    signal,
    headers: {
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
    },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok)
    throw new Error(
      result.error ||
        (response.status === 409
          ? "The configuration changed. Reload before trying again."
          : "Camera management is currently unavailable."),
    );
  return result as T;
}

function FeedCheck({ camera }: { camera: Camera }) {
  const [frame, setFrame] = useState<Frame | null>(null);
  const [failed, setFailed] = useState(false);
  const [fps, setFps] = useState<number | null>(null);
  const previous = useRef<{ frames: number; time: number } | null>(null);
  useEffect(() => {
    const now = performance.now();
    const count = camera.health?.frames;
    const last = previous.current;
    setFps(
      count !== undefined &&
        last &&
        count >= last.frames &&
        camera.status === "live"
        ? ((count - last.frames) * 1000) / Math.max(1, now - last.time)
        : null,
    );
    previous.current =
      count === undefined ? null : { frames: count, time: now };
  }, [camera]);
  useEffect(() => {
    const controller = new AbortController();
    let busy = false;
    async function poll() {
      if (busy) return;
      busy = true;
      try {
        const result = await request<{ frame: Frame | null }>(
          `/api/cameras/${encodeURIComponent(camera.id)}/frame`,
          undefined,
          controller.signal,
        );
        if (!controller.signal.aborted) {
          setFrame(result.frame);
          setFailed(false);
        }
      } catch {
        if (!controller.signal.aborted) setFailed(true);
      } finally {
        busy = false;
      }
    }
    void poll();
    const timer = setInterval(poll, 4000);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [camera.id]);
  return (
    <section
      className="cal-panel camera-feed-check"
      aria-label={`Feed check ${camera.id}`}
    >
      <h3>
        {camera.source_type === "recording"
          ? "Recording preview"
          : "Feed and tracking check"}
      </h3>
      <dl className="camera-facts">
        {camera.source_type !== "recording" && (
          <>
            <div>
              <dt>Connection</dt>
              <dd>
                {camera.status === "completed" ? "Finished" : camera.status}
              </dd>
            </div>
            <div>
              <dt>Tracking</dt>
              <dd>
                {camera.status === "completed"
                  ? "Recording finished"
                  : camera.health?.ready
                    ? "Ready"
                    : "Waiting for frames"}
              </dd>
            </div>
          </>
        )}
        {camera.source_type !== "recording" && (
          <div>
            <dt>Processing FPS</dt>
            <dd>{fps === null ? "Measuring…" : fps.toFixed(1)}</dd>
          </div>
        )}
        <div>
          <dt>Resolution</dt>
          <dd>
            {frame ? `${frame.width} × ${frame.height}` : "Awaiting preview"}
          </dd>
        </div>
      </dl>
      <p className="muted">
        {camera.source_type === "recording"
          ? "Open saved results to play this recording with tracking overlays."
          : camera.health?.ready
            ? "Tracking is receiving frames."
            : "Enable tracking and check the connection to receive frames."}
      </p>
      {frame ? (
        <figure>
          <img
            src={frame.image}
            alt={`${frame.timestamp_source === "recording_preview" ? "First recorded frame" : "Latest retained frame"} from ${camera.id}`}
          />
          <figcaption>
            {frame.timestamp_source === "recording_preview" ? (
              "First recorded frame. Set up rules before processing."
            ) : (
              <>
                Latest retained frame ·{" "}
                {timeLabel(frame.captured_at_unix_s, true)}. A retained image
                does not confirm the feed is currently live.
              </>
            )}
          </figcaption>
        </figure>
      ) : (
        <p>
          {failed
            ? "Preview is currently unavailable."
            : "No retained frame yet. Once the feed is enabled and reachable, its sampled preview appears here."}
        </p>
      )}
    </section>
  );
}

export function Cameras({
  cameras,
  groups,
  refreshGroups,
  configureAnalytics,
  playRecording,
  calibrate,
}: {
  cameras: Camera[];
  groups: CameraGroup[];
  refreshGroups: () => void;
  configureAnalytics: (cameraId: string) => void;
  playRecording: (cameraId: string) => void;
  calibrate: (id: string) => void;
}) {
  const [enabled, setEnabled] = useState<boolean | null>(null);
  const [recordingLimits, setRecordingLimits] =
    useState<RecordingLimits | null>(null);
  const [showFolderUpload, setShowFolderUpload] = useState(false);
  const [showMaterializations, setShowMaterializations] = useState(false);
  const [calibrationEnabled, setCalibrationEnabled] = useState(false);
  const [registered, setRegistered] = useState<RegisteredCamera[]>([]);
  const [recordingRuns, setRecordingRuns] = useState<
    Record<string, { runs: RecordingRun[]; loaded: boolean; error: string }>
  >({});
  const [loaded, setLoaded] = useState(false);
  const [managedGroups, setManagedGroups] = useState<CameraGroup[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [editing, setEditing] = useState<RegisteredCamera | null>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [draft, setDraft] = useState<CameraDraft>(emptyDraft);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [groupId, setGroupId] = useState("");
  const [groupName, setGroupName] = useState("");
  const [groupCameras, setGroupCameras] = useState<string[]>([]);
  const [groupMode, setGroupMode] =
    useState<CameraGroup["mode"]>("independent");
  const selected = cameras.find((camera) => camera.id === selectedId);
  const record = registered.find((camera) => camera.id === selectedId);
  const managed = enabled && loaded;
  const visibleGroups = managed ? managedGroups : groups;
  const recordingKey = registered
    .filter((camera) => camera.source_type === "recording")
    .map(
      (camera) =>
        `${camera.id}:${camera.processing_generation ?? ""}:${camera.recording_id ?? ""}`,
    )
    .join(",");

  function progressFor(camera: RegisteredCamera) {
    const result = recordingRuns[camera.id];
    const runs =
      result?.runs.filter(
        (item) => item.recording_id === camera.recording_id,
      ) ?? [];
    const run =
      runs.find(
        (item) =>
          camera.processing_generation === undefined ||
          item.settings.processing_generation === camera.processing_generation,
      ) ?? null;
    const pending: false | "queued" | "starting" =
      camera.enabled && !run && result?.loaded
        ? camera.status.observed_revision !== camera.revision
          ? ("queued" as const)
          : ("starting" as const)
        : false;
    return {
      run,
      pending,
      loading: !result?.loaded,
      error: result?.error || "",
      totalFrames: runs[0]?.frame_count,
    };
  }
  const recordingProgress =
    record?.source_type === "recording" ? progressFor(record) : null;
  const recordingFinished =
    recordingProgress?.run && recordingProgress.run.state !== "processing";

  useEffect(() => {
    if (!recordingKey) return;
    const ids = recordingKey.split(",").map((value) => value.split(":")[0]);
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      await Promise.all(
        ids.map(async (id) => {
          try {
            const result = await request<{ runs: RecordingRun[] }>(
              `/api/cameras/${encodeURIComponent(id)}/recording-runs`,
              undefined,
              controller.signal,
            );
            if (!controller.signal.aborted)
              setRecordingRuns((current) => ({
                ...current,
                [id]: { runs: result.runs, loaded: true, error: "" },
              }));
          } catch {
            if (!controller.signal.aborted)
              setRecordingRuns((current) => ({
                ...current,
                [id]: {
                  runs: current[id]?.runs ?? [],
                  loaded: true,
                  error:
                    "Processing progress could not be refreshed. Retrying automatically.",
                },
              }));
          }
        }),
      );
      if (!controller.signal.aborted) timer = setTimeout(poll, 4000);
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [recordingKey]);

  useEffect(() => {
    const controller = new AbortController();
    void request<{ enabled: boolean }>(
      "/api/registry/status",
      undefined,
      controller.signal,
    )
      .then((result) => {
        if (!controller.signal.aborted) setEnabled(result.enabled);
      })
      .catch(() => {
        if (!controller.signal.aborted)
          setError(
            "Camera registry status could not be loaded. Reload this page to retry.",
          );
      });
    void request<{ enabled: boolean }>(
      "/api/calibration/status",
      undefined,
      controller.signal,
    )
      .then((result) => {
        if (!controller.signal.aborted) setCalibrationEnabled(result.enabled);
      })
      .catch(() => {});
    void request<RecordingLimits>(
      "/api/recordings/status",
      undefined,
      controller.signal,
    )
      .then((result) => {
        if (!controller.signal.aborted) setRecordingLimits(result);
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    let polling = false;
    async function poll() {
      if (polling) return;
      polling = true;
      try {
        const [cameraResult, groupResult] = await Promise.all([
          request<{ cameras: RegisteredCamera[] }>(
            "/api/registry/cameras",
            undefined,
            controller.signal,
          ),
          request<{ groups: CameraGroup[] }>(
            "/api/registry/groups",
            undefined,
            controller.signal,
          ),
        ]);
        if (!controller.signal.aborted) {
          setRegistered((current) =>
            cameraResult.cameras.map((camera) => {
              const previous = current.find((item) => item.id === camera.id);
              return previous && previous.revision > camera.revision
                ? previous
                : camera;
            }),
          );
          setManagedGroups(groupResult.groups);
          setLoaded(true);
        }
      } catch (reason) {
        if (!controller.signal.aborted)
          setError(
            reason instanceof Error
              ? reason.message
              : "Camera status could not be refreshed.",
          );
      } finally {
        polling = false;
      }
    }
    void poll();
    const timer = setInterval(poll, 4000);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [enabled]);

  async function perform(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await action();
    } catch (reason) {
      setError(
        reason instanceof Error
          ? reason.message
          : "The operation could not be completed.",
      );
    } finally {
      setBusy(false);
    }
  }
  function choose(id: string) {
    setShowFolderUpload(false);
    setShowMaterializations(false);
    const camera = registered.find((item) => item.id === id) || null;
    setSelectedId(id);
    setEditing(null);
    setShowSettings(!id);
    setDraft(camera ? cameraDraft(camera) : emptyDraft());
    setError("");
    setNotice("");
  }
  function keep(camera: RegisteredCamera) {
    setRegistered((items) =>
      [...items.filter((item) => item.id !== camera.id), camera].sort((a, b) =>
        a.id.localeCompare(b.id),
      ),
    );
    setSelectedId(camera.id);
    setEditing(null);
    setShowSettings(false);
    setDraft(cameraDraft(camera));
  }
  function editCamera(camera: RegisteredCamera) {
    setEditing(camera);
    setDraft(cameraDraft(camera));
    setShowSettings(true);
    setError("");
    setNotice("");
  }
  function cancelSettings() {
    setEditing(null);
    setShowSettings(false);
    setDraft(record ? cameraDraft(record) : emptyDraft());
    setError("");
  }
  async function processRecording(camera: RegisteredCamera) {
    const result = await request<{ camera: RegisteredCamera }>(
      `/api/registry/cameras/${encodeURIComponent(camera.id)}`,
      { action: "process", revision: camera.revision },
    );
    keep(result.camera);
    setNotice(
      "Processing requested. A new result run will appear in Recordings; previous runs remain available.",
    );
  }
  async function changeEnabled(camera: RegisteredCamera) {
    const result = await request<{ camera: RegisteredCamera }>(
      `/api/registry/cameras/${encodeURIComponent(camera.id)}`,
      {
        name: camera.name,
        location: camera.location,
        ...(camera.source_type === "recording"
          ? { source_type: "recording", recording_id: camera.recording_id }
          : { source_secret: camera.source_secret }),
        capture_backend: camera.capture_backend,
        enabled: !camera.enabled,
        revision: camera.revision,
      },
    );
    keep(result.camera);
    setNotice(
      camera.source_type === "recording"
        ? result.camera.enabled
          ? "Processing requested. Frames will be processed once, in recording order."
          : "Processing stopped. Saved results remain available in Recordings."
        : result.camera.enabled
          ? "Tracking requested. Watch the connection and preview while the camera starts."
          : "Tracking disabled. Retained history remains available under its retention policy.",
    );
  }
  async function reloadCamera(id: string) {
    const result = await request<{ cameras: RegisteredCamera[] }>(
      "/api/registry/cameras",
    );
    setRegistered(result.cameras);
    const latest = result.cameras.find((camera) => camera.id === id);
    if (!latest) throw new Error("This camera is no longer available.");
    keep(latest);
    editCamera(latest);
    setNotice("Latest camera settings loaded.");
  }

  return (
    <main className="calibration-workspace cameras-workspace">
      {error && (
        <div className="notice error" role="alert">
          {error}
        </div>
      )}
      {notice && (
        <div className="cal-notice" role="status">
          {notice}
        </div>
      )}
      {(enabled === null || (enabled && !loaded)) && !error && (
        <p role="status">Checking camera management…</p>
      )}
      {enabled === false && (
        <section className="cal-panel">
          <h2>Cameras managed by your deployment</h2>
          <p>
            Camera registration is configured through Helm in this deployment.
            Change the camera list and stream Secret references there. You can
            inspect feeds and existing groups below.
          </p>
        </section>
      )}
      {managed && (
        <div className="cal-actions">
          <button className="button" disabled={busy} onClick={() => choose("")}>
            Register camera
          </button>
          {recordingLimits?.enabled && (
            <button
              className="button"
              disabled={busy}
              onClick={() => {
                setShowMaterializations(false);
                setShowFolderUpload(true);
              }}
            >
              Load folder
            </button>
          )}
          {recordingLimits?.materializations_enabled && (
            <button
              className="button"
              disabled={busy}
              onClick={() => {
                setShowFolderUpload(false);
                setShowMaterializations(true);
              }}
            >
              Use materialization
            </button>
          )}
        </div>
      )}
      <div className="camera-management-grid">
        <section className="cal-panel" aria-label="Registered cameras">
          <h2>Cameras</h2>
          {(managed ? registered : cameras).length ? (
            <div className="camera-registry-list">
              {(managed ? registered : cameras).map((camera) => (
                <div key={camera.id} className="camera-registry-item">
                  <button
                    className={selectedId === camera.id ? "selected" : ""}
                    disabled={busy}
                    onClick={() => choose(camera.id)}
                  >
                    <strong>{camera.name || camera.id}</strong>
                    <span>
                      {camera.id}
                      {"location" in camera && camera.location
                        ? ` · ${camera.location}`
                        : ""}
                    </span>
                    <small>
                      {"source_type" in camera &&
                      camera.source_type === "recording"
                        ? "Recording"
                        : "enabled" in camera
                          ? camera.enabled
                            ? "Tracking enabled"
                            : "Tracking disabled"
                          : camera.status}
                    </small>
                  </button>
                  {camera.source_type === "recording" &&
                    "source_secret" in camera && (
                      <RecordingProgress
                        {...progressFor(camera)}
                        compact
                        label={`Processing progress for ${camera.id}`}
                      />
                    )}
                </div>
              ))}
            </div>
          ) : (
            <p>
              {managed
                ? "No cameras registered. Add a feed using its stream Secret reference, then enable tracking."
                : "No cameras available yet."}
            </p>
          )}
        </section>
        <div className="camera-management-detail">
          {showMaterializations && (
            <MaterializationImport
              cameraIds={registered.map((camera) => camera.id)}
              onClose={() => setShowMaterializations(false)}
              onCreated={keep}
              onComplete={(count, reused) => {
                setShowMaterializations(false);
                setNotice(
                  count
                    ? `${count} materialized recording${count === 1 ? "" : "s"} added.${reused ? ` ${reused} already added; existing cameras reused.` : ""} Set up rules, then process using the cached detections.`
                    : `Already added. ${reused === 1 ? "The existing camera was" : `${reused} existing cameras were`} reused without creating duplicates.`,
                );
              }}
            />
          )}
          {showFolderUpload && recordingLimits?.enabled && (
            <FolderUpload
              limits={recordingLimits}
              cameraIds={registered.map((camera) => camera.id)}
              onClose={() => setShowFolderUpload(false)}
              onCreated={keep}
              onComplete={(count) => {
                setShowFolderUpload(false);
                setNotice(
                  count === 1
                    ? "Folder uploaded. Set up rules, then process the recording. The recording is stopped until you are ready."
                    : `Folder uploaded. ${count} recordings added. Set up rules, then process each recording.`,
                );
              }}
            />
          )}
          {managed &&
            (record || showSettings) &&
            !showFolderUpload &&
            !showMaterializations && (
              <section
                className="cal-panel camera-settings"
                aria-label="Camera details"
              >
                <div className="camera-detail-heading">
                  <div>
                    <h2>{record?.name || "Register a camera"}</h2>
                    {record && (
                      <p className="muted">
                        {record.id}
                        {record.location ? ` · ${record.location}` : ""}
                      </p>
                    )}
                  </div>
                  {record && !showSettings && (
                    <button
                      className="button"
                      disabled={busy}
                      onClick={() => editCamera(record)}
                    >
                      {record.source_type === "recording"
                        ? "Edit details"
                        : "Edit connection"}
                    </button>
                  )}
                </div>
                {!showSettings && record && (
                  <div className="camera-connection-summary">
                    <h3>
                      {record.source_type === "recording"
                        ? "Source"
                        : "Connection"}
                    </h3>
                    <dl className="camera-facts">
                      <div>
                        <dt>Input</dt>
                        <dd>
                          {record.source_type === "recording"
                            ? "Image sequence"
                            : "Network stream"}
                        </dd>
                      </div>
                      {record.source_type === "recording" ? (
                        <div>
                          <dt>Recording ID</dt>
                          <dd>{record.recording_id}</dd>
                        </div>
                      ) : (
                        <>
                          <div>
                            <dt>Stream Secret</dt>
                            <dd>
                              {record.source_secret?.name || "Not configured"}
                            </dd>
                          </div>
                          <div>
                            <dt>Secret key</dt>
                            <dd>
                              {record.source_secret?.key || "Not configured"}
                            </dd>
                          </div>
                          <div>
                            <dt>Capture backend</dt>
                            <dd>
                              {record.capture_backend === "gstreamer"
                                ? "GStreamer"
                                : "FFmpeg"}
                            </dd>
                          </div>
                        </>
                      )}
                    </dl>
                    <p className="muted">
                      {record.source_type === "recording"
                        ? "This recording uses saved frames. It does not need a live camera connection."
                        : "The stream address and credentials stay in the referenced Kubernetes Secret."}
                    </p>
                  </div>
                )}
                {showSettings && (
                  <form
                    aria-label="Camera settings"
                    onSubmit={(event) => {
                      event.preventDefault();
                      void perform(async () => {
                        const result = await request<{
                          camera: RegisteredCamera;
                        }>(
                          editing
                            ? `/api/registry/cameras/${encodeURIComponent(editing.id)}`
                            : "/api/registry/cameras",
                          {
                            ...draft,
                            ...(editing?.source_type === "recording"
                              ? {
                                  source_type: "recording",
                                  recording_id: editing.recording_id,
                                  source_secret: null,
                                }
                              : {}),
                            enabled: editing?.enabled || false,
                            ...(editing ? { revision: editing.revision } : {}),
                          },
                        );
                        keep(result.camera);
                        setNotice(
                          editing
                            ? "Camera settings saved."
                            : "Camera registered with tracking disabled. Enable tracking to verify the feed.",
                        );
                      });
                    }}
                  >
                    <p>
                      {editing?.source_type === "recording"
                        ? "Name this recording so it is easy to find in Rules and Alerts."
                        : "Give the camera a name and choose its stream connection. Credentials stay in the referenced Kubernetes Secret."}
                    </p>
                    <div className="cal-fields">
                      <label>
                        Camera ID
                        <input
                          value={draft.id}
                          disabled={busy || Boolean(editing)}
                          pattern="[a-z0-9]([a-z0-9-]{0,18}[a-z0-9])?"
                          maxLength={20}
                          required
                          onChange={(event) =>
                            setDraft({ ...draft, id: event.target.value })
                          }
                          placeholder="north-gate"
                        />
                      </label>
                      <label>
                        Display name
                        <input
                          value={draft.name}
                          disabled={busy}
                          required
                          maxLength={100}
                          onChange={(event) =>
                            setDraft({ ...draft, name: event.target.value })
                          }
                          placeholder="North entrance"
                        />
                      </label>
                    </div>
                    <label>
                      Location
                      <input
                        value={draft.location}
                        disabled={busy}
                        maxLength={200}
                        onChange={(event) =>
                          setDraft({ ...draft, location: event.target.value })
                        }
                        placeholder="Ground floor"
                      />
                    </label>
                    {editing?.source_type !== "recording" && (
                      <div className="camera-connection-summary">
                        <h3>Connection</h3>
                        <div className="cal-fields">
                          <label>
                            Stream Secret name
                            <input
                              value={draft.source_secret.name}
                              disabled={busy}
                              required
                              maxLength={253}
                              autoComplete="off"
                              spellCheck={false}
                              onChange={(event) =>
                                setDraft({
                                  ...draft,
                                  source_secret: {
                                    ...draft.source_secret,
                                    name: event.target.value,
                                  },
                                })
                              }
                              placeholder="camera-streams"
                            />
                          </label>
                          <label>
                            Stream Secret key
                            <input
                              value={draft.source_secret.key}
                              disabled={busy}
                              required
                              maxLength={253}
                              autoComplete="off"
                              spellCheck={false}
                              onChange={(event) =>
                                setDraft({
                                  ...draft,
                                  source_secret: {
                                    ...draft.source_secret,
                                    key: event.target.value,
                                  },
                                })
                              }
                              placeholder="NORTH_GATE_URL"
                            />
                          </label>
                        </div>
                        <p className="muted">
                          The Secret must already exist in the deployment
                          namespace.
                        </p>
                        <details className="camera-advanced-settings">
                          <summary>Advanced capture settings</summary>
                          <label>
                            Capture backend
                            <select
                              aria-label="Capture backend"
                              value={draft.capture_backend}
                              disabled={busy || Boolean(editing?.enabled)}
                              aria-describedby={
                                editing?.enabled
                                  ? "capture-backend-help"
                                  : undefined
                              }
                              onChange={(event) =>
                                setDraft({
                                  ...draft,
                                  capture_backend: event.target
                                    .value as CameraDraft["capture_backend"],
                                })
                              }
                            >
                              <option value="ffmpeg">FFmpeg</option>
                              <option value="gstreamer">GStreamer</option>
                            </select>
                          </label>
                          {editing?.enabled && (
                            <p className="muted" id="capture-backend-help">
                              Stop tracking to change the capture backend.
                            </p>
                          )}
                        </details>
                      </div>
                    )}
                    <div className="cal-actions">
                      <button className="button primary" disabled={busy}>
                        {editing ? "Save camera settings" : "Save camera"}
                      </button>
                      <button
                        className="button"
                        type="button"
                        disabled={busy}
                        onClick={cancelSettings}
                      >
                        Cancel
                      </button>
                      {record && (
                        <button
                          className="button"
                          type="button"
                          disabled={busy}
                          onClick={() =>
                            void perform(() => reloadCamera(record.id))
                          }
                        >
                          Reload camera settings
                        </button>
                      )}
                    </div>
                  </form>
                )}
              </section>
            )}
          {!selectedId &&
            !showSettings &&
            !showFolderUpload &&
            !showMaterializations && (
              <section className="cal-panel">
                <h2>Choose a camera</h2>
                <p>
                  Select a camera to see its connection, tracking status and
                  rules.
                </p>
              </section>
            )}
          {managed && record && !showFolderUpload && !showMaterializations && (
            <section className="cal-panel" aria-label="Camera workload">
              <h3>
                {record.source_type === "recording" ? "Processing" : "Tracking"}
              </h3>
              {recordingProgress ? (
                <RecordingProgress
                  {...recordingProgress}
                  label={`Selected recording processing progress for ${record.id}`}
                />
              ) : (
                <p>
                  <strong>{record.enabled ? "Enabled" : "Disabled"}</strong> ·{" "}
                  {record.status.phase}
                  {record.status.observed_revision !== record.revision
                    ? " · Applying camera settings"
                    : ""}
                </p>
              )}
              {record.status.message && <p>{record.status.message}</p>}
              {record.source_type !== "recording" && (
                <CameraDetectorSettings
                  key={record.id}
                  camera={record}
                  disabled={busy || showSettings}
                  request={request}
                  onSaved={(camera) =>
                    setRegistered((items) =>
                      items.map((item) =>
                        item.id === camera.id ? camera : item,
                      ),
                    )
                  }
                />
              )}
              {showSettings && (
                <p className="muted">
                  Save or cancel your edits before changing{" "}
                  {record.source_type === "recording"
                    ? "processing"
                    : "tracking"}
                  .
                </p>
              )}
              <button
                className="button"
                disabled={busy || showSettings}
                onClick={() =>
                  void perform(() =>
                    record.source_type === "recording" &&
                    (!record.enabled || recordingFinished)
                      ? processRecording(record)
                      : changeEnabled(record),
                  )
                }
              >
                {record.source_type === "recording"
                  ? recordingFinished
                    ? "Run again"
                    : record.enabled
                      ? "Stop processing"
                      : "Process recording"
                  : record.enabled
                    ? "Disable tracking"
                    : "Enable tracking"}
              </button>
              {record.source_type === "recording" &&
                record.enabled &&
                recordingFinished && (
                  <button
                    className="button"
                    disabled={busy || showSettings}
                    onClick={() => void perform(() => changeEnabled(record))}
                  >
                    Stop processing
                  </button>
                )}
              {record.source_type === "recording" && (
                <button
                  className="button"
                  onClick={() => playRecording(record.id)}
                >
                  Play saved results
                </button>
              )}
              {record.source_type === "recording" && (
                <p className="muted">
                  {recordingFinished
                    ? "Processing ended. Play saved results in Recordings, or run again to create a separate result set."
                    : "Set up rules before processing. Every frame is saved with tracking results. Play results separately in Recordings."}
                </p>
              )}
            </section>
          )}
          {(record || selected) &&
            !showFolderUpload &&
            !showMaterializations && (
              <section className="cal-panel" aria-label="Camera rules">
                <h3>
                  Rules for {record?.name || selected?.name || selectedId}
                </h3>
                <p>
                  Add counting or alerts, or reuse a rule from another camera.
                </p>
                <button
                  className="button"
                  onClick={() => configureAnalytics(selectedId)}
                >
                  Set up rules
                </button>
              </section>
            )}
          {selected && !showFolderUpload && !showMaterializations && (
            <FeedCheck key={selected.id} camera={selected} />
          )}
          {!selected && selectedId && (
            <section className="cal-panel">
              <p>
                Waiting for this camera to appear in the deployment. Its status
                will update automatically.
              </p>
            </section>
          )}
        </div>
      </div>
      <section className="cal-panel" aria-label="Camera groups">
        <h2>Camera groups</h2>
        <p>
          Organize cameras for the live view and search. Groups do not share
          rules; reuse settings from Rules.
        </p>
        <details>
          <summary>When to use overlapping tracking</summary>
          <p>
            Choose overlapping tracking only when cameras share a floor area and
            should link object identities. This requires calibration. Otherwise,
            leave independent tracking selected.
          </p>
        </details>
        {visibleGroups.length ? (
          <div className="camera-group-list">
            {visibleGroups.map((group) => (
              <article key={group.id} aria-label={`Group ${group.name}`}>
                <div>
                  <h3>{group.name}</h3>
                  <p>{group.camera_ids.join(", ")}</p>
                  <span className="tag">{groupStatusLabel(group)}</span>
                </div>
                <div className="cal-actions">
                  {managed && (
                    <label>
                      Tracking mode
                      <select
                        aria-label={`Tracking mode for ${group.name}`}
                        value={group.mode}
                        disabled={busy}
                        onChange={(event) =>
                          void perform(async () => {
                            const result = await request<{
                              group: CameraGroup;
                            }>(
                              `/api/registry/groups/${encodeURIComponent(group.id)}/mode`,
                              {
                                mode: event.target.value,
                                expected_active_version: group.active_version,
                              },
                            );
                            setManagedGroups((items) =>
                              items.map((item) =>
                                item.id === result.group.id
                                  ? result.group
                                  : item,
                              ),
                            );
                            refreshGroups();
                            setNotice(
                              result.group.mode === "independent"
                                ? "Group now uses independent tracking. Calibration is not required."
                                : "Overlapping tracking selected. Calibrate this group before enabling shared identities.",
                            );
                          })
                        }
                      >
                        <option value="independent">
                          Independent tracking
                        </option>
                        <option value="overlapping">
                          Overlapping tracking
                        </option>
                      </select>
                    </label>
                  )}
                  {group.mode === "overlapping" && (
                    <button
                      className="button"
                      disabled={!calibrationEnabled}
                      onClick={() => calibrate(group.id)}
                    >
                      Calibrate {group.name}
                    </button>
                  )}
                  {group.mode === "overlapping" && !calibrationEnabled && (
                    <small>
                      Enable calibration in the deployment to continue.
                    </small>
                  )}
                </div>
              </article>
            ))}
          </div>
        ) : (
          <p>
            No groups yet. Cameras can track independently without belonging to
            a group.
          </p>
        )}
        {managed && (
          <details className="camera-group-create">
            <summary>Create camera group</summary>
            <form
              onSubmit={(event) => {
                event.preventDefault();
                void perform(async () => {
                  const result = await request<{ group: CameraGroup }>(
                    "/api/registry/groups",
                    {
                      id: groupId,
                      name: groupName,
                      camera_ids: groupCameras,
                      mode: groupMode,
                    },
                  );
                  setManagedGroups((items) => [...items, result.group]);
                  setGroupId("");
                  setGroupName("");
                  setGroupCameras([]);
                  setGroupMode("independent");
                  refreshGroups();
                  setNotice("Camera group created.");
                });
              }}
            >
              <div className="cal-fields">
                <label>
                  Group ID
                  <input
                    value={groupId}
                    onChange={(event) => setGroupId(event.target.value)}
                    required
                    pattern="[a-z0-9][a-z0-9-]{0,63}"
                    maxLength={64}
                    disabled={busy}
                  />
                </label>
                <label>
                  Group name
                  <input
                    value={groupName}
                    onChange={(event) => setGroupName(event.target.value)}
                    required
                    maxLength={120}
                    disabled={busy}
                  />
                </label>
                <label>
                  Group tracking mode
                  <select
                    value={groupMode}
                    onChange={(event) =>
                      setGroupMode(event.target.value as CameraGroup["mode"])
                    }
                    disabled={busy}
                  >
                    <option value="independent">Independent tracking</option>
                    <option value="overlapping">Overlapping tracking</option>
                  </select>
                </label>
              </div>
              <fieldset>
                <legend>Group cameras</legend>
                {registered.map((camera) => (
                  <label key={camera.id} className="cal-choice">
                    <input
                      type="checkbox"
                      checked={groupCameras.includes(camera.id)}
                      disabled={
                        busy ||
                        (!groupCameras.includes(camera.id) &&
                          groupCameras.length >= 16)
                      }
                      onChange={(event) =>
                        setGroupCameras((items) =>
                          event.target.checked
                            ? [...items, camera.id]
                            : items.filter((id) => id !== camera.id),
                        )
                      }
                    />
                    {camera.name} ({camera.id})
                  </label>
                ))}
                {!registered.length && <p>Register a camera first.</p>}
              </fieldset>
              <button
                className="button primary"
                disabled={busy || !groupCameras.length}
              >
                Create group
              </button>
            </form>
          </details>
        )}
      </section>
    </main>
  );
}
