import React, {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { createRoot } from "react-dom/client";
import { Authentication, SessionControls } from "./Authentication";
import { apiFetch } from "./auth.ts";
import {
  attributeFields,
  cropBox,
  formatValue,
  identityKey,
  label,
  observation,
  polygon,
  timeLabel,
} from "./domain";
import type {
  AnalysisCrop,
  Attribute,
  Camera,
  EvidenceLocation,
  Frame,
  Identity,
  Observation,
  Track,
} from "./domain";
import { analysisSamples, lookupAnalysisCrops } from "./crops";
import { Calibration } from "./Calibration";
import { Cameras } from "./Cameras";
import {
  Navigation,
  pages,
  workspaceFromHash,
  type WorkspaceName,
} from "./Navigation";
import {
  AnalyticsWorkspace,
  Incidents,
  type AnalyticsFocus,
} from "./Incidents";
import {
  AlertSoundControls,
  Notifications,
  useAlertSound,
  useAlertSummary,
} from "./Notifications";
import type {
  IncidentFocus,
  NotificationStatus,
  RegionConfirmation,
  AlertSummary,
} from "./Notifications";
import type { GroundIncidentFocus } from "./groundIncidents";
import { CameraFeed } from "./CameraFeed";
import { LiveGroupView, LiveViewControls } from "./LiveGroupView";
import { recordingTime } from "./recordingPlayback";
import { RecordingCanvas } from "./RecordingCanvas";
import { retainFrame } from "./live";
import { LiveFrameSynchronizer } from "./liveSync";
import { trackColor } from "./trackColors";
import {
  cameraTrackPresentation,
  cameraGlobalSelection,
  sameGlobalSelection,
  type GlobalTrackSelection,
} from "./trackIdentity";
import {
  loadLiveLayout,
  liveLayoutStorageKey,
  type LiveLayout,
} from "./liveLayout";
import { selectionGuides } from "./selectionGuides";
import { useVideoRules, VideoRules } from "./VideoRules";
import {
  buildTrajectories,
  type TrackTrajectory,
  type TrajectoryFrame,
} from "./trajectories";
import { AssociationStatus, GlobalIdentity } from "./Association";
import { HeatmapOverlay } from "./HeatmapOverlay";
import type { HeatmapSnapshot } from "./heatmap";
import {
  associationInScope,
  camerasInScope,
  groupScope,
  groupScopeKey,
  groupSearchParameters,
  groupStatusLabel,
  selectedGroup,
} from "./groups";
import type { CameraGroup } from "./groups";
import type { CropLookup } from "./crops";
import {
  findSupportingObservation,
  lookupSupportingObservation,
  sourceSamples,
} from "./evidence";
import "./style.css";
import "./liveLayout.css";

const paths: Record<string, string> = {
  grid: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  search: "M21 21l-5-5 M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0",
  camera: "M3 6h12v12H3z M15 10l6-4v12l-6-4",
  target:
    "M8 3H3v5 M16 3h5v5 M3 16v5h5 M21 16v5h-5 M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0",
  clock: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M12 7v5l3 2",
  expand: "M8 3H3v5 M16 3h5v5 M3 16v5h5 M21 16v5h-5",
  close: "M6 6l12 12 M18 6L6 18",
  play: "M7 4l14 8-14 8z",
  pause: "M8 4v16 M16 4v16",
};
function Icon({ name, size = 20 }: { name: string; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d={paths[name] || paths.target} />
    </svg>
  );
}
async function api<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await apiFetch(path, { signal, cache: "no-store" });
  if (!response.ok)
    throw new Error(
      response.status === 503
        ? "Camera preview is unavailable."
        : "Could not load observations.",
    );
  return response.json();
}
function Crop({ frame, track }: { frame: Frame; track: Track }) {
  return (
    <svg
      viewBox={cropBox(track, frame)}
      role="img"
      aria-label={`Evidence for ${label(track)} track ${track.track_id}`}
    >
      <image href={frame.image} width={frame.width} height={frame.height} />
    </svg>
  );
}
function AnalysisCrops({
  frame,
  track,
  attribute,
}: {
  frame: Frame;
  track: Track;
  attribute: Attribute;
}) {
  const [opened, setOpened] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<CropLookup | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    if (!opened) return;
    let active = true;
    const controller = new AbortController();
    setResult(null);
    setError(false);
    lookupAnalysisCrops(
      frame,
      track,
      attribute,
      (path, signal) => api<{ crops: AnalysisCrop[] }>(path, signal),
      controller.signal,
    )
      .then((value) => {
        if (active) setResult(value);
      })
      .catch(() => {
        if (active) setError(true);
      });
    return () => {
      active = false;
      controller.abort();
    };
    // The parent remounts this disclosure when its identity or sources change.
  }, [opened, attempt]);
  const offset = frame.captured_at_unix_s - frame.timestamp_s;
  return (
    <div className="analysis-crops">
      <button
        className="text-button"
        aria-expanded={opened}
        onClick={() => setOpened((value) => !value)}
      >
        {opened ? "Hide analysis crops" : "View analysis crops"}
      </button>
      {opened && (
        <div className="analysis-crop-content">
          <small>
            Exact images sent for attribute analysis. These crops have separate
            retention from sampled full frames.
          </small>
          {!result && !error && (
            <span role="status">Loading analysis crops…</span>
          )}
          {result?.crops.map((crop) => (
            <figure key={crop.sample_id} className="analysis-crop-card">
              <img
                src={crop.image}
                alt={`Analysis crop for ${label(track)} track ${track.track_id}, source frame ${crop.frame_index}`}
              />
              <figcaption>
                <span>{timeLabel(offset + crop.timestamp_s, true)}</span>
                <span>Source frame {crop.frame_index}</span>
              </figcaption>
            </figure>
          ))}
          {result?.missing ? (
            <small role="status">
              {result.crops.length
                ? `${result.missing} source crop${result.missing === 1 ? " is" : "s are"} unavailable. Crops may have expired or were not archived.`
                : "No retained analysis crops are available for these source samples."}
            </small>
          ) : null}
          {(error || Boolean(result?.failed)) && (
            <>
              <small role="alert">
                Some analysis crops could not be loaded. Please try again.
              </small>
              <button
                className="text-button"
                onClick={() => setAttempt((value) => value + 1)}
              >
                Retry analysis crops
              </button>
            </>
          )}
        </div>
      )}
    </div>
  );
}
function CameraView({
  camera,
  frame,
  selected,
  globalSelection,
  choose,
  enlarged,
  expand,
  requestedAt,
  failed,
  paused,
  video,
  videoMode,
  controls,
  trackingFps,
  statusText,
  emptyText,
  trajectories = [],
  trajectoryStatus,
  trajectoryFrames,
  recordingPlaying = false,
  recordingWorker = false,
  onRecordingWorkerFailure,
  onFramePresented,
  showTrajectories,
  onToggleTrajectories,
  heatmap,
  showHeatmap,
  onToggleHeatmap,
  showRules,
  rulesAvailable,
  onToggleRules,
  editRules,
  scope,
}: {
  camera: Camera;
  frame: Frame | null;
  selected: Identity | null;
  globalSelection: GlobalTrackSelection | null;
  choose: (frame: Frame, track: Track) => void;
  enlarged: boolean;
  expand: () => void;
  requestedAt: number | null;
  failed: boolean;
  paused: boolean;
  video: React.ReactNode;
  videoMode: boolean;
  controls: React.ReactNode;
  trackingFps: number | null;
  statusText?: string;
  emptyText?: string;
  trajectories?: TrackTrajectory[];
  trajectoryStatus?: string;
  trajectoryFrames?: TrajectoryFrame[];
  recordingPlaying?: boolean;
  recordingWorker?: boolean;
  onRecordingWorkerFailure?: () => void;
  onFramePresented?: (frame: Frame) => void;
  showTrajectories: boolean;
  onToggleTrajectories: () => void;
  heatmap?: HeatmapSnapshot;
  showHeatmap: boolean;
  onToggleHeatmap: () => void;
  showRules: boolean;
  rulesAvailable: boolean;
  onToggleRules: () => void;
  editRules: () => void;
  scope: string;
}) {
  const imageRef = useRef<HTMLDivElement>(null);
  const rules = useVideoRules(
    camera.id,
    rulesAvailable && showRules && !videoMode,
    imageRef,
  );
  const [imageSize, setImageSize] = useState({ width: 0, height: 0 });
  useEffect(() => {
    const element = imageRef.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      setImageSize({
        width: entry.contentRect.width,
        height: entry.contentRect.height,
      });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  // SVG images use "meet" scaling, including letterboxing in camera tiles.
  const imageScale =
    frame && imageSize.width > 0 && imageSize.height > 0
      ? Math.min(imageSize.width / frame.width, imageSize.height / frame.height)
      : 1;
  const recording = camera.source_type === "recording";
  const presentations = new Map(
    frame?.tracks.map((track) => [
      track.track_id,
      recording
        ? {
            label: String(track.track_id),
            color: trackColor(track.track_id),
            title: `Recording track ${track.track_id}`,
            globalId: null,
          }
        : cameraTrackPresentation(frame, track, scope, requestedAt === null),
    ]),
  );
  const cameraName = camera.name || camera.id;
  const renderInWorker = recording && recordingWorker;
  const renderedTrajectories =
    recordingPlaying && !renderInWorker && frame && trajectoryFrames
      ? buildTrajectories(trajectoryFrames, frame)
      : trajectories;
  useLayoutEffect(() => {
    if (recordingPlaying && frame && !renderInWorker) onFramePresented?.(frame);
  }, [recordingPlaying, frame, renderInWorker, onFramePresented]);
  const selectedTrack = frame?.tracks.find((track) => {
    if (!recording && requestedAt === null && globalSelection)
      return sameGlobalSelection(
        globalSelection,
        cameraGlobalSelection(frame, track, scope, true),
      );
    return (
      selected &&
      identityKey(selected) ===
        identityKey({ ...frame, track_id: track.track_id })
    );
  });
  const historical = !recording && requestedAt !== null;
  const gap =
    frame &&
    requestedAt !== null &&
    requestedAt - frame.captured_at_unix_s >
      Math.max(5, 3 / (camera.archive?.fps || 1));
  const age = frame ? Date.now() / 1000 - frame.captured_at_unix_s : 0;
  const state =
    statusText ||
    (paused
      ? "Paused"
      : !historical && camera.status === "completed"
        ? "Finished"
        : videoMode
          ? "Live video"
          : historical
            ? gap
              ? "Recording gap"
              : "Playback"
            : camera.status === "offline"
              ? "Offline"
              : failed
                ? "Preview unavailable"
                : camera.status === "live" &&
                    frame &&
                    age > Math.max(5, 3 / (camera.archive?.fps || 1))
                  ? "Preview delayed"
                  : camera.status === "live"
                    ? camera.source_type === "recording"
                      ? "Replaying"
                      : "Live"
                    : camera.status === "offline"
                      ? "Offline"
                      : camera.status === "connecting"
                        ? "Connecting"
                        : "Metadata stale");
  return (
    <section
      className={`camera-card ${enlarged ? "expanded" : ""}`}
      aria-label={camera.id}
    >
      <header>
        <span>
          <Icon name="camera" size={17} />
          <strong
            title={
              cameraName === camera.id
                ? camera.id
                : `${cameraName} (${camera.id})`
            }
          >
            {cameraName}
          </strong>
        </span>
        <span className={`state ${state === "Live" ? "healthy" : ""}`}>
          {state}
        </span>
        <button
          className="icon-button"
          onClick={expand}
          aria-label={`${enlarged ? "Show grid" : "Enlarge"} ${camera.id}`}
        >
          <Icon name={enlarged ? "grid" : "expand"} size={17} />
        </button>
      </header>
      {!recording && controls}
      <div className="camera-image" ref={imageRef}>
        {videoMode ? (
          video || (
            <div className="camera-empty">Video paused while out of view.</div>
          )
        ) : frame && renderInWorker ? (
          <RecordingCanvas
            frame={frame}
            history={trajectoryFrames ?? []}
            zones={rules.zones}
            selected={selected}
            showRules={rulesAvailable && showRules}
            showTrajectories={showTrajectories}
            heatmap={showHeatmap ? heatmap : undefined}
            width={imageSize.width}
            height={imageSize.height}
            choose={choose}
            onPresented={onFramePresented!}
            onFailure={onRecordingWorkerFailure!}
          />
        ) : frame ? (
          <svg
            viewBox={`0 0 ${frame.width} ${frame.height}`}
            data-frame-id={frame.id}
            data-captured-at={frame.captured_at_unix_s}
            role="group"
            aria-label={
              recording
                ? `Tracked objects in frame ${frame.frame_index + 1}`
                : `Tracked objects at ${timeLabel(frame.captured_at_unix_s)}`
            }
          >
            <image
              href={frame.image}
              width={frame.width}
              height={frame.height}
            />
            {showHeatmap && !historical && heatmap && (
              <HeatmapOverlay
                heatmap={heatmap}
                width={frame.width}
                height={frame.height}
                label={`${cameraName} activity heatmap`}
              />
            )}
            {rulesAvailable && showRules && (
              <VideoRules
                zones={rules.zones}
                frame={frame}
                imageScale={imageScale}
              />
            )}
            {selectedTrack && (
              <g
                className="track-selection-guides"
                aria-hidden="true"
                style={{
                  color: presentations.get(selectedTrack.track_id)?.color,
                }}
              >
                {selectionGuides(selectedTrack, frame).map((guide, index) => (
                  <line
                    key={index}
                    x1={guide.start[0]}
                    y1={guide.start[1]}
                    x2={guide.end[0]}
                    y2={guide.end[1]}
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
              </g>
            )}
            {showTrajectories &&
              !historical &&
              renderedTrajectories.map((trajectory) => (
                <g
                  key={trajectory.trackId}
                  className="track-trajectory"
                  aria-label={`Trajectory for track ${trajectory.trackId}`}
                  style={{
                    color: presentations.get(trajectory.trackId)?.color,
                  }}
                >
                  <polyline
                    points={trajectory.points
                      .map((point) => point.join(","))
                      .join(" ")}
                    vectorEffect="non-scaling-stroke"
                  />
                  <circle
                    cx={trajectory.points[trajectory.points.length - 1][0]}
                    cy={trajectory.points[trajectory.points.length - 1][1]}
                    r={2.5 / imageScale}
                  />
                </g>
              ))}
            {frame.tracks.map((track) => {
              const active = track === selectedTrack;
              const presentation = presentations.get(track.track_id)!;
              const points = polygon(track);
              const [a, b, c, d] = track.geometry;
              const boxWidth = Math.abs(
                track.geometry_mode === "obb" ? c : c - a,
              );
              const boxHeight = Math.abs(
                track.geometry_mode === "obb" ? d : d - b,
              );
              const fontSize =
                Math.min(
                  14,
                  Math.max(
                    10,
                    Math.sqrt(boxWidth * boxHeight) * imageScale * 0.12,
                  ),
                ) / imageScale;
              const padding = fontSize * 0.2;
              const text = `${label(track)} · ${presentation.label}`;
              const x = Math.max(
                padding,
                Math.min(
                  Math.min(...points.map((point) => point[0])) + padding,
                  frame.width - text.length * fontSize * 0.65 - padding,
                ),
              );
              const y = Math.min(
                frame.height - padding - fontSize * 0.25,
                Math.max(
                  fontSize + padding,
                  Math.min(...points.map((point) => point[1])) - padding,
                ),
              );
              return (
                <g
                  key={track.track_id}
                  className={`track-box ${active ? "selected" : ""}`}
                  style={
                    {
                      color: presentation.color,
                      "--track-stroke-width": `${Math.max(2, frame.width / 450)}px`,
                    } as React.CSSProperties
                  }
                  onClick={() => choose(frame, track)}
                >
                  {/* Keep the accessible target on the box: a long label can
                      otherwise place its center outside the clickable geometry. */}
                  <g
                    role="button"
                    tabIndex={0}
                    aria-label={`Select ${label(track)} track ${track.track_id}`}
                    aria-pressed={Boolean(active)}
                    data-global-id={presentation.globalId || undefined}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        choose(frame, track);
                      }
                    }}
                  >
                    <title>{presentation.title}</title>
                    <polygon
                      points={points.map((p) => p.join(",")).join(" ")}
                      strokeWidth={Math.max(2, frame.width / 450)}
                      pointerEvents="all"
                    />
                  </g>
                  <text
                    aria-hidden="true"
                    x={x}
                    y={y}
                    fontSize={fontSize}
                    paintOrder="stroke"
                    stroke="#132321"
                    strokeWidth={fontSize * 0.1}
                  >
                    {text}
                  </text>
                </g>
              );
            })}
          </svg>
        ) : (
          <div className="camera-empty">
            <Icon name="camera" size={34} />
            <strong>
              {emptyText ||
                (historical
                  ? "No frame at this time"
                  : camera.archive
                    ? camera.live?.enabled
                      ? "Waiting for a tracked frame"
                      : "Waiting for a sampled frame"
                    : "Preview not available")}
            </strong>
            <p>
              {recording
                ? "Saved results stay available after processing stops."
                : historical
                  ? "Choose a time within this camera’s retained history."
                  : camera.status === "offline"
                    ? "The camera worker is not reachable."
                    : camera.live?.enabled
                      ? "Fresh frames appear when tracking starts."
                      : "Frames appear here when the worker starts archiving."}
            </p>
          </div>
        )}
        {!videoMode && frame && !renderInWorker && (
          <span className="frame-stamp">
            {recording
              ? `Frame ${frame.frame_index + 1} · ${recordingTime(frame.timestamp_s)}`
              : timeLabel(frame.captured_at_unix_s)}{" "}
            · {frame.tracks.length} objects
          </span>
        )}
      </div>
      {recording && controls}
      <div className="camera-overlay-controls">
        {rulesAvailable && (
          <label
            title={
              videoMode
                ? "Switch to tracked frames to show rules."
                : "Show this camera’s enabled regions and crossing lines."
            }
          >
            <input
              type="checkbox"
              aria-label={`Show rules for ${camera.id}`}
              checked={showRules}
              disabled={videoMode}
              onChange={onToggleRules}
            />
            Rules
          </label>
        )}
        <label
          title={
            videoMode
              ? "Switch to tracked frames to show trajectories."
              : historical
                ? "Trajectories are available in live tracked frames and saved recording results."
                : "Show the last 50 centroid positions for each visible track."
          }
        >
          <input
            type="checkbox"
            aria-label={`Show trajectories for ${camera.id}`}
            checked={showTrajectories}
            disabled={videoMode || historical}
            onChange={onToggleTrajectories}
          />
          Trajectories
        </label>
        <label
          title={
            videoMode
              ? "Switch to tracked frames to show activity."
              : historical
                ? "Heatmaps are available in live tracked frames and recording playback."
                : "Show where tracked objects spend time while this view is open."
          }
        >
          <input
            type="checkbox"
            aria-label={`Show heatmap for ${camera.id}`}
            checked={showHeatmap}
            disabled={videoMode || historical}
            onChange={onToggleHeatmap}
          />
          Heatmap
        </label>
        {showTrajectories && !videoMode && !historical && trajectoryStatus && (
          <span role="status">{trajectoryStatus}</span>
        )}
        {rulesAvailable && (
          <button className="camera-rules-edit" onClick={editRules}>
            Edit rules
          </button>
        )}
      </div>
      {showHeatmap && !videoMode && !historical && (
        <div className="camera-heatmap-legend">
          <span>
            {heatmap?.cells.length
              ? "Observed activity · last 60s"
              : "Collecting activity…"}
          </span>
          <span className="camera-heatmap-scale">
            Less <i aria-hidden="true" /> More
          </span>
          <small>
            {recording
              ? "Time at box centroids during playback. Resets on seek or run change."
              : "Time at box centroids observed in this view. Resets after interruptions."}
          </small>
        </div>
      )}
      {rulesAvailable && showRules && !videoMode && (
        <div className="camera-rule-status">
          {rules.status !== "ready" ? (
            <span role="status">
              {rules.status === "loading"
                ? "Loading rules…"
                : "Rules unavailable"}
            </span>
          ) : !rules.zones.length ? (
            <span>No enabled rules</span>
          ) : recording || historical ? (
            <>
              <span>Current rules · preview on saved tracks</span>
              <details>
                <summary>About rule previews</summary>
                <p>
                  Counts show observed object centroids inside each region in
                  this frame. Playback does not generate alerts.{" "}
                  {recording
                    ? "To evaluate new or changed rules, use Run again in Cameras."
                    : "Changed rules apply to new camera observations."}{" "}
                  Saved alerts are in Alerts.
                </p>
              </details>
            </>
          ) : (
            <span>Inside counts use this frame</span>
          )}
        </div>
      )}
      <footer>
        <span>
          {recording
            ? "Original frames · saved tracking results"
            : videoMode
              ? "Direct video"
              : !historical &&
                  camera.live?.enabled &&
                  camera.status !== "offline"
                ? `Up to ${camera.live.fps} FPS preview`
                : `${camera.archive?.fps || "—"} FPS sampled`}
        </span>
        <span>
          {videoMode
            ? "Use tracked frames to inspect objects"
            : historical
              ? "Recorded observation"
              : frame
                ? "Select a box to inspect"
                : "Awaiting evidence"}
        </span>
      </footer>
      {!recording &&
        !historical &&
        (trackingFps !== null ||
          camera.health?.latencies_s?.receipt_to_result?.p95 != null) && (
          <div className="camera-telemetry">
            {trackingFps !== null && (
              <span>{trackingFps.toFixed(1)} FPS tracked</span>
            )}
            {camera.health?.latencies_s?.receipt_to_result?.p95 != null && (
              <span title="95th percentile from decoder receipt to tracking result; excludes camera encoding and network delay.">
                {(
                  camera.health.latencies_s.receipt_to_result.p95 * 1000
                ).toFixed(0)}{" "}
                ms tracking p95
              </span>
            )}
            {frame && (
              <span title="Time since the decoder received this frame; camera and network latency are excluded.">
                {Math.max(0, age).toFixed(1)} s receipt age
              </span>
            )}
          </div>
        )}
    </section>
  );
}

function App() {
  const [hiddenRuleCameras, setHiddenRuleCameras] = useState<Set<string>>(
    () => new Set(),
  );
  const [trajectoryCameras, setTrajectoryCameras] = useState<Set<string>>(
    () => new Set(),
  );
  const [heatmapCameras, setHeatmapCameras] = useState<Set<string>>(
    () => new Set(),
  );
  const [workspace, updateWorkspace] = useState<WorkspaceName>(() =>
    workspaceFromHash(window.location.hash),
  );
  const setWorkspace = useCallback((next: WorkspaceName) => {
    const hash = `#${pages[next].path}`;
    if (window.location.hash !== hash) window.history.pushState(null, "", hash);
    updateWorkspace(next);
  }, []);
  useEffect(() => {
    const restore = () =>
      updateWorkspace(workspaceFromHash(window.location.hash));
    window.addEventListener("popstate", restore);
    window.addEventListener("hashchange", restore);
    return () => {
      window.removeEventListener("popstate", restore);
      window.removeEventListener("hashchange", restore);
    };
  }, []);
  const [scope, setScope] = useState("all");
  const [liveLayout, setLiveLayout] = useState<LiveLayout>(loadLiveLayout);
  useEffect(() => {
    try {
      localStorage.setItem(liveLayoutStorageKey, JSON.stringify(liveLayout));
    } catch {
      // Browsers that disable storage still support the current session layout.
    }
  }, [liveLayout]);
  const [groups, setGroups] = useState<CameraGroup[]>([]);
  const [groupsLoaded, setGroupsLoaded] = useState(false);
  const [groupsError, setGroupsError] = useState(false);
  const [retry, setRetry] = useState(0);
  const [focusAnalytics, setFocusAnalytics] = useState<AnalyticsFocus>();
  const [focusIncident, setFocusIncident] = useState<IncidentFocus>();
  const [focusGroundIncident, setFocusGroundIncident] =
    useState<GroundIncidentFocus>();
  const [groundRulesRequest, setGroundRulesRequest] = useState<{
    groupId: string;
    requestId: number;
  }>();
  const viewGroundAlerts = (groupId: string, eventId?: string) => {
    setFocusIncident(undefined);
    setFocusGroundIncident({ groupId, eventId, requestId: Date.now() });
    setWorkspace("incidents");
  };
  const openGroundRules = (groupId: string) => {
    setScope(groupScope(groupId));
    setLiveLayout((previous) => ({ ...previous, showMap: true }));
    setGroundRulesRequest({ groupId, requestId: Date.now() });
    setWorkspace("monitor");
  };
  const [recordingFocus, setRecordingFocus] = useState<{
    cameraId: string;
    requestId: number;
  }>();
  const [confirmation, setConfirmation] = useState<RegionConfirmation | null>(
    null,
  );
  const sound = useAlertSound();
  const [notificationStatus, setNotificationStatus] =
    useState<NotificationStatus>({ enabled: false, error: "" });
  const [alertRefresh, setAlertRefresh] = useState(0);
  const refreshAlerts = useCallback(
    () => setAlertRefresh((value) => value + 1),
    [],
  );
  const { summary: alertSummary, unavailable: alertCountUnavailable } =
    useAlertSummary(notificationStatus.enabled, alertRefresh);
  useEffect(() => {
    let active = true;
    let busy = false;
    const controller = new AbortController();
    async function poll() {
      if (busy) return;
      busy = true;
      try {
        const result = await api<{ groups: CameraGroup[] }>(
          "/api/camera-groups",
          controller.signal,
        );
        if (active) {
          setGroups(result.groups);
          setGroupsLoaded(true);
          setGroupsError(false);
        }
      } catch {
        if (active) setGroupsError(true);
      } finally {
        busy = false;
      }
    }
    void poll();
    const timer = setInterval(poll, 4000);
    return () => {
      active = false;
      controller.abort();
      clearInterval(timer);
    };
  }, [retry]);
  return (
    <>
      <ObservationWorkspace
        key={
          workspace === "cameras" ||
          workspace === "calibration" ||
          workspace === "incidents" ||
          workspace === "analytics"
            ? "management"
            : groupScopeKey(scope, groups)
        }
        trajectoryCameras={trajectoryCameras}
        heatmapCameras={heatmapCameras}
        toggleHeatmap={(cameraId) =>
          setHeatmapCameras((previous) => {
            const next = new Set(previous);
            if (next.has(cameraId)) next.delete(cameraId);
            else next.add(cameraId);
            return next;
          })
        }
        hiddenRuleCameras={hiddenRuleCameras}
        toggleRules={(cameraId) =>
          setHiddenRuleCameras((previous) => {
            const next = new Set(previous);
            if (next.has(cameraId)) next.delete(cameraId);
            else next.add(cameraId);
            return next;
          })
        }
        toggleTrajectory={(cameraId) =>
          setTrajectoryCameras((previous) => {
            const next = new Set(previous);
            if (next.has(cameraId)) next.delete(cameraId);
            else next.add(cameraId);
            return next;
          })
        }
        workspace={workspace}
        setWorkspace={setWorkspace}
        scope={scope}
        setScope={setScope}
        liveLayout={liveLayout}
        setLiveLayout={setLiveLayout}
        groups={groups}
        groupsLoaded={groupsLoaded}
        groupsError={groupsError}
        retryGroups={() => setRetry((value) => value + 1)}
        focusIncident={focusIncident}
        focusGroundIncident={focusGroundIncident}
        groundRulesRequest={groundRulesRequest}
        openGroundRules={openGroundRules}
        viewGroundAlerts={viewGroundAlerts}
        focusAnalytics={focusAnalytics}
        recordingFocus={recordingFocus}
        playRecording={(cameraId) => {
          setRecordingFocus({ cameraId, requestId: Date.now() });
          setScope("all");
          setWorkspace("recordings");
        }}
        configureAnalytics={(cameraId) => {
          setFocusAnalytics({ cameraId, requestId: Date.now() });
          setWorkspace("analytics");
        }}
        onRegionSaved={setConfirmation}
        onEnableSound={sound.enable}
        sound={sound}
        notificationStatus={notificationStatus}
        alertSummary={alertSummary}
        alertCountUnavailable={alertCountUnavailable}
        onAlertReviewed={refreshAlerts}
      />
      <Notifications
        scope={
          workspace === "monitor" ||
          workspace === "recordings" ||
          workspace === "investigate"
            ? scope
            : "all"
        }
        groups={groups}
        groupsLoaded={groupsLoaded}
        sound={sound}
        confirmation={confirmation}
        onStatus={setNotificationStatus}
        viewGround={viewGroundAlerts}
        view={(event) => {
          setFocusGroundIncident(undefined);
          setFocusIncident(
            event
              ? {
                  cameraId: event.camera_id,
                  eventId: event.id,
                  requestId: Date.now(),
                }
              : undefined,
          );
          setWorkspace("incidents");
        }}
      />
    </>
  );
}

function ObservationWorkspace({
  hiddenRuleCameras,
  toggleRules,
  trajectoryCameras,
  toggleTrajectory,
  heatmapCameras,
  toggleHeatmap,
  workspace,
  setWorkspace,
  scope,
  setScope,
  liveLayout,
  setLiveLayout,
  groups,
  groupsLoaded,
  groupsError,
  retryGroups,
  focusIncident,
  focusGroundIncident,
  groundRulesRequest,
  openGroundRules,
  viewGroundAlerts,
  focusAnalytics,
  recordingFocus,
  playRecording,
  configureAnalytics,
  onRegionSaved,
  onEnableSound,
  sound,
  notificationStatus,
  alertSummary,
  alertCountUnavailable,
  onAlertReviewed,
}: {
  hiddenRuleCameras: Set<string>;
  toggleRules: (cameraId: string) => void;
  trajectoryCameras: Set<string>;
  toggleTrajectory: (cameraId: string) => void;
  heatmapCameras: Set<string>;
  toggleHeatmap: (cameraId: string) => void;
  workspace: WorkspaceName;
  setWorkspace: (workspace: WorkspaceName) => void;
  scope: string;
  setScope: (scope: string) => void;
  liveLayout: LiveLayout;
  setLiveLayout: (layout: LiveLayout) => void;
  groups: CameraGroup[];
  groupsLoaded: boolean;
  groupsError: boolean;
  retryGroups: () => void;
  focusIncident?: IncidentFocus;
  focusGroundIncident?: GroundIncidentFocus;
  groundRulesRequest?: { groupId: string; requestId: number };
  openGroundRules: (groupId: string) => void;
  viewGroundAlerts: (groupId: string, eventId?: string) => void;
  focusAnalytics?: AnalyticsFocus;
  recordingFocus?: { cameraId: string; requestId: number };
  playRecording: (cameraId: string) => void;
  configureAnalytics: (cameraId: string) => void;
  onRegionSaved: (message: RegionConfirmation) => void;
  onEnableSound: () => Promise<boolean>;
  sound: ReturnType<typeof useAlertSound>;
  notificationStatus: NotificationStatus;
  alertSummary: AlertSummary | null;
  alertCountUnavailable: boolean;
  onAlertReviewed: () => void;
}) {
  const [cameras, setCameras] = useState<Camera[]>([]),
    [snapshots, setSnapshots] = useState<
      Record<
        string,
        { frame: Frame | null; at: number | null; paused?: boolean }
      >
    >({});
  const [liveSynchronizer] = useState(() => new LiveFrameSynchronizer());
  useEffect(() => () => liveSynchronizer.dispose(), [liveSynchronizer]);
  const [error, setError] = useState(""),
    [loading, setLoading] = useState(true);
  const [selection, setSelection] = useState<Identity | null>(null),
    [picked, setPicked] = useState<Frame | null>(null);
  const [globalSelection, setGlobalSelection] =
    useState<GlobalTrackSelection | null>(null);
  const [mapExpanded, setMapExpanded] = useState(false);
  const [tab, setTab] = useState("attributes"),
    [expanded, setExpanded] = useState<string | null>(null);
  const [at, setAt] = useState<number | null>(null),
    [playing, setPlaying] = useState(false);
  const [history, setHistory] = useState<Observation[]>([]),
    [historyError, setHistoryError] = useState("");
  const [sourceEvidence, setSourceEvidence] = useState<{
    key: string;
    row?: Observation;
    status: "loading" | "found" | "missing" | "error";
  } | null>(null);
  const [query, setQuery] = useState(""),
    [cameraFilter, setCameraFilter] = useState(""),
    [classFilter, setClassFilter] = useState("");
  const [attribute, setAttribute] = useState(""),
    [attributeValue, setAttributeValue] = useState("");
  const [from, setFrom] = useState(""),
    [to, setTo] = useState(""),
    [results, setResults] = useState<Observation[]>([]);
  const [searchState, setSearchState] = useState(""),
    [searched, setSearched] = useState(false);
  const selectionVersion = useRef(0);
  const searchRequest = useRef<AbortController | null>(null);
  const evidenceRequest = useRef<AbortController | null>(null);
  const imageUrls = useRef(new Set<string>());
  const ownFrame = useCallback((frame: Frame): Frame => {
    const copy = retainFrame(frame);
    if (copy.live_blob) imageUrls.current.add(copy.image);
    return copy;
  }, []);
  const onSnapshot = useCallback(
    (
      id: string,
      frame: Frame | null,
      requestedAt: number | null,
      paused = false,
    ) => {
      const copy = frame ? ownFrame(frame) : null;
      setSnapshots((previous) => ({
        ...previous,
        [id]: { frame: copy, at: requestedAt, paused },
      }));
    },
    [ownFrame],
  );
  useEffect(() => {
    const used = new Set([
      picked?.image,
      ...Object.values(snapshots).map((value) => value.frame?.image),
    ]);
    for (const url of imageUrls.current) {
      if (!used.has(url)) {
        URL.revokeObjectURL(url);
        imageUrls.current.delete(url);
      }
    }
  }, [snapshots, picked]);
  useEffect(
    () => () => {
      for (const url of imageUrls.current) URL.revokeObjectURL(url);
    },
    [],
  );
  const [historyRefresh, setHistoryRefresh] = useState(0);
  const group = selectedGroup(scope, groups);
  const scopedCameras = camerasInScope(cameras, groups, scope).filter(
    (camera) =>
      workspace === "recordings"
        ? camera.source_type === "recording"
        : workspace === "monitor"
          ? camera.source_type !== "recording"
          : true,
  );
  const scopedIds = new Set(scopedCameras.map((camera) => camera.id));
  const missingGroup = scope.startsWith("group:") && !group;
  const hasUngrouped =
    groupsLoaded && camerasInScope(cameras, groups, "ungrouped").length > 0;
  useEffect(() => {
    setExpanded(
      workspace === "recordings" ? (recordingFocus?.cameraId ?? null) : null,
    );
    setSelection(null);
    setPicked(null);
    setGlobalSelection(null);
    setMapExpanded(false);
    setAt(null);
    setPlaying(false);
  }, [workspace, recordingFocus]);
  useEffect(
    () => () => {
      selectionVersion.current++;
      searchRequest.current?.abort();
      evidenceRequest.current?.abort();
    },
    [],
  );

  useEffect(() => {
    let active = true,
      busy = false;
    const controller = new AbortController();
    async function poll() {
      if (busy) return;
      busy = true;
      try {
        const result = await api<{ cameras: Camera[] }>(
          "/api/cameras",
          controller.signal,
        );
        if (active) {
          setCameras(result.cameras);
          setError("");
        }
      } catch (e) {
        if (active)
          setError("Connection lost. Camera status may be out of date.");
      } finally {
        busy = false;
        if (active) setLoading(false);
      }
    }
    poll();
    const interval = setInterval(poll, 4000);
    return () => {
      active = false;
      controller.abort();
      clearInterval(interval);
    };
  }, []);
  const selectionId = selection ? identityKey(selection) : "";
  useEffect(() => {
    if (!selection) {
      setHistory([]);
      return;
    }
    if (
      cameras.find((camera) => camera.id === selection.camera_id)
        ?.source_type === "recording"
    ) {
      setHistory([]);
      setHistoryError(
        "Use the recording player to step through this run's saved frames.",
      );
      return;
    }
    let active = true;
    const controller = new AbortController();
    setHistoryError("");
    setHistory([]);
    const params = new URLSearchParams({
      session: selection.session_id,
      generation: String(selection.generation),
      track: String(selection.track_id),
    });
    api<{ observations: Observation[]; truncated: boolean }>(
      `/api/cameras/${selection.camera_id}/search?${params}`,
      controller.signal,
    )
      .then((data) => {
        if (active) {
          setHistory(data.observations);
          if (data.truncated)
            setHistoryError(
              "Showing the latest 250 samples. Search a narrower time range for earlier observations.",
            );
        }
      })
      .catch(() => {
        if (active) setHistoryError("History could not be loaded.");
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [selectionId, historyRefresh]);
  const earliest = Math.min(
    ...scopedCameras
      .filter((c) => c.source_type !== "recording")
      .map((c) => c.archive?.earliest)
      .filter((x): x is number => x != null),
  );
  const latest = Math.max(
    ...scopedCameras
      .filter((c) => c.source_type !== "recording")
      .map((c) => c.archive?.latest)
      .filter((x): x is number => x != null),
  );
  const hasHistory = Number.isFinite(earliest) && Number.isFinite(latest);
  useEffect(() => {
    if (!playing || !hasHistory) return;
    const interval = setInterval(
      () =>
        setAt((previous) => {
          const next = (previous ?? earliest) + 1;
          if (next >= latest) {
            setPlaying(false);
            return latest;
          }
          return next;
        }),
      1000,
    );
    return () => clearInterval(interval);
  }, [playing, earliest, latest, hasHistory]);

  function choose(frame: Frame, track: Track) {
    if (!scopedIds.has(frame.camera_id)) return;
    selectionVersion.current++;
    setSelection({ ...frame, track_id: track.track_id });
    setGlobalSelection(
      workspace === "monitor" && at === null
        ? cameraGlobalSelection(frame, track, scope, true)
        : null,
    );
    setPicked(ownFrame(frame));
    setTab("attributes");
    setHistoryRefresh((v) => v + 1);
  }
  async function jump(row: EvidenceLocation) {
    if (!scopedIds.has(row.camera_id)) return;
    if (
      cameras.find((camera) => camera.id === row.camera_id)?.source_type ===
      "recording"
    ) {
      setError("Use the recording player to choose a saved run and frame.");
      return;
    }
    evidenceRequest.current?.abort();
    const controller = new AbortController();
    evidenceRequest.current = controller;
    const version = ++selectionVersion.current;
    try {
      const result = await api<{ frame: Frame | null }>(
        `/api/cameras/${row.camera_id}/frame?id=${row.frame_id}`,
        controller.signal,
      );
      if (version !== selectionVersion.current) return;
      if (!result.frame) {
        setError("That evidence has expired from the retained history.");
        return;
      }
      const track = result.frame.tracks.find(
        (t) => t.track_id === row.track_id,
      );
      if (track) {
        setAt(row.seen);
        setPlaying(false);
        choose(result.frame, track);
        setError("");
      }
    } catch {
      if (!controller.signal.aborted && version === selectionVersion.current)
        setError("Evidence is currently unavailable.");
    }
  }
  async function search(event: React.FormEvent) {
    event.preventDefault();
    if (missingGroup || !scopedCameras.length) return;
    searchRequest.current?.abort();
    const controller = new AbortController();
    searchRequest.current = controller;
    setSearchState("Searching…");
    setSearched(true);
    const params = new URLSearchParams({
      q: query,
      camera: cameraFilter,
      ...groupSearchParameters(scope),
    });
    if (classFilter) params.set("class", classFilter);
    if (attribute) {
      params.set("attribute", attribute);
      params.set("value", attributeValue);
    }
    if (from) params.set("from", String(new Date(from).getTime() / 1000));
    if (to) params.set("to", String(new Date(to).getTime() / 1000));
    if (from && to && new Date(from) > new Date(to)) {
      setSearchState("Start time must precede end time.");
      return;
    }
    try {
      const data = await api<{
        observations: Observation[];
        unavailable: string[];
        truncated: boolean;
      }>(`/api/search?${params}`, controller.signal);
      if (controller.signal.aborted) return;
      setResults(
        data.observations.filter((row) => scopedIds.has(row.camera_id)),
      );
      setSearchState(
        [
          data.unavailable.length
            ? `Unavailable cameras: ${data.unavailable.join(", ")}`
            : "",
          data.truncated
            ? "Result limit reached. Narrow your time range or filters."
            : "",
        ]
          .filter(Boolean)
          .join(" "),
      );
    } catch {
      if (!controller.signal.aborted)
        setSearchState("Search failed. Please try again.");
    }
  }
  const displayedFrames: Record<string, Frame | null> = Object.fromEntries(
    Object.entries(snapshots)
      .filter(
        ([id, value]) =>
          scopedIds.has(id) &&
          (cameras.find((camera) => camera.id === id)?.source_type ===
            "recording" ||
            value.at === at),
      )
      .map(([id, value]) => [id, value.frame]),
  );
  const selectedLive = selection ? displayedFrames[selection.camera_id] : null;
  const matching =
    selectedLive &&
    (selectedLive.timestamp_source === "recording_media" ||
      at === null ||
      selectedLive.captured_at_unix_s <= at) &&
    selection &&
    selectedLive.session_id === selection.session_id &&
    selectedLive.generation === selection.generation &&
    selectedLive.tracks.some((t) => t.track_id === selection.track_id);
  const selectedFrame = matching
    ? selectedLive
    : picked &&
        scopedIds.has(picked.camera_id) &&
        (picked.timestamp_source === "recording_media" ||
          at === null ||
          picked.captured_at_unix_s <= at)
      ? picked
      : null;
  const rawSelectedTrack = selectedFrame?.tracks.find(
    (t) => t.track_id === selection?.track_id,
  );
  const selectedPresentation =
    selectedFrame &&
    rawSelectedTrack &&
    workspace === "monitor" &&
    cameras.find((camera) => camera.id === selectedFrame.camera_id)
      ?.source_type !== "recording"
      ? cameraTrackPresentation(
          selectedFrame,
          rawSelectedTrack,
          scope,
          at === null && Boolean(matching),
        )
      : null;
  useEffect(() => {
    // A camera-origin selection follows corrected live identity assignments.
    // Map-origin selections have no local anchor and remain global selections.
    if (
      workspace !== "monitor" ||
      at !== null ||
      !matching ||
      !selectedLive ||
      !rawSelectedTrack
    )
      return;
    const next = cameraGlobalSelection(
      selectedLive,
      rawSelectedTrack,
      scope,
      true,
    );
    setGlobalSelection((current) =>
      sameGlobalSelection(current, next) || (!current && !next)
        ? current
        : next,
    );
  }, [workspace, at, matching, selectedLive, rawSelectedTrack, scope]);
  const selectedTrack = rawSelectedTrack
    ? {
        ...rawSelectedTrack,
        association:
          selectedPresentation && !selectedPresentation.globalId
            ? null
            : associationInScope(rawSelectedTrack.association, scope),
      }
    : undefined;
  const rows = (
    workspace === "investigate"
      ? results.filter((row) => scopedIds.has(row.camera_id))
      : Object.values(displayedFrames)
          .flatMap((frame) =>
            frame ? frame.tracks.map((track) => observation(frame, track)) : [],
          )
          .sort(
            (a, b) =>
              a.camera_id.localeCompare(b.camera_id) || a.track_id - b.track_id,
          )
  ).map((row) => ({
    ...row,
    association: associationInScope(row.association, scope),
  }));
  const selectedState =
    at !== null
      ? matching || selectedFrame?.captured_at_unix_s === at
        ? "Recorded observation"
        : "Not in selected frame"
      : matching
        ? snapshots[selection!.camera_id]?.paused
          ? "Paused observation"
          : "Visible"
        : selectedLive && selectedLive.session_id !== selection?.session_id
          ? "Session ended"
          : "Not in latest frame";
  const attrs = selectedTrack?.attributes;
  const observed = attrs?.samples?.length
    ? Math.max(...attrs.samples.map((s) => s.timestamp_s))
    : null;
  const observedWall =
    selectedFrame && observed !== null
      ? selectedFrame.captured_at_unix_s - selectedFrame.timestamp_s + observed
      : null;
  const keys = attributeFields(attrs);
  const scores = Object.entries(attrs?.values || {}).filter(([key]) =>
    key.endsWith("_confidence"),
  );
  const samples =
    selectedFrame && attrs ? sourceSamples(selectedFrame, attrs.samples) : [];
  const evidenceKey =
    selection && samples.length ? JSON.stringify([selectionId, samples]) : "";
  const loadedEvidence =
    selectedFrame && selection
      ? findSupportingObservation(
          history,
          selectedFrame,
          selection.track_id,
          samples,
        )
      : undefined;
  useEffect(() => {
    if (
      !evidenceKey ||
      loadedEvidence ||
      !selectedFrame ||
      !selection ||
      selectedFrame.timestamp_source === "recording_media"
    ) {
      setSourceEvidence(null);
      return;
    }
    let active = true;
    const controller = new AbortController();
    setSourceEvidence({ key: evidenceKey, status: "loading" });
    lookupSupportingObservation(
      selectedFrame,
      selection.track_id,
      samples,
      (path, signal) => api<{ observations: Observation[] }>(path, signal),
      controller.signal,
    )
      .then((row) => {
        if (active)
          setSourceEvidence({
            key: evidenceKey,
            row,
            status: row ? "found" : "missing",
          });
      })
      .catch(() => {
        if (active) setSourceEvidence({ key: evidenceKey, status: "error" });
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [evidenceKey, loadedEvidence?.frame_id, historyRefresh]);
  const checkedEvidence =
    sourceEvidence?.key === evidenceKey ? sourceEvidence : null;
  const attributeEvidence =
    loadedEvidence ||
    (selectedFrame && selection && checkedEvidence?.row
      ? findSupportingObservation(
          [checkedEvidence.row],
          selectedFrame,
          selection.track_id,
          samples,
        )
      : undefined);
  const networkCameras = scopedCameras.filter(
    (camera) => camera.source_type !== "recording",
  );
  const recordingsOnly =
    workspace === "recordings" ||
    (scopedCameras.length > 0 && networkCameras.length === 0);
  const liveCount = networkCameras.filter(
    (camera) => camera.status === "live",
  ).length;
  const expandedCamera = expanded && scopedIds.has(expanded);
  const viewing = workspace === "monitor" || workspace === "recordings";
  const visibleCameras = expandedCamera
    ? scopedCameras.filter((c) => c.id === expanded)
    : scopedCameras;
  const liveSyncGroup = (camera: Camera): string | undefined => {
    if (
      workspace !== "monitor" ||
      at !== null ||
      camera.source_type === "recording"
    )
      return undefined;
    const candidates = groups.filter(
      (item) =>
        item.mode === "overlapping" && item.camera_ids.includes(camera.id),
    );
    // In All cameras, ambiguous membership cannot select a shared clock safely.
    const selected =
      group?.mode === "overlapping"
        ? group
        : candidates.length === 1
          ? candidates[0]
          : undefined;
    return selected &&
      visibleCameras.filter(
        (item) =>
          item.source_type !== "recording" &&
          selected.camera_ids.includes(item.id),
      ).length > 1
      ? selected.id
      : undefined;
  };

  return (
    <div className="app-shell">
      <Navigation
        workspace={workspace}
        alertCount={alertSummary?.needs_review ?? null}
        alertCountUnavailable={alertCountUnavailable}
        navigate={(next) => {
          setWorkspace(next);
          setPlaying(false);
          requestAnimationFrame(() =>
            document.getElementById("page-title")?.focus(),
          );
        }}
      />
      <div className="workspace">
        <header className="topbar">
          <div className="topbar-status">
            <span className={`connection ${error ? "warn" : ""}`} />
            {error ? "Connection issue" : loading ? "Connecting…" : "Connected"}
          </div>
          <div className="topbar-tools">
            <AlertSoundControls sound={sound} status={notificationStatus} />
            <details className="workspace-details">
              <summary>Workspace details</summary>
              <div>
                <p>
                  Local time ·{" "}
                  {Intl.DateTimeFormat().resolvedOptions().timeZone}
                </p>
                <p className="notification-scope">
                  Notifications:{" "}
                  {viewing || workspace === "investigate"
                    ? scope === "all"
                      ? "all cameras"
                      : group?.name || "current camera group"
                    : "all cameras"}
                </p>
                <p>Sound applies to rules with sound enabled.</p>
              </div>
            </details>
            <SessionControls />
          </div>
        </header>
        <div className="page-heading">
          <div>
            <h1 id="page-title" tabIndex={-1}>
              {pages[workspace].label}
            </h1>
            <p>{pages[workspace].description}</p>
          </div>
        </div>
        {error && (
          <div className="notice error" role="alert">
            {error}
          </div>
        )}
        {workspace === "analytics" ? (
          <AnalyticsWorkspace
            groups={groups}
            openGroundRules={openGroundRules}
            cameras={cameras}
            focusAnalytics={focusAnalytics}
            onRegionSaved={onRegionSaved}
            onEnableSound={onEnableSound}
          />
        ) : workspace === "incidents" ? (
          <Incidents
            groups={groups}
            focusGroundIncident={focusGroundIncident}
            groupNeedsReview={alertSummary?.groups}
            openGroundRules={openGroundRules}
            cameras={cameras}
            needsReview={alertSummary?.cameras}
            onReviewed={onAlertReviewed}
            focusIncident={focusIncident}
            configureAnalytics={configureAnalytics}
            onRegionSaved={onRegionSaved}
            onEnableSound={onEnableSound}
          />
        ) : workspace === "calibration" ? (
          <Calibration
            cameras={cameras}
            initialGroupId={
              group?.mode === "overlapping" ? group.id : undefined
            }
          />
        ) : workspace === "cameras" ? (
          <Cameras
            cameras={cameras}
            groups={groups}
            refreshGroups={retryGroups}
            configureAnalytics={configureAnalytics}
            playRecording={playRecording}
            calibrate={(id) => {
              setScope(groupScope(id));
              setWorkspace("calibration");
            }}
          />
        ) : (
          <>
            <section
              className="group-toolbar"
              aria-label="Camera group workspace"
            >
              <label>
                Camera group
                <select
                  aria-label="Camera group"
                  value={scope}
                  onChange={(event) => setScope(event.target.value)}
                >
                  <option value="all">All cameras</option>
                  {groups.map((item) => (
                    <option key={item.id} value={groupScope(item.id)}>
                      {item.name}
                    </option>
                  ))}
                  {(hasUngrouped || scope === "ungrouped") && (
                    <option value="ungrouped">Ungrouped cameras</option>
                  )}
                  {missingGroup && (
                    <option value={scope}>Unavailable group</option>
                  )}
                </select>
              </label>
              {workspace === "monitor" && (
                <LiveViewControls
                  showMap={liveLayout.showMap}
                  onShowMapChange={(showMap) => {
                    setLiveLayout({ ...liveLayout, showMap });
                    setMapExpanded(false);
                  }}
                  camerasPerRow={liveLayout.camerasPerRow}
                  onCamerasPerRowChange={(camerasPerRow) =>
                    setLiveLayout({ ...liveLayout, camerasPerRow })
                  }
                />
              )}
              <div className="group-context" aria-live="polite">
                {group && (
                  <span className="tag">{groupStatusLabel(group)}</span>
                )}
                <span>
                  {loading
                    ? "Loading cameras…"
                    : `${scopedCameras.length} camera${scopedCameras.length === 1 ? "" : "s"}`}
                </span>
                {!groupsLoaded && !groupsError && (
                  <small>Loading camera groups…</small>
                )}
                {groupsLoaded && !groups.length && scope === "all" && (
                  <small>No groups yet. Organize cameras in Cameras.</small>
                )}
                {scope === "ungrouped" && (
                  <small>Cameras outside all defined groups.</small>
                )}
                {group?.invalidated_reason && (
                  <small>{group.invalidated_reason}</small>
                )}
                {missingGroup && (
                  <small role="alert">
                    This group is no longer available. Choose another group or
                    All cameras.
                  </small>
                )}
              </div>
              <button
                className="button"
                onClick={() =>
                  setWorkspace(
                    group?.mode === "overlapping" ? "calibration" : "cameras",
                  )
                }
              >
                {group?.mode === "overlapping"
                  ? "Calibrate group"
                  : "Manage groups"}
              </button>
              {groupsError && (
                <div className="group-error" role="alert">
                  <span>
                    {groupsLoaded
                      ? "Camera groups could not be refreshed. Showing the last known grouping."
                      : "Camera groups could not be loaded. All cameras remain available."}
                  </span>
                  <button className="text-button" onClick={retryGroups}>
                    Retry camera groups
                  </button>
                </div>
              )}
            </section>
            <div className="summary-strip">
              <div>
                <Icon name="camera" />
                <span>
                  <strong>
                    {loading
                      ? "—"
                      : recordingsOnly
                        ? scopedCameras.length
                        : `${liveCount} / ${networkCameras.length}`}
                  </strong>{" "}
                  {recordingsOnly ? "Recordings" : "Cameras live"}
                </span>
              </div>
              <div>
                <Icon name="target" />
                <span>
                  <strong>
                    {Object.values(displayedFrames).reduce(
                      (sum, f) => sum + (f?.tracks.length || 0),
                      0,
                    )}
                  </strong>{" "}
                  Objects in view
                </span>
              </div>
              <div>
                <Icon name="clock" />
                <span>
                  <strong>
                    {recordingsOnly
                      ? "Saved results"
                      : at === null
                        ? "Live"
                        : timeLabel(at)}
                  </strong>{" "}
                  {recordingsOnly
                    ? "Each recording has its own player"
                    : at === null
                      ? "Visible camera observations"
                      : "Playback time"}
                </span>
              </div>
              <AssociationStatus
                group={group}
                ungrouped={scope === "ungrouped"}
                missingGroup={missingGroup}
              />
            </div>
            <div
              className={`work-area ${selection ? "" : "without-inspector"} ${workspace === "monitor" ? "live-work-area" : ""}`}
            >
              <main>
                {workspace === "investigate" && (
                  <form className="search-panel" onSubmit={search}>
                    <div className="section-heading">
                      <div>
                        <h2>Search observations</h2>
                        <p>
                          Match attributes observed within the selected period.
                        </p>
                      </div>
                      <Icon name="search" />
                    </div>
                    <div className="search-top">
                      <label className="search-field">
                        <span>Keywords or track ID</span>
                        <input
                          value={query}
                          onChange={(e) => setQuery(e.target.value)}
                          maxLength={128}
                          placeholder="Blue jacket, backpack, 42…"
                        />
                      </label>
                      <label>
                        Camera
                        <select
                          aria-label="Camera"
                          value={cameraFilter}
                          onChange={(e) => setCameraFilter(e.target.value)}
                        >
                          <option value="">
                            {scope === "all"
                              ? "All cameras"
                              : "All cameras in this group"}
                          </option>
                          {scopedCameras.map((c) => (
                            <option key={c.id}>{c.id}</option>
                          ))}
                        </select>
                      </label>
                      <label>
                        Class ID
                        <input
                          type="number"
                          min="0"
                          value={classFilter}
                          onChange={(e) => setClassFilter(e.target.value)}
                          placeholder="All classes"
                        />
                      </label>
                    </div>
                    <div className="search-bottom">
                      <label>
                        From
                        <input
                          type="datetime-local"
                          value={from}
                          onChange={(e) => setFrom(e.target.value)}
                        />
                      </label>
                      <label>
                        To
                        <input
                          type="datetime-local"
                          value={to}
                          onChange={(e) => setTo(e.target.value)}
                        />
                      </label>
                      <label>
                        Attribute
                        <input
                          value={attribute}
                          onChange={(e) => setAttribute(e.target.value)}
                          placeholder="e.g. upper_color"
                          maxLength={128}
                        />
                      </label>
                      <label>
                        Value contains
                        <input
                          value={attributeValue}
                          onChange={(e) => setAttributeValue(e.target.value)}
                          placeholder="e.g. blue"
                          maxLength={128}
                        />
                      </label>
                      <button
                        className="button primary"
                        type="submit"
                        disabled={
                          searchState === "Searching…" ||
                          missingGroup ||
                          !scopedCameras.length
                        }
                      >
                        Search
                      </button>
                    </div>
                    {searchState && (
                      <p className="search-message" role="status">
                        {searchState}
                      </p>
                    )}
                  </form>
                )}
                {viewing && (
                  <div
                    className={
                      workspace === "monitor"
                        ? `live-camera-layout ${liveLayout.showMap ? "with-map" : ""} ${liveLayout.showMap && mapExpanded ? "map-expanded" : ""}`
                        : undefined
                    }
                  >
                    <section
                      className={
                        workspace === "monitor"
                          ? "live-camera-feeds"
                          : undefined
                      }
                      aria-label="Camera feeds"
                    >
                      <div className="section-heading camera-heading">
                        <h2>
                          {workspace === "recordings"
                            ? "Saved recordings"
                            : "Camera views"}{" "}
                          <span className="count">{scopedCameras.length}</span>
                        </h2>
                        <span>
                          Exact frame overlays ·{" "}
                          {scopedCameras.every(
                            (camera) => camera.source_type === "recording",
                          )
                            ? "saved recording results"
                            : at === null
                              ? "offscreen views pause"
                              : "sampled playback"}
                        </span>
                      </div>
                      <div
                        className={`camera-grid ${expandedCamera || scopedCameras.length === 1 ? "single" : ""}`}
                        data-columns={
                          workspace === "monitor"
                            ? liveLayout.camerasPerRow
                            : undefined
                        }
                        style={
                          workspace === "monitor" &&
                          liveLayout.camerasPerRow !== "auto"
                            ? ({
                                "--camera-columns": liveLayout.camerasPerRow,
                              } as React.CSSProperties)
                            : undefined
                        }
                      >
                        {visibleCameras.map((camera) => (
                          <CameraFeed
                            key={camera.id}
                            camera={camera}
                            at={at}
                            onSnapshot={onSnapshot}
                            liveSync={
                              liveSyncGroup(camera)
                                ? {
                                    coordinator: liveSynchronizer,
                                    groupId: liveSyncGroup(camera)!,
                                  }
                                : undefined
                            }
                            showTrajectories={trajectoryCameras.has(camera.id)}
                            showHeatmap={heatmapCameras.has(camera.id)}
                            onToggleHeatmap={() => toggleHeatmap(camera.id)}
                            onToggleTrajectories={() =>
                              toggleTrajectory(camera.id)
                            }
                          >
                            {(feed) => (
                              <CameraView
                                {...feed}
                                camera={camera}
                                scope={scope}
                                rulesAvailable={
                                  notificationStatus.enabled ||
                                  Boolean(notificationStatus.error)
                                }
                                showRules={!hiddenRuleCameras.has(camera.id)}
                                onToggleRules={() => toggleRules(camera.id)}
                                editRules={() => configureAnalytics(camera.id)}
                                selected={selection}
                                globalSelection={
                                  workspace === "monitor" && at === null
                                    ? globalSelection
                                    : null
                                }
                                choose={choose}
                                requestedAt={
                                  camera.source_type === "recording" ? null : at
                                }
                                enlarged={expanded === camera.id}
                                expand={() =>
                                  setExpanded(
                                    expanded === camera.id ? null : camera.id,
                                  )
                                }
                              />
                            )}
                          </CameraFeed>
                        ))}
                        {!scopedCameras.length && (
                          <div className="empty-panel">
                            <Icon name="camera" size={36} />
                            <h2>
                              {loading
                                ? "Connecting to your cameras"
                                : workspace === "recordings"
                                  ? "No recordings in this view"
                                  : scope === "all"
                                    ? "No cameras available"
                                    : "No cameras in this group"}
                            </h2>
                            <p>
                              {loading
                                ? "Reading the deployment’s camera services."
                                : workspace === "recordings"
                                  ? "Load a folder in Cameras, then process it to view saved tracking results."
                                  : scope === "all"
                                    ? "Check that the monitor can reach the configured workers."
                                    : "Choose another group or All cameras to continue."}
                            </p>
                          </div>
                        )}
                      </div>
                    </section>
                    {workspace === "monitor" && liveLayout.showMap && (
                      <aside
                        className="live-camera-map"
                        aria-label="Camera group map"
                      >
                        {at !== null ? (
                          <section className="ground-group-picker">
                            <h2>Live map paused</h2>
                            <p>
                              Return to live cameras to see their current ground
                              positions alongside the video.
                            </p>
                            <button
                              className="button"
                              onClick={() => {
                                setAt(null);
                                setPlaying(false);
                              }}
                            >
                              Return to live
                            </button>
                          </section>
                        ) : (
                          <LiveGroupView
                            rulesEnabled={notificationStatus.enabled}
                            group={group}
                            groups={groups}
                            onOpenAlerts={
                              group
                                ? () => viewGroundAlerts(group.id)
                                : undefined
                            }
                            rulesEditorRequest={
                              groundRulesRequest?.groupId === group?.id
                                ? groundRulesRequest?.requestId
                                : undefined
                            }
                            cameras={scopedCameras}
                            loading={!groupsLoaded && !groupsError}
                            unavailable={groupsError}
                            selectGroup={(id) => setScope(groupScope(id))}
                            onCalibrate={() => setWorkspace("calibration")}
                            onManageGroups={() => setWorkspace("cameras")}
                            expanded={mapExpanded}
                            onExpandedChange={setMapExpanded}
                            selection={globalSelection}
                            onSelect={(next) => {
                              setGlobalSelection(next);
                              selectionVersion.current++;
                              setSelection(null);
                              setPicked(null);
                            }}
                          />
                        )}
                      </aside>
                    )}
                  </div>
                )}
                <section className="object-section">
                  <div className="section-heading">
                    <h2>
                      {viewing ? "Objects in view" : "Matching tracks"}{" "}
                      <span className="count">{rows.length}</span>
                    </h2>
                    <span>
                      {viewing
                        ? "Select a row to inspect"
                        : "One matching observation per camera track"}
                    </span>
                  </div>
                  <div className="table-scroll">
                    <table>
                      <thead>
                        <tr>
                          <th>Object</th>
                          <th>Camera</th>
                          <th>Observed attributes</th>
                          <th>Last shown</th>
                          <th />
                        </tr>
                      </thead>
                      <tbody>
                        {rows.map((row) => {
                          const key = identityKey(row),
                            selected = selectionId === key;
                          const frame = displayedFrames[row.camera_id];
                          const presentation =
                            workspace === "monitor" &&
                            frame?.id === row.frame_id &&
                            cameras.find(
                              (camera) => camera.id === row.camera_id,
                            )?.source_type !== "recording"
                              ? cameraTrackPresentation(
                                  frame,
                                  row,
                                  scope,
                                  at === null,
                                )
                              : null;
                          return (
                            <tr
                              key={key}
                              className={selected ? "selected" : ""}
                            >
                              <td>
                                <button
                                  className="object-button"
                                  onClick={() =>
                                    viewing && frame
                                      ? choose(frame, row)
                                      : jump(row)
                                  }
                                >
                                  {frame && frame.id === row.frame_id ? (
                                    <span className="thumb">
                                      <Crop frame={frame} track={row} />
                                    </span>
                                  ) : (
                                    <span className="thumb placeholder">
                                      <Icon name="target" />
                                    </span>
                                  )}
                                  <span>
                                    <strong>
                                      {label(row)}{" "}
                                      <span
                                        className="mono"
                                        title={presentation?.title}
                                        style={{
                                          color: presentation?.color,
                                        }}
                                        data-global-id={
                                          presentation?.globalId || undefined
                                        }
                                      >
                                        {presentation?.label ||
                                          `T${row.track_id}`}
                                      </span>
                                    </strong>
                                    <small>
                                      {presentation &&
                                        `Local L${row.track_id} · `}
                                      Session {row.session_id.slice(0, 8)}
                                    </small>
                                  </span>
                                </button>
                              </td>
                              <td>{row.camera_id}</td>
                              <td>
                                <div className="chips">
                                  {attributeFields(row.attributes)
                                    .slice(0, 2)
                                    .map((key) => (
                                      <span key={key} title={key}>
                                        {formatValue(
                                          row.attributes?.values?.[key],
                                        )}
                                      </span>
                                    ))}
                                  {!row.attributes?.values && (
                                    <span className="muted">
                                      Not yet observed
                                    </span>
                                  )}
                                </div>
                              </td>
                              <td className="mono">
                                {frame?.timestamp_source === "recording_media"
                                  ? recordingTime(row.timestamp_s)
                                  : timeLabel(row.seen)}
                              </td>
                              <td>
                                {selected && (
                                  <span className="selected-label">
                                    Selected
                                  </span>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                  {!rows.length && (
                    <div className="table-empty">
                      <Icon name={viewing ? "target" : "search"} size={26} />
                      <strong>
                        {workspace === "investigate"
                          ? searched
                            ? "No matching observations"
                            : "Start with a camera, time, or attribute"
                          : "No objects in the displayed frames"}
                      </strong>
                      <p>
                        {workspace === "investigate"
                          ? "Search covers retained sampled evidence. Try a wider time range."
                          : "A healthy camera can have no detections. Stream status is shown above."}
                      </p>
                    </div>
                  )}
                </section>
                {scopedCameras.some(
                  (camera) => camera.source_type !== "recording",
                ) && (
                  <section className="timeline">
                    <div className="timeline-top">
                      <span>
                        <Icon name="clock" />
                        <strong>Shared timeline</strong>
                        <span className="tag">Sampled history</span>
                      </span>
                      <span>{at === null ? "LIVE" : timeLabel(at, true)}</span>
                    </div>
                    <div className="timeline-controls">
                      <button
                        className="icon-button"
                        aria-label={
                          playing ? "Pause playback" : "Play sampled history"
                        }
                        disabled={!hasHistory}
                        onClick={() => {
                          if (at === null) setAt(earliest);
                          setPlaying(!playing);
                        }}
                      >
                        <Icon name={playing ? "pause" : "play"} />
                      </button>
                      <input
                        aria-label="Playback time"
                        type="range"
                        min={hasHistory ? earliest : 0}
                        max={hasHistory ? latest : 1}
                        step="0.1"
                        disabled={!hasHistory}
                        value={
                          hasHistory
                            ? Math.min(latest, Math.max(earliest, at ?? latest))
                            : 0
                        }
                        onChange={(e) => {
                          // Range inputs can round a timestamp below the first retained frame.
                          setAt(
                            Math.min(
                              latest,
                              Math.max(earliest, Number(e.target.value)),
                            ),
                          );
                          setPlaying(false);
                        }}
                      />
                      <button
                        className={`live-pill ${at === null ? "active" : ""}`}
                        onClick={() => {
                          setAt(null);
                          setPlaying(false);
                        }}
                      >
                        Live
                      </button>
                    </div>
                    <div className="timeline-labels">
                      <span>{timeLabel(hasHistory ? earliest : null)}</span>
                      <span>
                        Frames use capture receipt time; cameras may have
                        different delays.
                      </span>
                      <span>{timeLabel(hasHistory ? latest : null)}</span>
                    </div>
                  </section>
                )}
              </main>
              {selection && (
                <aside className="inspector">
                  <div className="inspector-heading">
                    <span>
                      <Icon name="target" />
                      <strong>Object inspector</strong>
                    </span>
                    {selection && (
                      <button
                        className="icon-button"
                        aria-label="Clear selected object"
                        onClick={() => {
                          selectionVersion.current++;
                          setSelection(null);
                          setGlobalSelection(null);
                          setPicked(null);
                        }}
                      >
                        <Icon name="close" size={18} />
                      </button>
                    )}
                  </div>
                  {selectedFrame && selectedTrack && selection ? (
                    <>
                      <div className="inspector-crop">
                        <Crop frame={selectedFrame} track={selectedTrack} />
                        <span className="evidence-label">
                          {selectedFrame.retained === false
                            ? selectedFrame.timestamp_source ===
                              "recording_media"
                              ? "Recorded observation · "
                              : "Live observation · "
                            : "Observation · "}
                          {selectedFrame.timestamp_source === "recording_media"
                            ? `Frame ${selectedFrame.frame_index + 1} · ${recordingTime(selectedFrame.timestamp_s)}`
                            : timeLabel(selectedFrame.captured_at_unix_s)}
                        </span>
                      </div>
                      <div className="object-title">
                        <div>
                          <span className="eyebrow">
                            {selectedPresentation?.globalId
                              ? "GLOBAL TRACK"
                              : "CAMERA TRACK"}
                          </span>
                          <h2>
                            {label(selectedTrack)}{" "}
                            <span
                              className="mono"
                              title={selectedPresentation?.title}
                              style={{ color: selectedPresentation?.color }}
                              data-global-id={
                                selectedPresentation?.globalId || undefined
                              }
                            >
                              {selectedPresentation?.label ||
                                `T${selectedTrack.track_id}`}
                            </span>
                          </h2>
                          <p>
                            {selection.camera_id} ·{" "}
                            {selectedPresentation &&
                              `Local L${selectedTrack.track_id} · `}
                            Session {selection.session_id.slice(0, 8)}
                          </p>
                        </div>
                        <span className="tag">{selectedState}</span>
                      </div>
                      {selectedTrack.association && (
                        <GlobalIdentity
                          key={selectedTrack.association.global_id}
                          assignment={selectedTrack.association}
                          selection={selection}
                          jump={jump}
                          cameraIds={
                            scope === "all" ? undefined : [...scopedIds]
                          }
                          groupId={group?.id}
                        />
                      )}
                      <div
                        className="inspector-tabs"
                        role="tablist"
                        aria-label="Object details"
                      >
                        {["attributes", "history", "diagnostics"].map(
                          (name) => (
                            <button
                              key={name}
                              role="tab"
                              aria-selected={tab === name}
                              onClick={() => {
                                setTab(name);
                                if (name === "history")
                                  setHistoryRefresh((v) => v + 1);
                              }}
                            >
                              {name}
                            </button>
                          ),
                        )}
                      </div>
                      <div className="inspector-body">
                        {tab === "attributes" && (
                          <>
                            <div className="section-heading">
                              <h3>Observed attributes</h3>
                              <span className="count">{keys.length}</span>
                            </div>
                            {keys.length ? (
                              keys.map((key) => (
                                <button
                                  className="attribute-row"
                                  key={key}
                                  disabled={
                                    selectedFrame.timestamp_source ===
                                    "recording_media"
                                  }
                                  onClick={() => {
                                    setTab("history");
                                    setHistoryRefresh((v) => v + 1);
                                    if (attributeEvidence)
                                      jump(attributeEvidence);
                                  }}
                                >
                                  <span>{key.replaceAll("_", " ")}</span>
                                  <strong>
                                    {formatValue(attrs?.values?.[key])}
                                  </strong>
                                </button>
                              ))
                            ) : (
                              <div className="attribute-empty">
                                <Icon name="target" />
                                <strong>
                                  {attrs?.status === "failed"
                                    ? "Attribute analysis unavailable"
                                    : "Attributes not yet observed"}
                                </strong>
                                <p>
                                  Unknown means no supported value was returned.
                                  It does not mean the attribute is absent.
                                </p>
                              </div>
                            )}
                            {attrs && (
                              <div className="provenance">
                                <span className="eyebrow">
                                  OBSERVATION SOURCE
                                </span>
                                <strong>{selection.camera_id}</strong>
                                <span>{timeLabel(observedWall, true)}</span>
                                <span>
                                  {attrs.samples.length} source frame
                                  {attrs.samples.length === 1 ? "" : "s"} ·{" "}
                                  {attrs.status}
                                </span>
                                {attributeEvidence ? (
                                  <button
                                    className="text-button"
                                    disabled={
                                      selectedFrame.timestamp_source ===
                                      "recording_media"
                                    }
                                    onClick={() => jump(attributeEvidence)}
                                  >
                                    View supporting frame
                                  </button>
                                ) : (
                                  <small>
                                    {evidenceKey &&
                                    (!checkedEvidence ||
                                      checkedEvidence.status === "loading")
                                      ? "Looking up the supporting frame…"
                                      : checkedEvidence?.status === "error"
                                        ? "Supporting frame could not be checked. Refresh track history to retry."
                                        : "The full supporting frame was not retained. History shows available sampled frames."}
                                  </small>
                                )}
                                {analysisSamples(selectedFrame, attrs).length >
                                  0 && (
                                  <AnalysisCrops
                                    key={JSON.stringify([
                                      identityKey({
                                        ...selectedFrame,
                                        track_id: selectedTrack.track_id,
                                      }),
                                      selectedTrack.class_id,
                                      attrs.model,
                                      analysisSamples(selectedFrame, attrs),
                                    ])}
                                    frame={selectedFrame}
                                    track={selectedTrack}
                                    attribute={attrs}
                                  />
                                )}
                              </div>
                            )}
                            <div className="inspector-note">
                              Attributes reflect observations up to this frame.
                              They are not a permanent identity or a
                              cross-camera match.
                            </div>
                            <button
                              className="button full"
                              onClick={() => {
                                setWorkspace("investigate");
                                setCameraFilter(selection.camera_id);
                                setQuery(String(selection.track_id));
                              }}
                            >
                              Search this object
                            </button>
                          </>
                        )}
                        {tab === "history" && (
                          <>
                            <div className="section-heading">
                              <h3>Track history</h3>
                              <span>{history.length} samples</span>
                            </div>
                            {historyError && <p role="alert">{historyError}</p>}
                            {!history.length && !historyError && (
                              <p className="muted">
                                No retained samples for this track.
                              </p>
                            )}
                            <div className="history-list">
                              {history.map((row) => (
                                <button
                                  key={row.frame_id}
                                  className={
                                    row.frame_id === selectedFrame.id
                                      ? "current"
                                      : ""
                                  }
                                  onClick={() => jump(row)}
                                >
                                  <span className="history-dot" />
                                  <span>
                                    <strong>{timeLabel(row.seen)}</strong>
                                    <small>
                                      {row.camera_id} ·{" "}
                                      {row.attributes?.status === "completed"
                                        ? "Attributes available"
                                        : "Tracking observation"}
                                    </small>
                                  </span>
                                  <span className="mono">T{row.track_id}</span>
                                </button>
                              ))}
                            </div>
                          </>
                        )}
                        {tab === "diagnostics" && (
                          <>
                            <h3>Observation diagnostics</h3>
                            <dl className="diagnostics">
                              <dt>Detection score</dt>
                              <dd>{selectedTrack.score.toFixed(3)}</dd>
                              <dt>Attribute scores</dt>
                              <dd>
                                {scores.length
                                  ? scores
                                      .map(
                                        ([key, value]) =>
                                          `${key.replaceAll("_", " ")}: ${formatValue(value)}`,
                                      )
                                      .join(" · ")
                                  : "Not supplied"}
                              </dd>
                              <dt>Cross-camera match</dt>
                              <dd>
                                {selectedTrack.association?.global_id ||
                                  "Not confirmed for this observation"}
                              </dd>
                              {selectedTrack.association && (
                                <>
                                  <dt>Calibration group</dt>
                                  <dd>{selectedTrack.association.group_id}</dd>
                                  <dt>Calibration version</dt>
                                  <dd>
                                    {
                                      selectedTrack.association
                                        .calibration_version
                                    }
                                  </dd>
                                </>
                              )}
                              <dt>Class ID</dt>
                              <dd>{selectedTrack.class_id}</dd>
                              <dt>Geometry</dt>
                              <dd>
                                {selectedTrack.geometry_mode.toUpperCase()}
                              </dd>
                              <dt>Frame index</dt>
                              <dd>{selectedFrame.frame_index}</dd>
                              <dt>Source time</dt>
                              <dd>{selectedFrame.timestamp_s.toFixed(3)} s</dd>
                              <dt>Time source</dt>
                              <dd>{selectedFrame.timestamp_source}</dd>
                              <dt>Attribute model</dt>
                              <dd>{attrs?.model || "No result"}</dd>
                              <dt>Result completed</dt>
                              <dd>
                                {attrs?.created_at
                                  ? new Date(attrs.created_at).toLocaleString()
                                  : "—"}
                              </dd>
                              <dt>Session</dt>
                              <dd>{selection.session_id}</dd>
                              <dt>Generation</dt>
                              <dd>{selection.generation}</dd>
                            </dl>
                            <details>
                              <summary>Raw observation</summary>
                              <pre>
                                {JSON.stringify(
                                  {
                                    track: selectedTrack,
                                    frame_id: selectedFrame.id,
                                  },
                                  null,
                                  2,
                                )}
                              </pre>
                            </details>
                          </>
                        )}
                      </div>
                    </>
                  ) : (
                    <div className="inspector-empty">
                      <h2>Loading object details…</h2>
                      <p>
                        Select another object if its recorded frame is
                        unavailable.
                      </p>
                    </div>
                  )}
                </aside>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <Authentication>
      <App />
    </Authentication>
  </React.StrictMode>,
);
