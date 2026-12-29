import { useEffect, useId, useMemo, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { Camera } from "./domain";
import type { CameraGroup } from "./groups";
import {
  advanceGroundTrajectories,
  groundTrajectoryPoints,
} from "./groundTrajectories.ts";
import type { GroundTrajectoryHistory } from "./groundTrajectories.ts";
import {
  freshGroundTracks,
  groundBounds,
  groundGrid,
  groundProjection,
  readGroundView,
} from "./groundView.ts";
import type { GroundView } from "./groundView.ts";
import { globalTrackColor } from "./trackColors.ts";
import { globalTrackLabel } from "./trackIdentity.ts";
import type { GlobalTrackSelection } from "./trackIdentity.ts";
import "./groundView.css";

const coverageColors = ["#367ab5", "#b67a37", "#8564a7", "#3f8d7e"];
const trajectoriesStorageKey = "boxmot.ground-trajectories";
type Snapshot = {
  scope: string;
  view: GroundView;
  receivedAt: number;
  trajectories: GroundTrajectoryHistory | null;
};

export function BirdsEyeView({
  group,
  cameras,
  onCalibrate,
  expanded,
  onExpandedChange,
  selection,
  onSelect,
}: {
  group: CameraGroup;
  cameras: Camera[];
  onCalibrate: () => void;
  expanded: boolean;
  onExpandedChange: (expanded: boolean) => void;
  selection: GlobalTrackSelection | null;
  onSelect: (selection: GlobalTrackSelection | null) => void;
}) {
  const scope = JSON.stringify([
    group.id,
    group.active_version,
    group.mode,
    group.status,
    [...group.camera_ids].sort(),
  ]);
  const enabled = group.mode === "overlapping" && group.status === "calibrated";
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [failed, setFailed] = useState(false);
  const [now, setNow] = useState(0);
  const [hidden, setHidden] = useState(document.hidden);
  const [showTrajectories, setShowTrajectories] = useState(() => {
    try {
      return localStorage.getItem(trajectoriesStorageKey) === "true";
    } catch {
      return false;
    }
  });
  const clipId = useId();

  useEffect(() => {
    let active = true;
    let request: AbortController | null = null;
    setSnapshot(null);
    setFailed(false);
    setHidden(document.hidden);
    if (!enabled) return;
    async function poll() {
      if (document.hidden) return;
      setNow(performance.now());
      if (request) return;
      const controller = new AbortController();
      const requestStartedAt = performance.now();
      request = controller;
      const timeout = window.setTimeout(() => controller.abort(), 1500);
      try {
        const response = await apiFetch(
          `/api/association/groups/${encodeURIComponent(group.id)}/ground-view`,
          { signal: controller.signal, cache: "no-store" },
        );
        if (!response.ok) throw new Error("Ground view unavailable.");
        const view = readGroundView(
          await response.json(),
          group.id,
          group.active_version,
          group.camera_ids,
        );
        if (!view) throw new Error("Invalid ground view.");
        if (active && !controller.signal.aborted && !document.hidden) {
          const receivedAt = performance.now();
          // Include transit time conservatively; a slow read cannot renew stale positions.
          setSnapshot((previous) => {
            // An interruption must not connect the old trail to a new visit.
            const history =
              previous?.scope === scope && previous.trajectories
                ? advanceGroundTrajectories(
                    previous.trajectories,
                    previous.view,
                    (receivedAt - previous.receivedAt) / 1000,
                  )
                : null;
            return {
              scope,
              view,
              receivedAt: requestStartedAt,
              trajectories: advanceGroundTrajectories(
                history,
                view,
                (receivedAt - requestStartedAt) / 1000,
              ),
            };
          });
          setNow(receivedAt);
          setFailed(false);
        }
      } catch {
        if (active && !document.hidden) {
          setFailed(true);
          setSnapshot((previous) =>
            previous ? { ...previous, trajectories: null } : null,
          );
        }
      } finally {
        window.clearTimeout(timeout);
        if (request === controller) request = null;
      }
    }
    function visibility() {
      setHidden(document.hidden);
      setSnapshot(null);
      request?.abort();
      if (!document.hidden) void poll();
    }
    void poll();
    const timer = window.setInterval(() => void poll(), 200);
    document.addEventListener("visibilitychange", visibility);
    return () => {
      active = false;
      request?.abort();
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", visibility);
    };
  }, [scope, enabled]);

  const current = snapshot?.scope === scope ? snapshot : null;
  const view = current?.view;
  const elapsed = current
    ? Math.max(0, (now - current.receivedAt) / 1000)
    : Infinity;
  const stale = Boolean(view && elapsed >= view.max_age_s);
  const tracks =
    view && !failed && !hidden ? freshGroundTracks(view, elapsed) : [];
  const trajectories = useMemo(
    () =>
      current && !failed && !hidden
        ? advanceGroundTrajectories(current.trajectories, current.view, elapsed)
        : null,
    [current, elapsed, failed, hidden],
  );
  const bounds = useMemo(
    () => groundBounds(view?.cameras || []),
    [view?.cameras],
  );
  const project = bounds ? groundProjection(bounds) : null;
  const grid = bounds ? groundGrid(bounds) : null;
  const selectionInScope =
    selection?.groupId === group.id &&
    selection.calibrationVersion === view?.calibration_version &&
    selection.calibrationEpoch === view?.calibration_epoch;
  const selected = selectionInScope
    ? tracks.find((track) => track.global_id === selection?.globalId)
    : null;

  useEffect(() => {
    if (!selection || selection.groupId !== group.id) return;
    // Map and camera polls arrive independently. An older map epoch must not
    // revoke a newer camera selection; it simply cannot highlight it yet.
    const newerMapEpoch =
      view?.calibration_version === selection.calibrationVersion &&
      view.calibration_epoch != null &&
      view.calibration_epoch > selection.calibrationEpoch;
    if (selection.calibrationVersion !== group.active_version || newerMapEpoch)
      onSelect(null);
  }, [view, group.id, group.active_version, selection, onSelect]);
  const cameraName = (id: string) =>
    cameras.find((camera) => camera.id === id)?.name || id;
  const ready = view?.status === "ready" && !stale && !failed && !hidden;
  const needsCalibration = !enabled || view?.status === "uncalibrated";
  const status =
    group.mode === "independent"
      ? "Independent cameras"
      : needsCalibration
        ? "Calibration required"
        : failed || view?.status === "unavailable"
          ? "Ground view unavailable"
          : stale || hidden || view?.status === "stale"
            ? "Updates paused · positions hidden"
            : ready
              ? `Live · ${tracks.length} global ${tracks.length === 1 ? "track" : "tracks"}`
              : "Connecting…";

  return (
    <section
      className={`ground-view ${expanded ? "ground-view-expanded" : "ground-view-compact"}`}
      aria-label={`${group.name} bird’s-eye view`}
    >
      <header className="ground-view-header">
        <div>
          <h2>Bird’s-eye view</h2>
          <p>{group.camera_ids.length} cameras · shared ground plane</p>
        </div>
        <div className="ground-view-controls">
          <label
            className="ground-trajectories-toggle"
            title="Show the last 10 seconds of observed movement"
          >
            <input
              type="checkbox"
              aria-label="Show trajectories in bird’s-eye view"
              checked={showTrajectories}
              onChange={(event) => {
                const checked = event.target.checked;
                setShowTrajectories(checked);
                try {
                  localStorage.setItem(trajectoriesStorageKey, String(checked));
                } catch {
                  // The toggle still works when browser storage is unavailable.
                }
              }}
            />
            Trajectories
          </label>
          <button
            type="button"
            className="button"
            aria-expanded={expanded}
            onClick={() => onExpandedChange(!expanded)}
          >
            {expanded ? "Collapse map" : "Expand map"}
          </button>
        </div>
      </header>
      {needsCalibration ? (
        <div className="ground-view-empty">
          <p>
            {group.mode === "independent"
              ? "Independent cameras do not share a ground plane. Use an overlapping group in Cameras for a shared view."
              : "Calibrate this group to place tracks on a shared ground plane."}
          </p>
          {group.mode !== "independent" && (
            <button
              type="button"
              className="button primary"
              onClick={onCalibrate}
            >
              Open calibration
            </button>
          )}
        </div>
      ) : bounds && project && grid ? (
        <div className="ground-view-map">
          <svg
            viewBox="0 0 960 560"
            role="group"
            aria-label="Bird’s-eye ground map"
          >
            <title>
              Ground-plane positions in metres, with Y increasing upward
            </title>
            <defs>
              <clipPath id={clipId}>
                <rect x="22" y="22" width="916" height="500" />
              </clipPath>
            </defs>
            <g className="ground-grid" aria-hidden="true">
              {grid.xs.map((x) => {
                const start = project([x, bounds.minY]);
                const end = project([x, bounds.maxY]);
                return (
                  <g key={`x${x}`}>
                    <line
                      x1={start[0]}
                      y1={start[1]}
                      x2={end[0]}
                      y2={end[1]}
                      className={x === 0 ? "ground-axis" : ""}
                    />
                    <text x={start[0]} y={start[1] + 20} textAnchor="middle">
                      {x}
                    </text>
                  </g>
                );
              })}
              {grid.ys.map((y) => {
                const start = project([bounds.minX, y]);
                const end = project([bounds.maxX, y]);
                return (
                  <g key={`y${y}`}>
                    <line
                      x1={start[0]}
                      y1={start[1]}
                      x2={end[0]}
                      y2={end[1]}
                      className={y === 0 ? "ground-axis" : ""}
                    />
                    <text x={start[0] - 9} y={start[1] + 4} textAnchor="end">
                      {y}
                    </text>
                  </g>
                );
              })}
              <text x="925" y="542" textAnchor="end">
                X (m)
              </text>
              <text x="24" y="22">
                Y (m)
              </text>
            </g>
            <g clipPath={`url(#${clipId})`}>
              {view?.cameras.map((camera, index) => (
                <polygon
                  key={camera.camera_id}
                  className="ground-coverage"
                  points={camera.region
                    .map((point) => project(point).join(","))
                    .join(" ")}
                  fill={coverageColors[index % coverageColors.length]}
                  stroke={coverageColors[index % coverageColors.length]}
                >
                  <title>
                    {cameraName(camera.camera_id)} calibrated region
                  </title>
                </polygon>
              ))}
              {showTrajectories &&
                view &&
                tracks.map((track) => {
                  const points = groundTrajectoryPoints(
                    trajectories,
                    view,
                    track.global_id,
                  );
                  if (points.length < 2) return null;
                  return (
                    <polyline
                      key={track.global_id}
                      className="ground-trajectory"
                      aria-label={`Trajectory for global track ${globalTrackLabel(track.global_id)}`}
                      points={points
                        .map((point) => project(point).join(","))
                        .join(" ")}
                      stroke={globalTrackColor(track.global_id)}
                      opacity={
                        selected && selected.global_id !== track.global_id
                          ? 0.3
                          : 0.75
                      }
                    />
                  );
                })}
              {tracks.map((track) => {
                const [x, y] = project(track.position);
                const color = globalTrackColor(track.global_id);
                const isSelected = selected?.global_id === track.global_id;
                const choose = () => {
                  if (
                    !view?.calibration_version ||
                    view.calibration_epoch == null
                  )
                    return;
                  onSelect(
                    isSelected
                      ? null
                      : {
                          groupId: group.id,
                          calibrationVersion: view.calibration_version,
                          calibrationEpoch: view.calibration_epoch,
                          globalId: track.global_id,
                        },
                  );
                };
                return (
                  <g
                    key={track.global_id}
                    className="ground-track"
                    transform={`translate(${x} ${y})`}
                    role="button"
                    tabIndex={0}
                    aria-label={`Global track ${globalTrackLabel(track.global_id)}`}
                    aria-pressed={isSelected}
                    onClick={choose}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        choose();
                      }
                    }}
                  >
                    <rect
                      className="ground-track-target"
                      x="-16"
                      y="-16"
                      width="106"
                      height="32"
                      fill="transparent"
                      aria-hidden="true"
                    />
                    <circle
                      className="ground-track-focus"
                      r="13"
                      fill="none"
                      stroke={color}
                      opacity={isSelected ? 1 : 0}
                    />
                    <circle
                      className="ground-track-dot"
                      r="7"
                      fill={color}
                      stroke="white"
                      strokeWidth="2"
                    />
                    <text x="12" y="4">
                      {globalTrackLabel(track.global_id)}
                    </text>
                  </g>
                );
              })}
            </g>
          </svg>
          {!tracks.length && (
            <div className="ground-view-message">
              {ready ? "No confirmed tracks on the ground plane" : status}
            </div>
          )}
        </div>
      ) : (
        <div className="ground-view-empty">
          <p>{status}</p>
        </div>
      )}
      <div className="ground-view-status">
        <span role="status">
          <span className={`connection ${ready ? "" : "warn"}`} />
          {status}
        </span>
        {ready && Boolean(view?.pending_count) && (
          <span>
            {view?.pending_count} camera{" "}
            {view?.pending_count === 1 ? "track" : "tracks"} awaiting a global
            ID
          </span>
        )}
        {grid && !needsCalibration && <span>Grid · {grid.step} m</span>}
        {showTrajectories && !needsCalibration && (
          <span>Trails · last 10 s</span>
        )}
      </div>
      {view && !needsCalibration && (
        <ul className="ground-view-legend" aria-label="Camera coverage">
          {view.cameras.map((camera, index) => (
            <li key={camera.camera_id}>
              <span
                style={{
                  background: coverageColors[index % coverageColors.length],
                }}
              />
              {cameraName(camera.camera_id)}
            </li>
          ))}
        </ul>
      )}
      {selected && (
        <div
          className="ground-view-selection"
          aria-label="Selected global track"
        >
          <strong style={{ color: globalTrackColor(selected.global_id) }}>
            {globalTrackLabel(selected.global_id)}
          </strong>
          <span>
            X {selected.position[0].toFixed(2)} m · Y{" "}
            {selected.position[1].toFixed(2)} m
          </span>
          <span>Seen by {selected.camera_ids.map(cameraName).join(", ")}</span>
          <button
            type="button"
            className="button"
            onClick={() => onSelect(null)}
          >
            Clear selection
          </button>
        </div>
      )}
      <p className="ground-view-note">
        Ground-plane estimates from camera calibration. Shaded areas show
        calibrated camera coverage; this is not a stitched aerial image. Colors
        and global IDs match the camera feeds.
      </p>
    </section>
  );
}
