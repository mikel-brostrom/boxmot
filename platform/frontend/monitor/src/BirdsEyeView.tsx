import { useEffect, useId, useMemo, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { Camera } from "./domain";
import type { CameraGroup } from "./groups";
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
import "./groundView.css";

const coverageColors = ["#367ab5", "#b67a37", "#8564a7", "#3f8d7e"];
type Snapshot = { scope: string; view: GroundView; receivedAt: number };

export function BirdsEyeView({
  group,
  cameras,
  onCalibrate,
  onShowCameras,
}: {
  group: CameraGroup;
  cameras: Camera[];
  onCalibrate: () => void;
  onShowCameras: () => void;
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
  const [selection, setSelection] = useState<{
    epoch: string;
    id: string;
  } | null>(null);
  const clipId = useId();

  useEffect(() => {
    let active = true;
    let request: AbortController | null = null;
    setSnapshot(null);
    setFailed(false);
    setSelection(null);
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
          setSnapshot({ scope, view, receivedAt: requestStartedAt });
          setNow(receivedAt);
          setFailed(false);
        }
      } catch {
        if (active && !document.hidden) setFailed(true);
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
  const bounds = useMemo(
    () => groundBounds(view?.cameras || []),
    [view?.cameras],
  );
  const project = bounds ? groundProjection(bounds) : null;
  const grid = bounds ? groundGrid(bounds) : null;
  const epoch = `${scope}:${view?.calibration_epoch}`;
  const selected =
    selection?.epoch === epoch
      ? tracks.find((track) => track.global_id === selection.id)
      : null;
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
      className="ground-view"
      aria-label={`${group.name} bird’s-eye view`}
    >
      <header className="ground-view-header">
        <div>
          <h2>Ground view</h2>
          <p>
            Shared track positions across {group.camera_ids.length} cameras.
          </p>
        </div>
        <button type="button" className="button" onClick={onShowCameras}>
          Show camera feeds
        </button>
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
              {tracks.map((track) => {
                const [x, y] = project(track.position);
                const color = globalTrackColor(track.global_id);
                const isSelected = selected?.global_id === track.global_id;
                const choose = () =>
                  setSelection(
                    isSelected ? null : { epoch, id: track.global_id },
                  );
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
            onClick={() => setSelection(null)}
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
