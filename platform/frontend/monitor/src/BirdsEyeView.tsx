import { useEffect, useId, useMemo, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { Camera } from "./domain";
import type { CameraGroup } from "./groups";
import { groundHeatmapPoints, groundHeatmapScope } from "./groundHeatmap.ts";
import {
  GroundRuleOverlay,
  GroundRulesEditor,
  useGroundRules,
} from "./GroundRules.tsx";
import {
  groundRuleInScope,
  groundRuleMetric,
  groundRuleMetricLabel,
  groundRulePoint,
} from "./groundRules.ts";
import type { GroundRuleScope } from "./groundRules";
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
import {
  HEATMAP_WINDOW_SECONDS,
  HeatmapHistory,
  heatmapColor,
} from "./heatmap.ts";
import type { HeatmapSnapshot } from "./heatmap.ts";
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
  onOpenAlerts,
  rulesEditorRequest,
  rulesEnabled = false,
}: {
  group: CameraGroup;
  cameras: Camera[];
  onCalibrate: () => void;
  expanded: boolean;
  onExpandedChange: (expanded: boolean) => void;
  selection: GlobalTrackSelection | null;
  onSelect: (selection: GlobalTrackSelection | null) => void;
  onOpenAlerts?: () => void;
  rulesEditorRequest?: number;
  rulesEnabled?: boolean;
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
  const [knownRuleScope, setKnownRuleScope] = useState<GroundRuleScope | null>(
    null,
  );
  const [showRules, setShowRules] = useState(true);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [mapVisible, setMapVisible] = useState(false);
  const mapRef = useRef<HTMLDivElement>(null);
  const [heatmapHistory] = useState(() => new HeatmapHistory());
  const [heatmapSnapshot, setHeatmapSnapshot] = useState<{
    scope: string;
    activity: HeatmapSnapshot;
  } | null>(null);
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
  const heatmapScope = view && bounds ? groundHeatmapScope(view, bounds) : null;
  const heatmapActive = showHeatmap && ready && mapVisible;
  const heatmap =
    heatmapActive && heatmapSnapshot?.scope === heatmapScope
      ? heatmapSnapshot.activity
      : null;
  useEffect(() => {
    const element = mapRef.current;
    if (!element) {
      setMapVisible(false);
      return;
    }
    const observer = new IntersectionObserver(([entry]) =>
      setMapVisible(entry.isIntersecting),
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [scope, Boolean(bounds)]);
  useEffect(() => {
    if (!heatmapActive || !view || !bounds || !heatmapScope) {
      heatmapHistory.clear();
      setHeatmapSnapshot(null);
      return;
    }
    heatmapHistory.push(
      heatmapScope,
      view.generated_at,
      groundHeatmapPoints(view, bounds, elapsed),
      Math.min(view.max_age_s, 2),
    );
    setHeatmapSnapshot({
      scope: heatmapScope,
      activity: heatmapHistory.snapshot(view.generated_at + elapsed),
    });
  }, [heatmapActive, heatmapScope, view, bounds, elapsed, heatmapHistory]);
  const ruleScope: GroundRuleScope | null = !enabled
    ? null
    : view?.calibration_version && view.calibration_epoch != null
      ? {
          group_id: group.id,
          calibration_version: view.calibration_version,
          calibration_epoch: view.calibration_epoch,
        }
      : knownRuleScope?.group_id === group.id &&
          knownRuleScope.calibration_version === group.active_version
        ? knownRuleScope
        : null;
  useEffect(() => {
    if (view?.calibration_version && view.calibration_epoch != null)
      setKnownRuleScope({
        group_id: group.id,
        calibration_version: view.calibration_version,
        calibration_epoch: view.calibration_epoch,
      });
  }, [group.id, view?.calibration_version, view?.calibration_epoch]);
  const rules = useGroundRules(group.id, ruleScope, enabled && rulesEnabled);
  const activeRules = rules.zones.filter(
    (rule) => rule.enabled && groundRuleInScope(rule, ruleScope),
  );
  const ruleAnalytics =
    ready &&
    !rules.loadError &&
    rules.analytics &&
    rules.analytics.status === "ready" &&
    view &&
    rules.analytics.observed_at != null &&
    view.generated_at - rules.analytics.observed_at < 2
      ? rules.analytics
      : null;
  const ruleCapacityLimited =
    rules.analytics?.status === "capacity_limited" &&
    groundRuleInScope(rules.analytics, ruleScope);
  useEffect(() => {
    if (rulesEditorRequest && ruleScope && rulesEnabled) rules.setOpen(true);
  }, [
    rulesEditorRequest,
    rulesEnabled,
    group.id,
    ruleScope?.calibration_version,
    ruleScope?.calibration_epoch,
  ]);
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
        <div
          ref={mapRef}
          className={`ground-view-map${rulesEnabled && rules.open && rules.draft ? " ground-view-drawing" : ""}`}
        >
          <svg
            viewBox="0 0 960 560"
            role="group"
            aria-label="Bird’s-eye ground map"
            onClick={(event) => {
              if (!rulesEnabled || !rules.open || !rules.draft || rules.busy)
                return;
              const transform = event.currentTarget.getScreenCTM();
              if (!transform) return;
              const point = new DOMPoint(
                event.clientX,
                event.clientY,
              ).matrixTransform(transform.inverse());
              if (
                point.x < 22 ||
                point.x > 938 ||
                point.y < 22 ||
                point.y > 522
              )
                return;
              rules.addPoint(groundRulePoint([point.x, point.y], bounds));
            }}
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
              {showHeatmap && (
                <g
                  className="ground-heatmap"
                  role="img"
                  aria-label={`${group.name} ground activity heatmap`}
                >
                  <title>
                    Observed activity in the last {HEATMAP_WINDOW_SECONDS}{" "}
                    seconds; each global identity is counted once across
                    cameras.
                  </title>
                  {heatmap?.cells.map((cell) => {
                    const width = (bounds.maxX - bounds.minX) / heatmap.columns;
                    const height = (bounds.maxY - bounds.minY) / heatmap.rows;
                    const topLeft = project([
                      bounds.minX + cell.column * width,
                      bounds.maxY - cell.row * height,
                    ]);
                    const bottomRight = project([
                      bounds.minX + (cell.column + 1) * width,
                      bounds.maxY - (cell.row + 1) * height,
                    ]);
                    return (
                      <rect
                        key={`${cell.column}:${cell.row}`}
                        x={topLeft[0]}
                        y={topLeft[1]}
                        width={bottomRight[0] - topLeft[0]}
                        height={bottomRight[1] - topLeft[1]}
                        fill={heatmapColor(cell.intensity)}
                      />
                    );
                  })}
                </g>
              )}
              {rulesEnabled &&
                showRules &&
                activeRules.map((rule) => (
                  <GroundRuleOverlay
                    key={rule.id}
                    rule={rule}
                    project={project}
                    label={groundRuleMetricLabel(
                      rule,
                      groundRuleMetric(rule, ruleAnalytics, ruleScope),
                    )}
                  />
                ))}
              {rulesEnabled && rules.open && rules.draft && (
                <GroundRuleOverlay
                  draft
                  rule={{
                    name: rules.draft.name,
                    type: rules.draft.type,
                    polygon: rules.draft.points,
                  }}
                  project={project}
                />
              )}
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
      <div className="camera-overlay-controls">
        {rulesEnabled && (
          <label title="Show this group’s enabled ground-plane regions and crossing lines.">
            <input
              type="checkbox"
              aria-label="Show rules in bird’s-eye view"
              checked={showRules}
              onChange={(event) => setShowRules(event.target.checked)}
            />
            Rules
          </label>
        )}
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
                /* The toggle still works without browser storage. */
              }
            }}
          />
          Trajectories
        </label>
        <label title="Show where confirmed identities have spent time while this map is visible. Shared identities count once across cameras.">
          <input
            type="checkbox"
            aria-label="Show heatmap in bird’s-eye view"
            checked={showHeatmap}
            disabled={!enabled}
            onChange={(event) => setShowHeatmap(event.target.checked)}
          />
          Heatmap
        </label>
        {rulesEnabled && (
          <button
            type="button"
            className="camera-rules-edit"
            aria-expanded={rules.open}
            disabled={!enabled}
            onClick={() => rules.setOpen(!rules.open)}
          >
            {rules.open ? "Close rules" : "Edit rules"}
          </button>
        )}
      </div>
      {showHeatmap && !needsCalibration && (
        <div className="ground-heatmap-legend">
          <span>Observed activity · last {HEATMAP_WINDOW_SECONDS}s</span>
          <span className="ground-heatmap-scale">
            Low{" "}
            <span
              aria-hidden="true"
              style={{
                background: `linear-gradient(90deg, ${[0.05, 0.25, 0.5, 0.75, 1].map(heatmapColor).join(", ")})`,
              }}
            />{" "}
            High
          </span>
          <small>
            Collected while enabled and visible. Relative time spent; shared
            identities count once. Resets after interruptions.
          </small>
        </div>
      )}
      {rulesEnabled && showRules && !needsCalibration && (
        <div className="camera-rule-status" role="status">
          {rules.loadError
            ? "Rules unavailable"
            : ruleCapacityLimited
              ? "Rules paused · capacity reached"
              : !rules.loaded
                ? "Loading rules…"
                : `${activeRules.length} enabled ${activeRules.length === 1 ? "rule" : "rules"}`}
          {rules.zones.some((rule) => !groundRuleInScope(rule, ruleScope)) && (
            <span>Calibration changed · review saved rules</span>
          )}
        </div>
      )}
      {rulesEnabled && rules.open && (
        <GroundRulesEditor
          rules={{ ...rules, analytics: ruleAnalytics }}
          scope={ruleScope}
          live={ready}
          onOpenAlerts={onOpenAlerts}
        />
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
