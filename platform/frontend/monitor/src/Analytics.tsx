import { analyticsStatus, heatmapCells } from "./analytics";
import type { Camera, Frame } from "./domain";
import { timeLabel } from "./domain";
import { useIncidentClock } from "./incidentClock";
import { dwellDuration, ruleTypes } from "./incidents";
import type { IncidentZone } from "./incidents";

/** Display worker observations; browser polling never contributes to the counts. */
export function Analytics({
  camera,
  frame,
  zones,
}: {
  camera: Camera;
  frame: Frame | null;
  zones: IncidentZone[];
}) {
  const now = useIncidentClock(true);
  const data = camera.health?.incidents?.analytics;
  const status = analyticsStatus(camera, now);
  const current = status === "live";
  const cells = data ? heatmapCells(data.heatmap) : [];
  const referenceFrame =
    frame?.session_id === data?.session_id &&
    frame?.generation === data?.generation
      ? frame
      : null;
  return (
    <section
      className="cal-panel incident-analytics"
      aria-label="Camera analytics"
    >
      <div className="section-heading">
        <div>
          <span className="eyebrow">OBSERVED ACTIVITY</span>
          <h2>Counts and activity</h2>
        </div>
        <span className="tag">
          {current
            ? "Live observations"
            : status === "stale"
              ? "Observations stale"
              : status === "waiting"
                ? "Waiting for observations"
                : "Live counts unavailable"}
        </span>
      </div>
      <p className="cal-hint">
        Counts and crossings cover the current tracking interval and reset after
        an interruption. Region membership uses each bounding box centroid.
        Counts include the classes selected in each rule.
      </p>
      {!current && (
        <p className="cal-notice" role="status">
          {status === "waiting"
            ? "Waiting for a tracked frame. No occupancy is known yet."
            : "Fresh tracking is unavailable. Current occupancy is unknown, not zero."}
          {data?.captured_at_unix_s != null &&
            ` Last observed ${timeLabel(data.captured_at_unix_s, true)}.`}
        </p>
      )}
      {data && (
        <>
          <p className="cal-hint">
            Tracking interval started {timeLabel(data.started_at_unix_s, true)}{" "}
            · updated {timeLabel(data.captured_at_unix_s, true)}
          </p>
          <div className="analytics-table-scroll">
            <table className="analytics-table">
              <caption>Region counts and directional crossings</caption>
              <thead>
                <tr>
                  <th>Rule</th>
                  <th>Inside now</th>
                  <th>Peak</th>
                  <th>Entries / exits</th>
                  <th>A → B / B → A</th>
                  <th>Longest / mean stay</th>
                  <th>Condition</th>
                </tr>
              </thead>
              <tbody>
                {data.rules.map((rule) => {
                  const zone = zones.find(
                    (zone) =>
                      zone.id === rule.id && zone.revision === rule.revision,
                  );
                  const available = current && Boolean(zone?.enabled);
                  return (
                    <tr key={`${rule.id}/${rule.revision}`}>
                      <th scope="row">
                        {zone?.name ?? rule.id}
                        <small>
                          {ruleTypes[rule.type]} · revision {rule.revision}
                        </small>
                      </th>
                      <td>
                        {available && rule.count !== null ? rule.count : "—"}
                      </td>
                      <td>{rule.count === null ? "—" : rule.peak_count}</td>
                      <td>
                        {rule.type === "line_crossing"
                          ? "—"
                          : `${rule.entries} / ${rule.exits}`}
                      </td>
                      <td>
                        {rule.type === "line_crossing"
                          ? `${rule.crossings_a_to_b} / ${rule.crossings_b_to_a}`
                          : "—"}
                      </td>
                      <td>
                        {available && rule.count !== null
                          ? `${dwellDuration(rule.max_dwell_seconds)} / ${dwellDuration(rule.mean_dwell_seconds)}`
                          : "—"}
                      </td>
                      <td>
                        {!available
                          ? "Unavailable"
                          : rule.type === "occupancy" || rule.type === "dwell"
                            ? rule.threshold_active
                              ? `Reached · ${dwellDuration(rule.condition_dwell_seconds)}`
                              : "Below threshold"
                            : "Monitoring"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {!data.rules.length && (
            <p className="cal-hint">
              Save a rule to see region counts or directional crossings.
            </p>
          )}
          <details className="analytics-heatmap">
            <summary>
              Centroid activity · last {data.heatmap.window_seconds} seconds
            </summary>
            <p className="cal-hint">
              All tracked classes. Brighter cells mean more observed
              object-seconds, not more unique people. Activity uses one-second
              buckets.
            </p>
            <svg
              viewBox={`0 0 ${data.heatmap.width} ${data.heatmap.height}`}
              preserveAspectRatio="none"
              style={{
                aspectRatio: referenceFrame
                  ? `${referenceFrame.width} / ${referenceFrame.height}`
                  : `${data.heatmap.width} / ${data.heatmap.height}`,
              }}
              role="img"
              aria-label={`Centroid activity heatmap for ${camera.name || camera.id}`}
            >
              <title>
                {current ? "Observed activity" : "Last recorded activity"} in
                the last {data.heatmap.window_seconds} seconds
              </title>
              {referenceFrame && (
                <image
                  href={referenceFrame.image}
                  width={data.heatmap.width}
                  height={data.heatmap.height}
                  preserveAspectRatio="none"
                  opacity="0.6"
                />
              )}
              {cells.map((cell) => (
                <rect
                  key={`${cell.x}/${cell.y}`}
                  x={cell.x}
                  y={cell.y}
                  width="1"
                  height="1"
                  fill="#ffb347"
                  opacity={cell.opacity}
                >
                  <title>{cell.value.toFixed(2)} object-seconds</title>
                </rect>
              ))}
            </svg>
            <p className="cal-hint">
              {cells.length
                ? "Relative intensity: dim → bright."
                : "No observed activity in this window."}
              {!current && " Heatmap is frozen at the last observation."}
              {referenceFrame &&
                ` Reference image: ${timeLabel(referenceFrame.captured_at_unix_s, true)}.`}
            </p>
          </details>
        </>
      )}
    </section>
  );
}
