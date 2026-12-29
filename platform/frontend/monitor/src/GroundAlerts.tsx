import { useEffect, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import { timeLabel } from "./domain";
import type { CameraGroup } from "./groups";
import { groundBounds, groundProjection } from "./groundView.ts";
import { incidentCondition, incidentTypes } from "./incidents.ts";
import {
  groundIncidentDescription,
  groundIncidentTitle,
  mergeGroundIncident,
} from "./groundIncidents.ts";
import type { GroundIncident, GroundIncidentFocus } from "./groundIncidents";
import { globalTrackColor } from "./trackColors.ts";
import { globalTrackLabel } from "./trackIdentity.ts";
import "./groundAlerts.css";

async function request<T>(
  path: string,
  signal?: AbortSignal,
  body?: unknown,
): Promise<T> {
  const response = await apiFetch(path, {
    cache: "no-store",
    signal,
    ...(body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
  });
  const result = await response.json();
  if (!response.ok)
    throw new Error(result.error || "Group alerts are unavailable.");
  return result;
}

/** Render the rule and observed ground positions retained at the trigger. */
function GroundEvidence({ event }: { event: GroundIncident }) {
  const tracks =
    event.tracks ||
    (event.support_point && event.global_id
      ? [{ global_id: event.global_id, position: event.support_point }]
      : []);
  const points = [
    ...event.zone.polygon,
    ...tracks.map((track) => track.position),
  ];
  // Line evidence also needs a nonzero viewport when it is vertical or horizontal.
  const bounds = groundBounds([
    {
      camera_id: "",
      region: [
        ...points,
        [points[0][0] - 0.5, points[0][1] - 0.5],
        [points[0][0] + 0.5, points[0][1] + 0.5],
      ],
    },
  ]);
  if (!bounds) return null;
  const project = groundProjection(bounds);
  const polygon = event.zone.polygon
    .map((point) => project(point).join(","))
    .join(" ");
  return (
    <figure className="ground-incident-evidence">
      <svg
        viewBox="0 0 960 560"
        role="img"
        aria-label="Saved ground-plane evidence"
      >
        {event.type === "line_crossing" ? (
          <polyline
            points={polygon}
            fill="none"
            stroke="var(--accent)"
            strokeWidth="3"
          />
        ) : (
          <polygon
            points={polygon}
            fill="rgba(91, 190, 163, .12)"
            stroke="var(--accent)"
            strokeWidth="3"
          />
        )}
        {tracks.map((track) => {
          const [x, y] = project(track.position);
          return (
            <g key={track.global_id}>
              <circle
                cx={x}
                cy={y}
                r="8"
                fill={globalTrackColor(track.global_id)}
              />
              <text x={x + 13} y={y + 5} fill="currentColor" fontSize="16">
                {globalTrackLabel(track.global_id)}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption>
        Saved ground positions and rule boundary at the alert. Coordinates are
        in metres.
        {event.evidence_truncated
          ? " Position evidence was capped for this event."
          : ""}
      </figcaption>
    </figure>
  );
}

/** Ground alerts share the inbox workflow but retain their own metric evidence. */
export function GroundAlerts({
  group,
  focus,
  onReviewed,
  editRules,
}: {
  group: CameraGroup;
  focus?: GroundIncidentFocus;
  onReviewed?: () => void;
  editRules?: () => void;
}) {
  const [events, setEvents] = useState<GroundIncident[]>([]);
  const [selected, setSelected] = useState<GroundIncident | null>(null);
  const [state, setState] = useState("all");
  const [type, setType] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [reviewing, setReviewing] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const detail = useRef<HTMLElement>(null);
  useEffect(() => {
    const controller = new AbortController();
    let busy = false;
    setLoading(true);
    setEvents([]);
    async function poll() {
      if (busy) return;
      busy = true;
      try {
        const query = new URLSearchParams({ group: group.id, state });
        if (type) query.set("type", type);
        const result = await request<{ events: GroundIncident[] }>(
          `/api/incidents/ground-events?${query}`,
          controller.signal,
        );
        if (controller.signal.aborted) return;
        setEvents(result.events);
        setSelected((previous) =>
          previous
            ? mergeGroundIncident(
                previous,
                result.events.find((event) => event.id === previous.id),
              )
            : null,
        );
        setError("");
      } catch (error) {
        if (!controller.signal.aborted)
          setError(
            error instanceof Error
              ? error.message
              : "Group alerts are unavailable.",
          );
      } finally {
        busy = false;
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    void poll();
    const timer = setInterval(poll, 5000);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [group.id, state, type, refresh]);
  useEffect(() => {
    if (focus?.groupId !== group.id || !focus.eventId) return;
    const controller = new AbortController();
    void request<{ event: GroundIncident }>(
      `/api/incidents/ground-events/${encodeURIComponent(focus.eventId)}?group=${encodeURIComponent(group.id)}`,
      controller.signal,
    )
      .then(({ event }) => {
        if (!controller.signal.aborted) setSelected(event);
      })
      .catch((error) => {
        if (!controller.signal.aborted) setError(error.message);
      });
    return () => controller.abort();
  }, [group.id, focus?.requestId]);
  useEffect(() => {
    if (selected) detail.current?.focus();
  }, [selected?.id]);
  async function review(event: GroundIncident) {
    setReviewing(true);
    try {
      await request(
        `/api/incidents/ground-events/${encodeURIComponent(event.id)}/ack`,
        undefined,
        { group_id: group.id },
      );
      const { event: updated } = await request<{ event: GroundIncident }>(
        `/api/incidents/ground-events/${encodeURIComponent(event.id)}?group=${encodeURIComponent(group.id)}`,
      );
      setSelected((previous) =>
        previous?.id === event.id
          ? mergeGroundIncident(previous, updated)
          : previous,
      );
      setRefresh((value) => value + 1);
      onReviewed?.();
      setError("");
    } catch (error) {
      setError(
        error instanceof Error ? error.message : "Could not review this alert.",
      );
    } finally {
      setReviewing(false);
    }
  }
  return (
    <section className="cal-panel" aria-label="Group alerts">
      <h2>Group alerts</h2>
      <p>
        One alert per global track across the group. Evidence retains the rule,
        ground positions and supporting camera tracks.
      </p>
      <div className="form-row">
        <label>
          State
          <select
            value={state}
            onChange={(event) => setState(event.target.value)}
          >
            <option value="all">All</option>
            <option value="open">Needs review</option>
            <option value="reviewed">Reviewed</option>
          </select>
        </label>
        <label>
          Alert type
          <select
            value={type}
            onChange={(event) => setType(event.target.value)}
          >
            <option value="">All types</option>
            {Object.entries(incidentTypes).map(([value, name]) => (
              <option key={value} value={value}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <button
          className="button"
          onClick={() => setRefresh((value) => value + 1)}
        >
          Refresh alerts
        </button>
        {editRules && (
          <button className="button" onClick={editRules}>
            Edit rules on map
          </button>
        )}
      </div>
      {error && (
        <p className="notice error" role="alert">
          {error}
        </p>
      )}
      {loading ? (
        <p role="status">Loading group alerts…</p>
      ) : events.length ? (
        <ul className="ground-alert-list">
          {events.map((event) => (
            <li key={event.id}>
              <button onClick={() => setSelected(event)}>
                <strong>{groundIncidentTitle(event)}</strong>
                <span>{groundIncidentDescription(event)}</span>
                <small>
                  {timeLabel(event.captured_at_unix_s)} ·{" "}
                  {event.acknowledged_at ? "Reviewed" : "Needs review"}
                </small>
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <p>No group alerts match these filters.</p>
      )}
      {selected && (
        <section
          className="ground-alert-detail"
          ref={detail}
          tabIndex={-1}
          aria-label="Group alert details"
        >
          <h3>{groundIncidentTitle(selected)}</h3>
          <p>{groundIncidentDescription(selected)}</p>
          <GroundEvidence event={selected} />
          <p>
            {incidentCondition(selected.zone)} · Rule revision{" "}
            {selected.zone_revision}
          </p>
          <p>
            Calibration {selected.calibration_version} · epoch{" "}
            {selected.calibration_epoch}
          </p>
          <details>
            <summary>Supporting tracks</summary>
            <ul>
              {selected.members.map((member) => (
                <li
                  key={`${member.camera_id}/${member.session_id}/${member.generation}/${member.track_id}`}
                >
                  {member.camera_id} · local track {member.track_id} ·
                  generation {member.generation} · session {member.session_id}
                </li>
              ))}
            </ul>
          </details>
          <div className="form-row">
            <button
              className="button"
              disabled={Boolean(selected.acknowledged_at) || reviewing}
              onClick={() => void review(selected)}
            >
              {selected.acknowledged_at
                ? "Reviewed"
                : reviewing
                  ? "Saving…"
                  : "Review"}
            </button>
            <button className="button" onClick={() => setSelected(null)}>
              Close details
            </button>
          </div>
        </section>
      )}
    </section>
  );
}
