import type { GroundPoint } from "./groundView";
import type { GroundRule } from "./groundRules";
import type { CrossingDirection, IncidentType } from "./incidents";
import { directionLabel, dwellDuration, incidentTypes } from "./incidents.ts";
import { globalTrackLabel } from "./trackIdentity.ts";

export type GroundIncidentFocus = {
  groupId: string;
  eventId?: string;
  requestId: number;
};
export type GroundIncident = {
  id: string;
  group_id: string;
  calibration_version: string;
  calibration_epoch: number;
  coordinate_space: "ground_m";
  evidence_kind: "ground";
  type: IncidentType;
  zone_id: string;
  zone_revision: number;
  zone: GroundRule;
  global_id: string | null;
  class_id: number | null;
  support_point: GroundPoint | null;
  members: {
    camera_id: string;
    session_id: string;
    generation: number;
    track_id: number;
  }[];
  camera_ids: string[];
  captured_at_unix_s: number;
  started_at_unix_s: number;
  timestamp_s: number;
  dwell_seconds: number;
  direction?: CrossingDirection;
  count?: number;
  count_threshold?: number;
  tracks?: { global_id: string; position: GroundPoint }[];
  evidence_truncated?: boolean;
  visit_dwell_seconds?: number;
  visit_last_seen_at_unix_s?: number;
  visit_status?: "active" | "ended" | "interrupted";
  acknowledged_at: string | null;
  created_at: string;
};

export function groundIncidentTitle(event: GroundIncident): string {
  return `${incidentTypes[event.type] || "Alert"} — ${event.zone.name}`;
}

/** Describe observed progress; a stopped feed never adds browser elapsed time. */
export function groundIncidentDescription(event: GroundIncident): string {
  const subject = event.global_id
    ? `Person ${globalTrackLabel(event.global_id)}`
    : `${event.count ?? 0} people`;
  if (event.type === "region_entry") return `${subject} entered the region.`;
  if (event.type === "region_exit") return `${subject} left the region.`;
  if (event.type === "line_crossing")
    return `${subject} crossed ${directionLabel(event.direction)}.`;
  const duration = dwellDuration(
    event.visit_dwell_seconds ?? event.dwell_seconds,
  );
  const condition =
    event.type === "occupancy"
      ? `Count at or above ${event.count_threshold ?? event.zone.count_threshold}`
      : `${subject} in the region`;
  const end =
    event.visit_status === "interrupted"
      ? " (tracking interrupted)"
      : event.visit_status === "ended"
        ? " (ended)"
        : "";
  return `${condition}: ${duration} observed${end}.`;
}

/** Preserve retained trigger evidence when only visit progress changes. */
export function mergeGroundIncident(
  event: GroundIncident,
  update?: GroundIncident,
): GroundIncident {
  if (!update || update.id !== event.id || update.group_id !== event.group_id)
    return event;
  const merged = {
    ...event,
    acknowledged_at: update.acknowledged_at || event.acknowledged_at,
  };
  if (event.visit_status === "ended" || event.visit_status === "interrupted")
    return merged;
  if (
    Number.isFinite(update.visit_dwell_seconds) &&
    update.visit_dwell_seconds! >= (event.visit_dwell_seconds ?? 0) &&
    (update.visit_last_seen_at_unix_s ?? 0) >=
      (event.visit_last_seen_at_unix_s ?? 0)
  ) {
    merged.visit_dwell_seconds = update.visit_dwell_seconds;
    merged.visit_last_seen_at_unix_s = update.visit_last_seen_at_unix_s;
    merged.visit_status = update.visit_status;
  }
  return merged;
}
