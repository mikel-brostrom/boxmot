import type { Track } from "./domain";

export type ZonePoint = [number, number];
export type IncidentType =
  "dwell" | "region_entry" | "region_exit" | "line_crossing" | "occupancy";
export type RuleType = IncidentType | "region_count";
export type CrossingDirection = "both" | "a_to_b" | "b_to_a";
export const incidentTypes: Record<IncidentType, string> = {
  dwell: "Dwell",
  region_entry: "Region entry",
  region_exit: "Region exit",
  line_crossing: "Line crossing",
  occupancy: "Occupancy / queue",
};
export const ruleTypes: Record<RuleType, string> = {
  region_count: "Region counting",
  line_crossing: "Line crossing",
  occupancy: "Occupancy / queue",
  dwell: "Dwell",
  region_entry: "Region entry",
  region_exit: "Region exit",
};
export const ruleDescriptions: Record<RuleType, string> = {
  region_count:
    "Count objects inside a region, with entries, exits and dwell statistics. No alerts.",
  line_crossing:
    "Count crossings in both directions and alert for your selected direction.",
  occupancy:
    "Alert when a region or queue reaches a count threshold for a chosen time.",
  dwell: "Alert when an object stays in a region longer than your chosen time.",
  region_entry: "Alert when an observed object moves into a region.",
  region_exit: "Alert when an observed object moves out of a region.",
};
export type IncidentZone = {
  id: string;
  camera_id: string;
  name: string;
  polygon: ZonePoint[];
  type?: RuleType;
  direction?: CrossingDirection;
  count_threshold?: number;
  dwell_seconds: number;
  class_ids: number[];
  enabled: boolean;
  notification_sound: boolean;
  revision: number;
};
export type IncidentEvent = {
  id: string;
  camera_id: string;
  type: IncidentType;
  zone_id: string;
  zone_name: string;
  zone_revision: number;
  zone: IncidentZone;
  session_id: string;
  generation: number;
  track_id: number | null;
  class_id: number | null;
  count?: number;
  count_threshold?: number;
  direction?: CrossingDirection;
  tracks?: Track[];
  evidence_truncated?: boolean;
  started_at_unix_s: number;
  captured_at_unix_s: number;
  dwell_seconds: number;
  visit_dwell_seconds?: number | null;
  visit_last_seen_at_unix_s?: number | null;
  visit_status?: "active" | "ended" | "interrupted" | "completed" | null;
  timestamp_s: number;
  timing_source?: "capture_monotonic" | "recording_media";
  frame_index: number;
  sample_id: string;
  width: number;
  height: number;
  encoded_width: number;
  encoded_height: number;
  track: Track | null;
  acknowledged_at: string | null;
  created_at: string;
  image?: string;
};

/** Format an elapsed visit without rounding it past the actual duration. */
export function dwellDuration(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const remaining = total % 60;
  if (hours) return `${hours}h ${String(minutes).padStart(2, "0")}m`;
  if (minutes) return `${minutes}m ${String(remaining).padStart(2, "0")}s`;
  return `${total}s`;
}

/** Describe the actual detector label and identity captured in the event. */
export function incidentSubject(event: IncidentEvent): string {
  if (event.type === "occupancy") return `${event.count ?? 0} objects`;
  const name = event.track?.class_name || `Class ${event.class_id}`;
  return `${name.charAt(0).toUpperCase()}${name.slice(1)} #${event.track_id}`;
}

/** Use recorded observations only; never count elapsed browser time as presence. */
export function incidentVisitDescription(
  event: IncidentEvent,
  nowUnixS: number,
): string {
  const subject = incidentSubject(event);
  if (event.type === "region_entry") return `${subject} entered the region.`;
  if (event.type === "region_exit") return `${subject} left the region.`;
  if (event.type === "line_crossing")
    return `${subject} crossed the line ${directionLabel(event.direction)}.`;
  if (event.type === "occupancy") {
    const condition = `at or above ${event.count_threshold ?? event.zone.count_threshold}`;
    if (!hasVisitProgress(event))
      return `${subject} in the region at alert · threshold ${event.count_threshold ?? event.zone.count_threshold}.`;
    const duration = dwellDuration(event.visit_dwell_seconds!);
    if (event.visit_status === "ended")
      return `Observed count stayed ${condition} for ${duration}, then fell below the threshold.`;
    if (event.visit_status === "interrupted")
      return `Count ${condition} observed for ${duration} (tracking interrupted).`;
    if (event.visit_status === "completed")
      return `Count ${condition} observed for ${duration} (recording finished).`;
    if (nowUnixS - event.visit_last_seen_at_unix_s! > 15)
      return `Count ${condition} last observed for ${duration}.`;
    return `Observed count has stayed ${condition} for ${duration}.`;
  }
  if (!hasVisitProgress(event))
    return `${subject} · ${dwellDuration(event.dwell_seconds)} at alert.`;
  const duration = dwellDuration(event.visit_dwell_seconds!);
  if (event.visit_status === "ended")
    return `${subject} was in the region for ${duration}.`;
  if (event.visit_status === "interrupted")
    return `${subject} observed in the region for ${duration} (tracking interrupted).`;
  if (event.visit_status === "completed")
    return `${subject} observed in the region for ${duration} (recording finished).`;
  if (nowUnixS - event.visit_last_seen_at_unix_s! > 15)
    return `${subject} last observed in the region for ${duration}.`;
  return `${subject} has been in the region for ${duration}.`;
}

function hasVisitProgress(event: IncidentEvent): boolean {
  return (
    typeof event.visit_dwell_seconds === "number" &&
    Number.isFinite(event.visit_dwell_seconds) &&
    event.visit_dwell_seconds >= 0 &&
    typeof event.visit_last_seen_at_unix_s === "number" &&
    Number.isFinite(event.visit_last_seen_at_unix_s) &&
    ["active", "ended", "interrupted", "completed"].includes(
      event.visit_status || "",
    )
  );
}

/** Merge mutable visit state without changing the retained trigger evidence. */
export function mergeIncidentProgress(
  event: IncidentEvent,
  update: IncidentEvent | undefined,
): IncidentEvent {
  if (!update || update.id !== event.id || update.camera_id !== event.camera_id)
    return event;
  const merged = {
    ...event,
    acknowledged_at: update.acknowledged_at || event.acknowledged_at,
  };
  if (["ended", "interrupted", "completed"].includes(event.visit_status || ""))
    return merged;
  if (
    hasVisitProgress(update) &&
    (!hasVisitProgress(event) ||
      update.visit_dwell_seconds! > event.visit_dwell_seconds! ||
      (update.visit_dwell_seconds === event.visit_dwell_seconds &&
        (update.visit_status !== "active" ||
          update.visit_last_seen_at_unix_s! >=
            event.visit_last_seen_at_unix_s!)))
  ) {
    merged.visit_dwell_seconds = Math.max(
      update.visit_dwell_seconds!,
      event.visit_dwell_seconds || 0,
    );
    merged.visit_last_seen_at_unix_s = update.visit_last_seen_at_unix_s;
    merged.visit_status = update.visit_status;
  }
  return merged;
}

/** Explain the saved rule, including class IDs that have no known label. */
export function dwellCondition(classIds: number[], seconds: number): string {
  const subject =
    classIds.length === 1 && classIds[0] === 0
      ? "a person"
      : classIds.length === 1
        ? `an object in class ${classIds[0]}`
        : `an object in classes ${classIds.join(", ")}`;
  const amount = seconds % 60 === 0 ? seconds / 60 : seconds;
  const unit = seconds % 60 === 0 ? "minute" : "second";
  return `Notify when ${subject} stays for at least ${amount} ${unit}${amount === 1 ? "" : "s"}.`;
}

/** Map a pointer on a scaled, uncropped image to normalized zone coordinates. */
export function zonePoint(
  x: number,
  y: number,
  bounds: { left: number; top: number; width: number; height: number },
): ZonePoint {
  if (
    ![x, y, bounds.left, bounds.top, bounds.width, bounds.height].every(
      Number.isFinite,
    ) ||
    bounds.width <= 0 ||
    bounds.height <= 0
  )
    throw new Error("The camera image dimensions are unavailable.");
  return [
    Math.max(0, Math.min(1, (x - bounds.left) / bounds.width)),
    Math.max(0, Math.min(1, (y - bounds.top) / bounds.height)),
  ];
}

/** Reject malformed class filters instead of silently turning blanks into class 0. */
export function parseClassIds(value: string): number[] {
  const parts = value.split(",").map((part) => part.trim());
  if (
    !parts.length ||
    parts.length > 32 ||
    parts.some(
      (part) =>
        !/^\d+$/.test(part) ||
        !Number.isSafeInteger(Number(part)) ||
        Number(part) > 100000,
    )
  )
    throw new Error(
      "Enter 1 to 32 class IDs between 0 and 100000, separated by commas.",
    );
  return [...new Set(parts.map(Number))];
}

/** Provide immediate feedback for incomplete and zero-area drawn zones. */
export function validateZonePolygon(points: ZonePoint[]): void {
  if (points.length < 3 || points.length > 32)
    throw new Error("Draw between 3 and 32 points around the zone.");
  if (
    points.some((point) =>
      point.some((value) => !Number.isFinite(value) || value < 0 || value > 1),
    )
  )
    throw new Error("Keep every zone point inside the camera image.");
  const area = points.reduce((sum, [x, y], index) => {
    const [nextX, nextY] = points[(index + 1) % points.length];
    return sum + x * nextY - nextX * y;
  }, 0);
  if (Math.abs(area) < 1e-8)
    throw new Error("Draw a zone with an area, without crossing its edges.");
}

/** Include the immutable revision when changing a saved rule. */
export function zoneChange(zone: IncidentZone, enabled: boolean) {
  return {
    id: zone.id,
    camera_id: zone.camera_id,
    name: zone.name,
    polygon: zone.polygon,
    dwell_seconds: zone.dwell_seconds,
    ...(zone.type ? { type: zone.type } : {}),
    ...(zone.type === "line_crossing"
      ? { direction: zone.direction ?? "both" }
      : {}),
    ...(zone.type === "occupancy"
      ? { count_threshold: zone.count_threshold }
      : {}),
    class_ids: zone.class_ids,
    enabled,
    notification_sound: zone.notification_sound,
    revision: zone.revision,
  };
}

/** Copy reusable settings without camera identity, revision or image geometry. */
export function reusableRuleSettings(zone: IncidentZone) {
  const type = zone.type ?? "dwell";
  return {
    name: zone.name,
    type,
    dwell_seconds: zone.dwell_seconds,
    class_ids: [...zone.class_ids],
    enabled: zone.enabled,
    notification_sound:
      type === "region_count" ? false : zone.notification_sound,
    ...(type === "line_crossing"
      ? { direction: zone.direction ?? "both" }
      : {}),
    ...(type === "occupancy" ? { count_threshold: zone.count_threshold } : {}),
  };
}

/** Label the captured event rather than the current editable rule. */
export function incidentTitle(event: IncidentEvent): string {
  const title =
    event.type === "occupancy"
      ? "Occupancy alert"
      : `${incidentTypes[event.type]}${event.type === "dwell" ? " alert" : ""}`;
  return `${title} — ${event.zone_name}`;
}

/** Side labels use the signed cross product of the line from point 1 to 2. */
export function directionLabel(
  direction: CrossingDirection | undefined,
): string {
  return direction === "a_to_b"
    ? "A → B"
    : direction === "b_to_a"
      ? "B → A"
      : "in either direction";
}

/** Explain the saved condition, including queue thresholds and crossing direction. */
export function incidentCondition(
  zone: Pick<
    IncidentZone,
    "type" | "class_ids" | "dwell_seconds" | "count_threshold" | "direction"
  >,
): string {
  const kind = zone.type ?? "dwell";
  if (kind === "dwell")
    return dwellCondition(zone.class_ids, zone.dwell_seconds);
  const classes = `class${zone.class_ids.length === 1 ? "" : "es"} ${zone.class_ids.join(", ")}`;
  const people = zone.class_ids.length === 1 && zone.class_ids[0] === 0;
  const objects = people ? "people" : `objects (${classes})`;
  const subject = people ? "a person" : `an object (${classes})`;
  if (kind === "region_count")
    return `Count ${objects} inside the region, including entries and exits. No alerts.`;
  if (kind === "occupancy")
    return `Notify when at least ${zone.count_threshold} ${objects} occupy the region${zone.dwell_seconds ? ` for ${zone.dwell_seconds} second${zone.dwell_seconds === 1 ? "" : "s"}` : ""}.`;
  if (kind === "line_crossing")
    return `Notify when ${subject} crosses ${directionLabel(zone.direction)}.`;
  return `Notify when ${subject} ${kind === "region_entry" ? "enters" : "leaves"} the region.`;
}

/** Validate a finite line segment independently of polygon area validation. */
export function validateIncidentGeometry(
  points: ZonePoint[],
  type: RuleType,
): void {
  if (type !== "line_crossing") return validateZonePolygon(points);
  if (
    points.length !== 2 ||
    points.some((point) =>
      point.some((value) => !Number.isFinite(value) || value < 0 || value > 1),
    )
  )
    throw new Error(
      "Draw exactly two points inside the camera image for the crossing line.",
    );
  if (
    Math.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]) <= 1e-8
  )
    throw new Error("The crossing line needs two distinct points.");
}

/** Keep occupancy evidence aggregate; an empty region has no invented object. */
export function incidentTracks(event: IncidentEvent): Track[] {
  return event.type === "occupancy"
    ? (event.tracks ?? [])
    : event.track
      ? [event.track]
      : [];
}

/** Place direction labels on their actual signed sides in image coordinates. */
export function lineSideLabels(
  points: ZonePoint[],
  width: number,
  height: number,
): { label: string; x: number; y: number }[] {
  if (points.length !== 2) return [];
  const [a, b] = points.map(([x, y]) => [x * width, y * height]);
  const dx = b[0] - a[0],
    dy = b[1] - a[1],
    length = Math.hypot(dx, dy);
  if (!length) return [];
  const offset = Math.min(width, height) * 0.06;
  return [-1, 1].map((side) => ({
    label: side < 0 ? "A" : "B",
    x: (a[0] + b[0]) / 2 + ((side * -dy) / length) * offset,
    y: (a[1] + b[1]) / 2 + ((side * dx) / length) * offset,
  }));
}
