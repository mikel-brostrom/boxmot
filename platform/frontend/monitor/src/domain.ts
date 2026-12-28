import type { IncidentAnalytics } from "./analytics";

export type Attribute = {
  status: string;
  values: Record<string, unknown> | null;
  model: string;
  samples: { frame_index: number; timestamp_s: number; sample_id: string }[];
  created_at?: string;
  display_fields?: string[];
};
export type Track = {
  track_id: number;
  class_id: number;
  class_name?: string;
  geometry_mode: string;
  geometry: number[];
  detection_index?: number;
  score: number;
  attributes: Attribute | null;
  association?: AssociationAssignment | null;
};
export type Frame = {
  id: string;
  camera_id: string;
  session_id: string;
  generation: number;
  frame_index: number;
  sample_id: string;
  timestamp_s: number;
  captured_at_unix_s: number;
  timestamp_source: string;
  width: number;
  height: number;
  image: string;
  // Browser-owned bytes for independently retaining a live image in the inspector.
  live_blob?: Blob;
  retained?: boolean;
  tracks: Track[];
};
export type Observation = Track & {
  frame_id: string;
  camera_id: string;
  session_id: string;
  generation: number;
  seen: number;
  sample_id: string;
  timestamp_s: number;
};
export type Identity = {
  camera_id: string;
  session_id: string;
  generation: number;
  track_id: number;
};
export type AssociationAssignment = Identity & {
  global_id: string;
  group_id: string;
  calibration_version: string;
  calibration_epoch: number;
  first_seen: number;
  last_seen: number;
  confirmed_at: number;
  first_timestamp_s: number;
  last_timestamp_s: number;
  confirmed_timestamp_s: number;
  // Exclusive source-time boundary when a local ID stops identifying this person.
  ended_timestamp_s?: number | null;
  // The live gateway verified this immutable local binding against the active epoch.
  live_identity_confirmed?: boolean;
};
export type AssociationSighting = AssociationAssignment & {
  frame_id: string | null;
  seen: number | null;
};
export type EvidenceLocation = Identity & { frame_id: string; seen: number };
export type AnalysisCrop = Identity & {
  run_id: string;
  class_id: number;
  model: string;
  sample_id: string;
  frame_index: number;
  timestamp_s: number;
  retained_at_unix_s: number;
  image: string;
};
export type CameraProvisioning = {
  phase: string;
  message: string;
  observed_revision: number;
  processing_generation?: number;
  queue_position?: number;
};
export type Camera = {
  id: string;
  source_type?: "network" | "recording";
  recording_id?: string | null;
  name?: string;
  location?: string;
  enabled?: boolean;
  revision?: number;
  processing_generation?: number;
  provisioning?: CameraProvisioning;
  status: string;
  live?: {
    enabled: boolean;
    fps: number;
    width: number;
    max_age_s: number;
    whep_url?: string;
  };
  health: {
    ready: boolean;
    incidents?: { analytics?: IncidentAnalytics | null } | null;
    frames: number;
    dropped_frames: number;
    mean_frame_ms: number;
    frame_age_s: number | null;
    latency_origin?: "decoder_receipt";
    latencies_s?: Record<
      string,
      {
        count: number;
        window_count: number;
        p50: number | null;
        p95: number | null;
        p99: number | null;
        max: number | null;
        last: number | null;
        mean: number | null;
      }
    >;
  } | null;
  archive: {
    earliest: number | null;
    latest: number | null;
    frames: number;
    fps: number;
    dropped: number;
    failures: number;
  } | null;
};

export const identityKey = (value: Identity) =>
  JSON.stringify([
    value.camera_id,
    value.session_id,
    value.generation,
    value.track_id,
  ]);
export const label = (track: Track) =>
  track.class_name || `Class ${track.class_id}`;
export const formatValue = (value: unknown): string =>
  value === null || value === undefined
    ? "Unknown"
    : value === true
      ? "Yes"
      : value === false
        ? "No"
        : typeof value === "object"
          ? JSON.stringify(value)
          : String(value);
export const attributeFields = (
  attribute: Attribute | null | undefined,
): string[] => {
  const values = attribute?.values || {};
  return (
    attribute?.display_fields?.length
      ? attribute.display_fields
      : Object.keys(values)
  ).filter((key) => !key.endsWith("_confidence") && key in values);
};
export const timeLabel = (seconds: number | null | undefined, date = false) =>
  seconds == null
    ? "—"
    : new Date(seconds * 1000).toLocaleString(
        undefined,
        date
          ? {
              month: "short",
              day: "numeric",
              hour: "2-digit",
              minute: "2-digit",
              second: "2-digit",
            }
          : { hour: "2-digit", minute: "2-digit", second: "2-digit" },
      );
export function polygon(track: Track): number[][] {
  const g = track.geometry;
  if (track.geometry_mode !== "obb")
    return [
      [g[0], g[1]],
      [g[2], g[1]],
      [g[2], g[3]],
      [g[0], g[3]],
    ];
  const [cx, cy, w, h, a] = g;
  return [
    [-w / 2, -h / 2],
    [w / 2, -h / 2],
    [w / 2, h / 2],
    [-w / 2, h / 2],
  ].map(([x, y]) => [
    cx + x * Math.cos(a) - y * Math.sin(a),
    cy + x * Math.sin(a) + y * Math.cos(a),
  ]);
}
export function cropBox(track: Track, frame: Frame): string {
  const points = polygon(track),
    xs = points.map((p) => p[0]),
    ys = points.map((p) => p[1]);
  const x = Math.max(0, Math.min(...xs) - 12),
    y = Math.max(0, Math.min(...ys) - 12);
  return `${x} ${y} ${Math.max(1, Math.min(frame.width, Math.max(...xs) + 12) - x)} ${Math.max(1, Math.min(frame.height, Math.max(...ys) + 12) - y)}`;
}
export function observation(frame: Frame, track: Track): Observation {
  return {
    ...track,
    frame_id: frame.id,
    camera_id: frame.camera_id,
    session_id: frame.session_id,
    generation: frame.generation,
    seen: frame.captured_at_unix_s,
    timestamp_s: frame.timestamp_s,
    sample_id: frame.sample_id,
  };
}
