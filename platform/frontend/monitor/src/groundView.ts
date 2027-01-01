export type GroundPoint = [number, number];
export type GroundCamera = { camera_id: string; region: GroundPoint[] };
export type GroundTrack = {
  global_id: string;
  position: GroundPoint;
  observed_at: number;
  camera_ids: string[];
};
export type GroundView = {
  group_id: string;
  calibration_version: string | null;
  calibration_epoch: number | null;
  status: "ready" | "uncalibrated" | "unavailable" | "stale";
  generated_at: number;
  max_age_s: number;
  cameras: GroundCamera[];
  tracks: GroundTrack[];
  pending_count?: number;
};
export type GroundBounds = {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
};

const record = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);
const finite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);
const point = (value: unknown): value is GroundPoint =>
  Array.isArray(value) && value.length === 2 && value.every(finite);

/** Reject another group's/version's geometry before it can reach the map. */
export function readGroundView(
  value: unknown,
  groupId: string,
  version: string | null,
  cameraIds?: string[],
): GroundView | null {
  if (
    !record(value) ||
    value.group_id !== groupId ||
    value.calibration_version !== version ||
    !["ready", "uncalibrated", "unavailable", "stale"].includes(
      String(value.status),
    ) ||
    !finite(value.generated_at) ||
    !finite(value.max_age_s) ||
    value.max_age_s <= 0 ||
    !Array.isArray(value.cameras) ||
    value.cameras.length > 64 ||
    !Array.isArray(value.tracks) ||
    value.tracks.length > 2000 ||
    !(
      value.calibration_epoch === null ||
      (Number.isSafeInteger(value.calibration_epoch) &&
        Number(value.calibration_epoch) >= 0)
    )
  )
    return null;
  if (
    !value.cameras.every(
      (camera) =>
        record(camera) &&
        typeof camera.camera_id === "string" &&
        (!cameraIds || cameraIds.includes(camera.camera_id)) &&
        Array.isArray(camera.region) &&
        camera.region.length >= 3 &&
        camera.region.length <= 1024 &&
        camera.region.every(point),
    ) ||
    !value.tracks.every(
      (track) =>
        record(track) &&
        typeof track.global_id === "string" &&
        Boolean(track.global_id) &&
        point(track.position) &&
        finite(track.observed_at) &&
        track.observed_at > 0 &&
        Array.isArray(track.camera_ids) &&
        track.camera_ids.length <= 64 &&
        track.camera_ids.every(
          (id) =>
            typeof id === "string" && (!cameraIds || cameraIds.includes(id)),
        ),
    )
  )
    return null;
  return {
    ...(value as GroundView),
    max_age_s: Math.min(value.max_age_s, 2),
    pending_count:
      Number.isSafeInteger(value.pending_count) &&
      Number(value.pending_count) >= 0
        ? Number(value.pending_count)
        : 0,
  };
}

/** Use server-relative ages plus browser elapsed time, never browser wall time. */
export function freshGroundTracks(
  view: GroundView,
  elapsedSeconds: number,
): GroundTrack[] {
  if (
    view.status !== "ready" ||
    !finite(elapsedSeconds) ||
    elapsedSeconds < 0 ||
    elapsedSeconds >= Math.min(view.max_age_s, 2)
  )
    return [];
  const tracks = new Map<string, GroundTrack>();
  for (const track of view.tracks) {
    const age = view.generated_at - track.observed_at + elapsedSeconds;
    if (age < 0 || age >= Math.min(view.max_age_s, 2)) continue;
    const previous = tracks.get(track.global_id);
    if (!previous || previous.observed_at < track.observed_at)
      tracks.set(track.global_id, track);
  }
  return [...tracks.values()];
}

/** Stable camera coverage, rather than moving tracks, determines the viewport. */
export function groundBounds(cameras: GroundCamera[]): GroundBounds | null {
  const points = cameras.flatMap((camera) => camera.region).filter(point);
  if (points.length < 3) return null;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const [x, y] of points) {
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
  }
  const span = Math.max(maxX - minX, maxY - minY);
  if (!Number.isFinite(span) || span <= 0) return null;
  const margin = Math.max(0.5, span * 0.06);
  const bounds = {
    minX: minX - margin,
    maxX: maxX + margin,
    minY: minY - margin,
    maxY: maxY + margin,
  };
  return Object.values(bounds).every(Number.isFinite) ? bounds : null;
}

/** Preserve metre scale in both axes; world Y increases upward on screen. */
export function groundProjection(
  bounds: GroundBounds,
  width = 960,
  height = 560,
  padding = 44,
): (point: GroundPoint) => GroundPoint {
  const scale = Math.min(
    (width - padding * 2) / (bounds.maxX - bounds.minX),
    (height - padding * 2) / (bounds.maxY - bounds.minY),
  );
  const centreX = (bounds.minX + bounds.maxX) / 2;
  const centreY = (bounds.minY + bounds.maxY) / 2;
  return ([x, y]) => [
    width / 2 + (x - centreX) * scale,
    height / 2 - (y - centreY) * scale,
  ];
}

/** A bounded, readable metre grid for small rooms and larger sites alike. */
export function groundGrid(bounds: GroundBounds): {
  step: number;
  xs: number[];
  ys: number[];
} {
  const desired =
    Math.max(bounds.maxX - bounds.minX, bounds.maxY - bounds.minY) / 10;
  const power = 10 ** Math.floor(Math.log10(desired));
  const step =
    ([1, 2, 5, 10].find((factor) => factor * power >= desired) || 10) * power;
  const ticks = (min: number, max: number): number[] => {
    const first = Math.ceil(min / step);
    const count = Math.min(20, Math.floor(max / step) - first + 1);
    return Array.from({ length: Math.max(0, count) }, (_, index) =>
      Number(((first + index) * step).toPrecision(10)),
    );
  };
  return {
    step,
    xs: ticks(bounds.minX, bounds.maxX),
    ys: ticks(bounds.minY, bounds.maxY),
  };
}
