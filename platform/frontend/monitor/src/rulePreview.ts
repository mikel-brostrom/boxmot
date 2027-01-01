import type { Frame, Track } from "./domain";
import type { IncidentZone, ZonePoint } from "./incidents";

/** Use the incident evaluator's observed AABB/OBB centroid, normalized to the image. */
function centroid(
  track: Track,
  width: number,
  height: number,
): ZonePoint | null {
  if (
    !Number.isSafeInteger(track.detection_index) ||
    track.detection_index! < 0
  )
    return null;
  const box = track.geometry;
  const size =
    track.geometry_mode === "aabb" ? 4 : track.geometry_mode === "obb" ? 5 : 0;
  if (
    !size ||
    !Array.isArray(box) ||
    box.length !== size ||
    !box.every(Number.isFinite)
  )
    return null;
  if (track.geometry_mode === "aabb") {
    const [x1, y1, x2, y2] = box;
    if (x2 <= x1 || y2 <= y1) return null;
    return [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height];
  }
  const [x, y, boxWidth, boxHeight] = box;
  return boxWidth > 0 && boxHeight > 0 ? [x / width, y / height] : null;
}

/** Include polygon boundaries with the same tolerance as the Python evaluator. */
function contains(points: ZonePoint[], point: ZonePoint): boolean {
  let inside = false;
  for (let index = 0; index < points.length; index++) {
    const a = points[index];
    const b = points[(index + 1) % points.length];
    const cross =
      (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]);
    if (
      Math.abs(cross) <= 1e-10 &&
      point[0] >= Math.min(a[0], b[0]) - 1e-10 &&
      point[0] <= Math.max(a[0], b[0]) + 1e-10 &&
      point[1] >= Math.min(a[1], b[1]) - 1e-10 &&
      point[1] <= Math.max(a[1], b[1]) + 1e-10
    )
      return true;
    if (a[1] > point[1] !== b[1] > point[1]) {
      const x = a[0] + ((point[1] - a[1]) * (b[0] - a[0])) / (b[1] - a[1]);
      if (point[0] < x) inside = !inside;
    }
  }
  return inside;
}

/** Preview current-rule occupancy in one frame; never infer visits, crossings or alerts. */
export function ruleFrameCount(
  zone: IncidentZone,
  frame: Frame,
): number | null {
  if (zone.type === "line_crossing") return null;
  if (
    !zone.enabled ||
    zone.camera_id !== frame.camera_id ||
    !Number.isFinite(frame.width) ||
    !Number.isFinite(frame.height) ||
    frame.width <= 0 ||
    frame.height <= 0 ||
    zone.polygon.length < 3 ||
    zone.polygon.length > 32 ||
    !zone.polygon.every(
      (point) =>
        point.length === 2 &&
        point.every(
          (value) => Number.isFinite(value) && value >= 0 && value <= 1,
        ),
    )
  )
    return 0;
  const observed = new Set<number>();
  let count = 0;
  // Match the worker's bounded observation set and first-valid-observation deduplication.
  for (const track of frame.tracks.slice(0, 4096)) {
    if (
      !Number.isSafeInteger(track.track_id) ||
      observed.has(track.track_id) ||
      !Number.isSafeInteger(track.class_id) ||
      track.class_id < 0
    )
      continue;
    const point = centroid(track, frame.width, frame.height);
    if (!point) continue;
    observed.add(track.track_id);
    if (
      zone.class_ids.includes(track.class_id) &&
      contains(zone.polygon, point)
    )
      count++;
  }
  return count;
}
