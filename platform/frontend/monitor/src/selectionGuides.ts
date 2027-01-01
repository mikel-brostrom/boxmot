import { polygon } from "./domain.ts";
import type { Frame, Track } from "./domain.ts";

type Point = [number, number];
type Guide = { start: Point; end: Point };
const EPSILON = 1e-9;

/** Require positive-area overlap, including rotated boxes near image corners. */
function overlapsImage(
  points: number[][],
  width: number,
  height: number,
): boolean {
  const image = [
    [0, 0],
    [width, 0],
    [width, height],
    [0, height],
  ];
  const axes: Point[] = [
    [1, 0],
    [0, 1],
  ];
  for (const index of [1, 3]) {
    const dx = points[index][0] - points[0][0];
    const dy = points[index][1] - points[0][1];
    const length = Math.hypot(dx, dy);
    if (!Number.isFinite(length) || length <= EPSILON) return false;
    axes.push([dx / length, dy / length]);
  }
  return axes.every(([x, y]) => {
    const boxProjection = points.map((point) => point[0] * x + point[1] * y);
    const imageProjection = image.map((point) => point[0] * x + point[1] * y);
    return (
      boxProjection.every(Number.isFinite) &&
      imageProjection.every(Number.isFinite) &&
      Math.min(Math.max(...boxProjection), Math.max(...imageProjection)) -
        Math.max(Math.min(...boxProjection), Math.min(...imageProjection)) >
        EPSILON
    );
  });
}

/** Clip an outward half-line, never extending it inward through the selected box. */
function clipRay(
  start: Point,
  direction: Point,
  width: number,
  height: number,
): Guide | null {
  let enter = 0;
  let exit = Infinity;
  for (const [axis, bound] of [
    [0, width],
    [1, height],
  ]) {
    if (Math.abs(direction[axis]) <= EPSILON) {
      if (start[axis] < 0 || start[axis] > bound) return null;
      continue;
    }
    const first = -start[axis] / direction[axis];
    const last = (bound - start[axis]) / direction[axis];
    enter = Math.max(enter, Math.min(first, last));
    exit = Math.min(exit, Math.max(first, last));
  }
  if (!Number.isFinite(exit) || exit - enter <= EPSILON) return null;
  const point = (distance: number): Point => [
    Math.min(width, Math.max(0, start[0] + distance * direction[0])),
    Math.min(height, Math.max(0, start[1] + distance * direction[1])),
  ];
  const guide = { start: point(enter), end: point(exit) };
  return [...guide.start, ...guide.end].every(Number.isFinite) ? guide : null;
}

/** Draw from each real box-side midpoint outward to the visible image boundary. */
export function selectionGuides(
  track: Track,
  frame: Pick<Frame, "width" | "height">,
): Guide[] {
  const { width, height } = frame;
  const geometry = track.geometry;
  const size =
    track.geometry_mode === "aabb" ? 4 : track.geometry_mode === "obb" ? 5 : 0;
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0 ||
    !size ||
    !Array.isArray(geometry) ||
    geometry.length !== size ||
    !geometry.every(Number.isFinite)
  )
    return [];
  if (
    track.geometry_mode === "aabb"
      ? geometry[2] <= geometry[0] || geometry[3] <= geometry[1]
      : geometry[2] <= 0 || geometry[3] <= 0
  )
    return [];
  const points = polygon(track);
  if (
    !points.every((point) => point.every(Number.isFinite)) ||
    !overlapsImage(points, width, height)
  )
    return [];
  const center: Point =
    track.geometry_mode === "obb"
      ? [geometry[0], geometry[1]]
      : [geometry[0] / 2 + geometry[2] / 2, geometry[1] / 2 + geometry[3] / 2];
  const guides: Guide[] = [];
  for (let index = 0; index < points.length; index += 1) {
    const next = points[(index + 1) % points.length];
    const start: Point = [
      points[index][0] / 2 + next[0] / 2,
      points[index][1] / 2 + next[1] / 2,
    ];
    const direction: Point = [start[0] - center[0], start[1] - center[1]];
    const length = Math.hypot(...direction);
    if (!Number.isFinite(length) || length <= EPSILON) continue;
    const guide = clipRay(
      start,
      [direction[0] / length, direction[1] / length],
      width,
      height,
    );
    if (guide) guides.push(guide);
  }
  return guides;
}
