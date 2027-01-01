import type { TrajectoryFrame } from "./trajectories";

export const HEATMAP_WINDOW_SECONDS = 60;
const MAX_IDENTITIES = 2000;
const MAX_GRID_CELLS = 4096;

export type HeatmapPoint = { id: string; x: number; y: number; at: number };
export type HeatmapCell = {
  column: number;
  row: number;
  seconds: number;
  intensity: number;
};
export type HeatmapSnapshot = {
  columns: number;
  rows: number;
  cells: HeatmapCell[];
};

export function emptyHeatmap(columns = 32, rows = 24): HeatmapSnapshot {
  return { columns, rows, cells: [] };
}

/** Use the same translucent blue-to-red density scale on SVG and canvas. */
export function heatmapColor(intensity: number): string {
  const value = Number.isFinite(intensity)
    ? Math.max(0, Math.min(1, intensity))
    : 0;
  return `hsl(${240 * (1 - value)} 95% 50% / ${value > 0 ? 0.15 + 0.4 * value : 0})`;
}

function validPoint(point: HeatmapPoint, now: number): boolean {
  return (
    typeof point.id === "string" &&
    point.id.length > 0 &&
    point.id.length <= 256 &&
    Number.isFinite(point.x) &&
    Number.isFinite(point.y) &&
    point.x >= 0 &&
    point.x <= 1 &&
    point.y >= 0 &&
    point.y <= 1 &&
    Number.isFinite(point.at) &&
    point.at >= 0 &&
    point.at < Number.MAX_SAFE_INTEGER &&
    point.at <= now &&
    point.at >= now - HEATMAP_WINDOW_SECONDS
  );
}

/**
 * Accumulate observed object-seconds, rather than samples or predicted motion.
 * Positions are normalized to the image or calibrated world bounds. Intervals
 * occupy their previous observed position. One-second buckets bound storage;
 * the oldest partial bucket is proportionally clipped (up to 1s resolution).
 */
export class HeatmapHistory {
  private readonly columns: number;
  private readonly rows: number;
  private scope: string | null = null;
  private lastPush: number | null = null;
  private previous = new Map<string, HeatmapPoint>();
  private buckets = new Map<number, Float64Array>();

  constructor(columns = 32, rows = 24) {
    if (
      !Number.isInteger(columns) ||
      !Number.isInteger(rows) ||
      columns <= 0 ||
      rows <= 0 ||
      columns * rows > MAX_GRID_CELLS
    )
      throw new RangeError("Heatmaps require between 1 and 4096 grid cells.");
    this.columns = columns;
    this.rows = rows;
  }

  clear(): void {
    this.scope = null;
    this.lastPush = null;
    this.previous.clear();
    this.buckets.clear();
  }

  push(
    scope: string,
    now: number,
    points: HeatmapPoint[],
    maxGapSeconds = 5,
  ): HeatmapSnapshot {
    const maxGap =
      Number.isFinite(maxGapSeconds) && maxGapSeconds > 0 ? maxGapSeconds : 5;
    if (
      this.scope !== scope ||
      (this.lastPush !== null &&
        (now < this.lastPush || now - this.lastPush > maxGap))
    )
      this.clear();
    if (!this.advance(now)) return emptyHeatmap(this.columns, this.rows);
    this.scope = scope;
    this.lastPush = now;

    const current = new Map<string, HeatmapPoint>();
    for (const point of points) {
      if (!validPoint(point, now)) continue;
      const duplicate = current.get(point.id);
      if (duplicate && duplicate.at >= point.at) continue;
      if (!duplicate && current.size >= MAX_IDENTITIES) continue;
      // Copy only coordinates and identity; never retain an input frame/payload.
      current.set(point.id, {
        id: point.id,
        x: point.x,
        y: point.y,
        at: point.at,
      });
    }
    for (const [id, point] of current) {
      const previous = this.previous.get(id);
      if (!previous) continue;
      const elapsed = point.at - previous.at;
      if (elapsed === 0) {
        current.set(id, previous);
        continue;
      }
      if (elapsed < 0) {
        // A stale individual observation cannot rewind or bridge its history.
        current.delete(id);
        continue;
      }
      if (elapsed > maxGap) continue;
      this.accumulate(previous, point.at, now);
    }
    // Missing identities break continuity, but their existing heat may age out.
    this.previous = current;
    return this.snapshot(now);
  }

  /** Age retained evidence without adding heat for an unobserved time interval. */
  snapshot(now: number): HeatmapSnapshot {
    const result = emptyHeatmap(this.columns, this.rows);
    if (!this.advance(now)) return result;
    const totals = new Float64Array(this.columns * this.rows);
    const cutoff = now - HEATMAP_WINDOW_SECONDS;
    for (const [second, bucket] of this.buckets) {
      const fraction = Math.min(1, second + 1 - cutoff);
      for (let index = 0; index < totals.length; index += 1)
        totals[index] += bucket[index] * fraction;
    }
    let maximum = 0;
    for (const seconds of totals) maximum = Math.max(maximum, seconds);
    for (let index = 0; index < totals.length; index += 1) {
      const seconds = totals[index];
      if (seconds > 0)
        result.cells.push({
          column: index % this.columns,
          row: Math.floor(index / this.columns),
          seconds,
          intensity: seconds / maximum,
        });
    }
    return result;
  }

  private advance(now: number): boolean {
    if (!Number.isFinite(now) || now < 0 || now >= Number.MAX_SAFE_INTEGER) {
      this.clear();
      return false;
    }
    const cutoff = now - HEATMAP_WINDOW_SECONDS;
    for (const second of this.buckets.keys())
      if (second + 1 <= cutoff) this.buckets.delete(second);
    for (const [id, point] of this.previous)
      if (point.at < cutoff) this.previous.delete(id);
    return true;
  }

  private accumulate(point: HeatmapPoint, end: number, now: number): void {
    const column = Math.min(
      this.columns - 1,
      Math.floor(point.x * this.columns),
    );
    const row = Math.min(this.rows - 1, Math.floor(point.y * this.rows));
    const cell = row * this.columns + column;
    let start = Math.max(point.at, now - HEATMAP_WINDOW_SECONDS);
    while (start < end) {
      const second = Math.floor(start);
      const stop = Math.min(end, second + 1);
      let bucket = this.buckets.get(second);
      if (!bucket) {
        bucket = new Float64Array(this.columns * this.rows);
        this.buckets.set(second, bucket);
      }
      bucket[cell] += stop - start;
      start = stop;
    }
  }
}

/** Validated box centroids, matching Python and camera trajectory geometry. */
export function cameraHeatmapPoints(frame: TrajectoryFrame): HeatmapPoint[] {
  if (
    !Number.isFinite(frame.width) ||
    !Number.isFinite(frame.height) ||
    frame.width <= 0 ||
    frame.height <= 0 ||
    !Number.isFinite(frame.timestamp_s) ||
    frame.timestamp_s < 0 ||
    frame.timestamp_s >= Number.MAX_SAFE_INTEGER
  )
    return [];
  const points: HeatmapPoint[] = [];
  for (const track of frame.tracks) {
    const geometry = track.geometry;
    if (
      !Number.isSafeInteger(track.track_id) ||
      !Number.isSafeInteger(track.class_id) ||
      track.track_id < 0 ||
      track.class_id < 0 ||
      !geometry.every(Number.isFinite)
    )
      continue;
    let x: number;
    let y: number;
    if (track.geometry_mode === "aabb" && geometry.length === 4) {
      const [x1, y1, x2, y2] = geometry;
      if (x2 <= x1 || y2 <= y1) continue;
      x = x1 * 0.5 + x2 * 0.5;
      y = y1 * 0.5 + y2 * 0.5;
    } else if (track.geometry_mode === "obb" && geometry.length === 5) {
      const [cx, cy, width, height] = geometry;
      if (width <= 0 || height <= 0) continue;
      x = cx;
      y = cy;
    } else continue;
    const point = {
      id: `${track.track_id}:${track.class_id}:${track.geometry_mode}`,
      x: x / frame.width,
      y: y / frame.height,
      at: frame.timestamp_s,
    };
    if (validPoint(point, frame.timestamp_s)) points.push(point);
  }
  return points;
}
