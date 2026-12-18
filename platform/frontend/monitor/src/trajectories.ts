import type { Frame, Track } from "./domain";

export const TRAJECTORY_LENGTH = 50;

export type TrajectoryFrame = Pick<
  Frame,
  | "camera_id"
  | "session_id"
  | "generation"
  | "frame_index"
  | "timestamp_s"
  | "width"
  | "height"
  | "tracks"
>;

export type TrackTrajectory = {
  trackId: number;
  points: [number, number][];
};

function sameScope(left: TrajectoryFrame, right: TrajectoryFrame): boolean {
  return (
    left.camera_id === right.camera_id &&
    left.session_id === right.session_id &&
    left.generation === right.generation &&
    left.width === right.width &&
    left.height === right.height
  );
}

/** Use box centroids, matching Python's trajectory plotting for AABB and OBB. */
function centroid(track: Track): [number, number] | null {
  const geometry = track.geometry;
  if (!geometry.every(Number.isFinite)) return null;
  if (track.geometry_mode === "aabb" && geometry.length === 4) {
    const [x1, y1, x2, y2] = geometry;
    if (x2 <= x1 || y2 <= y1) return null;
    return [x1 * 0.5 + x2 * 0.5, y1 * 0.5 + y2 * 0.5];
  }
  if (track.geometry_mode === "obb" && geometry.length === 5) {
    const [cx, cy, width, height] = geometry;
    return width > 0 && height > 0 ? [cx, cy] : null;
  }
  return null;
}

/** Build only the current identities' contiguous, observed centroid histories. */
export function buildTrajectories(
  frames: TrajectoryFrame[],
  current: TrajectoryFrame,
): TrackTrajectory[] {
  const byIndex = new Map<number, TrajectoryFrame>();
  for (const frame of frames) {
    if (
      sameScope(frame, current) &&
      frame.frame_index <= current.frame_index &&
      frame.timestamp_s <= current.timestamp_s
    )
      byIndex.set(frame.frame_index, frame);
  }
  // The displayed frame wins over prefetched or duplicate metadata.
  byIndex.set(current.frame_index, current);
  const history = [...byIndex.values()]
    .sort((left, right) => left.frame_index - right.frame_index)
    .slice(-TRAJECTORY_LENGTH)
    .map((frame) => ({
      frame,
      tracks: new Map(frame.tracks.map((track) => [track.track_id, track])),
    }));
  const trails: TrackTrajectory[] = [];
  const active = new Map(
    current.tracks.map((track) => [track.track_id, track]),
  );
  for (const track of active.values()) {
    const points: [number, number][] = [];
    let timestamp = current.timestamp_s;
    for (let index = history.length - 1; index >= 0; index -= 1) {
      const { frame, tracks } = history[index];
      const previous = tracks.get(track.track_id);
      if (
        frame.timestamp_s > timestamp ||
        !previous ||
        previous.class_id !== track.class_id ||
        previous.geometry_mode !== track.geometry_mode
      )
        break;
      const point = centroid(previous);
      if (!point) break;
      points.push(point);
      timestamp = frame.timestamp_s;
    }
    if (points.length)
      trails.push({ trackId: track.track_id, points: points.reverse() });
  }
  return trails;
}

/** Keep a bounded live history without retaining images or attribute payloads. */
export class TrajectoryHistory {
  private frames: TrajectoryFrame[] = [];

  clear(): void {
    this.frames = [];
  }

  push(frame: TrajectoryFrame | null, maxGapSeconds = 5): TrackTrajectory[] {
    if (!frame) {
      this.clear();
      return [];
    }
    const previous = this.frames.at(-1);
    if (
      previous &&
      (!sameScope(previous, frame) ||
        frame.frame_index < previous.frame_index ||
        frame.timestamp_s < previous.timestamp_s ||
        frame.timestamp_s - previous.timestamp_s > maxGapSeconds)
    )
      this.clear();
    const snapshot: TrajectoryFrame = {
      camera_id: frame.camera_id,
      session_id: frame.session_id,
      generation: frame.generation,
      frame_index: frame.frame_index,
      timestamp_s: frame.timestamp_s,
      width: frame.width,
      height: frame.height,
      tracks: frame.tracks.map((track) => ({
        track_id: track.track_id,
        class_id: track.class_id,
        geometry_mode: track.geometry_mode,
        geometry: [...track.geometry],
        score: track.score,
        attributes: null,
      })),
    };
    if (this.frames.at(-1)?.frame_index === snapshot.frame_index)
      this.frames.pop();
    this.frames.push(snapshot);
    if (this.frames.length > TRAJECTORY_LENGTH) this.frames.shift();
    return buildTrajectories(this.frames, snapshot);
  }
}
