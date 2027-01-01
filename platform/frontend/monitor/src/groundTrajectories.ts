import { freshGroundTracks } from "./groundView.ts";
import type { GroundPoint, GroundView } from "./groundView.ts";

export type GroundTrajectorySample = {
  position: GroundPoint;
  observedAt: number;
};
export type GroundTrajectoryHistory = {
  groupId: string;
  calibrationVersion: string | null;
  calibrationEpoch: number | null;
  tracks: Map<string, GroundTrajectorySample[]>;
};

const MAX_DURATION_S = 10;
const MAX_POINTS = 50;
const MAX_TRACKS = 2000;

function sameScope(
  history: GroundTrajectoryHistory | null,
  view: GroundView,
): history is GroundTrajectoryHistory {
  return (
    history !== null &&
    history.groupId === view.group_id &&
    history.calibrationVersion === view.calibration_version &&
    history.calibrationEpoch === view.calibration_epoch
  );
}

/** Retain recent observed positions, never predictions or paths across a gap. */
export function advanceGroundTrajectories(
  previous: GroundTrajectoryHistory | null,
  view: GroundView,
  elapsedSeconds: number,
): GroundTrajectoryHistory {
  const history: GroundTrajectoryHistory = {
    groupId: view.group_id,
    calibrationVersion: view.calibration_version,
    calibrationEpoch: view.calibration_epoch,
    tracks: new Map(),
  };
  const previousTracks = sameScope(previous, view) ? previous.tracks : null;
  const cutoff = view.generated_at + elapsedSeconds - MAX_DURATION_S;
  const maxGap = Math.min(view.max_age_s, 2);

  for (const track of freshGroundTracks(view, elapsedSeconds).slice(
    0,
    MAX_TRACKS,
  )) {
    let samples = previousTracks?.get(track.global_id) ?? [];
    const last = samples.at(-1);
    if (last && track.observed_at - last.observedAt >= maxGap) samples = [];

    // Repeated snapshots and out-of-order observations do not add path points.
    if (!last || track.observed_at > last.observedAt) {
      samples = [
        ...samples,
        {
          position: [...track.position],
          observedAt: track.observed_at,
        },
      ];
    }
    samples = samples
      .filter((sample) => sample.observedAt >= cutoff)
      .slice(-MAX_POINTS);
    if (samples.length) history.tracks.set(track.global_id, samples);
  }
  return history;
}

/** Keep paths in the same camera group and calibration as their markers. */
export function groundTrajectoryPoints(
  history: GroundTrajectoryHistory | null,
  view: GroundView,
  globalId: string,
): GroundPoint[] {
  if (view.status !== "ready" || !sameScope(history, view)) return [];
  return (history.tracks.get(globalId) ?? []).map((sample) => sample.position);
}
