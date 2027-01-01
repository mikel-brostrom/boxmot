import { freshGroundTracks } from "./groundView.ts";
import type { GroundBounds, GroundView } from "./groundView.ts";
import type { HeatmapPoint } from "./heatmap.ts";

/** Coverage, calibration and group changes start a new activity window. */
export function groundHeatmapScope(
  view: GroundView,
  bounds: GroundBounds,
): string {
  return JSON.stringify([
    view.group_id,
    view.calibration_version,
    view.calibration_epoch,
    bounds.minX,
    bounds.maxX,
    bounds.minY,
    bounds.maxY,
    view.cameras.map((camera) => camera.camera_id).sort(),
  ]);
}

/** Count each fresh global identity once, normalized to the stable map bounds. */
export function groundHeatmapPoints(
  view: GroundView,
  bounds: GroundBounds,
  elapsedSeconds: number,
): HeatmapPoint[] {
  return freshGroundTracks(view, elapsedSeconds).map((track) => ({
    id: track.global_id,
    x: (track.position[0] - bounds.minX) / (bounds.maxX - bounds.minX),
    y: (bounds.maxY - track.position[1]) / (bounds.maxY - bounds.minY),
    at: track.observed_at,
  }));
}
