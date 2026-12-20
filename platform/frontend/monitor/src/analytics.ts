import type { Camera } from "./domain";
import type { RuleType } from "./incidents";

export type RuleAnalytics = {
  id: string;
  revision: number;
  type: RuleType;
  count: number | null;
  peak_count: number;
  entries: number;
  exits: number;
  crossings_a_to_b: number;
  crossings_b_to_a: number;
  max_dwell_seconds: number;
  mean_dwell_seconds: number;
  threshold_active: boolean;
  condition_dwell_seconds: number;
};
export type IncidentAnalytics = {
  session_id: string | null;
  generation: number | null;
  captured_at_unix_s: number | null;
  started_at_unix_s: number | null;
  rules: RuleAnalytics[];
  heatmap: {
    width: number;
    height: number;
    window_seconds: number;
    bucket_seconds: number;
    values: number[];
  };
};

/** A stopped camera has unknown occupancy, rather than zero occupancy. */
export function analyticsStatus(
  camera: Camera,
  now: number,
): "live" | "stale" | "unavailable" | "waiting" {
  if (!camera.health?.ready || camera.status !== "live") return "unavailable";
  const data = camera.health.incidents?.analytics;
  if (!data || data.captured_at_unix_s === null) return "waiting";
  if (
    !Number.isFinite(data.captured_at_unix_s) ||
    now - data.captured_at_unix_s > 15
  )
    return "stale";
  return "live";
}

/** Convert a bounded, row-major object-seconds grid into renderable cells. */
export function heatmapCells(
  heatmap: IncidentAnalytics["heatmap"],
): { x: number; y: number; value: number; opacity: number }[] {
  const { width, height, values } = heatmap;
  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width < 1 ||
    height < 1 ||
    width * height > 4096 ||
    values.length !== width * height ||
    values.some((value) => !Number.isFinite(value) || value < 0)
  )
    return [];
  const maximum = Math.max(...values);
  return values.flatMap((value, index) =>
    value > 0
      ? [
          {
            x: index % width,
            y: Math.floor(index / width),
            value,
            opacity: 0.15 + 0.65 * Math.sqrt(value / maximum),
          },
        ]
      : [],
  );
}
