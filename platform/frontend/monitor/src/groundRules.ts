import type { RuleAnalytics } from "./analytics";
import type { GroundBounds, GroundPoint } from "./groundView";
import { groundProjection } from "./groundView.ts";
import type { CrossingDirection, RuleType } from "./incidents";

export type GroundRuleScope = {
  group_id: string;
  calibration_version: string;
  calibration_epoch: number;
};
export type GroundRule = GroundRuleScope & {
  id: string;
  name: string;
  polygon: GroundPoint[];
  type: RuleType;
  direction?: CrossingDirection;
  count_threshold?: number;
  dwell_seconds: number;
  class_ids: number[];
  enabled: boolean;
  notification_sound: boolean;
  revision: number;
  coordinate_space: "ground_m";
};
export type GroundAnalytics = GroundRuleScope & {
  status:
    "ready" | "stale" | "unavailable" | "uncalibrated" | "capacity_limited";
  observed_at: number | null;
  started_at: number | null;
  rules: GroundRuleAnalytics[];
};
export type GroundRuleAnalytics = RuleAnalytics & {
  capacity_limited?: boolean;
};
export type GroundDraft = {
  editing: GroundRule | null;
  name: string;
  type: RuleType;
  points: GroundPoint[];
  seconds: string;
  count: string;
  direction: CrossingDirection;
  enabled: boolean;
  sound: boolean;
  recalibrated: boolean;
};

/** Rule coordinates have meaning only in their saved calibration epoch. */
export function groundRuleInScope(
  rule: GroundRuleScope,
  scope: GroundRuleScope | null,
): boolean {
  return Boolean(
    scope &&
    rule.group_id === scope.group_id &&
    rule.calibration_version === scope.calibration_version &&
    rule.calibration_epoch === scope.calibration_epoch,
  );
}

/** Convert SVG view-box coordinates back to metres, including negative axes. */
export function groundRulePoint(
  point: GroundPoint,
  bounds: GroundBounds,
): GroundPoint {
  const project = groundProjection(bounds);
  const origin = project([0, 0]);
  const unit = project([1, 0]);
  const scale = unit[0] - origin[0];
  return [
    Number(((point[0] - origin[0]) / scale).toFixed(3)),
    Number(((origin[1] - point[1]) / scale).toFixed(3)),
  ];
}

/** Ground-plane Y is upward: A is the negative cross-product side. */
export function groundLineSides(
  points: GroundPoint[],
  project: (point: GroundPoint) => GroundPoint,
): { label: string; point: GroundPoint }[] {
  if (points.length !== 2) return [];
  const [a, b] = points.map(project);
  const dx = b[0] - a[0],
    dy = b[1] - a[1];
  const length = Math.hypot(dx, dy);
  if (!length) return [];
  return [-1, 1].map((side) => ({
    label: side < 0 ? "A" : "B",
    point: [
      (a[0] + b[0]) / 2 + ((side * dy) / length) * 24,
      (a[1] + b[1]) / 2 - ((side * dx) / length) * 24,
    ],
  }));
}

/** Validate metric geometry without applying camera image [0, 1] limits. */
export function validateGroundGeometry(
  points: GroundPoint[],
  type: RuleType,
): void {
  if (
    points.some(
      (point) =>
        point.length !== 2 ||
        point.some(
          (value) => !Number.isFinite(value) || Math.abs(value) > 100000,
        ),
    )
  )
    throw new Error(
      "Use finite ground coordinates between −100,000 and 100,000 metres.",
    );
  if (type === "line_crossing") {
    if (
      points.length !== 2 ||
      Math.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]) <
        1e-6
    )
      throw new Error(
        "Draw exactly two distinct points for the crossing line.",
      );
    return;
  }
  if (points.length < 3 || points.length > 32)
    throw new Error("Draw between 3 and 32 points around the region.");
  const area = points.reduce((sum, [x, y], index) => {
    const next = points[(index + 1) % points.length];
    return sum + x * next[1] - next[0] * y;
  }, 0);
  if (Math.abs(area) < 1e-8)
    throw new Error("Draw a region with an area, without crossing its edges.");
}

/** Copy settings, but require new geometry when calibration has changed. */
export function groundRuleDraft(
  rule: GroundRule | null,
  scope: GroundRuleScope | null,
): GroundDraft {
  const recalibrated = Boolean(rule && !groundRuleInScope(rule, scope));
  return {
    editing: rule,
    name: rule?.name || "",
    type: rule?.type || "region_count",
    points: rule && !recalibrated ? rule.polygon.map(([x, y]) => [x, y]) : [],
    seconds: String(rule?.dwell_seconds ?? 0),
    count: String(rule?.count_threshold ?? 5),
    direction: rule?.direction || "both",
    enabled: rule?.enabled ?? true,
    sound: rule?.notification_sound ?? false,
    recalibrated,
  };
}

/** Match analytics to the exact saved rule revision; never revive old counts. */
export function groundRuleMetric(
  rule: GroundRule,
  analytics: GroundAnalytics | null,
  scope: GroundRuleScope | null,
): GroundRuleAnalytics | null {
  if (
    !analytics ||
    analytics.status !== "ready" ||
    !groundRuleInScope(analytics, scope) ||
    !groundRuleInScope(rule, scope)
  )
    return null;
  return (
    analytics.rules.find(
      (item) => item.id === rule.id && item.revision === rule.revision,
    ) || null
  );
}

export function groundRuleMetricLabel(
  rule: GroundRule,
  metric: GroundRuleAnalytics | null,
): string {
  if (!metric) return "Waiting for observations";
  if (metric.capacity_limited) return "Counts unavailable · capacity reached";
  if (rule.type === "line_crossing")
    return `A → B ${metric.crossings_a_to_b} · B → A ${metric.crossings_b_to_a}`;
  return `${metric.count ?? "—"} inside${metric.threshold_active ? " · Threshold reached" : ""}`;
}
