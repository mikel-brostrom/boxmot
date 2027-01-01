import assert from "node:assert/strict";
import test from "node:test";
import { groundProjection } from "./groundView.ts";
import {
  groundLineSides,
  groundRuleDraft,
  groundRuleInScope,
  groundRuleMetric,
  groundRuleMetricLabel,
  groundRulePoint,
  validateGroundGeometry,
} from "./groundRules.ts";
import type { GroundRule } from "./groundRules";
import type { RuleAnalytics } from "./analytics";

const scope = {
  group_id: "terrace",
  calibration_version: "v1",
  calibration_epoch: 2,
};
const rule: GroundRule = {
  ...scope,
  id: "rule",
  name: "Entrance",
  polygon: [
    [-5, -2],
    [4, -2],
    [4, 3],
  ],
  type: "region_count",
  class_ids: [0],
  dwell_seconds: 0,
  enabled: true,
  notification_sound: false,
  revision: 3,
  coordinate_space: "ground_m",
};

test("metric drawing reverses the displayed map projection without normalizing coordinates", () => {
  for (const bounds of [
    { minX: -10, maxX: 10, minY: -5, maxY: 5 },
    { minX: 100, maxX: 110, minY: -30, maxY: 30 },
  ]) {
    const project = groundProjection(bounds);
    for (const point of [
      [-5, -2],
      [0, 0],
      [100.125, -20.875],
    ] as [number, number][])
      assert.deepEqual(groundRulePoint(project(point), bounds), point);
  }
});

test("ground crossing directions respect upward metric Y rather than downward image Y", () => {
  const project = groundProjection({ minX: -10, maxX: 10, minY: -5, maxY: 5 });
  const labels = groundLineSides(
    [
      [0, 0],
      [4, 0],
    ],
    project,
  );
  const centre = project([2, 0]);
  assert.ok(labels.find((item) => item.label === "A")!.point[1] > centre[1]);
  assert.ok(labels.find((item) => item.label === "B")!.point[1] < centre[1]);
  const reversed = groundLineSides(
    [
      [4, 0],
      [0, 0],
    ],
    project,
  );
  assert.ok(reversed.find((item) => item.label === "A")!.point[1] < centre[1]);
});

test("metric shapes allow negative coordinates and metres beyond the camera unit square", () => {
  assert.doesNotThrow(() =>
    validateGroundGeometry(rule.polygon, "region_count"),
  );
  assert.doesNotThrow(() =>
    validateGroundGeometry(
      [
        [-1, -2],
        [4, 8],
      ],
      "line_crossing",
    ),
  );
  assert.throws(() =>
    validateGroundGeometry(
      [
        [1, 1],
        [1, 1],
      ],
      "line_crossing",
    ),
  );
  assert.throws(() =>
    validateGroundGeometry(
      [
        [0, 0],
        [1, 1],
      ],
      "dwell",
    ),
  );
  assert.throws(() =>
    validateGroundGeometry(
      [
        [0, 0],
        [1, 1],
        [2, 2],
      ],
      "dwell",
    ),
  );
  assert.throws(() =>
    validateGroundGeometry(
      [
        [0, 0],
        [100001, 1],
      ],
      "line_crossing",
    ),
  );
  assert.throws(() =>
    validateGroundGeometry(
      [
        [NaN, 0],
        [1, 1],
      ],
      "line_crossing",
    ),
  );
});

test("calibration and epoch changes require redrawing and cannot display old metrics", () => {
  assert.ok(groundRuleInScope(rule, scope));
  const draft = groundRuleDraft(rule, scope);
  assert.deepEqual(draft.points, rule.polygon);
  draft.points[0][0] = 77;
  assert.equal(rule.polygon[0][0], -5);
  for (const next of [
    null,
    { ...scope, group_id: "other" },
    { ...scope, calibration_version: "v2" },
    { ...scope, calibration_epoch: 3 },
  ]) {
    assert.equal(groundRuleInScope(rule, next), false);
    assert.deepEqual(groundRuleDraft(rule, next).points, []);
    assert.equal(groundRuleDraft(rule, next).recalibrated, true);
  }
  const metric = {
    id: rule.id,
    revision: rule.revision,
    count: 2,
  } as RuleAnalytics;
  const analytics = {
    ...scope,
    status: "ready" as const,
    observed_at: 20,
    started_at: 10,
    rules: [metric],
  };
  assert.equal(groundRuleMetric(rule, analytics, scope), metric);
  assert.equal(
    groundRuleMetric({ ...rule, revision: 4 }, analytics, scope),
    null,
  );
  assert.equal(
    groundRuleMetric(rule, { ...analytics, calibration_epoch: 1 }, scope),
    null,
  );
  assert.equal(groundRuleMetric(rule, analytics, null), null);
  assert.equal(
    groundRuleMetric(rule, { ...analytics, status: "stale" }, scope),
    null,
  );
  assert.equal(
    groundRuleMetric(rule, { ...analytics, status: "capacity_limited" }, scope),
    null,
  );
  assert.equal(
    groundRuleMetricLabel(rule, {
      ...metric,
      count: null,
      capacity_limited: true,
    }),
    "Counts unavailable · capacity reached",
  );
});
