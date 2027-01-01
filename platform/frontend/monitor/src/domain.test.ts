import { strict as assert } from "node:assert";
import { test } from "node:test";
import {
  attributeFields,
  formatValue,
  identityKey,
  polygon,
} from "./domain.ts";

test("identity includes camera, session, and generation", () => {
  const base = {
    camera_id: "north",
    session_id: "a",
    generation: 1,
    track_id: 42,
  };
  for (const change of [
    { camera_id: "south" },
    { session_id: "b" },
    { generation: 2 },
  ])
    assert.notEqual(identityKey(base), identityKey({ ...base, ...change }));
});
test("unknown and absence remain distinct", () => {
  assert.equal(formatValue(null), "Unknown");
  assert.equal(formatValue(false), "No");
  assert.equal(formatValue(0), "0");
});
test("oriented geometry is projected without using enclosing boxes", () => {
  const points = polygon({
    track_id: 1,
    class_id: 0,
    geometry_mode: "obb",
    geometry: [10, 20, 4, 2, Math.PI / 2],
    score: 1,
    attributes: null,
  });
  assert.ok(Math.abs(points[0][0] - 11) < 1e-10);
  assert.ok(Math.abs(points[0][1] - 18) < 1e-10);
});

test("class display fields exclude diagnostic confidence values", () => {
  assert.deepEqual(
    attributeFields({
      status: "completed",
      model: "test",
      samples: [],
      values: {
        color: "blue",
        color_confidence: 0.9,
        pose: "standing",
        internal: "hidden",
      },
      display_fields: ["color", "color_confidence", "pose", "missing"],
    }),
    ["color", "pose"],
  );
});
