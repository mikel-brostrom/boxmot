import { strict as assert } from "node:assert";
import { test } from "node:test";
import { trackColor } from "./trackColors.ts";

// Verified against boxmot.engine.tracking.sinks._track_color(id)[::-1].
// Expected hex values use RGB; using Python's BGR tuple directly swaps red/blue.
const pythonColors: [number, string][] = [
  [0, "#f23c3c"],
  [1, "#3c71f2"],
  [2, "#a6f23c"],
  [3, "#f23cdb"],
  [4, "#3cf2d3"],
  [5, "#f29e3c"],
  [6, "#693cf2"],
  [42, "#f23c6a"],
  [255, "#3c86f2"],
  [256, "#bbf23c"],
  [1024, "#f23ccd"],
  [1000000, "#f23c48"],
  [2147483647, "#f2ca3c"],
];

test("track colors match canonical Python RGB colors, including identity zero", () => {
  for (const [id, expected] of pythonColors)
    assert.equal(trackColor(id), expected, `track ${id}`);
});

test("negative identities use the same positive hue remainder as Python", () => {
  assert.equal(trackColor(-1), "#3cf271");
  assert.equal(trackColor(-2), "#a63cf2");
  assert.equal(trackColor(-42), "#f26a3c");
});

test("identity colors remain stable when tracks appear in a different order", () => {
  const forward = new Map(pythonColors.map(([id]) => [id, trackColor(id)]));
  for (const [id] of [...pythonColors].reverse())
    assert.equal(trackColor(id), forward.get(id));
});
