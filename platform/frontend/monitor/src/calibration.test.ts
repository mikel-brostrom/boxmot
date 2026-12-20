import { strict as assert } from "node:assert";
import { test } from "node:test";
import { imagePoint, parseLens } from "./calibration.ts";

test("landmarks map resized previews to original pixels independently of page position", () => {
  assert.deepEqual(
    imagePoint(
      300,
      160,
      { left: 100, top: 60, width: 400, height: 200 },
      1920,
      1080,
    ),
    [960, 540],
  );
  assert.deepEqual(
    imagePoint(
      220,
      720,
      { left: 20, top: 620, width: 400, height: 200 },
      1920,
      1080,
    ),
    [960, 540],
  );
});
test("landmarks clamp to image pixel bounds and reject unmeasured previews", () => {
  assert.deepEqual(
    imagePoint(
      -1,
      1000,
      { left: 0, top: 0, width: 320, height: 180 },
      1920,
      1080,
    ),
    [0, 1079],
  );
  assert.throws(() =>
    imagePoint(0, 0, { left: 0, top: 0, width: 0, height: 0 }, 1920, 1080),
  );
});
test("lens import rejects resolution mismatch and unsupported distortion vectors", () => {
  const lens = {
    camera_matrix: [
      [900, 0, 960],
      [0, 900, 540],
      [0, 0, 1],
    ],
    distortion: [0, 0, 0, 0, 0],
    width: 1920,
    height: 1080,
  };
  assert.deepEqual(parseLens(JSON.stringify(lens), 1920, 1080), lens);
  assert.throws(() => parseLens(JSON.stringify(lens), 640, 360));
  assert.throws(() =>
    parseLens(JSON.stringify({ ...lens, distortion: [0] }), 1920, 1080),
  );
});
