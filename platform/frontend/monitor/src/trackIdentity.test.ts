import { strict as assert } from "node:assert";
import { test } from "node:test";
import type { AssociationAssignment, Frame, Track } from "./domain.ts";
import { cameraTrackPresentation } from "./trackIdentity.ts";
import { globalTrackColor, trackColor } from "./trackColors.ts";

const globalId = "72b39b31-9c55-5e86-80ea-6e078b30e3cd";
const frame: Frame = {
  id: "north-10",
  camera_id: "north",
  session_id: "session-north",
  generation: 1,
  frame_index: 250,
  sample_id: "250",
  timestamp_s: 10,
  captured_at_unix_s: 1700000010,
  timestamp_source: "capture",
  width: 360,
  height: 288,
  image: "",
  tracks: [],
};
const assignment: AssociationAssignment = {
  camera_id: frame.camera_id,
  session_id: frame.session_id,
  generation: frame.generation,
  track_id: 7,
  global_id: globalId,
  group_id: "terrace",
  calibration_version: "calibration-1",
  calibration_epoch: 1,
  first_seen: 1700000000,
  last_seen: 1700000015,
  confirmed_at: 1700000005,
  first_timestamp_s: 0,
  last_timestamp_s: 15,
  confirmed_timestamp_s: 5,
};
const track: Track = {
  track_id: 7,
  class_id: 0,
  class_name: "Person",
  geometry_mode: "aabb",
  geometry: [20, 10, 50, 70],
  score: 0.9,
  attributes: null,
  association: assignment,
};

test("confirmed global identities share labels and colors across different local IDs", () => {
  const first = cameraTrackPresentation(frame, track, "all");
  const second = cameraTrackPresentation(
    { ...frame, camera_id: "south", session_id: "session-south" },
    {
      ...track,
      track_id: 82,
      association: {
        ...assignment,
        camera_id: "south",
        session_id: "session-south",
        track_id: 82,
      },
    },
    "group:terrace",
  );
  assert.equal(first.label, "G72b39b31");
  assert.equal(second.label, first.label);
  assert.equal(second.color, first.color);
  assert.equal(first.globalId, globalId);
  assert.match(first.title, /north local track 7/);
  assert.match(second.title, /south local track 82/);
  assert.match(first.title, /ground plane/);
});

test("pending local identities keep Python colors and an explicit local label", () => {
  const result = cameraTrackPresentation(
    frame,
    { ...track, association: null },
    "all",
  );
  assert.equal(result.label, "L7");
  assert.equal(result.globalId, null);
  assert.equal(result.color, trackColor(7));
  assert.match(result.title, /No confirmed cross-camera link/);
});

test("assignments from another camera, session, generation or local track never leak", () => {
  const replacements: Partial<AssociationAssignment>[] = [
    { camera_id: "south" },
    { session_id: "restarted" },
    { generation: 2 },
    { track_id: 82 },
  ];
  for (const replacement of replacements) {
    const result = cameraTrackPresentation(
      frame,
      { ...track, association: { ...assignment, ...replacement } },
      "all",
    );
    assert.equal(result.globalId, null);
    assert.equal(result.label, "L7");
  }
});

test("global labels honor the selected group and the confirmed source-time interval", () => {
  for (const scope of ["ungrouped", "group:another"])
    assert.equal(cameraTrackPresentation(frame, track, scope).globalId, null);
  for (const timestamp_s of [4.99, 15.01, NaN])
    assert.equal(
      cameraTrackPresentation({ ...frame, timestamp_s }, track, "all").globalId,
      null,
    );
  for (const timestamp_s of [5, 15])
    assert.equal(
      cameraTrackPresentation({ ...frame, timestamp_s }, track, "all").globalId,
      globalId,
    );
});

test("global colors depend on the complete identity and do not depend on camera order", () => {
  const nextId = "72b39b31-9c55-5e86-80ea-6e078b30e3ce";
  const first = globalTrackColor(globalId);
  assert.notEqual(globalTrackColor(nextId), first);
  assert.equal(globalTrackColor(globalId), first);
  assert.match(first, /^#[0-9a-f]{6}$/);
});

test("only live packets may use the server's one-second bounded assignment extension", () => {
  const current = { ...frame, timestamp_s: 15.75, live_blob: new Blob() };
  const linked = {
    ...track,
    association: { ...assignment, live_valid_until_timestamp_s: 16 },
  };
  assert.equal(
    cameraTrackPresentation(current, linked, "all", true).globalId,
    globalId,
  );
  assert.equal(
    cameraTrackPresentation(current, linked, "all", false).globalId,
    null,
  );
  assert.equal(
    cameraTrackPresentation(
      { ...current, live_blob: undefined },
      linked,
      "all",
      true,
    ).globalId,
    null,
  );
  for (const timestamp_s of [4.99, 16.01])
    assert.equal(
      cameraTrackPresentation({ ...current, timestamp_s }, linked, "all", true)
        .globalId,
      null,
    );
  for (const live_valid_until_timestamp_s of [14, 17, NaN, Infinity])
    assert.equal(
      cameraTrackPresentation(
        current,
        {
          ...track,
          association: { ...assignment, live_valid_until_timestamp_s },
        },
        "all",
        true,
      ).globalId,
      null,
    );
});
