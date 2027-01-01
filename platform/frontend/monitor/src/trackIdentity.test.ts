import { strict as assert } from "node:assert";
import { test } from "node:test";
import type { AssociationAssignment, Frame, Track } from "./domain.ts";
import {
  cameraGlobalSelection,
  cameraTrackPresentation,
  sameGlobalSelection,
} from "./trackIdentity.ts";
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

test("linked selection follows the confirmed global identity across local tracks", () => {
  const first = cameraGlobalSelection(frame, track, "group:terrace");
  const second = cameraGlobalSelection(
    { ...frame, camera_id: "south", session_id: "south-session" },
    {
      ...track,
      track_id: 82,
      association: {
        ...assignment,
        camera_id: "south",
        session_id: "south-session",
        track_id: 82,
      },
    },
    "group:terrace",
  );
  assert.ok(sameGlobalSelection(first, second));
  assert.deepEqual(first, {
    groupId: "terrace",
    calibrationVersion: "calibration-1",
    calibrationEpoch: 1,
    globalId,
  });
});

test("linked selection never crosses calibration, group or unconfirmed observation boundaries", () => {
  const first = cameraGlobalSelection(frame, track, "all")!;
  for (const replacement of [
    { groupId: "another" },
    { calibrationVersion: "new-calibration" },
    { calibrationEpoch: 2 },
    { globalId: "another-person" },
  ])
    assert.equal(
      sameGlobalSelection(first, { ...first, ...replacement }),
      false,
    );
  assert.equal(sameGlobalSelection(first, null), false);
  assert.equal(sameGlobalSelection(null, null), false);
  assert.equal(
    cameraGlobalSelection(frame, { ...track, association: null }, "all"),
    null,
  );
  assert.equal(cameraGlobalSelection(frame, track, "group:another"), null);
  assert.equal(
    cameraGlobalSelection({ ...frame, timestamp_s: 4.99 }, track, "all"),
    null,
  );
  assert.equal(
    cameraGlobalSelection({ ...frame, session_id: "restarted" }, track, "all"),
    null,
  );
});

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

test("active live identities remain stable after motion evidence stops updating", () => {
  const current = { ...frame, timestamp_s: 15.75, live_blob: new Blob() };
  const linked = {
    ...track,
    association: { ...assignment, live_identity_confirmed: true },
  };
  const original = cameraTrackPresentation(frame, track, "all");
  for (const timestamp_s of [15.75, 16, 20, 50, 3600]) {
    const result = cameraTrackPresentation(
      { ...current, timestamp_s },
      linked,
      "all",
      true,
    );
    assert.equal(result.globalId, globalId);
    assert.equal(result.label, original.label);
    assert.equal(result.color, original.color);
  }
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
  assert.equal(
    cameraTrackPresentation(
      { ...current, timestamp_s: 4.99 },
      linked,
      "all",
      true,
    ).globalId,
    null,
  );
  assert.equal(
    cameraTrackPresentation(current, track, "all", true).globalId,
    null,
  );
  assert.equal(
    cameraTrackPresentation(
      current,
      { ...track, association: null },
      "all",
      true,
    ).globalId,
    null,
  );
  assert.equal(
    cameraTrackPresentation(
      { ...current, session_id: "restarted" },
      linked,
      "all",
      true,
    ).globalId,
    null,
  );
  assert.equal(
    cameraTrackPresentation({ ...current, generation: 2 }, linked, "all", true)
      .globalId,
    null,
  );
  assert.equal(
    cameraTrackPresentation(current, linked, "group:another", true).globalId,
    null,
  );
});

test("a new confirmed epoch replaces a live identity immediately instead of preserving its color", () => {
  const current = { ...frame, timestamp_s: 20, live_blob: new Blob() };
  const previous = cameraTrackPresentation(
    current,
    {
      ...track,
      association: { ...assignment, live_identity_confirmed: true },
    },
    "all",
    true,
  );
  const nextId = "a9c39b31-9c55-5e86-80ea-6e078b30e3cd";
  const next = cameraTrackPresentation(
    current,
    {
      ...track,
      association: {
        ...assignment,
        global_id: nextId,
        calibration_epoch: 2,
        live_identity_confirmed: true,
      },
    },
    "all",
    true,
  );
  assert.equal(next.globalId, nextId);
  assert.notEqual(next.label, previous.label);
  assert.notEqual(next.color, previous.color);
});

test("closed local identity intervals exclude the end boundary even with live proof", () => {
  const closed = {
    ...track,
    association: {
      ...assignment,
      ended_timestamp_s: 12,
      live_identity_confirmed: true,
    },
  };
  for (const live of [false, true]) {
    const observed = { ...frame, live_blob: new Blob() };
    assert.equal(
      cameraTrackPresentation(
        { ...observed, timestamp_s: 11.99 },
        closed,
        "all",
        live,
      ).globalId,
      globalId,
    );
    for (const timestamp_s of [12, 12.01, 20])
      assert.equal(
        cameraTrackPresentation(
          { ...observed, timestamp_s },
          closed,
          "all",
          live,
        ).globalId,
        null,
      );
    const replacement = {
      ...track,
      association: {
        ...assignment,
        global_id: "replacement-person",
        confirmed_timestamp_s: 12,
        ended_timestamp_s: null,
      },
    };
    assert.equal(
      cameraTrackPresentation(
        { ...observed, timestamp_s: 12 },
        replacement,
        "all",
        live,
      ).globalId,
      "replacement-person",
    );
    assert.equal(
      cameraTrackPresentation(observed, replacement, "all", live).globalId,
      null,
    );
  }
});
