import { strict as assert } from "node:assert";
import { test } from "node:test";
import type { AssociationAssignment, Frame } from "./domain.ts";
import { CameraSnapshotCadence } from "./liveSnapshots.ts";

const assignment: AssociationAssignment = {
  camera_id: "north",
  session_id: "north-session",
  generation: 1,
  track_id: 7,
  global_id: "global-person",
  group_id: "terrace",
  calibration_version: "calibration-1",
  calibration_epoch: 1,
  confirmed_timestamp_s: 5,
  first_timestamp_s: 0,
  last_timestamp_s: 10,
  first_seen: 1700000000,
  last_seen: 1700000010,
  confirmed_at: 1700000005,
  live_identity_confirmed: true,
};

function frame(association: AssociationAssignment | null = assignment): Frame {
  return {
    id: "north-250",
    camera_id: "north",
    session_id: "north-session",
    generation: 1,
    frame_index: 250,
    sample_id: "250",
    timestamp_s: 10,
    captured_at_unix_s: 1700000010,
    timestamp_source: "capture",
    width: 360,
    height: 288,
    image: "",
    live_blob: new Blob(),
    tracks: [
      {
        track_id: 7,
        class_id: 0,
        class_name: "Person",
        geometry_mode: "aabb",
        geometry: [80, 60, 120, 180],
        score: 0.9,
        attributes: null,
        association,
      },
    ],
  };
}

test("the first real frame reaches the list immediately after an empty snapshot", () => {
  const cadence = new CameraSnapshotCadence(true);
  assert.equal(cadence.accept(null, 0, true), true);
  assert.equal(cadence.accept(frame(), 10), true);
  assert.equal(cadence.accept(frame(), 20), false);
});

test("ordinary motion stays throttled even when metadata and track order change", () => {
  const cadence = new CameraSnapshotCadence(true);
  const current = frame();
  current.tracks.push({ ...current.tracks[0], track_id: 8, association: null });
  assert.equal(cadence.accept(current, 0), true);
  const moved = {
    ...current,
    id: "next-frame",
    timestamp_s: 11,
    frame_index: 275,
    captured_at_unix_s: 1700000011,
    tracks: [...current.tracks].reverse().map((track) => ({
      ...track,
      score: 0.8,
      geometry: [90, 60, 130, 180],
    })),
  };
  assert.equal(cadence.accept(moved, 50), false);
  assert.equal(cadence.accept(moved, 999), false);
  assert.equal(cadence.accept(moved, 1000), true);
});

test("delayed confirmation, revocation and replacement bypass the position cadence", () => {
  const cadence = new CameraSnapshotCadence(true);
  assert.equal(cadence.accept(frame(null), 0), true);
  assert.equal(cadence.accept(frame(), 10), true);
  assert.equal(cadence.accept(frame(null), 20), true);
  assert.equal(cadence.accept(frame(), 30), true);
  assert.equal(
    cadence.accept(frame({ ...assignment, global_id: "another-person" }), 40),
    true,
  );
});

test("local membership, camera session and processing generation update immediately", () => {
  for (const changed of [
    { ...frame(), tracks: [] },
    {
      ...frame(),
      tracks: [{ ...frame().tracks[0], track_id: 8, association: null }],
    },
    { ...frame(), session_id: "restarted-session" },
    { ...frame(), generation: 2 },
    { ...frame(), camera_id: "south" },
  ]) {
    const cadence = new CameraSnapshotCadence(true);
    cadence.accept(frame(), 0);
    assert.equal(cadence.accept(changed, 10), true);
  }
});

test("same-global-ID group, calibration and interval changes reach the inspector immediately", () => {
  for (const changed of [
    { group_id: "another-group" },
    { calibration_version: "calibration-2" },
    { calibration_epoch: 2 },
    { confirmed_timestamp_s: 6 },
  ]) {
    const cadence = new CameraSnapshotCadence(true);
    cadence.accept(frame(), 0);
    assert.equal(
      cadence.accept(frame({ ...assignment, ...changed }), 10),
      true,
    );
  }
});

test("crossing an identity interval boundary updates instead of retaining a stale global color", () => {
  const cadence = new CameraSnapshotCadence(true);
  const closed = frame({ ...assignment, ended_timestamp_s: 11 });
  cadence.accept(closed, 0);
  assert.equal(cadence.accept({ ...closed, timestamp_s: 11 }, 10), true);
  assert.equal(cadence.accept({ ...closed, timestamp_s: 12 }, 20), false);

  const historical = new CameraSnapshotCadence(false);
  historical.accept(frame(), 0);
  assert.equal(historical.accept({ ...frame(), timestamp_s: 11 }, 10), true);
});

test("forced refresh and stale-frame clearing are immediate", () => {
  const cadence = new CameraSnapshotCadence(true);
  cadence.accept(frame(), 0);
  assert.equal(cadence.accept(frame(), 1, true), true);
  assert.equal(cadence.accept(null, 2), true);
  assert.equal(cadence.accept(null, 3), false);
});
