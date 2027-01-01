import { strict as assert } from "node:assert";
import { test } from "node:test";
import type { AssociationAssignment, Camera } from "./domain.ts";
import type { CameraGroup } from "./groups.ts";
import {
  associationInScope,
  camerasInScope,
  groupScope,
  groupScopeKey,
  groupSearchParameters,
  groupStatusLabel,
} from "./groups.ts";

const cameras: Camera[] = ["north", "loading", "offline", "outside"].map(
  (id) => ({
    id,
    status: id === "offline" ? "offline" : "ready",
    health: null,
    archive: null,
  }),
);
const groups: CameraGroup[] = [
  {
    id: "entrance",
    name: "Entrance",
    camera_ids: ["north", "loading"],
    mode: "overlapping",
    active_version: null,
    invalidated_reason: null,
    status: "uncalibrated",
  },
  {
    id: "yard",
    name: "Yard",
    camera_ids: ["loading", "offline"],
    mode: "overlapping",
    active_version: "v1",
    invalidated_reason: null,
    status: "calibrated",
  },
];

test("camera scopes preserve offline cameras and exclude overlapping memberships from ungrouped", () => {
  assert.equal(camerasInScope(cameras, groups, "all"), cameras);
  assert.deepEqual(
    camerasInScope(cameras, groups, groupScope("yard")).map(
      (camera) => camera.id,
    ),
    ["loading", "offline"],
  );
  assert.deepEqual(
    camerasInScope(cameras, groups, "ungrouped").map((camera) => camera.id),
    ["outside"],
  );
  assert.deepEqual(camerasInScope(cameras, [], "ungrouped"), cameras);
});

test("a deleted or unknown group remains empty instead of widening the scope", () => {
  assert.deepEqual(camerasInScope(cameras, groups, groupScope("missing")), []);
  assert.deepEqual(camerasInScope(cameras, [], groupScope("entrance")), []);
});

test("only scope membership changes reset observation workspaces", () => {
  const scope = groupScope("entrance");
  const reordered = [
    {
      ...groups[0],
      name: "Renamed",
      camera_ids: ["loading", "north"],
      status: "calibrated" as const,
    },
    groups[1],
  ];
  assert.equal(groupScopeKey(scope, groups), groupScopeKey(scope, reordered));
  assert.notEqual(
    groupScopeKey(scope, groups),
    groupScopeKey(scope, [{ ...groups[0], camera_ids: ["north"] }]),
  );
  assert.notEqual(groupScopeKey(scope, groups), groupScopeKey(scope, []));
  assert.equal(
    groupScopeKey("ungrouped", groups),
    groupScopeKey("ungrouped", reordered.reverse()),
  );
  assert.equal(groupScopeKey("all", groups), groupScopeKey("all", []));
});

test("search scopes are transmitted to the server before limiting results", () => {
  assert.deepEqual(groupSearchParameters("all"), {});
  assert.deepEqual(groupSearchParameters("ungrouped"), { ungrouped: "1" });
  assert.deepEqual(groupSearchParameters(groupScope("entrance")), {
    group: "entrance",
  });
  assert.equal(groupStatusLabel(groups[0]), "Needs calibration");
  assert.equal(
    groupStatusLabel({ ...groups[0], mode: "independent" }),
    "Calibration not required",
  );
  assert.equal(
    groupStatusLabel({ ...groups[0], status: "invalidated" }),
    "Invalidated",
  );
});

test("overlapping camera memberships do not borrow another group's global identity", () => {
  const assignment: AssociationAssignment = {
    camera_id: "loading",
    session_id: "session",
    generation: 1,
    track_id: 42,
    global_id: "entity",
    group_id: "yard",
    calibration_version: "v1",
    calibration_epoch: 1,
    first_seen: 100,
    last_seen: 102,
    confirmed_at: 101,
    first_timestamp_s: 0,
    last_timestamp_s: 2,
    confirmed_timestamp_s: 1,
  };
  assert.equal(associationInScope(assignment, "all"), assignment);
  assert.equal(associationInScope(assignment, groupScope("yard")), assignment);
  assert.equal(associationInScope(assignment, groupScope("entrance")), null);
  assert.equal(associationInScope(assignment, "ungrouped"), null);
  assert.equal(associationInScope(undefined, "all"), null);
});
