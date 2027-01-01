import { strict as assert } from "node:assert";
import { test } from "node:test";
import type { Track } from "./domain.ts";
import {
  buildTrajectories,
  TRAJECTORY_LENGTH,
  TrajectoryHistory,
  type TrajectoryFrame,
} from "./trajectories.ts";

function track(id = 0, x = 0, overrides: Partial<Track> = {}): Track {
  return {
    track_id: id,
    class_id: 0,
    geometry_mode: "aabb",
    geometry: [x, 0, x + 10, 20],
    score: 0.9,
    attributes: null,
    ...overrides,
  };
}

function frame(
  index: number,
  tracks = [track(0, index)],
  overrides: Partial<TrajectoryFrame> = {},
): TrajectoryFrame {
  return {
    camera_id: "north",
    session_id: "session-1",
    generation: 1,
    frame_index: index,
    timestamp_s: index / 30,
    width: 640,
    height: 480,
    tracks,
    ...overrides,
  };
}

test("trajectories use AABB and rotated OBB centroids in chronological order", () => {
  const first = frame(0, [
    track(),
    track(7, 0, {
      geometry_mode: "obb",
      geometry: [10, 20, 4, 8, Math.PI / 4],
    }),
  ]);
  const current = frame(1, [
    track(0, 0, { geometry: [2, 4, 12, 24] }),
    track(7, 0, {
      geometry_mode: "obb",
      geometry: [15, 30, 4, 8, Math.PI / 2],
    }),
  ]);
  assert.deepEqual(buildTrajectories([current, first], current), [
    {
      trackId: 0,
      points: [
        [5, 10],
        [7, 14],
      ],
    },
    {
      trackId: 7,
      points: [
        [10, 20],
        [15, 30],
      ],
    },
  ]);
});

test("a new current identity has one point and absent identities are not drawn", () => {
  const previous = frame(0, [track(99)]);
  const current = frame(1, [track(0, 10)]);
  assert.deepEqual(buildTrajectories([previous], current), [
    { trackId: 0, points: [[15, 10]] },
  ]);
  assert.deepEqual(buildTrajectories([previous, current], frame(2, [])), []);
});

test("a missing observation breaks the individual trail before reappearance", () => {
  const frames = [frame(0), frame(1, []), frame(2), frame(3)];
  assert.deepEqual(buildTrajectories(frames, frames[3]), [
    {
      trackId: 0,
      points: [
        [7, 10],
        [8, 10],
      ],
    },
  ]);
});

test("class and geometry-mode changes start a new trail for the identity", () => {
  for (const changed of [
    { class_id: 1 },
    { geometry_mode: "obb", geometry: [5, 10, 10, 20, 0] },
  ]) {
    const current = frame(2, [track(0, 0, changed)]);
    const result = buildTrajectories(
      [frame(0), frame(1, [track(0, 0, changed)]), current],
      current,
    );
    assert.equal(result.length, 1);
    assert.equal(result[0].points.length, 2);
  }
});

test("invalid geometry cannot join history or emit a current point", () => {
  const invalidTracks = [
    track(0, 0, { geometry: [0, 0, Number.NaN, 20] }),
    track(0, 0, { geometry: [0, 0, 10] }),
    track(0, 0, { geometry: [10, 0, 5, 20] }),
    track(0, 0, { geometry_mode: "obb", geometry: [5, 10, 0, 20, 0] }),
    track(0, 0, { geometry_mode: "obb", geometry: [5, 10, 10, 20, Infinity] }),
    track(0, 0, { geometry_mode: "unknown" }),
  ];
  for (const invalid of invalidTracks) {
    const bad = frame(1, [invalid]);
    const current = frame(2);
    assert.deepEqual(buildTrajectories([frame(0), bad], current), [
      { trackId: 0, points: [[7, 10]] },
    ]);
    assert.deepEqual(buildTrajectories([frame(0)], bad), []);
  }
});

test("future metadata is excluded, duplicate indices collapse and current wins", () => {
  const current = frame(3, [track(0, 30)]);
  const result = buildTrajectories(
    [
      frame(4),
      frame(1, [track(0, 999)]),
      frame(3, [track(0, 999)]),
      frame(0),
      frame(1, [track(0, 10)]),
      frame(2, [track(0, 20)], { timestamp_s: 20 }),
    ],
    current,
  );
  assert.deepEqual(result, [
    {
      trackId: 0,
      points: [
        [5, 10],
        [15, 10],
        [35, 10],
      ],
    },
  ]);
});

test("different cameras, sessions, generations or resolutions cannot contribute", () => {
  const current = frame(1);
  for (const change of [
    { camera_id: "south" },
    { session_id: "session-2" },
    { generation: 2 },
    { width: 1280 },
    { height: 720 },
  ]) {
    assert.deepEqual(
      buildTrajectories([frame(0, undefined, change)], current),
      [{ trackId: 0, points: [[6, 10]] }],
    );
  }
});

test("only the last 50 chronological observations are retained", () => {
  assert.equal(TRAJECTORY_LENGTH, 50);
  const frames = Array.from({ length: 100 }, (_, index) => frame(index));
  const current = frames.at(-1)!;
  const result = buildTrajectories([...frames].reverse(), current);
  assert.equal(result[0].points.length, 50);
  assert.deepEqual(result[0].points[0], [55, 10]);
  assert.deepEqual(result[0].points.at(-1), [104, 10]);
});

test("live duplicates replace the current observation without lengthening trails", () => {
  const history = new TrajectoryHistory();
  assert.equal(history.push(frame(0))[0].points.length, 1);
  assert.equal(history.push(frame(0))[0].points.length, 1);
  assert.equal(history.push(frame(1))[0].points.length, 2);
  assert.deepEqual(history.push(frame(1, [track(0, 20)])), [
    {
      trackId: 0,
      points: [
        [5, 10],
        [25, 10],
      ],
    },
  ]);
});

test("live history resets on scope, size, backwards index or backwards time", () => {
  const changes = [
    { camera_id: "south" },
    { session_id: "session-2" },
    { generation: 2 },
    { width: 1280 },
    { height: 720 },
    { frame_index: 0 },
    { timestamp_s: 0 },
  ];
  for (const change of changes) {
    const history = new TrajectoryHistory();
    history.push(frame(0));
    history.push(frame(1));
    assert.equal(history.push(frame(2, undefined, change))[0].points.length, 1);
  }
});

test("live history resets after a long gap, null or an explicit clear", () => {
  const history = new TrajectoryHistory();
  history.push(frame(0));
  history.push(frame(1));
  assert.equal(history.push(frame(200))[0].points.length, 1);
  assert.equal(history.push(frame(201))[0].points.length, 2);
  assert.deepEqual(history.push(null), []);
  assert.equal(history.push(frame(202))[0].points.length, 1);
  history.clear();
  assert.equal(history.push(frame(203))[0].points.length, 1);
  assert.equal(history.push(frame(205), 0.05)[0].points.length, 1);
});

test("live snapshots copy geometry without retaining images or attribute payloads", () => {
  const history = new TrajectoryHistory();
  const source = {
    ...frame(0),
    image: "private-image-payload",
    live_blob: { image: "private-blob-payload" },
    tracks: [
      track(0, 0, {
        class_name: "unused-class-name",
        attributes: {
          status: "completed",
          values: { description: "private-attribute-payload" },
          model: "model",
          samples: [],
        },
      }),
    ],
  };
  history.push(source);
  source.tracks[0].geometry[0] = 100;
  assert.deepEqual(history.push(frame(1))[0].points, [
    [5, 10],
    [6, 10],
  ]);
  const retained = JSON.stringify(history);
  for (const excluded of [
    "private-image-payload",
    "private-blob-payload",
    "private-attribute-payload",
    "unused-class-name",
  ])
    assert.equal(retained.includes(excluded), false);
});

test("live storage is bounded and removes old disappeared identities", () => {
  const history = new TrajectoryHistory();
  history.push(frame(0, [track(99)]));
  let latest = history.push(frame(1));
  for (let index = 2; index < 100; index += 1)
    latest = history.push(frame(index));
  assert.equal(latest[0].points.length, 50);
  assert.deepEqual(latest[0].points[0], [55, 10]);
  assert.equal(JSON.stringify(history).includes('"track_id":99'), false);
});
