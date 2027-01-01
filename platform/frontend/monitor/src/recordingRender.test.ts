import assert from "node:assert/strict";
import test from "node:test";
import type { TestContext } from "node:test";
import type { Frame, Track } from "./domain.ts";
import { heatmapColor } from "./heatmap.ts";
import type { HeatmapSnapshot } from "./heatmap.ts";
import type { IncidentZone } from "./incidents.ts";
import {
  buildRecordingScene,
  drawRecordingScene,
  MAX_RENDER_PIXELS,
} from "./recordingRender.ts";
import type {
  RecordingRenderRequest,
  RecordingRenderResponse,
  RecordingRenderSuccess,
} from "./recordingRender.ts";
import {
  createRecordingRenderQueue,
  recordingFrameRenderer,
} from "./recordingRender.worker.ts";
import { trackColor } from "./trackColors.ts";

const track = (overrides: Partial<Track> = {}): Track => ({
  track_id: 7,
  class_id: 0,
  class_name: "person",
  geometry_mode: "aabb",
  geometry: [10, 20, 50, 80],
  detection_index: 0,
  score: 0.9,
  attributes: null,
  ...overrides,
});
const frame = (overrides: Partial<Frame> = {}): Frame => ({
  id: "frame-a",
  camera_id: "camera-a",
  session_id: "run-a",
  generation: 1,
  frame_index: 1,
  sample_id: "sample-a",
  timestamp_s: 0.1,
  captured_at_unix_s: 1700000000,
  timestamp_source: "recording",
  width: 200,
  height: 100,
  image: "blob:unused",
  live_blob: new Blob(["source image"]),
  tracks: [track()],
  ...overrides,
});
const zone = (overrides: Partial<IncidentZone> = {}): IncidentZone => ({
  id: "zone-a",
  camera_id: "camera-a",
  name: "Entrance",
  polygon: [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ],
  type: "region_count",
  dwell_seconds: 3,
  class_ids: [0],
  enabled: true,
  notification_sound: false,
  revision: 1,
  ...overrides,
});
const request = (
  overrides: Partial<RecordingRenderRequest> = {},
): RecordingRenderRequest => ({
  id: 1,
  frame: frame(),
  history: [],
  zones: [],
  selected: null,
  showRules: false,
  showTrajectories: false,
  width: 400,
  height: 400,
  pixelRatio: 2,
  ...overrides,
});
const nextTurn = () => new Promise<void>((resolve) => setImmediate(resolve));
const heatmap = (
  overrides: Partial<HeatmapSnapshot> = {},
): HeatmapSnapshot => ({
  columns: 32,
  rows: 24,
  cells: [{ column: 8, row: 6, seconds: 2, intensity: 0.5 }],
  ...overrides,
});

test("scene letterboxing and hit polygons preserve the original frame coordinates", () => {
  const scene = buildRecordingScene(request());
  assert.deepEqual(scene.image, {
    x: 0,
    y: 100,
    width: 400,
    height: 200,
    scale: 2,
  });
  assert.deepEqual([scene.pixelWidth, scene.pixelHeight], [800, 800]);
  assert.deepEqual(scene.tracks[0].sourcePoints, [
    [10, 20],
    [50, 20],
    [50, 80],
    [10, 80],
  ]);
  assert.deepEqual(scene.tracks[0].points, [
    [20, 140],
    [100, 140],
    [100, 260],
    [20, 260],
  ]);
  assert.equal(scene.tracks[0].color, trackColor(7));
  assert.equal(scene.tracks[0].label.text, "person · 7");
});

test("rotated boxes use their true corners and invalid geometry never reaches drawing", () => {
  const scene = buildRecordingScene(
    request({
      frame: frame({
        tracks: [
          track({
            geometry_mode: "obb",
            geometry: [100, 50, 40, 20, Math.PI / 2],
          }),
          track({ track_id: 8, geometry: [0, 0, NaN, 10] }),
          track({ track_id: 9, geometry_mode: "mask" }),
          track({ track_id: 10, geometry: [5, 5, 5, 10] }),
        ],
      }),
    }),
  );
  assert.equal(scene.tracks.length, 1);
  const expected = [
    [110, 30],
    [110, 70],
    [90, 70],
    [90, 30],
  ];
  scene.tracks[0].sourcePoints.forEach((point, index) => {
    assert.ok(Math.abs(point[0] - expected[index][0]) < 1e-8);
    assert.ok(Math.abs(point[1] - expected[index][1]) < 1e-8);
  });
});

test("selection guides and highlighting require the entire camera/run/generation identity", () => {
  const selected = {
    camera_id: "camera-a",
    session_id: "run-a",
    generation: 1,
    track_id: 7,
  };
  const active = buildRecordingScene(request({ selected }));
  assert.equal(active.tracks[0].selected, true);
  assert.equal(active.tracks[0].strokeWidth, 7);
  assert.equal(active.guides.length, 4);
  assert.ok(
    active.guides.every(({ start, end }) =>
      [...start, ...end].every(Number.isFinite),
    ),
  );
  for (const mismatch of [
    { camera_id: "camera-b" },
    { session_id: "run-b" },
    { generation: 2 },
  ]) {
    const scene = buildRecordingScene(
      request({ selected: { ...selected, ...mismatch } }),
    );
    assert.equal(scene.tracks[0].selected, false);
    assert.deepEqual(scene.guides, []);
  }
});

test("label sizing stays readable and bounded independently of source and backing resolution", () => {
  const scene = buildRecordingScene(
    request({
      frame: frame({
        tracks: [
          track({ geometry: [0, 0, 1, 1] }),
          track({ track_id: 8, geometry: [0, 0, 200, 100] }),
        ],
      }),
      pixelRatio: 3,
    }),
  );
  assert.deepEqual(
    scene.tracks.map((value) => value.label.fontSize),
    [10, 14],
  );
  assert.ok(
    scene.tracks.every(
      ({ label }) => label.x >= scene.image.x && label.y >= scene.image.y,
    ),
  );
});

test("rules use observed centroid counts, camera scoping and current line-side labels", () => {
  const scene = buildRecordingScene(
    request({
      showRules: true,
      zones: [
        zone(),
        zone({ id: "disabled", enabled: false }),
        zone({ id: "other", camera_id: "camera-b" }),
        zone({
          id: "line",
          name: "Door",
          type: "line_crossing",
          polygon: [
            [0.5, 0],
            [0.5, 1],
          ],
        }),
      ],
      frame: frame({
        tracks: [track(), track({ track_id: 8, detection_index: -1 })],
      }),
    }),
  );
  assert.deepEqual(
    scene.rules.map(({ id }) => id),
    ["zone-a", "line"],
  );
  assert.equal(scene.rules[0].count, 1);
  assert.equal(scene.rules[0].description, "Rule Entrance: 1 inside");
  assert.equal(scene.rules[1].count, null);
  assert.equal(scene.rules[1].description, "Rule Door: line crossing");
  assert.deepEqual(
    scene.rules[1].sides.map(({ text }) => text),
    ["A", "B"],
  );
  assert.equal(scene.rules[1].sides[0].x, 214);
  assert.equal(scene.rules[1].sides[1].x, 186);
  assert.deepEqual(buildRecordingScene(request({ zones: [zone()] })).rules, []);
});

test("trajectory geometry includes full saved history and excludes other runs and future frames", () => {
  const history = [
    frame({
      frame_index: 0,
      timestamp_s: 0,
      tracks: [track({ geometry: [0, 20, 40, 80] })],
    }),
    frame({ session_id: "other", frame_index: 0, timestamp_s: 0 }),
    frame({ frame_index: 2, timestamp_s: 0.2 }),
  ];
  const scene = buildRecordingScene(
    request({ history, showTrajectories: true }),
  );
  assert.deepEqual(scene.trajectories, [
    {
      trackId: 7,
      color: trackColor(7),
      points: [
        [40, 200],
        [60, 200],
      ],
    },
  ]);
  assert.deepEqual(buildRecordingScene(request({ history })).trajectories, []);
});

test("backing allocation is bounded even for high-density large viewports", () => {
  const scene = buildRecordingScene(
    request({ width: 8192, height: 8192, pixelRatio: 8 }),
  );
  assert.ok(scene.pixelWidth <= 4096 && scene.pixelHeight <= 4096);
  assert.ok(scene.pixelWidth * scene.pixelHeight <= MAX_RENDER_PIXELS);
  assert.deepEqual(scene.image, {
    x: 0,
    y: 2048,
    width: 8192,
    height: 4096,
    scale: 40.96,
  });
  for (const invalid of [
    { width: 0 },
    { height: Infinity },
    { pixelRatio: -1 },
  ])
    assert.throws(() => buildRecordingScene(request(invalid)), /dimensions/);
});

test("heatmap cells align with the letterboxed source and do not alter object hit targets", () => {
  const plain = buildRecordingScene(request());
  const scene = buildRecordingScene(request({ heatmap: heatmap() }));
  assert.deepEqual(scene.heatmap, [
    {
      x: 100,
      y: 150,
      width: 12.5,
      height: 200 / 24,
      color: heatmapColor(0.5),
    },
  ]);
  assert.deepEqual(scene.tracks, plain.tracks);
  assert.deepEqual(plain.heatmap, []);
});

test("heatmap rendering discards invalid cells and bounds input to one grid", () => {
  const valid = heatmap().cells[0];
  const invalid = [
    { column: -1 },
    { column: 32 },
    { row: -1 },
    { row: 24 },
    { column: 1.5 },
    { seconds: 0 },
    { seconds: NaN },
    { intensity: 0 },
    { intensity: 2 },
    { intensity: Infinity },
  ].map((values) => ({ ...valid, ...values }));
  const filtered = buildRecordingScene(
    request({ heatmap: heatmap({ cells: [...invalid, valid, valid] }) }),
  );
  assert.equal(filtered.heatmap.length, 1);
  for (const dimensions of [
    { columns: 0 },
    { rows: -1 },
    { columns: NaN },
    { rows: 1.5 },
    { columns: 33 },
  ]) {
    const scene = buildRecordingScene(
      request({ heatmap: heatmap(dimensions) }),
    );
    assert.deepEqual(scene.heatmap, []);
  }
  const cells = Array.from({ length: 32 * 24 }, (_, index) => ({
    column: index % 32,
    row: Math.floor(index / 32),
    seconds: 1,
    intensity: 1,
  }));
  Object.defineProperty(cells, 32 * 24, {
    get() {
      assert.fail("Rendering must not inspect cells beyond the grid limit.");
    },
  });
  assert.equal(
    buildRecordingScene(request({ heatmap: heatmap({ cells }) })).heatmap
      .length,
    32 * 24,
  );
});

type Call = {
  name: string;
  args: unknown[];
  alpha: unknown;
  width: unknown;
  color: unknown;
  fillColor: unknown;
};
function drawingContext(fail = false) {
  const calls: Call[] = [];
  const properties: Record<string, unknown> = {};
  const context = new Proxy(properties, {
    get(target, key: string) {
      if (key in target) return target[key];
      return (...args: unknown[]) => {
        calls.push({
          name: key,
          args,
          alpha: target.globalAlpha,
          width: target.lineWidth,
          color: target.strokeStyle,
          fillColor: target.fillStyle,
        });
        if (fail && key === "drawImage")
          throw new Error("Drawing fixture failed.");
      };
    },
  }) as unknown as OffscreenCanvasRenderingContext2D;
  return { context, calls };
}

test("canvas composition draws the source first and preserves overlay styles and layering", () => {
  const scene = buildRecordingScene(
    request({
      selected: {
        camera_id: "camera-a",
        session_id: "run-a",
        generation: 1,
        track_id: 7,
      },
      showRules: true,
      zones: [zone()],
      showTrajectories: true,
      heatmap: heatmap(),
    }),
  );
  const { context, calls } = drawingContext();
  drawRecordingScene(context, {} as ImageBitmap, scene);
  const firstStroke = calls.findIndex(({ name }) => name === "stroke");
  const imageDraw = calls.findIndex(({ name }) => name === "drawImage");
  const heatmapDraw = calls.findIndex(
    ({ name, fillColor }) =>
      name === "fillRect" && fillColor === heatmapColor(0.5),
  );
  assert.ok(imageDraw < heatmapDraw && heatmapDraw < firstStroke);
  assert.deepEqual(calls[heatmapDraw].args, [100, 150, 12.5, 200 / 24]);
  assert.equal(calls[firstStroke].color, "#f7d676");
  assert.ok(
    calls.some(
      ({ name, alpha, width }) =>
        name === "stroke" && alpha === 0.7 && width === 1,
    ),
  );
  assert.ok(
    calls.some(
      ({ name, alpha, width }) =>
        name === "stroke" && alpha === 0.75 && width === 2,
    ),
  );
  assert.ok(calls.some(({ name, alpha }) => name === "fill" && alpha === 0.12));
  assert.equal(calls.at(-1)?.name, "restore");
});

function bitmap() {
  let closed = 0;
  return {
    image: {
      close: () => {
        closed++;
      },
    } as ImageBitmap,
    closed: () => closed,
  };
}
function workerEnvironment(context: TestContext, fail = false) {
  const previousCanvas = globalThis.OffscreenCanvas;
  const previousDecode = globalThis.createImageBitmap;
  const { context: drawing, calls } = drawingContext(fail);
  const sources: ReturnType<typeof bitmap>[] = [];
  const outputs: ReturnType<typeof bitmap>[] = [];
  const canvases: { width: number; height: number }[] = [];
  globalThis.createImageBitmap = (async () => {
    const source = bitmap();
    sources.push(source);
    return source.image;
  }) as typeof createImageBitmap;
  globalThis.OffscreenCanvas = class {
    width: number;
    height: number;
    constructor(width: number, height: number) {
      this.width = width;
      this.height = height;
      canvases.push(this);
    }
    getContext() {
      return drawing;
    }
    transferToImageBitmap() {
      const output = bitmap();
      outputs.push(output);
      return output.image;
    }
  } as unknown as typeof OffscreenCanvas;
  context.after(() => {
    globalThis.OffscreenCanvas = previousCanvas;
    globalThis.createImageBitmap = previousDecode;
  });
  return { sources, outputs, canvases, calls };
}

test("worker rendering reuses one surface, closes source bitmaps and returns source-space hit metadata", async (context) => {
  const environment = workerEnvironment(context);
  const render = recordingFrameRenderer();
  const result = await render(
    request({
      showRules: true,
      zones: [zone()],
      showTrajectories: true,
      heatmap: heatmap(),
    }),
    () => true,
  );
  assert.deepEqual(result?.tracks, [
    {
      trackId: 7,
      points: [
        [10, 20],
        [50, 20],
        [50, 80],
        [10, 80],
      ],
    },
  ]);
  assert.deepEqual(result?.ruleLabels, ["Rule Entrance: 1 inside"]);
  assert.deepEqual(result?.trajectoryIds, [7]);
  assert.ok(
    environment.calls.some(
      ({ name, fillColor }) =>
        name === "fillRect" && fillColor === heatmapColor(0.5),
    ),
  );
  await render(request({ id: 2, width: 800, height: 400 }), () => true);
  assert.equal(environment.canvases.length, 1);
  assert.deepEqual(
    environment.sources.map((value) => value.closed()),
    [1, 1],
  );
  assert.deepEqual(
    environment.outputs.map((value) => value.closed()),
    [0, 0],
  );
});

test("superseded source decodes and failed draws close their source without producing a bitmap", async (context) => {
  const environment = workerEnvironment(context, true);
  const render = recordingFrameRenderer();
  assert.equal(await render(request(), () => false), null);
  assert.equal(environment.canvases.length, 0);
  await assert.rejects(
    render(request(), () => true),
    /Drawing fixture/,
  );
  assert.deepEqual(
    environment.sources.map((value) => value.closed()),
    [1, 1],
  );
  assert.deepEqual(environment.outputs, []);
  await assert.rejects(
    render(request({ frame: frame({ live_blob: undefined }) }), () => true),
    /bytes/,
  );
  assert.equal(environment.sources.length, 2);
});

test("worker queue keeps only the newest pending request and closes superseded output", async () => {
  const old = bitmap(),
    newest = bitmap();
  let finish!: (value: RecordingRenderSuccess) => void;
  const pending = new Promise<RecordingRenderSuccess>((resolve) => {
    finish = resolve;
  });
  const calls: number[] = [];
  const replies: RecordingRenderResponse[] = [];
  const result = (id: number, value: ImageBitmap): RecordingRenderSuccess => ({
    id,
    bitmap: value,
    tracks: [],
    ruleLabels: [],
    trajectoryIds: [],
  });
  const enqueue = createRecordingRenderQueue(
    async ({ id }) => {
      calls.push(id);
      return id === 1 ? pending : result(id, newest.image);
    },
    (response, transfer) => {
      if ("bitmap" in response) assert.deepEqual(transfer, [response.bitmap]);
      replies.push(response);
    },
  );
  enqueue(request({ id: 1 }));
  enqueue(request({ id: 2 }));
  enqueue(request({ id: 3 }));
  assert.deepEqual(calls, [1]);
  finish(result(1, old.image));
  await nextTurn();
  assert.deepEqual(calls, [1, 3]);
  assert.equal(old.closed(), 1);
  assert.equal(newest.closed(), 0);
  assert.deepEqual(
    replies.filter((value) => "error" in value).map(({ id }) => id),
    [2, 1],
  );
  assert.equal(replies.at(-1)?.id, 3);
});

test("worker queue reports rendering errors and releases an output if transfer fails", async () => {
  const replies: RecordingRenderResponse[] = [];
  const output = bitmap();
  const enqueue = createRecordingRenderQueue(
    async ({ id }) => {
      if (id === 1) throw new Error("private fixture detail");
      return {
        id,
        bitmap: output.image,
        tracks: [],
        ruleLabels: [],
        trajectoryIds: [],
      };
    },
    (response) => {
      if ("bitmap" in response) throw new Error("Transfer failed.");
      replies.push(response);
    },
  );
  enqueue(request({ id: 1 }));
  await nextTurn();
  assert.deepEqual(replies, [
    { id: 1, error: "The recorded frame could not be rendered." },
  ]);
  enqueue(request({ id: 2 }));
  await nextTurn();
  assert.equal(output.closed(), 1);
});
