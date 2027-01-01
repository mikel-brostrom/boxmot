import { strict as assert } from "node:assert";
import { test } from "node:test";
import { recordingWork } from "./recordingStatus.ts";
import type { RecordingRun } from "./recordingPlayback.ts";

const camera = {
  enabled: true,
  revision: 3,
  processing_generation: 2,
  recording_id: "source",
  status: {
    phase: "queued",
    observed_revision: 3,
    processing_generation: 2,
    queue_position: 3,
    message: "",
  },
};
const completed: RecordingRun = {
  id: "old",
  camera_id: "recorded",
  recording_id: "source",
  state: "completed",
  frame_count: 100,
  processed_frames: 100,
  fps: 25,
  duration_s: 4,
  width: 640,
  height: 480,
  created_at: "2026-12-20T12:00:00Z",
  finished_at: "2026-12-20T12:00:04Z",
  settings: { processing_generation: 1 },
};

test("queue position belongs to the new generation, not completed saved results", () => {
  const progress = recordingWork(camera, [completed]);
  assert.equal(progress.pending, "queued");
  assert.equal(progress.queuePosition, 3);
  assert.equal(progress.run, null);
  assert.equal(progress.finished, false);
  assert.equal(progress.totalFrames, 100);
});

test("current run starts without waiting for a controller status refresh", () => {
  const current = {
    ...completed,
    id: "new",
    state: "processing" as const,
    processed_frames: 10,
    settings: { processing_generation: 2 },
  };
  const progress = recordingWork(camera, [current, completed]);
  assert.equal(progress.run, current);
  assert.equal(progress.pending, false);
  assert.equal(progress.queuePosition, undefined);
});

test("completed results win over an interrupted duplicate for the same request", () => {
  const current = { ...completed, settings: { processing_generation: 2 } };
  const interrupted = {
    ...current,
    id: "duplicate",
    state: "interrupted" as const,
  };
  assert.equal(recordingWork(camera, [interrupted, current]).run, current);
});

test("missing run generation applies only to initial generation zero", () => {
  const initial = { ...completed, settings: {} };
  assert.equal(recordingWork(camera, [initial]).run, null);
  assert.equal(
    recordingWork({ ...camera, processing_generation: 0 }, [initial]).run,
    initial,
  );
});

test("cancelled queued generation does not show old progress or remain queued", () => {
  const progress = recordingWork({ ...camera, enabled: false }, [completed]);
  assert.equal(progress.phase, "disabled");
  assert.equal(progress.pending, false);
  assert.equal(progress.run, null);
  assert.equal(progress.finished, false);
});

test("controller failure before the first frame allows retry", () => {
  const progress = recordingWork(
    { ...camera, status: { ...camera.status, phase: "error" } },
    [completed],
  );
  assert.equal(progress.phase, "failed");
  assert.equal(progress.pending, false);
  assert.equal(progress.finished, true);
});

test("worker failure is shown while the saved run awaits lease expiry", () => {
  const current = {
    ...completed,
    state: "processing" as const,
    settings: { processing_generation: 2 },
  };
  const progress = recordingWork(
    { ...camera, status: { ...camera.status, phase: "failed" } },
    [current],
  );
  assert.equal(progress.phase, "failed");
  assert.equal(progress.finished, true);
});

test("current completed result takes precedence over a stale provisioning error", () => {
  const current = { ...completed, settings: { processing_generation: 2 } };
  const progress = recordingWork(
    { ...camera, status: { ...camera.status, phase: "error" } },
    [current],
  );
  assert.equal(progress.run, current);
  assert.equal(progress.phase, undefined);
});

test("completed current generation survives worker shutdown and remains repeatable", () => {
  const current = { ...completed, settings: { processing_generation: 2 } };
  for (const enabled of [true, false]) {
    const progress = recordingWork(
      { ...camera, enabled, status: { ...camera.status, phase: "completed" } },
      [current],
    );
    assert.equal(progress.run, current);
    assert.equal(progress.phase, undefined);
    assert.equal(progress.pending, false);
    assert.equal(progress.finished, true);
  }
});

test("stale provisioning never completes a new generation or copies its queue position", () => {
  const progress = recordingWork(
    {
      ...camera,
      status: {
        ...camera.status,
        processing_generation: 1,
        phase: "completed",
      },
    },
    [completed],
  );
  assert.equal(progress.pending, "queued");
  assert.equal(progress.phase, undefined);
  assert.equal(progress.queuePosition, undefined);
  assert.equal(progress.finished, false);
});
