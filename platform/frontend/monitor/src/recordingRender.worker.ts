import { buildRecordingScene, drawRecordingScene } from "./recordingRender.ts";
import type {
  RecordingRenderRequest,
  RecordingRenderResponse,
  RecordingRenderSuccess,
} from "./recordingRender.ts";

type Render = (
  request: RecordingRenderRequest,
  current: () => boolean,
) => Promise<RecordingRenderSuccess | null>;
type Reply = (
  response: RecordingRenderResponse,
  transfer?: Transferable[],
) => void;

/** Keep only the newest pending scene; a source decode already in progress is closed on completion. */
export function createRecordingRenderQueue(
  render: Render,
  reply: Reply,
): (request: RecordingRenderRequest) => void {
  let running = false;
  let version = 0;
  let pending: { request: RecordingRenderRequest; version: number } | null =
    null;
  const send = (response: RecordingRenderResponse) => {
    try {
      reply(response, "bitmap" in response ? [response.bitmap] : []);
    } catch {
      if ("bitmap" in response) response.bitmap.close();
    }
  };
  const drain = async () => {
    running = true;
    while (pending) {
      const selected = pending;
      pending = null;
      try {
        const result = await render(
          selected.request,
          () => selected.version === version,
        );
        if (result && selected.version === version) send(result);
        else {
          result?.bitmap.close();
          send({ id: selected.request.id, error: "Render superseded." });
        }
      } catch {
        send({
          id: selected.request.id,
          error: "The recorded frame could not be rendered.",
        });
      }
    }
    running = false;
  };
  return (request) => {
    if (pending) send({ id: pending.request.id, error: "Render superseded." });
    pending = { request, version: ++version };
    if (!running) void drain();
  };
}

/** Reuse one bounded canvas per playing recording, without fetching or decoding in the UI thread. */
export function recordingFrameRenderer(): Render {
  let canvas: OffscreenCanvas | null = null;
  return async (request, current) => {
    const scene = buildRecordingScene(request);
    if (!(request.frame.live_blob instanceof Blob))
      throw new Error("Recorded image bytes are unavailable.");
    const source = await createImageBitmap(request.frame.live_blob);
    try {
      if (!current()) return null;
      if (!canvas)
        canvas = new OffscreenCanvas(scene.pixelWidth, scene.pixelHeight);
      if (canvas.width !== scene.pixelWidth) canvas.width = scene.pixelWidth;
      if (canvas.height !== scene.pixelHeight)
        canvas.height = scene.pixelHeight;
      const context = canvas.getContext("2d", { alpha: false });
      if (!context) throw new Error("Recorded frame drawing is unavailable.");
      drawRecordingScene(context, source, scene);
      const bitmap = canvas.transferToImageBitmap();
      return {
        id: request.id,
        bitmap,
        tracks: scene.tracks.map((track) => ({
          trackId: track.trackId,
          points: track.sourcePoints,
        })),
        ruleLabels: scene.rules.map((rule) => rule.description),
        trajectoryIds: scene.trajectories.map((trail) => trail.trackId),
      };
    } finally {
      source.close();
    }
  };
}

// Node imports exercise the scene/queue helpers; only a worker installs its message handler.
if (typeof self !== "undefined") {
  const scope = self as unknown as {
    onmessage: ((event: MessageEvent<RecordingRenderRequest>) => void) | null;
    postMessage: Reply;
  };
  const enqueue = createRecordingRenderQueue(
    recordingFrameRenderer(),
    (response, transfer) => scope.postMessage(response, transfer),
  );
  scope.onmessage = ({ data }) => enqueue(data);
}
