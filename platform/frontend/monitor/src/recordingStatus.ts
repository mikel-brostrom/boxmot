import type { CameraProvisioning } from "./domain.ts";
import type { RecordingRun } from "./recordingPlayback.ts";

export type RecordingPhase =
  "processing" | "completed" | "failed" | "stopping" | "disabled";

/** A new request must never inherit progress or completion from an older run. */
export function recordingWork(
  camera: {
    enabled?: boolean;
    revision?: number;
    processing_generation?: number;
    recording_id?: string | null;
    status?: CameraProvisioning;
  },
  runs: RecordingRun[],
): {
  run: RecordingRun | null;
  pending: false | "queued" | "starting";
  phase?: RecordingPhase;
  queuePosition?: number;
  totalFrames?: number;
  finished: boolean;
} {
  const matching = runs.filter(
    (run) => run.recording_id === camera.recording_id,
  );
  const generationRuns = matching.filter(
    (item) =>
      camera.processing_generation === undefined ||
      (item.settings.processing_generation ?? 0) ===
        camera.processing_generation,
  );
  const run =
    generationRuns.find((item) => item.state === "completed") ??
    generationRuns[0] ??
    null;
  const status = camera.status;
  const currentStatus =
    status &&
    (status.processing_generation === camera.processing_generation ||
      (status.processing_generation === undefined &&
        status.observed_revision === camera.revision));
  const requestedPhase = currentStatus ? status.phase : undefined;
  let phase: RecordingPhase | undefined;
  let pending: false | "queued" | "starting" = false;
  if (!camera.enabled && run?.state === "processing") phase = "stopping";
  else if (!camera.enabled && !run) phase = "disabled";
  else if (
    run?.state !== "completed" &&
    (requestedPhase === "error" || requestedPhase === "failed")
  )
    phase = "failed";
  else if (run?.state !== "completed" && requestedPhase === "stopping")
    phase = "stopping";
  else if (!run && camera.enabled) {
    if (requestedPhase === "completed" || requestedPhase === "failed")
      phase = requestedPhase;
    else
      pending =
        requestedPhase === "starting" || requestedPhase === "processing"
          ? "starting"
          : "queued";
  }
  return {
    run,
    pending,
    phase,
    queuePosition:
      pending === "queued" && currentStatus ? status.queue_position : undefined,
    totalFrames: matching[0]?.frame_count,
    finished: Boolean(
      (run && run.state !== "processing") ||
      phase === "failed" ||
      phase === "completed",
    ),
  };
}
