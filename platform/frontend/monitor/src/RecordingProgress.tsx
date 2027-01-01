import { useEffect, useRef, useState } from "react";
import type { RecordingRun } from "./recordingPlayback";
import type { RecordingPhase } from "./recordingStatus";
import "./recordingProgress.css";

type ProgressSample = { frames: number; at: number };

/** Measure committed frames against elapsed wall time, never the source frame rate. */
function useProcessingRate(run: RecordingRun | null): number | null {
  const samples = useRef<{ id: string; values: ProgressSample[] } | null>(null);
  const [rate, setRate] = useState<number | null>(null);
  useEffect(() => {
    if (!run || run.state !== "processing") {
      samples.current = null;
      setRate(null);
      return;
    }
    const sample = { frames: run.processed_frames, at: performance.now() };
    const previous = samples.current;
    const values =
      previous?.id === run.id && previous.values.at(-1)!.frames <= sample.frames
        ? previous.values.filter((value) => sample.at - value.at <= 16000)
        : [];
    values.push(sample);
    samples.current = { id: run.id, values };
    const first = values[0];
    const elapsed = sample.at - first.at;
    setRate(
      elapsed >= 1000
        ? ((sample.frames - first.frames) * 1000) / elapsed
        : null,
    );
  }, [run]);
  return rate;
}

function remainingTime(seconds: number): string {
  if (seconds < 60) return `${Math.max(1, Math.ceil(seconds))}s`;
  if (seconds < 3600) return `${Math.ceil(seconds / 60)} min`;
  return `${Math.ceil(seconds / 3600)} h`;
}

/** Progress belongs to the processing run; playback has its own independent clock. */
export function RecordingProgress({
  run,
  loading = false,
  pending = false,
  error = "",
  label = "Recording processing progress",
  compact = false,
  totalFrames,
  phase,
  queuePosition,
}: {
  run: RecordingRun | null;
  loading?: boolean;
  pending?: false | "queued" | "starting";
  error?: string;
  label?: string;
  compact?: boolean;
  totalFrames?: number;
  phase?: RecordingPhase;
  queuePosition?: number;
}) {
  const current = pending ? null : run;
  const total = current?.frame_count ?? totalFrames ?? 0;
  const processed = Math.min(
    total,
    Math.max(0, current?.processed_frames ?? 0),
  );
  const percentage = total > 0 ? Math.floor((processed / total) * 100) : null;
  const rate = useProcessingRate(phase ? null : current);
  const finalizing =
    current?.state === "processing" && processed === total && total > 0;
  const state = error
    ? "Progress unavailable"
    : pending === "queued"
      ? queuePosition
        ? `Queued · position ${queuePosition}`
        : "Queued"
      : pending === "starting"
        ? "Starting processing"
        : phase
          ? {
              processing: "Processing",
              completed: "Completed",
              failed: "Failed",
              stopping: "Stopping processing",
              disabled: "Not processing",
            }[phase]
          : !current
            ? loading
              ? "Checking processing…"
              : "Not processed"
            : finalizing
              ? "Finalizing results"
              : {
                  processing: "Processing",
                  completed: "Completed",
                  interrupted: "Interrupted",
                  failed: "Failed",
                }[current.state];
  return (
    <div
      className={`recording-progress${compact ? " recording-progress-compact" : ""}`}
      data-state={
        error ? "unavailable" : pending || phase || current?.state || "idle"
      }
    >
      <div className="recording-progress-heading">
        <strong>{state}</strong>
        {percentage !== null && <span>{percentage}%</span>}
      </div>
      <progress
        aria-label={label}
        aria-valuetext={
          total > 0
            ? `${state}: ${processed.toLocaleString()} of ${total.toLocaleString()} frames, ${percentage}%`
            : state
        }
        max={total || 100}
        value={total > 0 ? processed : loading || pending ? undefined : 0}
      />
      {total > 0 && (
        <span className="recording-progress-count">
          {processed.toLocaleString()} / {total.toLocaleString()} frames saved
        </span>
      )}
      {!compact &&
        !error &&
        !finalizing &&
        current?.state === "processing" &&
        rate !== null && (
          <span className="recording-progress-rate">
            {rate.toFixed(1)} frames/s processing
            {rate > 0 &&
              ` · About ${remainingTime((total - processed) / rate)} remaining`}
          </span>
        )}
      {!compact && pending === "queued" && (
        <p className="muted">
          Waiting for a recording processing slot. Saved results remain playable
          while you wait.
        </p>
      )}
      {!compact &&
        !phase &&
        (pending === "starting" || current?.state === "processing") && (
          <p className="muted">
            Processing runs as fast as available resources allow. Source FPS
            sets playback speed and recording timestamps, not processing speed.
          </p>
        )}
      {!compact && current?.state === "interrupted" && (
        <p className="muted">
          Processing stopped early. Saved frames remain playable.
        </p>
      )}
      {!compact && (current?.state === "failed" || phase === "failed") && (
        <p className="muted">
          Processing failed. Saved frames remain playable; run again to retry.
        </p>
      )}
      {!compact && error && <p className="muted">{error}</p>}
    </div>
  );
}
