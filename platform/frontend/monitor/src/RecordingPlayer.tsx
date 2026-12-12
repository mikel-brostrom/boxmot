import { useEffect, useRef, useState } from "react";
import type { FeedState } from "./CameraFeed";
import type { Camera, Frame } from "./domain";
import {
  RecordingBuffer,
  recordingRequest,
  recordingTime,
} from "./recordingPlayback";
import type { RecordingRun } from "./recordingPlayback";

/** Play persisted results against original source frames, independently of the worker. */
export function RecordingPlayer({
  camera,
  onSnapshot,
  children,
}: {
  camera: Camera;
  onSnapshot: (
    id: string,
    frame: Frame | null,
    at: number | null,
    paused?: boolean,
  ) => void;
  children: (state: FeedState) => React.ReactNode;
}) {
  const element = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  const [runs, setRuns] = useState<RecordingRun[]>([]);
  const [runId, setRunId] = useState("");
  const [loaded, setLoaded] = useState(false);
  const [index, setIndex] = useState(0);
  const [frame, setFrame] = useState<Frame | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [error, setError] = useState("");
  const [listError, setListError] = useState("");
  const [retry, setRetry] = useState(0);
  const snapshot = useRef(onSnapshot);
  snapshot.current = onSnapshot;
  const buffer = useRef<RecordingBuffer | null>(null);
  const run = runs.find((value) => value.id === runId);
  const count = run?.processed_frames ?? 0;
  const runFps = run?.fps || 1;

  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) =>
      setVisible(entry.isIntersecting),
    );
    if (element.current) observer.observe(element.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => () => snapshot.current(camera.id, null, null), [camera.id]);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const response = await recordingRequest<{ runs: RecordingRun[] }>(
          `/api/cameras/${encodeURIComponent(camera.id)}/recording-runs`,
          controller.signal,
        );
        if (controller.signal.aborted) return;
        setRuns(response.runs);
        setRunId((id) =>
          response.runs.some((item) => item.id === id)
            ? id
            : response.runs[0]?.id || "",
        );
        setListError("");
        setLoaded(true);
      } catch {
        if (!controller.signal.aborted)
          setListError(
            "Run history could not be loaded. Retry to check saved results.",
          );
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(poll, 4000);
      }
    };
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [camera.id, retry]);

  useEffect(() => {
    const current =
      runId && visible ? new RecordingBuffer(camera.id, runId) : null;
    buffer.current = current;
    if (!visible && frame) snapshot.current(camera.id, frame, null, true);
    setFrame(null);
    setPlaying(false);
    setError("");
    return () => current?.dispose();
  }, [camera.id, runId, retry, visible]);

  useEffect(() => {
    setIndex(0);
    snapshot.current(camera.id, null, null);
  }, [camera.id, runId, retry]);

  useEffect(() => {
    let active = true;
    if (!buffer.current || !count) return;
    const current = buffer.current;
    setError("");
    void current
      .frame(index)
      .then((next) => {
        if (!active) return;
        current.pin(index);
        setFrame(next);
        snapshot.current(camera.id, next, null);
        for (let ahead = 1; ahead <= 2 && index + ahead < count; ahead++)
          void current.frame(index + ahead).catch(() => undefined);
      })
      .catch((reason) => {
        if (!active) return;
        setPlaying(false);
        setError(
          reason instanceof Error ? reason.message : "Playback unavailable.",
        );
      });
    return () => {
      active = false;
    };
  }, [camera.id, runId, index, count, retry, visible]);

  useEffect(() => {
    if (
      !playing ||
      !frame ||
      frame.frame_index !== index ||
      frame.session_id !== runId
    )
      return;
    if (index >= count - 1) {
      setPlaying(false);
      return;
    }
    const timer = setTimeout(
      () => setIndex((value) => value + 1),
      1000 / runFps / speed,
    );
    return () => clearTimeout(timer);
  }, [playing, frame, index, count, runId, runFps, speed]);

  useEffect(() => {
    const visibility = () => {
      if (document.hidden) setPlaying(false);
    };
    document.addEventListener("visibilitychange", visibility);
    return () => document.removeEventListener("visibilitychange", visibility);
  }, []);

  const available = Boolean(run && count);
  const visibleFrame = frame?.session_id === runId ? frame : null;
  const displayed = visibleFrame?.frame_index ?? 0;
  const busy = available && (!frame || frame.frame_index !== index);
  const seek = (value: number) => {
    setPlaying(false);
    setIndex(value);
  };
  const empty = !loaded
    ? "Loading saved results…"
    : available
      ? visible
        ? "Loading recorded frame…"
        : "Playback paused outside view."
      : run
        ? run.state === "processing"
          ? "Processing the first frame…"
          : "This run has no saved frames."
        : "No tracking results yet.";
  const controls = (
    <div
      className="recording-player"
      aria-label={`${camera.id} recording player`}
    >
      <div className="recording-run-heading">
        <label>
          Result run
          <select
            aria-label={`Result run for ${camera.id}`}
            value={runId}
            disabled={!runs.length}
            onChange={(event) => {
              setRunId(event.target.value);
              setIndex(0);
              setFrame(null);
              setPlaying(false);
            }}
          >
            {!runs.length && <option value="">No runs yet</option>}
            {runs.map((value, position) => (
              <option key={value.id} value={value.id}>
                {new Date(value.created_at).toLocaleString()} · {value.state} ·{" "}
                {value.id.slice(0, 8)}
                {position === 0 ? " · Latest" : ""}
              </option>
            ))}
          </select>
        </label>
        {run && (
          <span className="muted">
            {run.processed_frames.toLocaleString()} /{" "}
            {run.frame_count.toLocaleString()} frames saved · {run.state}
          </span>
        )}
      </div>
      {run?.error && <p role="alert">{run.error}</p>}
      {(error || listError) && (
        <p role="alert">
          {error || listError}{" "}
          <button
            className="text-button"
            onClick={() => setRetry((value) => value + 1)}
          >
            Retry results
          </button>
        </p>
      )}
      {available ? (
        <>
          <div className="recording-playback-controls">
            <button
              className="button"
              aria-label={`Previous frame for ${camera.id}`}
              disabled={index === 0}
              onClick={() => seek(Math.max(0, index - 1))}
            >
              Previous
            </button>
            <button
              className="button primary"
              aria-label={`${playing ? "Pause" : "Play"} results for ${camera.id}`}
              disabled={Boolean(error)}
              onClick={() => {
                if (!playing && index >= count - 1) setIndex(0);
                setPlaying((value) => !value);
              }}
            >
              {playing ? "Pause" : "Play results"}
            </button>
            <button
              className="button"
              aria-label={`Next frame for ${camera.id}`}
              disabled={index >= count - 1}
              onClick={() => seek(Math.min(count - 1, index + 1))}
            >
              Next
            </button>
            <label>
              Speed{" "}
              <select
                aria-label={`Playback speed for ${camera.id}`}
                value={speed}
                onChange={(event) => setSpeed(Number(event.target.value))}
              >
                {[0.25, 0.5, 1, 2].map((value) => (
                  <option key={value} value={value}>
                    {value}×
                  </option>
                ))}
              </select>
            </label>
          </div>
          <input
            type="range"
            aria-label={`Recording frame for ${camera.id}`}
            min="0"
            max={Math.max(0, count - 1)}
            step="1"
            value={index}
            onChange={(event) => seek(Number(event.target.value))}
          />
          <div className="recording-position">
            <span>
              Frame {displayed + 1} / {run?.frame_count} ·{" "}
              {recordingTime(frame?.timestamp_s ?? 0)} /{" "}
              {recordingTime(run?.duration_s ?? 0)}
            </span>
            <span aria-live="polite">
              {busy ? "Loading frame…" : playing ? "Playing" : "Paused"}
            </span>
          </div>
        </>
      ) : (
        <p>
          {empty}{" "}
          {loaded && <a href="#cameras">Process recording in Cameras</a>}
        </p>
      )}
      {run?.state === "processing" && (
        <p className="muted">
          Processing continues separately. More saved frames appear as they are
          ready.
        </p>
      )}
      {runs.length > 0 && (
        <p className="muted">
          Older result runs may expire under the storage retention policy.
        </p>
      )}
      {run && (
        <details className="recording-run-settings">
          <summary>Run settings</summary>
          <pre>{JSON.stringify(run.settings, null, 2)}</pre>
        </details>
      )}
    </div>
  );
  return (
    <div ref={element} className="camera-feed">
      {children({
        frame: visibleFrame,
        failed: Boolean(error),
        paused: !playing,
        video: null,
        videoMode: false,
        controls,
        trackingFps: null,
        statusText: playing ? "Playing results" : "Saved results",
        emptyText: empty,
      })}
    </div>
  );
}
