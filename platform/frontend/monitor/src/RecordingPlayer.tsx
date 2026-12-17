import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import type { FeedState } from "./CameraFeed";
import type { Camera, Frame } from "./domain";
import {
  RecordingBuffer,
  recordingRequest,
  recordingTime,
} from "./recordingPlayback";
import type { RecordingRun } from "./recordingPlayback";
import { RecordingClock, recordingLead } from "./recordingTiming";
import { RecordingBudget } from "./recordingBudget";
import { RecordingProgress } from "./RecordingProgress";
import { buildTrajectories } from "./trajectories";
import type { TrackTrajectory } from "./trajectories";

const trajectoryKey = (frame: Frame): string =>
  `${frame.camera_id}:${frame.session_id}:${frame.generation}:${frame.frame_index}:${frame.timestamp_s}`;

const playbackBudget = new RecordingBudget();
const subscribeBudget = (notify: () => void) =>
  playbackBudget.subscribe(notify);

/** Play persisted results against original source frames, independently of the worker. */
export function RecordingPlayer({
  camera,
  showTrajectories,
  onSnapshot,
  children,
}: {
  camera: Camera;
  showTrajectories: boolean;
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
  const [buffering, setBuffering] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [error, setError] = useState("");
  const [listError, setListError] = useState("");
  const [retry, setRetry] = useState(0);
  const [trajectoryEpoch, setTrajectoryEpoch] = useState(0);
  const [trajectoryState, setTrajectoryState] = useState<{
    key: string;
    trajectories: TrackTrajectory[];
    status: string;
  }>({ key: "", trajectories: [], status: "" });
  const trajectoryRefresh = useRef<() => void>(() => undefined);
  const trajectoryFrame = useRef<Frame | null>(null);
  trajectoryFrame.current =
    frame?.session_id === runId && frame.camera_id === camera.id ? frame : null;
  const snapshot = useRef(onSnapshot);
  snapshot.current = onSnapshot;
  const buffer = useRef<RecordingBuffer | null>(null);
  const run = runs.find((value) => value.id === runId);
  const count = run?.processed_frames ?? 0;
  const runFps = run?.fps || 1;
  const runWidth = run?.width || 1;
  const runHeight = run?.height || 1;
  const budgetKey = `${camera.id}/${runId}`;
  const allocation = useSyncExternalStore(
    subscribeBudget,
    useCallback(() => playbackBudget.snapshot(budgetKey), [budgetKey]),
  );
  const position = useRef(index);
  position.current = index;
  const availableCount = useRef(count);
  availableCount.current = count;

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
      runId && visible
        ? new RecordingBuffer(camera.id, runId, runWidth, runHeight)
        : null;
    buffer.current = current;
    if (!visible && frame?.session_id === runId)
      snapshot.current(camera.id, frame, null, true);
    setFrame(null);
    setPlaying(false);
    setBuffering(false);
    setError("");
    return () => current?.dispose();
  }, [camera.id, runId, runWidth, runHeight, retry, visible]);

  useEffect(() => {
    setIndex(0);
  }, [camera.id, runId]);

  useEffect(() => {
    snapshot.current(camera.id, null, null);
  }, [camera.id, runId, retry]);

  useEffect(() => {
    let active = true;
    if (!buffer.current || !count || playing) return;
    const current = buffer.current;
    // Paused viewing and seeking request one image, without downloading the sequence.
    current.prefetch(index, index + 1);
    void current
      .frame(index)
      .then((next) => {
        if (!active) return;
        current.pin(index);
        setFrame(next);
        snapshot.current(camera.id, next, null, true);
      })
      .catch((reason) => {
        if (!active) return;
        setError(
          reason instanceof Error ? reason.message : "Playback unavailable.",
        );
      });
    return () => {
      active = false;
    };
  }, [camera.id, runId, index, count, retry, visible, playing]);

  useEffect(() => {
    if (!playing || !visible || !runId) return;
    return playbackBudget.register(
      budgetKey,
      runFps * speed,
      runWidth,
      runHeight,
    );
  }, [budgetKey, playing, visible, runId, runFps, speed, runWidth, runHeight]);

  useEffect(() => {
    const current = buffer.current;
    if (!playing || !current || !visible) return;
    let active = true;
    let animation = 0;
    let preparing = false;
    let lastSnapshot = -Infinity;
    let lastTick = performance.now();
    let renderPressureAt = -Infinity;
    let stride = 1;
    let origin = position.current;
    const clock = new RecordingClock();
    const sampling = () => {
      const next = playbackBudget.snapshot(budgetKey);
      const changed =
        stride !== next.stride || current.capacity !== next.capacity;
      if (stride !== next.stride) origin = position.current;
      stride = next.stride;
      current.setCapacity(next.capacity);
      return changed;
    };
    const publish = (next: Frame) => {
      current.pin(next.frame_index);
      position.current = next.frame_index;
      setFrame(next);
      setIndex(next.frame_index);
      // The card stays at playback cadence; workspace tables need fewer updates.
      if (performance.now() - lastSnapshot >= 500) {
        lastSnapshot = performance.now();
        snapshot.current(camera.id, next, null);
      }
      current.prefetch(next.frame_index, availableCount.current, stride);
    };
    const prepare = async (target: number) => {
      preparing = true;
      setBuffering(true);
      try {
        sampling();
        const lead = recordingLead(runFps / stride, speed, current.capacity);
        await current.prepare(target, availableCount.current, lead, stride);
        if (!active) return;
        const next = current.ready(target);
        if (!next) return;
        publish(next);
        clock.reset(target, performance.now(), runFps, speed);
        origin = target;
        lastTick = performance.now();
        setBuffering(false);
        preparing = false;
        animation = requestAnimationFrame(tick);
      } catch (reason) {
        if (!active) return;
        setPlaying(false);
        setBuffering(false);
        setError(
          reason instanceof Error ? reason.message : "Playback unavailable.",
        );
      }
    };
    const tick = (now: number) => {
      if (!active || preparing) return;
      const target = Math.min(availableCount.current - 1, clock.frameAt(now));
      if (now - lastTick > Math.max(75, (2000 * stride) / (runFps * speed)))
        renderPressureAt = now;
      lastTick = now;
      if (sampling())
        current.prefetch(position.current, availableCount.current, stride);
      const scheduled =
        target === availableCount.current - 1
          ? target
          : origin + Math.floor(Math.max(0, target - origin) / stride) * stride;
      if (scheduled > position.current) {
        const next = current.ready(scheduled);
        if (!next) {
          // A slow decoder or a busy main thread needs fewer display frames, not a
          // slower media clock. Pure network stalls retain their scheduled position.
          if (current.decodeLimited(scheduled) || now - renderPressureAt < 1000)
            playbackBudget.reportPressure(budgetKey, now);
          void prepare(scheduled);
          return;
        }
        publish(next);
      }
      if (target >= availableCount.current - 1) {
        setPlaying(false);
        return;
      }
      animation = requestAnimationFrame(tick);
    };
    void prepare(position.current);
    return () => {
      active = false;
      cancelAnimationFrame(animation);
    };
  }, [camera.id, runId, runFps, speed, playing, retry, visible]);

  useEffect(() => {
    const visibility = () => {
      if (document.hidden) setPlaying(false);
    };
    document.addEventListener("visibilitychange", visibility);
    return () => document.removeEventListener("visibilitychange", visibility);
  }, []);

  useEffect(() => {
    const current = buffer.current;
    const controller = new AbortController();
    let active = true;
    let pending = false;
    let retryAt = 0;
    let timer: ReturnType<typeof setTimeout> | undefined;
    setTrajectoryState({ key: "", trajectories: [], status: "" });
    current?.clearHistory();
    if (!showTrajectories || !visible || !current) {
      trajectoryRefresh.current = () => undefined;
      return;
    }
    const latest = () => {
      const selected = trajectoryFrame.current;
      return selected?.session_id === runId &&
        selected.camera_id === camera.id &&
        selected.frame_index === position.current
        ? selected
        : null;
    };
    const refresh = () => {
      const selected = latest();
      if (!active || controller.signal.aborted || !selected) return;
      const key = trajectoryKey(selected);
      const ready = current.historyReady(selected.frame_index);
      if (ready) {
        retryAt = 0;
        setTrajectoryState({
          key,
          trajectories: buildTrajectories(ready, selected),
          status: "",
        });
        return;
      }
      setTrajectoryState({
        key,
        trajectories: buildTrajectories([selected], selected),
        status:
          retryAt > performance.now()
            ? "Trajectories unavailable"
            : "Loading trajectories…",
      });
      if (pending || retryAt > performance.now()) return;
      pending = true;
      clearTimeout(timer);
      let failed = false;
      void current
        .history(selected.frame_index, controller.signal)
        .then((frames) => {
          if (!active || controller.signal.aborted) return;
          const displayed = latest();
          // A late response can populate metadata caches, but never draws on another frame.
          if (displayed && trajectoryKey(displayed) === key)
            setTrajectoryState({
              key,
              trajectories: buildTrajectories(frames, displayed),
              status: "",
            });
        })
        .catch(() => {
          if (!active || controller.signal.aborted) return;
          failed = true;
          retryAt = performance.now() + 2000;
          const displayed = latest();
          if (displayed)
            setTrajectoryState({
              key: trajectoryKey(displayed),
              trajectories: buildTrajectories([displayed], displayed),
              status: "Trajectories unavailable",
            });
          timer = setTimeout(refresh, 2000);
        })
        .finally(() => {
          pending = false;
          const displayed = latest();
          if (
            active &&
            !failed &&
            displayed &&
            trajectoryKey(displayed) !== key
          )
            refresh();
        });
    };
    trajectoryRefresh.current = refresh;
    refresh();
    return () => {
      active = false;
      controller.abort();
      clearTimeout(timer);
      current.clearHistory();
      trajectoryRefresh.current = () => undefined;
    };
  }, [
    camera.id,
    runId,
    runWidth,
    runHeight,
    retry,
    visible,
    showTrajectories,
    trajectoryEpoch,
  ]);

  useLayoutEffect(() => {
    trajectoryRefresh.current();
  }, [frame, index]);

  const available = Boolean(run && count);
  const visibleFrame =
    frame?.session_id === runId && frame.camera_id === camera.id ? frame : null;
  const matchingTrajectories =
    showTrajectories &&
    visible &&
    visibleFrame &&
    visibleFrame.frame_index === index &&
    trajectoryState.key === trajectoryKey(visibleFrame);
  const displayed = visibleFrame?.frame_index ?? 0;
  const busy = available && (!frame || frame.frame_index !== index);
  const seek = (value: number) => {
    buffer.current?.clearHistory();
    setTrajectoryEpoch((epoch) => epoch + 1);
    setPlaying(false);
    setBuffering(false);
    setError("");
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
      {run?.state === "processing" && (
        <RecordingProgress
          run={run}
          compact
          label={`Processing progress for ${camera.id}`}
        />
      )}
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
              className="button primary"
              aria-label={`${playing ? "Pause" : "Play"} results for ${camera.id}`}
              disabled={Boolean(error)}
              onClick={() => {
                if (!playing && index >= count - 1) {
                  buffer.current?.clearHistory();
                  setTrajectoryEpoch((epoch) => epoch + 1);
                  position.current = 0;
                  setIndex(0);
                }
                setPlaying((value) => !value);
              }}
            >
              {playing ? "Pause" : "Play results"}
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
              {playing
                ? buffering
                  ? "Buffering…"
                  : "Playing"
                : busy
                  ? "Loading frame…"
                  : "Paused"}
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
        <details className="recording-details">
          <summary>Playback details</summary>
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
                    {new Date(value.created_at).toLocaleString()} ·{" "}
                    {value.state} · {value.id.slice(0, 8)}
                    {position === 0 ? " · Latest" : ""}
                  </option>
                ))}
              </select>
            </label>
          </div>
          {available && (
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
                className="button"
                aria-label={`Next frame for ${camera.id}`}
                disabled={index >= count - 1}
                onClick={() => seek(Math.min(count - 1, index + 1))}
              >
                Next
              </button>
            </div>
          )}
          {run && (
            <p className="muted">
              {run.state} · {run.processed_frames.toLocaleString()} /{" "}
              {run.frame_count.toLocaleString()} frames saved ·{" "}
              {Number(runFps.toFixed(2))} FPS
            </p>
          )}
          {run && (
            <p
              className="muted"
              aria-label={`Playback preview rate for ${camera.id}`}
            >
              Preview:{" "}
              {Number(
                ((runFps * speed) / (playing ? allocation.stride : 1)).toFixed(
                  1,
                ),
              )}{" "}
              FPS · source: {Number(runFps.toFixed(2))} FPS. Preview detail
              adapts when the browser is busy; playback keeps the selected
              speed. Pause and step to inspect every saved frame.
            </p>
          )}
          <p className="muted">
            Older result runs may expire under the storage retention policy.
          </p>
          {run && (
            <details className="recording-run-settings">
              <summary>Run settings</summary>
              <pre>{JSON.stringify(run.settings, null, 2)}</pre>
            </details>
          )}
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
        trajectories: matchingTrajectories ? trajectoryState.trajectories : [],
        trajectoryStatus: matchingTrajectories
          ? trajectoryState.status
          : undefined,
        statusText: playing
          ? buffering
            ? "Buffering results"
            : "Playing results"
          : "Saved results",
        emptyText: empty,
      })}
    </div>
  );
}
