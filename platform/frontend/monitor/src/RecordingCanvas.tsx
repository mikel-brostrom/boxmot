import { useLayoutEffect, useRef, useState } from "react";
import {
  identityKey,
  label,
  type Frame,
  type Identity,
  type Track,
} from "./domain";
import type { HeatmapSnapshot } from "./heatmap";
import type { IncidentZone } from "./incidents";
import { recordingTime } from "./recordingPlayback";
import type {
  RecordingRenderRequest,
  RecordingRenderResponse,
} from "./recordingRender";
import type { TrajectoryFrame } from "./trajectories";

/** Capability checks only; worker startup/render errors also fall back to SVG. */
export function supportsRecordingWorker(): boolean {
  return (
    typeof Worker !== "undefined" &&
    typeof OffscreenCanvas !== "undefined" &&
    typeof createImageBitmap === "function"
  );
}

type Props = {
  frame: Frame;
  history: TrajectoryFrame[];
  zones: IncidentZone[];
  selected: Identity | null;
  showRules: boolean;
  showTrajectories: boolean;
  heatmap?: HeatmapSnapshot;
  width: number;
  height: number;
  choose: (frame: Frame, track: Track) => void;
  onPresented: (frame: Frame) => void;
  onFailure: () => void;
};

type Rendered = Extract<RecordingRenderResponse, { bitmap: ImageBitmap }>;
type Presentation = { frame: Frame; result: Omit<Rendered, "bitmap"> };

function sameRender(left: Props, right: Props): boolean {
  return (
    left.frame === right.frame &&
    (!left.showTrajectories || left.history === right.history) &&
    (!left.showRules || left.zones === right.zones) &&
    left.selected === right.selected &&
    left.showRules === right.showRules &&
    left.showTrajectories === right.showTrajectories &&
    left.heatmap === right.heatmap &&
    left.width === right.width &&
    left.height === right.height
  );
}

/** Hit testing runs only on interaction; coordinates are supplied by the worker. */
function contains(points: [number, number][], x: number, y: number): boolean {
  let inside = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const [a, b] = points[i],
      [c, d] = points[j];
    if (b > y !== d > y && x < ((c - a) * (y - b)) / (d - b) + a)
      inside = !inside;
  }
  return inside;
}

/** Atomically present worker-drawn imagery and overlays, with one render in flight. */
export function RecordingCanvas(props: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const latest = useRef(props);
  latest.current = props;
  const request = useRef<() => void>(() => undefined);
  const [presented, setPresented] = useState<Presentation | null>(null);
  const presentedRef = useRef<Presentation | null>(null);
  const [focused, setFocused] = useState<number | null>(null);

  useLayoutEffect(() => {
    let active = true;
    let worker: Worker;
    let sequence = 0;
    let pending: { id: number; props: Props } | null = null;
    let completed: Props | null = null;
    let queued = false;
    let scheduled = false;
    let timeout: ReturnType<typeof setTimeout> | undefined;
    const element = canvas.current!;
    const bitmapContext = element.getContext("bitmaprenderer");
    const context = bitmapContext ? null : element.getContext("2d");
    const fail = () => {
      if (!active) return;
      active = false;
      clearTimeout(timeout);
      worker?.terminate();
      latest.current.onFailure();
    };
    try {
      if (!bitmapContext && !context) throw new Error("Canvas unavailable");
      worker = new Worker(
        new URL("./recordingRender.worker.ts", import.meta.url),
        { type: "module" },
      );
    } catch {
      fail();
      return;
    }
    const send = () => {
      if (!active) return;
      if (pending) {
        queued = !sameRender(pending.props, latest.current);
        return;
      }
      const current = latest.current;
      if (completed && sameRender(completed, current)) return;
      if (!(current.width > 0 && current.height > 0)) return;
      queued = false;
      const id = ++sequence;
      pending = { id, props: current };
      const payload: RecordingRenderRequest = {
        id,
        frame: {
          ...current.frame,
          tracks: current.frame.tracks.map((track) => ({
            ...track,
            attributes: null,
            association: null,
          })),
        },
        history: current.history,
        zones: current.zones,
        selected: current.selected,
        showRules: current.showRules,
        showTrajectories: current.showTrajectories,
        heatmap: current.heatmap,
        width: current.width,
        height: current.height,
        pixelRatio: window.devicePixelRatio || 1,
      };
      timeout = setTimeout(fail, 10000);
      try {
        worker.postMessage(payload);
      } catch {
        fail();
      }
    };
    worker.onmessage = ({ data }: MessageEvent<RecordingRenderResponse>) => {
      if (!active || !pending || data.id !== pending.id) {
        if ("bitmap" in data) data.bitmap.close();
        return;
      }
      clearTimeout(timeout);
      const submitted = pending.props;
      pending = null;
      if ("error" in data) {
        fail();
        return;
      }
      // Image and applicable overlays must all match before acknowledging a frame.
      if (!sameRender(submitted, latest.current)) {
        data.bitmap.close();
        schedule();
        return;
      }
      try {
        if (element.width !== data.bitmap.width)
          element.width = data.bitmap.width;
        if (element.height !== data.bitmap.height)
          element.height = data.bitmap.height;
        if (bitmapContext) bitmapContext.transferFromImageBitmap(data.bitmap);
        else context!.drawImage(data.bitmap, 0, 0);
        element.dataset.frameIndex = String(submitted.frame.frame_index);
        const { bitmap: _bitmap, ...result } = data;
        const next = { frame: submitted.frame, result };
        completed = submitted;
        presentedRef.current = next;
        setPresented(next);
        submitted.onPresented(submitted.frame);
      } catch {
        fail();
      } finally {
        data.bitmap.close();
      }
      if (queued) schedule();
    };
    worker.onerror = (event) => {
      event.preventDefault();
      fail();
    };
    worker.onmessageerror = fail;
    const schedule = () => {
      if (!active || scheduled) return;
      scheduled = true;
      // A parent layout effect attaches cached trajectory metadata to the new
      // frame. Coalesce that synchronous update before cloning a worker payload.
      queueMicrotask(() => {
        scheduled = false;
        send();
      });
    };
    request.current = schedule;
    schedule();
    return () => {
      active = false;
      clearTimeout(timeout);
      request.current = () => undefined;
      worker.terminate();
    };
  }, []);

  useLayoutEffect(() => {
    request.current();
  }, [
    props.frame,
    props.history,
    props.zones,
    props.selected,
    props.showRules,
    props.showTrajectories,
    props.heatmap,
    props.width,
    props.height,
  ]);

  const display = presented?.frame;
  return (
    <div
      className="recording-canvas-view"
      role="group"
      aria-label={
        display
          ? `Tracked objects in frame ${display.frame_index + 1}`
          : "Preparing recorded frame"
      }
    >
      <canvas
        ref={canvas}
        className="recording-canvas"
        data-renderer="worker"
        aria-label={
          display
            ? `Tracked recording frame ${display.frame_index + 1}`
            : "Preparing recorded frame"
        }
        onClick={(event) => {
          const current = presentedRef.current;
          if (!current) return;
          const bounds = event.currentTarget.getBoundingClientRect();
          const scale = Math.min(
            bounds.width / current.frame.width,
            bounds.height / current.frame.height,
          );
          if (!(scale > 0)) return;
          const x =
            (event.clientX -
              bounds.left -
              (bounds.width - current.frame.width * scale) / 2) /
            scale;
          const y =
            (event.clientY -
              bounds.top -
              (bounds.height - current.frame.height * scale) / 2) /
            scale;
          const hit = [...current.result.tracks]
            .reverse()
            .find((track) => contains(track.points, x, y));
          const track = current.frame.tracks.find(
            (track) => track.track_id === hit?.trackId,
          );
          if (track) latest.current.choose(current.frame, track);
        }}
      />
      {display && (
        <>
          <div className="recording-accessibility">
            {display.tracks.map((track) => (
              <button
                key={track.track_id}
                type="button"
                className="recording-track-button"
                aria-label={`Select ${label(track)} track ${track.track_id}`}
                aria-pressed={
                  props.selected !== null &&
                  identityKey(props.selected) ===
                    identityKey({ ...display, track_id: track.track_id })
                }
                onFocus={() => setFocused(track.track_id)}
                onBlur={() => setFocused(null)}
                onClick={() => props.choose(display, track)}
              >
                Select {label(track)} track {track.track_id}
              </button>
            ))}
            {presented.result.ruleLabels.map((text, index) => (
              <span key={index} role="img" aria-label={text} />
            ))}
            {presented.result.trajectoryIds.map((id) => (
              <span
                key={id}
                role="img"
                aria-label={`Trajectory for track ${id}`}
              />
            ))}
          </div>
          {focused !== null && (
            <span className="recording-focus-hint">
              Select track {focused} · Enter
            </span>
          )}
          <span className="frame-stamp">
            Frame {display.frame_index + 1} ·{" "}
            {recordingTime(display.timestamp_s)} · {display.tracks.length}{" "}
            objects
          </span>
        </>
      )}
    </div>
  );
}
