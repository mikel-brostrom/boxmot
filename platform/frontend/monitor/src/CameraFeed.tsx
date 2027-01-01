import React, { useEffect, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { Camera, Frame } from "./domain";
import { RecordingPlayer } from "./RecordingPlayer";
import { connectWhep, fetchLiveFrame, releaseFrame } from "./live";
import { CameraSnapshotCadence } from "./liveSnapshots";
import type {
  LiveDecodedSize,
  LiveSyncBinding,
  LiveSyncStatus,
} from "./liveSync";
import { TrajectoryHistory } from "./trajectories";
import type { TrackTrajectory, TrajectoryFrame } from "./trajectories";
import type { HeatmapSnapshot } from "./heatmap";
import { useCameraHeatmap } from "./useCameraHeatmap";

export type FeedState = {
  frame: Frame | null;
  failed: boolean;
  paused: boolean;
  video: React.ReactNode;
  videoMode: boolean;
  controls: React.ReactNode;
  trackingFps: number | null;
  statusText?: string;
  emptyText?: string;
  trajectories?: TrackTrajectory[];
  trajectoryStatus?: string;
  trajectoryFrames?: TrajectoryFrame[];
  heatmap?: HeatmapSnapshot;
  recordingPlaying?: boolean;
  recordingWorker?: boolean;
  onRecordingWorkerFailure?: () => void;
  onFramePresented?: (frame: Frame) => void;
};

function LiveVideo({ endpoint }: { endpoint: string }) {
  const video = useRef<HTMLVideoElement>(null);
  const [status, setStatus] = useState("Connecting video…");
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    let active = true;
    let attempts = 0;
    let timer: ReturnType<typeof setTimeout>;
    let controller: AbortController | undefined;
    const attempt = () => {
      if (!active || !video.current) return;
      attempts++;
      controller = new AbortController();
      const current = controller;
      let failed = false;
      const timeout = setTimeout(() => fail(), 20000);
      const fail = () => {
        if (failed || !active) return;
        failed = true;
        clearTimeout(timeout);
        current.abort();
        setStatus(
          attempts < 3 ? "Reconnecting video…" : "Live video unavailable",
        );
        if (attempts < 3) timer = setTimeout(attempt, attempts * 1500);
      };
      setStatus("Connecting video…");
      void connectWhep(video.current, endpoint, current.signal, (state) => {
        if (!active || current.signal.aborted) return;
        if (state === "connected") {
          clearTimeout(timeout);
          setStatus("");
        } else if (state === "failed" || state === "disconnected") fail();
      }).catch(fail);
      current.signal.addEventListener("abort", () => clearTimeout(timeout), {
        once: true,
      });
    };
    attempt();
    return () => {
      active = false;
      clearTimeout(timer);
      controller?.abort();
    };
  }, [endpoint, retry]);
  return (
    <>
      <video
        ref={video}
        autoPlay
        muted
        playsInline
        aria-label="Live camera video without tracking overlays"
      />
      {status && (
        <div className="video-status" role="status">
          <span>{status}</span>
          {status === "Live video unavailable" && (
            <button
              className="button"
              onClick={() => setRetry((value) => value + 1)}
            >
              Retry video
            </button>
          )}
        </div>
      )}
      <span className="frame-stamp">Live video · tracking overlays off</span>
    </>
  );
}

/** A camera owns its own request cadence, visibility, timeout and image lifetime. */
function NetworkCameraFeed({
  camera,
  at,
  onSnapshot,
  showTrajectories,
  showHeatmap,
  liveSync,
  children,
}: {
  camera: Camera;
  at: number | null;
  showTrajectories: boolean;
  showHeatmap: boolean;
  liveSync?: LiveSyncBinding;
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
  const [hidden, setHidden] = useState(document.hidden);
  const [videoMode, setVideoMode] = useState(false);
  const [frame, setFrame] = useState<Frame | null>(null);
  const [frameAt, setFrameAt] = useState<number | null>(at);
  const [failed, setFailed] = useState(false);
  const [syncStatus, setSyncStatus] = useState<LiveSyncStatus>({
    kind: "independent",
  });
  const [trackingFps, setTrackingFps] = useState<number | null>(null);
  const previousHealth = useRef<{ frames: number; time: number } | null>(null);
  const urls = useRef(new Set<string>());
  const snapshot = useRef(onSnapshot);
  snapshot.current = onSnapshot;
  const useVideo = videoMode && at === null && Boolean(camera.live?.whep_url);
  const active = visible && !hidden;
  const live = Boolean(
    camera.live?.enabled && !["offline", "completed"].includes(camera.status),
  );
  const fps = Math.max(0.1, Math.min(30, camera.live?.fps || 1));
  const maxAge = Math.max(0.1, camera.live?.max_age_s || 5);
  const { heatmap, updateHeatmap } = useCameraHeatmap(
    showHeatmap && at === null && !useVideo && active,
    frame,
    Math.max(5, 3 / fps),
  );
  const history = useRef(new TrajectoryHistory());
  const [trajectories, setTrajectories] = useState<TrackTrajectory[]>([]);
  const frameRef = useRef(frame);
  frameRef.current = frame;
  const trajectoryEnabled = showTrajectories && at === null && !useVideo;
  const trajectoryEnabledRef = useRef(trajectoryEnabled);
  trajectoryEnabledRef.current = trajectoryEnabled;

  useEffect(() => {
    history.current.clear();
    setTrajectories(
      trajectoryEnabled ? history.current.push(frameRef.current) : [],
    );
  }, [trajectoryEnabled]);

  useEffect(() => {
    const time = performance.now();
    const frames = camera.health?.frames;
    const previous = previousHealth.current;
    setTrackingFps(
      frames !== undefined &&
        previous &&
        frames >= previous.frames &&
        time > previous.time
        ? ((frames - previous.frames) * 1000) / (time - previous.time)
        : null,
    );
    previousHealth.current = frames === undefined ? null : { frames, time };
  }, [camera.health]);

  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) =>
      setVisible(entry.isIntersecting),
    );
    if (element.current) observer.observe(element.current);
    const visibility = () => setHidden(document.hidden);
    document.addEventListener("visibilitychange", visibility);
    return () => {
      observer.disconnect();
      document.removeEventListener("visibilitychange", visibility);
    };
  }, []);
  useEffect(() => {
    for (const url of urls.current) {
      if (url !== frame?.image) {
        URL.revokeObjectURL(url);
        urls.current.delete(url);
      }
    }
  }, [frame]);
  useEffect(
    () => () => {
      for (const url of urls.current) URL.revokeObjectURL(url);
      snapshot.current(camera.id, null, at);
    },
    [],
  );

  useEffect(() => {
    let running = true;
    let controller: AbortController | undefined;
    let timer: ReturnType<typeof setTimeout>;
    let expiry: ReturnType<typeof setTimeout>;
    let after = "";
    let lastFresh = 0;
    const cadence = new CameraSnapshotCadence(live && at === null);
    const publish = (next: Frame | null, force = false) => {
      updateHeatmap(next);
      if (next?.live_blob) urls.current.add(next.image);
      if (trajectoryEnabledRef.current) {
        setTrajectories(history.current.push(next, Math.max(5, 3 / fps)));
      } else if (!next) {
        history.current.clear();
      }
      setFrameAt(at);
      setFrame(next);
      if (cadence.accept(next, performance.now(), force)) {
        snapshot.current(camera.id, next, at);
      }
    };
    setFailed(false);
    setSyncStatus({ kind: "independent" });
    if (!active && !useVideo) {
      // Keep the last observation table stable as it scrolls into view. The tile
      // itself clears, and the inspector explicitly marks this snapshot paused.
      snapshot.current(camera.id, frame, at, true);
      setFrame(null);
      history.current.clear();
      setTrajectories([]);
      return;
    }
    publish(null, true);
    if (!active || useVideo) return;
    const syncMember =
      live && at === null && liveSync
        ? liveSync.coordinator.register(
            liveSync.groupId,
            camera.id,
            (delivery) => {
              if (!running) {
                releaseFrame(delivery.frame);
                return;
              }
              // Membership/reset changes need a new copy of the current frame,
              // even when its ID has not advanced since independent playback.
              if (!delivery.frame) after = "";
              setSyncStatus(delivery.status);
              publish(delivery.frame, delivery.frame === null);
            },
          )
        : undefined;
    const clear = () => {
      if (syncMember) syncMember.clear();
      else publish(null, true);
    };
    const poll = async () => {
      const started = performance.now();
      controller = new AbortController();
      const current = controller;
      const timeout = setTimeout(() => current.abort(), 5000);
      let delay = live && at === null ? 1000 / fps : 1000;
      let pending: Frame | null = null;
      let decodedSize: LiveDecodedSize | undefined;
      try {
        let next: Frame | null;
        if (live && at === null) {
          next = await fetchLiveFrame(camera.id, after, current.signal);
        } else {
          const suffix = at === null ? "" : `?at=${at}`;
          const response = await apiFetch(
            `/api/cameras/${encodeURIComponent(camera.id)}/frame${suffix}`,
            {
              signal: current.signal,
              cache: "no-store",
            },
          );
          if (!response.ok) throw new Error("Preview unavailable.");
          next = (await response.json()).frame;
        }
        pending = next;
        if (syncMember && next?.live_blob) {
          // Decode before committing the paired batch, so a tile cannot keep
          // its previous JPEG while the other tile shows the new moment.
          const image = new Image();
          image.src = next.image;
          await image.decode();
          decodedSize = {
            width: image.naturalWidth,
            height: image.naturalHeight,
          };
        }
        if (!running || current.signal.aborted) {
          releaseFrame(next);
          pending = null;
          return;
        }
        setFailed(false);
        if (next) {
          after = next.id;
          lastFresh = performance.now();
          if (syncMember)
            syncMember.push(next, {
              decodedSize,
              remainingFreshnessMs:
                maxAge * 1000 -
                Math.max(0, Date.now() - next.captured_at_unix_s * 1000),
            });
          else publish(next, at !== null || !live);
          pending = null;
          if (live && at === null) {
            clearTimeout(expiry);
            expiry = setTimeout(() => {
              if (running) clear();
            }, maxAge * 1000);
          }
        } else if (
          !live ||
          (lastFresh && performance.now() - lastFresh > maxAge * 1000)
        ) {
          clear();
        }
      } catch {
        releaseFrame(pending);
        if (running) {
          setFailed(true);
          clear();
        }
        delay = Math.max(1000, delay);
      } finally {
        clearTimeout(timeout);
        if (running && at === null)
          timer = setTimeout(
            poll,
            Math.max(0, delay - (performance.now() - started)),
          );
      }
    };
    void poll();
    return () => {
      running = false;
      controller?.abort();
      clearTimeout(timer);
      clearTimeout(expiry);
      syncMember?.disconnect();
    };
  }, [
    camera.id,
    live,
    fps,
    maxAge,
    at,
    active,
    useVideo,
    liveSync?.coordinator,
    liveSync?.groupId,
  ]);

  return (
    <div ref={element} className="camera-feed">
      {children({
        frame: frameAt === at ? frame : null,
        trajectories: trajectoryEnabled ? trajectories : [],
        heatmap,
        trackingFps,
        failed,
        statusText:
          syncStatus.kind === "aligned"
            ? `Receipt-aligned · ${Math.round(syncStatus.skewS * 1000)} ms`
            : syncStatus.kind === "waiting"
              ? "Waiting for aligned frames"
              : undefined,
        emptyText:
          syncStatus.kind === "waiting"
            ? "Waiting for the visible cameras to reach the same moment."
            : undefined,
        paused: !active,
        videoMode: useVideo,
        video:
          useVideo && active && camera.live?.whep_url ? (
            <LiveVideo endpoint={camera.live.whep_url} />
          ) : null,
        controls:
          at === null && camera.live?.whep_url ? (
            <div
              className="camera-mode"
              aria-label={`${camera.id} viewing mode`}
            >
              <button
                aria-pressed={!videoMode}
                onClick={() => setVideoMode(false)}
              >
                Tracked frames
              </button>
              <button
                aria-pressed={videoMode}
                onClick={() => setVideoMode(true)}
              >
                Live video
              </button>
            </div>
          ) : null,
      })}
    </div>
  );
}

/** Recorded sources use saved results, while network cameras retain live polling. */
export function CameraFeed(
  props: Omit<
    Parameters<typeof NetworkCameraFeed>[0],
    "showTrajectories" | "children"
  > & {
    showTrajectories: boolean;
    onToggleTrajectories: () => void;
    onToggleHeatmap: () => void;
    children: (
      state: FeedState & {
        showTrajectories: boolean;
        onToggleTrajectories: () => void;
        showHeatmap: boolean;
        onToggleHeatmap: () => void;
      },
    ) => React.ReactNode;
  },
) {
  const render = (state: FeedState) =>
    props.children({
      ...state,
      showTrajectories: props.showTrajectories,
      onToggleTrajectories: props.onToggleTrajectories,
      showHeatmap: props.showHeatmap,
      onToggleHeatmap: props.onToggleHeatmap,
    });
  return props.camera.source_type === "recording" ? (
    <RecordingPlayer
      camera={props.camera}
      onSnapshot={props.onSnapshot}
      showTrajectories={props.showTrajectories}
      showHeatmap={props.showHeatmap}
    >
      {render}
    </RecordingPlayer>
  ) : (
    <NetworkCameraFeed {...props}>{render}</NetworkCameraFeed>
  );
}
