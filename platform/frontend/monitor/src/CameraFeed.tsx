import React, { useEffect, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { Camera, Frame } from "./domain";
import { RecordingPlayer } from "./RecordingPlayer";
import { connectWhep, fetchLiveFrame, releaseFrame } from "./live";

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
  children,
}: {
  camera: Camera;
  at: number | null;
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
    let lastSnapshot = -Infinity;
    const publish = (next: Frame | null, force = false) => {
      if (next?.live_blob) urls.current.add(next.image);
      setFrameAt(at);
      setFrame(next);
      if (force || performance.now() - lastSnapshot >= 1000) {
        snapshot.current(camera.id, next, at);
        lastSnapshot = performance.now();
      }
    };
    setFailed(false);
    if (!active && !useVideo) {
      // Keep the last observation table stable as it scrolls into view. The tile
      // itself clears, and the inspector explicitly marks this snapshot paused.
      snapshot.current(camera.id, frame, at, true);
      setFrame(null);
      return;
    }
    publish(null, true);
    if (!active || useVideo) return;
    const poll = async () => {
      const started = performance.now();
      controller = new AbortController();
      const current = controller;
      const timeout = setTimeout(() => current.abort(), 5000);
      let delay = live && at === null ? 1000 / fps : 1000;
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
        if (!running || current.signal.aborted) {
          releaseFrame(next);
          return;
        }
        setFailed(false);
        if (next) {
          after = next.id;
          lastFresh = performance.now();
          publish(next, at !== null || !live);
          if (live && at === null) {
            clearTimeout(expiry);
            expiry = setTimeout(() => {
              if (running) publish(null, true);
            }, maxAge * 1000);
          }
        } else if (
          !live ||
          (lastFresh && performance.now() - lastFresh > maxAge * 1000)
        ) {
          publish(null, true);
        }
      } catch {
        if (running) {
          setFailed(true);
          publish(null, true);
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
    };
  }, [camera.id, live, fps, maxAge, at, active, useVideo]);

  return (
    <div ref={element} className="camera-feed">
      {children({
        frame: frameAt === at ? frame : null,
        trackingFps,
        failed,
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
export function CameraFeed(props: Parameters<typeof NetworkCameraFeed>[0]) {
  return props.camera.source_type === "recording" ? (
    <RecordingPlayer camera={props.camera} onSnapshot={props.onSnapshot}>
      {props.children}
    </RecordingPlayer>
  ) : (
    <NetworkCameraFeed {...props} />
  );
}
