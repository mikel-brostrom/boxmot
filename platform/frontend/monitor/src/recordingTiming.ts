/** Keep playback tied to elapsed media time instead of accumulating render delays. */
export class RecordingClock {
  private anchorFrame = 0;
  private anchorTime = 0;
  private rate = 1;

  reset(frame: number, now: number, fps: number, speed: number): void {
    this.anchorFrame = frame;
    this.anchorTime = now;
    this.rate = (fps * speed) / 1000;
  }

  frameAt(now: number): number {
    return (
      this.anchorFrame +
      Math.floor(Math.max(0, now - this.anchorTime) * this.rate)
    );
  }

  /** After a slow presentation, make just the next frame due without another interval of waiting. */
  clampAfterPresentation(frame: number, now: number): void {
    if (this.frameAt(now) > frame) {
      this.anchorFrame = frame + 1;
      this.anchorTime = now;
    }
  }
}

type RecordingScheduling = {
  requestFrame: (callback: (now: number) => void) => number;
  cancelFrame: (handle: number) => void;
  microtask: (callback: () => void) => void;
  now: () => number;
};

const browserScheduling: RecordingScheduling = {
  requestFrame: (callback) => requestAnimationFrame(callback),
  cancelFrame: (handle) => cancelAnimationFrame(handle),
  microtask: (callback) => queueMicrotask(callback),
  now: () => performance.now(),
};

/** Pace future frames with rAF, but wake overdue frames without another refresh-cycle wait. */
export class RecordingScheduler {
  private animation: number | null = null;
  private queued = false;
  private stopped = false;
  private readonly tick: (now: number) => void;
  private readonly scheduling: RecordingScheduling;

  constructor(
    tick: (now: number) => void,
    scheduling: RecordingScheduling = browserScheduling,
  ) {
    this.tick = tick;
    this.scheduling = scheduling;
  }

  request(immediate = false): void {
    if (this.stopped || this.queued) return;
    if (immediate) {
      if (this.animation !== null) {
        this.scheduling.cancelFrame(this.animation);
        this.animation = null;
      }
      this.queued = true;
      this.scheduling.microtask(() => {
        this.queued = false;
        if (!this.stopped) this.tick(this.scheduling.now());
      });
    } else if (this.animation === null) {
      this.animation = this.scheduling.requestFrame((now) => {
        this.animation = null;
        if (!this.stopped) this.tick(now);
      });
    }
  }

  stop(): void {
    this.stopped = true;
    if (this.animation !== null) {
      this.scheduling.cancelFrame(this.animation);
      this.animation = null;
    }
  }
}

/** Bound the lookahead by both frame count and estimated decoded image memory. */
export function recordingWindow(width: number, height: number): number {
  const decodedBytes = Math.max(1, width * height * 4);
  // Two frames are necessary for an atomic image/overlay swap, even for large sources.
  return Math.max(
    2,
    Math.min(48, Math.floor((96 * 1024 * 1024) / decodedBytes)),
  );
}

/** A short lead absorbs request jitter; it never requires frames not yet processed. */
export function recordingLead(
  fps: number,
  speed: number,
  capacity: number,
): number {
  return Math.max(1, Math.min(capacity - 1, Math.ceil(fps * speed * 0.25)));
}
