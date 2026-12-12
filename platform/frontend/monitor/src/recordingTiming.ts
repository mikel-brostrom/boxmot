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
