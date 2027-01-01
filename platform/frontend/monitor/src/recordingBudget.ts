export type RecordingAllocation = Readonly<{
  stride: number;
  capacity: number;
}>;
export type RecordingPlaybackMode = "every-frame" | "adaptive";

const PRESSURE_INTERVAL_MS = 1000;
const SHARED_IMAGE_BYTES = 192 * 1024 * 1024;
const PLAYER_IMAGE_BYTES = 96 * 1024 * 1024;
const MAX_IMAGE_FRAMES = 48;
const INACTIVE: RecordingAllocation = Object.freeze({ stride: 1, capacity: 2 });

type Player = {
  token: symbol;
  demand: number;
  displayFPS: number;
  lastPressure: number;
  mode: RecordingPlaybackMode;
  imageBytes: number;
  allocation: RecordingAllocation;
};

/** Bound shared lookahead while keeping adaptive preview decisions per player. */
export class RecordingBudget {
  private players = new Map<string, Player>();
  private listeners = new Set<() => void>();

  /** Register a playing source; an older cleanup cannot remove its replacement. */
  register(
    id: string,
    demandFPS: number,
    width: number,
    height: number,
    mode: RecordingPlaybackMode = "every-frame",
  ): () => void {
    if (typeof id !== "string" || !id.trim())
      throw new TypeError("A recording player requires a nonempty identity.");
    if (mode !== "every-frame" && mode !== "adaptive")
      throw new TypeError("Select every-frame or adaptive recording playback.");
    if (
      !Number.isFinite(demandFPS) ||
      demandFPS <= 0 ||
      demandFPS > Number.MAX_SAFE_INTEGER ||
      !Number.isSafeInteger(width) ||
      !Number.isSafeInteger(height) ||
      width <= 0 ||
      height <= 0 ||
      !Number.isSafeInteger(width * height * 4)
    )
      throw new RangeError(
        "A recording player requires a valid rate and image size.",
      );
    const token = Symbol(id);
    this.players.set(id, {
      token,
      demand: demandFPS,
      displayFPS: demandFPS,
      lastPressure: -Infinity,
      mode,
      imageBytes: width * height * 4,
      allocation: this.snapshot(id),
    });
    this.allocate();
    return () => {
      const current = this.players.get(id);
      if (current?.token !== token) return;
      this.players.delete(id);
      this.allocate(current.allocation !== INACTIVE);
    };
  }

  /** Subscribe to allocation changes without tying the budget to a UI framework. */
  subscribe(callback: () => void): () => void {
    this.listeners.add(callback);
    return () => this.listeners.delete(callback);
  }

  /** Return an immutable reference that stays stable while its values are unchanged. */
  snapshot(id: string): RecordingAllocation {
    return this.players.get(id)?.allocation ?? INACTIVE;
  }

  /** Reduce only an opted-in player's preview rate after measured contention. */
  reportPressure(id: string, now: number): boolean {
    const player = this.players.get(id);
    if (
      !player ||
      player.mode !== "adaptive" ||
      !Number.isFinite(now) ||
      now < 0 ||
      now - player.lastPressure < PRESSURE_INTERVAL_MS
    )
      return false;
    const sampledFPS = player.demand / player.allocation.stride;
    const next = Math.min(player.displayFPS, Math.max(1, sampledFPS / 2));
    if (next >= player.displayFPS) return false;
    player.displayFPS = next;
    player.lastPressure = now;
    this.allocate();
    return true;
  }

  private allocate(changed = false): void {
    const count = this.players.size;
    const imageBytes = Math.min(PLAYER_IMAGE_BYTES, SHARED_IMAGE_BYTES / count);
    for (const player of this.players.values()) {
      // Timestamp-derived rates can round just above an integer sampling boundary.
      const stride =
        player.mode === "every-frame"
          ? 1
          : Math.max(1, Math.ceil(player.demand / player.displayFPS - 1e-9));
      // Two frames permit atomic image/overlay swaps even for oversized sources.
      const capacity = Math.max(
        2,
        Math.min(MAX_IMAGE_FRAMES, Math.floor(imageBytes / player.imageBytes)),
      );
      if (
        stride !== player.allocation.stride ||
        capacity !== player.allocation.capacity
      ) {
        player.allocation = Object.freeze({ stride, capacity });
        changed = true;
      }
    }
    if (changed) for (const listener of [...this.listeners]) listener();
  }
}
