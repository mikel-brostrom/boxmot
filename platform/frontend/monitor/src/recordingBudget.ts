export type RecordingAllocation = Readonly<{
  stride: number;
  capacity: number;
}>;

const MAX_DISPLAY_FPS = 60;
const PRESSURE_INTERVAL_MS = 1000;
const SHARED_IMAGE_BYTES = 192 * 1024 * 1024;
const PLAYER_IMAGE_BYTES = 96 * 1024 * 1024;
const MAX_IMAGE_FRAMES = 48;
const INACTIVE: RecordingAllocation = Object.freeze({ stride: 1, capacity: 2 });

type Player = {
  token: symbol;
  demand: number;
  imageBytes: number;
  allocation: RecordingAllocation;
};

/** Share image decoding and lookahead among active recording players. */
export class RecordingBudget {
  private players = new Map<string, Player>();
  private listeners = new Set<() => void>();
  private displayFPS = MAX_DISPLAY_FPS;
  private lastPressure = -Infinity;

  /** Register a playing source; an older cleanup cannot remove its replacement. */
  register(
    id: string,
    demandFPS: number,
    width: number,
    height: number,
  ): () => void {
    if (typeof id !== "string" || !id.trim())
      throw new TypeError("A recording player requires a nonempty identity.");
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
      imageBytes: width * height * 4,
      allocation: this.snapshot(id),
    });
    this.allocate();
    return () => {
      const current = this.players.get(id);
      if (current?.token !== token) return;
      this.players.delete(id);
      if (!this.players.size) {
        this.displayFPS = MAX_DISPLAY_FPS;
        this.lastPressure = -Infinity;
      }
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

  /** Reduce shared decode demand after a due frame exhausts the ready-image buffer. */
  reportPressure(id: string, now: number): boolean {
    if (
      !this.players.has(id) ||
      !Number.isFinite(now) ||
      now < 0 ||
      now - this.lastPressure < PRESSURE_INTERVAL_MS
    )
      return false;
    const sampledFPS = [...this.players.values()].reduce(
      (total, player) => total + player.demand / player.allocation.stride,
      0,
    );
    const minimumFPS = Math.min(MAX_DISPLAY_FPS, this.players.size);
    const next = Math.min(
      this.displayFPS,
      Math.max(minimumFPS, sampledFPS / 2),
    );
    if (next >= this.displayFPS) return false;
    this.displayFPS = next;
    this.lastPressure = now;
    this.allocate();
    return true;
  }

  private allocate(changed = false): void {
    const count = this.players.size;
    const fairFPS = this.displayFPS / count;
    const imageBytes = Math.min(PLAYER_IMAGE_BYTES, SHARED_IMAGE_BYTES / count);
    for (const player of this.players.values()) {
      // Timestamp-derived rates can round just above an integer sampling boundary.
      const stride = Math.max(1, Math.ceil(player.demand / fairFPS - 1e-9));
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
