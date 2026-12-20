import { apiFetch } from "./auth.ts";
import type { Frame } from "./domain";
import { recordingWindow } from "./recordingTiming.ts";
import { TRAJECTORY_LENGTH } from "./trajectories.ts";
import type { TrajectoryFrame } from "./trajectories.ts";

export type RecordingRun = {
  id: string;
  camera_id: string;
  recording_id: string;
  state: "processing" | "completed" | "interrupted" | "failed";
  created_at: string;
  finished_at: string | null;
  frame_count: number;
  processed_frames: number;
  fps: number;
  width: number;
  height: number;
  duration_s: number;
  settings: Record<string, unknown>;
  error?: string | null;
};

export const RESULT_PAGE_SIZE = 120;
export const recordingTime = (seconds: number): string => {
  const centiseconds = Math.max(0, Math.round(seconds * 100));
  const whole = Math.floor(centiseconds / 100);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}.${String(centiseconds % 100).padStart(2, "0")}`;
};

export async function recordingRequest<T>(
  path: string,
  signal: AbortSignal,
): Promise<T> {
  const response = await apiFetch(path, { signal, cache: "no-store" });
  if (!response.ok)
    throw new Error("Saved tracking results could not be loaded.");
  return response.json();
}

type Pending<T> = { value: Promise<T>; controller: AbortController; ready?: T };

/** Retain only trajectory metadata, never decoded images, object URLs or attribute payloads. */
const trajectoryFrame = (frame: Frame): TrajectoryFrame => ({
  camera_id: frame.camera_id,
  session_id: frame.session_id,
  generation: frame.generation,
  frame_index: frame.frame_index,
  timestamp_s: frame.timestamp_s,
  width: frame.width,
  height: frame.height,
  tracks: frame.tracks.map((track) => ({
    track_id: track.track_id,
    class_id: track.class_id,
    geometry_mode: track.geometry_mode,
    geometry: track.geometry,
    score: track.score,
    attributes: null,
  })),
});

function abortable<T>(value: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted)
    return Promise.reject(new DOMException("Aborted", "AbortError"));
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(new DOMException("Aborted", "AbortError"));
    signal.addEventListener("abort", abort, { once: true });
    value
      .then(resolve, reject)
      .finally(() => signal.removeEventListener("abort", abort));
  });
}

/** A bounded lookahead belonging to one run, with at most four image requests in flight. */
export class RecordingBuffer {
  private pages = new Map<number, Pending<Frame[]>>();
  private images = new Map<number, Pending<Frame>>();
  private urls = new Set<string>();
  private requests = new Set<AbortController>();
  private disposed = false;
  private displayed: number | null = null;
  private active = 0;
  private aheadPage: number | null = null;
  private waiting = new Set<() => void>();
  private historyRows = new Map<number, TrajectoryFrame>();
  private historyPages = new Map<number, Pending<TrajectoryFrame[]>>();
  private historyController: AbortController | null = null;
  private historyTarget: number | null = null;
  private camera: string;
  private run: string;
  private decoding = new Map<number, AbortSignal>();
  private decodeImages = true;
  private decoded = new WeakSet<Frame>();
  private decodePromises = new WeakMap<Frame, Promise<void>>();
  private window: { index: number; count: number; stride: number } | null =
    null;
  capacity: number;

  constructor(camera: string, run: string, width: number, height: number) {
    this.camera = camera;
    this.run = run;
    this.capacity = recordingWindow(width, height);
  }

  /** Clear and cancel trajectory-only work without interrupting video playback. */
  clearHistory(): void {
    this.historyController?.abort();
    this.historyController = null;
    this.historyTarget = null;
    for (const entry of this.historyPages.values()) entry.controller.abort();
    this.historyRows.clear();
    this.historyPages.clear();
  }

  private historical(index: number): TrajectoryFrame | undefined {
    const retained = this.historyRows.get(index);
    if (retained) return retained;
    for (const entry of this.historyPages.values()) {
      const frame = entry.ready?.find((value) => value.frame_index === index);
      if (frame) return frame;
    }
    for (const entry of this.pages.values()) {
      const frame = entry.ready?.find((value) => value.frame_index === index);
      if (frame) return trajectoryFrame(frame);
    }
    const image = this.images.get(index)?.ready;
    return image ? trajectoryFrame(image) : undefined;
  }

  private retainHistory(frames: TrajectoryFrame[]): void {
    const target = this.historyTarget;
    if (target === null) return;
    const merged = new Map(this.historyRows);
    for (const frame of frames) merged.set(frame.frame_index, frame);
    this.historyRows = new Map(
      [...merged].filter(
        ([index]) =>
          index >= Math.max(0, target - TRAJECTORY_LENGTH + 1) &&
          index <= target,
      ),
    );
  }

  /** Return an already cached, complete history window without an asynchronous update. */
  historyReady(index: number): TrajectoryFrame[] | undefined {
    if (this.disposed || !Number.isSafeInteger(index) || index < 0)
      return undefined;
    this.historyTarget = index;
    const frames: TrajectoryFrame[] = [];
    for (
      let cursor = Math.max(0, index - TRAJECTORY_LENGTH + 1);
      cursor <= index;
      cursor++
    ) {
      const frame = this.historical(cursor);
      if (
        !frame ||
        frame.camera_id !== this.camera ||
        frame.session_id !== this.run
      )
        return undefined;
      frames.push(frame);
    }
    this.retainHistory(frames);
    return frames;
  }

  private historyPage(
    start: number,
    signal: AbortSignal,
  ): Promise<TrajectoryFrame[]> {
    const controller = new AbortController();
    const abort = () => controller.abort();
    signal.addEventListener("abort", abort, { once: true });
    if (signal.aborted) controller.abort();
    this.requests.add(controller);
    const entry: Pending<TrajectoryFrame[]> = {
      controller,
      value: recordingRequest<{ frames: Frame[] }>(
        `/api/cameras/${encodeURIComponent(this.camera)}/recording-runs/${encodeURIComponent(this.run)}/frames?start=${start}&limit=${RESULT_PAGE_SIZE}`,
        controller.signal,
      )
        .then(({ frames }) => {
          if (controller.signal.aborted || this.disposed)
            throw new DOMException("Aborted", "AbortError");
          const rows = frames.map(trajectoryFrame);
          if (
            rows.some(
              (frame) =>
                frame.camera_id !== this.camera ||
                frame.session_id !== this.run,
            )
          )
            throw new Error(
              "Trajectory history does not match this result run.",
            );
          entry.ready = rows;
          return rows;
        })
        .catch((error) => {
          if (this.historyPages.get(start) === entry)
            this.historyPages.delete(start);
          throw error;
        })
        .finally(() => {
          signal.removeEventListener("abort", abort);
          this.requests.delete(controller);
        }),
    };
    this.historyPages.set(start, entry);
    while (this.historyPages.size > 2) {
      const oldest = this.historyPages.keys().next().value!;
      this.historyPages.get(oldest)?.controller.abort();
      this.historyPages.delete(oldest);
    }
    return entry.value;
  }

  /** Load preceding saved metadata, including the displayed frame, without downloading images. */
  async history(
    index: number,
    signal: AbortSignal,
  ): Promise<TrajectoryFrame[]> {
    if (this.disposed || signal.aborted)
      throw new DOMException("Aborted", "AbortError");
    if (!Number.isSafeInteger(index) || index < 0)
      throw new Error("Invalid trajectory frame.");
    this.historyTarget = index;
    this.historyController?.abort();
    const controller = new AbortController();
    this.historyController = controller;
    const abort = () => controller.abort();
    signal.addEventListener("abort", abort, { once: true });
    const frames: TrajectoryFrame[] = [];
    try {
      for (
        let cursor = Math.max(0, index - TRAJECTORY_LENGTH + 1);
        cursor <= index;
        cursor++
      ) {
        if (controller.signal.aborted || this.disposed)
          throw new DOMException("Aborted", "AbortError");
        let frame = this.historical(cursor);
        if (!frame) {
          // A playback page already in flight can serve history without another HTTP request.
          const shared = [...this.pages].find(
            ([start, entry]) =>
              !entry.ready &&
              start <= cursor &&
              cursor < start + RESULT_PAGE_SIZE,
          );
          if (shared) {
            const page = await abortable(shared[1].value, controller.signal);
            const found = page.find((value) => value.frame_index === cursor);
            if (found) frame = trajectoryFrame(found);
          }
          if (!frame) {
            const page = await abortable(
              this.historyPage(cursor, controller.signal),
              controller.signal,
            );
            frame = page.find((value) => value.frame_index === cursor);
          }
        }
        if (
          !frame ||
          frame.camera_id !== this.camera ||
          frame.session_id !== this.run
        )
          throw new Error("Trajectory history is unavailable.");
        frames.push(frame);
      }
      if (controller.signal.aborted || this.disposed)
        throw new DOMException("Aborted", "AbortError");
      this.retainHistory(frames);
      return frames;
    } finally {
      signal.removeEventListener("abort", abort);
      if (this.historyController === controller) this.historyController = null;
    }
  }

  pin(index: number): void {
    this.displayed = index;
  }

  ready(index: number): Frame | undefined {
    const frame = this.images.get(index)?.ready;
    return frame && (!this.decodeImages || this.decoded.has(frame))
      ? frame
      : undefined;
  }

  /** Workers decode their own Blob; SVG presentation requires a decoded image. */
  setDecodeImages(enabled: boolean): void {
    this.decodeImages = enabled;
  }

  /** Check a frame rather than an index so replaced runs cannot reuse readiness. */
  isDecoded(frame: Frame): boolean {
    return this.decoded.has(frame);
  }

  /** Distinguish browser decode contention from an image still arriving over the network. */
  decodeLimited(index: number): boolean {
    if (this.ready(index)) return false;
    return (
      this.decoding.has(index) ||
      (this.images.has(index) &&
        this.active > 0 &&
        this.decoding.size === this.active)
    );
  }

  /** Share the decoded lookahead budget with other playing recordings. */
  setCapacity(capacity: number): void {
    if (this.disposed || !Number.isFinite(capacity)) return;
    const next = Math.max(2, Math.min(48, Math.floor(capacity)));
    if (this.capacity === next) return;
    this.capacity = next;
    if (this.window) {
      const { index, count, stride } = this.window;
      this.prefetch(index, count, stride);
    }
    for (const wake of [...this.waiting]) wake();
  }

  private scheduled(index: number, count: number, stride: number): number[] {
    const slots =
      this.capacity -
      (this.displayed !== null && this.displayed !== index ? 1 : 0);
    const frames: number[] = [];
    for (
      let next = index;
      next < count && frames.length < slots;
      next += stride
    ) {
      frames.push(next);
      // The exact final frame remains reachable even when it is off the sampling grid.
      if (next < count - 1 && next + stride >= count && frames.length < slots)
        frames.push(count - 1);
    }
    return frames;
  }

  /** Cancel obsolete seeks and fill a bounded forward window without blocking playback. */
  prefetch(index: number, count: number, stride = 1): void {
    if (this.disposed) return;
    stride = Math.max(1, Math.floor(stride));
    this.window = { index, count, stride };
    // Fetch the next result page before its first image enters the smaller image window.
    // Remember the attempt even if short pages evict it; missing rows still load on demand.
    const ahead = (Math.floor(index / RESULT_PAGE_SIZE) + 1) * RESULT_PAGE_SIZE;
    if (ahead < count && this.aheadPage !== ahead) {
      this.aheadPage = ahead;
      void this.page(ahead).catch(() => undefined);
    }
    const scheduled = new Set(this.scheduled(index, count, stride));
    for (const [key, entry] of this.images) {
      if (key !== this.displayed && !scheduled.has(key)) {
        this.images.delete(key);
        entry.controller.abort();
        void entry.value
          .then((frame) => this.release(frame.image))
          .catch(() => undefined);
      }
    }
    for (const next of scheduled) void this.frame(next).catch(() => undefined);
  }

  /** Buffer scheduled display frames; metadata and exact stepping retain every source frame. */
  async prepare(
    index: number,
    count: number,
    lead: number,
    stride = 1,
  ): Promise<void> {
    this.prefetch(index, count, stride);
    await Promise.all(
      this.scheduled(index, count, stride)
        .slice(0, lead + 1)
        .map((next) => this.frame(next)),
    );
  }

  dispose(): void {
    this.disposed = true;
    this.clearHistory();
    for (const entry of [...this.pages.values(), ...this.images.values()])
      entry.controller.abort();
    for (const controller of this.requests) controller.abort();
    this.requests.clear();
    for (const url of this.urls) URL.revokeObjectURL(url);
    this.urls.clear();
    this.pages.clear();
    this.images.clear();
  }

  private release(url: string): void {
    this.urls.delete(url);
    URL.revokeObjectURL(url);
  }

  private page(start: number, fresh = false): Promise<Frame[]> {
    let pending = this.pages.get(start);
    if (fresh && pending?.ready) {
      this.pages.delete(start);
      pending = undefined;
    }
    if (!pending) {
      const controller = new AbortController();
      this.requests.add(controller);
      const entry: Pending<Frame[]> = {
        controller,
        value: recordingRequest<{ frames: Frame[] }>(
          `/api/cameras/${encodeURIComponent(this.camera)}/recording-runs/${encodeURIComponent(this.run)}/frames?start=${start}&limit=${RESULT_PAGE_SIZE}`,
          controller.signal,
        )
          .then(({ frames }) => {
            entry.ready = frames;
            return frames;
          })
          .catch((error) => {
            if (this.pages.get(start) === entry) this.pages.delete(start);
            throw error;
          })
          .finally(() => this.requests.delete(controller)),
      };
      this.pages.set(start, entry);
      pending = entry;
      while (this.pages.size > 3) {
        const oldest = this.pages.keys().next().value!;
        // Existing callers may still need a pending page; its lifetime remains bounded
        // by the four active image requests and the run's disposal signal.
        this.pages.delete(oldest);
      }
    }
    return pending.value;
  }

  private async metadata(index: number): Promise<Frame> {
    for (const entry of this.pages.values()) {
      const frame = entry.ready?.find((value) => value.frame_index === index);
      if (frame) return frame;
    }
    const pending = [...this.pages].find(
      ([start, entry]) =>
        !entry.ready && start <= index && index < start + RESULT_PAGE_SIZE,
    );
    const shortBefore = [...this.pages].some(
      ([start, entry]) =>
        start <= index && entry.ready && entry.ready.length < RESULT_PAGE_SIZE,
    );
    const start = shortBefore
      ? index
      : Math.floor(index / RESULT_PAGE_SIZE) * RESULT_PAGE_SIZE;
    const frames = await (pending ? pending[1].value : this.page(start));
    const frame = frames.find((value) => value.frame_index === index);
    if (frame) return frame;
    // The byte limit can shorten a page, and a processing run can append to it.
    // Keep its existing rows and fetch only the missing range.
    const extra = await this.page(index, true);
    const found = extra.find((value) => value.frame_index === index);
    if (!found) throw new Error("This frame has not been processed yet.");
    return found;
  }

  frame(index: number): Promise<Frame> {
    if (this.disposed)
      return Promise.reject(new DOMException("Aborted", "AbortError"));
    let pending = this.images.get(index);
    if (!pending) {
      const controller = new AbortController();
      const entry: Pending<Frame> = {
        controller,
        value: this.load(index, controller.signal)
          .then((frame) => {
            entry.ready = frame;
            return frame;
          })
          .catch((error) => {
            if (this.images.get(index) === entry) this.images.delete(index);
            throw error;
          }),
      };
      this.images.set(index, entry);
      pending = entry;
    }
    if (!this.decodeImages) return pending.value;
    const entry = pending;
    return entry.value.then(async (frame) => {
      try {
        await this.decode(frame, index, entry.controller.signal);
        return frame;
      } catch (error) {
        if (this.images.get(index) === entry) {
          this.images.delete(index);
          entry.controller.abort();
          this.release(frame.image);
        }
        throw error;
      }
    });
  }

  private decode(
    frame: Frame,
    index: number,
    signal: AbortSignal,
  ): Promise<void> {
    if (this.disposed || signal.aborted)
      return Promise.reject(new DOMException("Aborted", "AbortError"));
    if (this.decoded.has(frame)) return Promise.resolve();
    const existing = this.decodePromises.get(frame);
    if (existing) return existing;
    const promise = Promise.resolve().then(async () => {
      const image = new Image();
      image.src = frame.image;
      this.decoding.set(index, signal);
      try {
        await image.decode();
        if (this.disposed || signal.aborted)
          throw new DOMException("Aborted", "AbortError");
        this.decoded.add(frame);
      } finally {
        if (this.decoding.get(index) === signal) this.decoding.delete(index);
        this.decodePromises.delete(frame);
      }
    });
    this.decodePromises.set(frame, promise);
    return promise;
  }

  private async slot(signal: AbortSignal): Promise<void> {
    while (this.active >= Math.min(4, this.capacity - 1)) {
      await new Promise<void>((resolve) => {
        const wake = () => {
          this.waiting.delete(wake);
          signal.removeEventListener("abort", wake);
          resolve();
        };
        this.waiting.add(wake);
        signal.addEventListener("abort", wake, { once: true });
      });
      if (signal.aborted || this.disposed)
        throw new DOMException("Aborted", "AbortError");
    }
    if (signal.aborted || this.disposed)
      throw new DOMException("Aborted", "AbortError");
    this.active++;
  }

  private async load(index: number, signal: AbortSignal): Promise<Frame> {
    await this.slot(signal);
    try {
      const frame = await this.metadata(index);
      if (this.disposed || signal.aborted)
        throw new DOMException("Aborted", "AbortError");
      const response = await apiFetch(frame.image, { signal });
      if (!response.ok)
        throw new Error("The recorded image could not be loaded.");
      const blob = await response.blob();
      if (this.disposed || signal.aborted)
        throw new DOMException("Aborted", "AbortError");
      const url = URL.createObjectURL(blob);
      this.urls.add(url);
      try {
        const loaded = { ...frame, image: url, live_blob: blob };
        if (this.decodeImages) await this.decode(loaded, index, signal);
        if (this.disposed || signal.aborted)
          throw new DOMException("Aborted", "AbortError");
        return loaded;
      } catch (error) {
        this.release(url);
        throw error;
      }
    } finally {
      this.active--;
      for (const wake of [...this.waiting]) wake();
    }
  }
}
