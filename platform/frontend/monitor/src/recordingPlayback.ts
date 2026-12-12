import { apiFetch } from "./auth.ts";
import type { Frame } from "./domain";
import { recordingWindow } from "./recordingTiming";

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
  readonly capacity: number;

  constructor(
    private camera: string,
    private run: string,
    width: number,
    height: number,
  ) {
    this.capacity = recordingWindow(width, height);
  }

  pin(index: number): void {
    this.displayed = index;
  }

  ready(index: number): Frame | undefined {
    return this.images.get(index)?.ready;
  }

  /** Cancel obsolete seeks and fill a bounded forward window without blocking playback. */
  prefetch(index: number, count: number): void {
    // Fetch the next result page before its first image enters the smaller image window.
    // Remember the attempt even if short pages evict it; missing rows still load on demand.
    const ahead = (Math.floor(index / RESULT_PAGE_SIZE) + 1) * RESULT_PAGE_SIZE;
    if (ahead < count && this.aheadPage !== ahead) {
      this.aheadPage = ahead;
      void this.page(ahead).catch(() => undefined);
    }
    const slots =
      this.capacity -
      (this.displayed !== null && this.displayed !== index ? 1 : 0);
    const end = Math.min(count, index + slots);
    for (const [key, entry] of this.images) {
      if (key !== this.displayed && (key < index || key >= end)) {
        this.images.delete(key);
        entry.controller.abort();
        void entry.value
          .then((frame) => this.release(frame.image))
          .catch(() => undefined);
      }
    }
    for (let next = index; next < end; next++)
      void this.frame(next).catch(() => undefined);
  }

  /** Wait for a contiguous initial lead before starting or resuming the media clock. */
  async prepare(index: number, count: number, lead: number): Promise<void> {
    this.prefetch(index, count);
    const slots =
      this.capacity -
      (this.displayed !== null && this.displayed !== index ? 1 : 0);
    const end = Math.min(count, index + Math.min(lead + 1, slots));
    await Promise.all(
      Array.from({ length: end - index }, (_, offset) =>
        this.frame(index + offset),
      ),
    );
  }

  dispose(): void {
    this.disposed = true;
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
    return pending.value;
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
        const image = new Image();
        image.src = url;
        await image.decode();
        if (this.disposed || signal.aborted)
          throw new DOMException("Aborted", "AbortError");
        return { ...frame, image: url, live_blob: blob };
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
