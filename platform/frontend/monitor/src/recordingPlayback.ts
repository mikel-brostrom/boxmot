import { apiFetch } from "./auth.ts";
import type { Frame } from "./domain";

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

type Pending<T> = { value: Promise<T>; controller: AbortController };

/** A bounded cache belonging to one run; eviction also cancels pending requests. */
export class RecordingBuffer {
  private pages = new Map<number, Pending<Frame[]>>();
  private images = new Map<number, Pending<Frame>>();
  private urls = new Set<string>();
  private disposed = false;
  private displayed: number | null = null;

  constructor(
    private camera: string,
    private run: string,
  ) {}

  pin(index: number): void {
    this.displayed = index;
  }

  dispose(): void {
    this.disposed = true;
    for (const entry of [...this.pages.values(), ...this.images.values()])
      entry.controller.abort();
    for (const url of this.urls) URL.revokeObjectURL(url);
    this.urls.clear();
    this.pages.clear();
    this.images.clear();
  }

  private page(index: number, exact = false): Promise<Frame[]> {
    const start = exact
      ? index
      : Math.floor(index / RESULT_PAGE_SIZE) * RESULT_PAGE_SIZE;
    let pending = this.pages.get(start);
    if (!pending) {
      const controller = new AbortController();
      const entry: Pending<Frame[]> = {
        controller,
        value: recordingRequest<{ frames: Frame[] }>(
          `/api/cameras/${encodeURIComponent(this.camera)}/recording-runs/${encodeURIComponent(this.run)}/frames?start=${start}&limit=${RESULT_PAGE_SIZE}`,
          controller.signal,
        )
          .then(({ frames }) => {
            // Retry incomplete pages as processing appends more results.
            if (
              frames.length < RESULT_PAGE_SIZE &&
              this.pages.get(start) === entry
            )
              this.pages.delete(start);
            return frames;
          })
          .catch((error) => {
            if (this.pages.get(start) === entry) this.pages.delete(start);
            throw error;
          }),
      };
      this.pages.set(start, entry);
      pending = entry;
      while (this.pages.size > 3) {
        const oldest = this.pages.keys().next().value!;
        this.pages.get(oldest)!.controller.abort();
        this.pages.delete(oldest);
      }
    }
    return pending.value;
  }

  async frame(index: number): Promise<Frame> {
    let pending = this.images.get(index);
    if (!pending) {
      const controller = new AbortController();
      const entry: Pending<Frame> = {
        controller,
        value: this.load(index, controller.signal).catch((error) => {
          if (this.images.get(index) === entry) this.images.delete(index);
          throw error;
        }),
      };
      this.images.set(index, entry);
      pending = entry;
      // Keep the displayed image while a seek loads or fails; never show mismatched boxes.
      while (this.images.size > 4) {
        const oldest = [...this.images.keys()].find(
          (key) => key !== this.displayed,
        )!;
        const old = this.images.get(oldest)!;
        this.images.delete(oldest);
        old.controller.abort();
        void old.value
          .then((frame) => {
            this.urls.delete(frame.image);
            URL.revokeObjectURL(frame.image);
          })
          .catch(() => undefined);
      }
    }
    return pending.value;
  }

  private async load(index: number, signal: AbortSignal): Promise<Frame> {
    const frames = await this.page(index);
    // Large result frames may make the server return a shorter page.
    const frame =
      frames.find((value) => value.frame_index === index) ??
      (await this.page(index, true)).find(
        (value) => value.frame_index === index,
      );
    if (!frame) throw new Error("This frame has not been processed yet.");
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
      this.urls.delete(url);
      URL.revokeObjectURL(url);
      throw error;
    }
  }
}
