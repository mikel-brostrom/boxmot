import { apiFetch } from "./auth.ts";
import type { Frame, Track } from "./domain.ts";

const MAX_ENVELOPE_BYTES = 16 * 1024 * 1024;
const MAX_METADATA_BYTES = 1024 * 1024;

/** Decode one atomic image/overlay response, rejecting incomplete envelopes. */
export function decodeLiveFrame(buffer: ArrayBuffer, cameraId: string): Frame {
  if (buffer.byteLength < 8 || buffer.byteLength > MAX_ENVELOPE_BYTES)
    throw new Error("Invalid live frame size.");
  const length = new DataView(buffer).getUint32(0, false);
  if (!length || length > MAX_METADATA_BYTES || length + 6 >= buffer.byteLength)
    throw new Error("Invalid live frame metadata length.");
  const frame = JSON.parse(
    new TextDecoder("utf-8", { fatal: true }).decode(
      new Uint8Array(buffer, 4, length),
    ),
  );
  const finite = (value: unknown) =>
    typeof value === "number" && Number.isFinite(value);
  const validTrack = (track: Track) =>
    track &&
    Number.isInteger(track.track_id) &&
    Number.isInteger(track.class_id) &&
    finite(track.score) &&
    ["aabb", "obb"].includes(track.geometry_mode) &&
    Array.isArray(track.geometry) &&
    track.geometry.length === (track.geometry_mode === "obb" ? 5 : 4) &&
    track.geometry.every(finite);
  if (
    !frame ||
    frame.camera_id !== cameraId ||
    typeof frame.id !== "string" ||
    !frame.id ||
    typeof frame.session_id !== "string" ||
    !frame.session_id ||
    !Number.isInteger(frame.generation) ||
    !Number.isInteger(frame.frame_index) ||
    typeof frame.sample_id !== "string" ||
    typeof frame.timestamp_source !== "string" ||
    !finite(frame.timestamp_s) ||
    !finite(frame.captured_at_unix_s) ||
    !Number.isInteger(frame.width) ||
    frame.width <= 0 ||
    !Number.isInteger(frame.height) ||
    frame.height <= 0 ||
    !Array.isArray(frame.tracks) ||
    !frame.tracks.every(validTrack)
  )
    throw new Error("Invalid live frame metadata.");
  const jpeg = new Uint8Array(buffer, length + 4);
  if (
    jpeg[0] !== 0xff ||
    jpeg[1] !== 0xd8 ||
    jpeg.at(-2) !== 0xff ||
    jpeg.at(-1) !== 0xd9
  )
    throw new Error("Incomplete live image.");
  const blob = new Blob([jpeg], { type: "image/jpeg" });
  return { ...frame, image: URL.createObjectURL(blob), live_blob: blob };
}

/** Fetch at most one bounded frame; 204 leaves the current image unchanged. */
export async function fetchLiveFrame(
  cameraId: string,
  after: string,
  signal: AbortSignal,
): Promise<Frame | null> {
  const query = after ? `?after=${encodeURIComponent(after)}` : "";
  const response = await apiFetch(
    `/api/cameras/${encodeURIComponent(cameraId)}/live${query}`,
    {
      signal,
      cache: "no-store",
      redirect: "error",
    },
  );
  if (response.status === 204) return null;
  if (
    !response.ok ||
    response.headers.get("content-type")?.split(";")[0] !==
      "application/octet-stream"
  )
    throw new Error("Live preview is unavailable.");
  const reader = response.body?.getReader();
  if (!reader) throw new Error("Missing live frame.");
  const chunks: Uint8Array[] = [];
  let length = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      length += value.byteLength;
      if (length > MAX_ENVELOPE_BYTES)
        throw new Error("Live frame exceeds size limit.");
      chunks.push(value);
    }
  } finally {
    await reader.cancel();
  }
  signal.throwIfAborted();
  const bytes = new Uint8Array(length);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return decodeLiveFrame(bytes.buffer, cameraId);
}

/** Each view owns its URL, while the browser shares immutable JPEG bytes. */
export function retainFrame(frame: Frame): Frame {
  return frame.live_blob
    ? { ...frame, image: URL.createObjectURL(frame.live_blob) }
    : frame;
}

export function releaseFrame(frame: Frame | null): void {
  if (frame?.live_blob) URL.revokeObjectURL(frame.image);
}

/** WHEP signaling and session cleanup must remain on the dashboard origin. */
export function sameOriginUrl(value: string, base: string): string {
  const url = new URL(value, base);
  if (
    url.origin !== new URL(base).origin ||
    url.username ||
    url.password ||
    !["http:", "https:"].includes(url.protocol)
  )
    throw new Error("Live video requires a same-origin endpoint.");
  return url.href;
}

/** Non-trickle WHEP connection. Aborting closes both the peer and server session. */
export async function connectWhep(
  video: HTMLVideoElement,
  endpoint: string,
  signal: AbortSignal,
  onState: (state: RTCPeerConnectionState) => void,
): Promise<() => void> {
  const url = sameOriginUrl(endpoint, window.location.href);
  signal.throwIfAborted();
  const peer = new RTCPeerConnection({ iceServers: [] });
  let session: string | null = null;
  let closed = false;
  const removeSession = () => {
    if (!session) return;
    const target = session;
    session = null;
    void apiFetch(target, {
      method: "DELETE",
      credentials: "same-origin",
      redirect: "error",
      signal: AbortSignal.timeout(3000),
      keepalive: true,
    }).catch(() => undefined);
  };
  const close = () => {
    closed = true;
    peer.close();
    video.srcObject = null;
    removeSession();
    signal.removeEventListener("abort", close);
  };
  signal.addEventListener("abort", close, { once: true });
  peer.ontrack = (event) => {
    if (!closed) {
      video.srcObject = event.streams[0] || new MediaStream([event.track]);
      void video.play().catch(() => undefined);
    }
  };
  peer.onconnectionstatechange = () => {
    if (!closed) onState(peer.connectionState);
  };
  try {
    peer.addTransceiver("video", { direction: "recvonly" });
    await peer.setLocalDescription(await peer.createOffer());
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(
        () => finish(new Error("Video negotiation timed out.")),
        10000,
      );
      const changed = () => {
        if (peer.iceGatheringState === "complete") finish();
      };
      const aborted = () => finish(new DOMException("Aborted", "AbortError"));
      function finish(error?: Error) {
        clearTimeout(timer);
        peer.removeEventListener("icegatheringstatechange", changed);
        signal.removeEventListener("abort", aborted);
        error ? reject(error) : resolve();
      }
      peer.addEventListener("icegatheringstatechange", changed);
      signal.addEventListener("abort", aborted, { once: true });
      if (signal.aborted) aborted();
      else changed();
    });
    signal.throwIfAborted();
    const response = await apiFetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/sdp" },
      body: peer.localDescription!.sdp,
      signal,
      redirect: "error",
      credentials: "same-origin",
    });
    const location = response.headers.get("location");
    if (location) session = sameOriginUrl(location, url);
    if (!response.ok || !session)
      throw new Error("Video session was rejected.");
    if (closed) {
      removeSession();
      signal.throwIfAborted();
    }
    await peer.setRemoteDescription({
      type: "answer",
      sdp: await response.text(),
    });
    signal.throwIfAborted();
    return close;
  } catch (error) {
    close();
    throw error;
  }
}
