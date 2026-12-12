import { useEffect, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { RegisteredCamera } from "./Cameras";
import { inspectFolder, recordingCameraId } from "./recordings.ts";
import type { FolderSelection, RecordingLimits } from "./recordings.ts";

type SavedUpload = {
  id: string;
  name: string;
  state: "uploading" | "ready";
  referenced: boolean;
  uploaded_files?: number;
  file_count?: number;
};

async function uploadRequest<T>(
  path: string,
  options: RequestInit,
): Promise<T> {
  const response = await apiFetch(path, options);
  const result = await response.json().catch(() => ({}));
  if (!response.ok)
    throw new Error(
      result.error || "The folder could not be uploaded. Try again.",
    );
  return result as T;
}

/** Upload browser-selected frames and register a stopped source ready for rules. */
export function FolderUpload({
  limits,
  cameraIds,
  onCreated,
  onClose,
}: {
  limits: RecordingLimits;
  cameraIds: string[];
  onCreated: (camera: RegisteredCamera) => void;
  onClose: () => void;
}) {
  const [selection, setSelection] = useState<FolderSelection | null>(null);
  const [name, setName] = useState("");
  const [id, setId] = useState("");
  const [fps, setFps] = useState("30");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [phase, setPhase] = useState<
    "idle" | "reading" | "uploading" | "registering" | "canceling"
  >("idle");
  const [uploaded, setUploaded] = useState(0);
  const [unused, setUnused] = useState<SavedUpload[]>([]);
  const [listError, setListError] = useState("");
  const [listRefresh, setListRefresh] = useState(0);
  const [removing, setRemoving] = useState("");
  const mounted = useRef(true);
  const selectionVersion = useRef(0);
  const job = useRef<{ controller: AbortController; canceled: boolean } | null>(
    null,
  );
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      if (job.current) {
        job.current.canceled = true;
        job.current.controller.abort();
      }
    };
  }, []);
  const busy = phase !== "idle";
  useEffect(() => {
    const controller = new AbortController();
    void uploadRequest<{ recordings: SavedUpload[] }>("/api/recordings", {
      signal: controller.signal,
      cache: "no-store",
    })
      .then(({ recordings }) => {
        if (!controller.signal.aborted) {
          setUnused(
            recordings.filter(
              (item) =>
                !item.referenced &&
                (item.state === "uploading" || item.referenced === false),
            ),
          );
          setListError("");
        }
      })
      .catch(() => {
        if (!controller.signal.aborted)
          setListError("Could not check for unused uploads.");
      });
    return () => controller.abort();
  }, [listRefresh]);

  async function removeUpload(recordingId: string) {
    setRemoving(recordingId);
    setListError("");
    try {
      await uploadRequest(
        `/api/recordings/${encodeURIComponent(recordingId)}`,
        { method: "DELETE" },
      );
      if (mounted.current)
        setUnused((items) => items.filter((item) => item.id !== recordingId));
    } catch (reason) {
      if (mounted.current)
        setListError(
          reason instanceof Error
            ? reason.message
            : "Could not remove the upload.",
        );
    } finally {
      if (mounted.current) setRemoving("");
    }
  }

  async function choose(files: File[]) {
    const version = ++selectionVersion.current;
    setPhase("reading");
    setSelection(null);
    setError("");
    setNotice("");
    try {
      const next = await inspectFolder(files, limits);
      if (!mounted.current || version !== selectionVersion.current) return;
      setSelection(next);
      setName(next.name);
      setId(recordingCameraId(next.name));
      setFps(String(next.fps ?? 30));
    } catch (reason) {
      if (mounted.current && version === selectionVersion.current)
        setError(
          reason instanceof Error
            ? reason.message
            : "Could not read the selected folder.",
        );
    } finally {
      if (mounted.current && version === selectionVersion.current)
        setPhase("idle");
    }
  }

  async function upload() {
    if (!selection || job.current) return;
    if (cameraIds.includes(id)) {
      setError("This camera ID is already in use. Choose a different ID.");
      return;
    }
    const active = { controller: new AbortController(), canceled: false };
    job.current = active;
    let recordingId: string | null = null;
    let cameraCreated = false;
    setPhase("uploading");
    setUploaded(0);
    setError("");
    setNotice("");
    const checkCanceled = () => {
      if (active.canceled)
        throw new DOMException("Upload canceled.", "AbortError");
    };
    try {
      // Let allocation finish even after cancellation, so its ID can be removed.
      const result = await uploadRequest<{ recording: { id: string } }>(
        "/api/recordings",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: name.trim(),
            fps: Number(fps),
            files: selection.files.map(({ path, file }) => ({
              path,
              size: file.size,
            })),
          }),
        },
      );
      recordingId = result.recording.id;
      checkCanceled();
      for (const [index, { file }] of selection.files.entries()) {
        await uploadRequest(
          `/api/recordings/${encodeURIComponent(recordingId)}/files/${index}`,
          {
            method: "POST",
            headers: { "Content-Type": "application/octet-stream" },
            body: file,
            signal: active.controller.signal,
          },
        );
        checkCanceled();
        if (mounted.current) setUploaded(index + 1);
      }
      await uploadRequest(
        `/api/recordings/${encodeURIComponent(recordingId)}/complete`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: "{}",
          signal: active.controller.signal,
        },
      );
      checkCanceled();
      if (mounted.current) setPhase("registering");
      // Registration is the final durable operation; do not interrupt its response.
      const resultCamera = await uploadRequest<{ camera: RegisteredCamera }>(
        "/api/registry/cameras",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            id,
            name: name.trim(),
            location: "",
            source_type: "recording",
            recording_id: recordingId,
            enabled: false,
          }),
        },
      );
      cameraCreated = true;
      if (mounted.current) onCreated(resultCamera.camera);
    } catch (reason) {
      let cleanupFailed = false;
      if (recordingId && !cameraCreated) {
        try {
          await uploadRequest(
            `/api/recordings/${encodeURIComponent(recordingId)}`,
            { method: "DELETE" },
          );
        } catch {
          cleanupFailed = true;
        }
      }
      if (mounted.current) {
        if (active.canceled && !cleanupFailed)
          setNotice("Upload canceled. No camera was added.");
        else
          setError(
            `${active.canceled ? "Upload canceled." : reason instanceof Error ? reason.message : "Upload failed."}${cleanupFailed ? " The incomplete recording could not be removed. Try again when the connection is restored." : ""}`,
          );
      }
    } finally {
      job.current = null;
      if (mounted.current) setPhase("idle");
    }
  }

  return (
    <section
      className="cal-panel folder-upload"
      aria-label="Load a recording folder"
    >
      <h2>Load folder</h2>
      <p>
        Choose one image sequence from your computer: a folder of JPEG or PNG
        frames, or a MOT sequence containing img1 and seqinfo.ini. Annotation
        files are ignored.
      </p>
      <p className="muted">
        The platform saves a copy. Set up rules before starting the replay; each
        frame is processed once, in filename order.
      </p>
      {error && (
        <p className="notice error" role="alert">
          {error}
        </p>
      )}
      {notice && <p role="status">{notice}</p>}
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void upload();
        }}
      >
        <label>
          Recording folder
          <input
            type="file"
            {...{ webkitdirectory: "", directory: "" }}
            multiple
            disabled={busy}
            onChange={(event) => {
              if (event.target.files?.length)
                void choose(Array.from(event.target.files));
            }}
          />
        </label>
        {phase === "reading" && <p role="status">Reading folder…</p>}
        {selection && (
          <>
            <p>
              {selection.frameCount.toLocaleString()} frames ·{" "}
              {(selection.totalBytes / 1024 / 1024).toFixed(1)} MB
            </p>
            <div className="cal-fields">
              <label>
                Recording name
                <input
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  disabled={busy}
                  maxLength={100}
                  required
                />
              </label>
              <label>
                Camera ID
                <input
                  value={id}
                  onChange={(event) => setId(event.target.value)}
                  disabled={busy}
                  pattern="[a-z0-9]([a-z0-9-]{0,18}[a-z0-9])?"
                  maxLength={20}
                  required
                />
              </label>
              <label>
                Frames per second
                <input
                  type="number"
                  value={fps}
                  min="0.01"
                  max="240"
                  step="any"
                  onChange={(event) => setFps(event.target.value)}
                  disabled={busy || selection.fps !== null}
                  required
                />
              </label>
            </div>
            <p className="muted">
              {selection.fps === null
                ? "No seqinfo.ini found. Enter the original frame rate so dwell times are correct."
                : "Frame rate read from seqinfo.ini."}
            </p>
            {busy && phase !== "reading" && (
              <div role="status">
                <p>
                  {phase === "canceling"
                    ? "Canceling upload…"
                    : phase === "registering"
                      ? "Adding recording to Cameras…"
                      : `Uploading ${uploaded} of ${selection.files.length} files…`}
                </p>
                <progress
                  aria-label="Folder upload progress"
                  value={uploaded}
                  max={selection.files.length}
                />
              </div>
            )}
          </>
        )}
        <div className="cal-actions">
          <button className="button primary" disabled={busy || !selection}>
            Upload folder
          </button>
          {phase === "uploading" || phase === "canceling" ? (
            <button
              className="button"
              type="button"
              disabled={phase === "canceling"}
              onClick={() => {
                if (job.current) {
                  job.current.canceled = true;
                  job.current.controller.abort();
                  setPhase("canceling");
                }
              }}
            >
              Cancel upload
            </button>
          ) : (
            <button
              className="button"
              type="button"
              disabled={busy}
              onClick={onClose}
            >
              Close
            </button>
          )}
        </div>
      </form>
      {(unused.length > 0 || listError) && (
        <section aria-label="Unused uploads">
          <h3>Unused uploads</h3>
          <p className="muted">
            These uploads are not assigned to a camera. Remove an unused copy,
            then choose the folder again to upload it.
          </p>
          {listError && <p role="alert">{listError}</p>}
          {unused.map((item) => (
            <div className="cal-actions" key={item.id}>
              <span>
                {item.name} ·{" "}
                {item.state === "ready"
                  ? "Ready · not assigned to a camera"
                  : `${item.uploaded_files} / ${item.file_count} files`}
              </span>
              <button
                type="button"
                className="button"
                disabled={busy || Boolean(removing)}
                onClick={() => void removeUpload(item.id)}
                aria-label={`Remove upload ${item.name}`}
              >
                {removing === item.id ? "Removing…" : "Remove upload"}
              </button>
            </div>
          ))}
          <button
            type="button"
            className="button"
            disabled={busy || Boolean(removing)}
            onClick={() => setListRefresh((value) => value + 1)}
          >
            Refresh uploads
          </button>
        </section>
      )}
    </section>
  );
}
