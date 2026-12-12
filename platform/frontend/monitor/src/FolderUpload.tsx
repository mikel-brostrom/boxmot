import { useEffect, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { RegisteredCamera } from "./Cameras";
import { inspectFolder, uniqueRecordingCameraId } from "./recordings.ts";
import type { FolderSelection, RecordingLimits } from "./recordings.ts";

type SavedUpload = {
  id: string;
  name: string;
  state: "uploading" | "ready";
  referenced: boolean;
  uploaded_files?: number;
  file_count?: number;
  total_bytes?: number;
};

type SequenceDraft = {
  selection: FolderSelection;
  name: string;
  id: string;
  fps: string;
  included: boolean;
  imported: boolean;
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
  onComplete,
  onClose,
}: {
  limits: RecordingLimits;
  cameraIds: string[];
  onCreated: (camera: RegisteredCamera) => void;
  onComplete: (count: number) => void;
  onClose: () => void;
}) {
  const [sequences, setSequences] = useState<SequenceDraft[]>([]);
  const [currentName, setCurrentName] = useState("");
  const [fileCount, setFileCount] = useState(0);
  const [saved, setSaved] = useState<SavedUpload[]>([]);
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
          setSaved(recordings);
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
      if (mounted.current) {
        setUnused((items) => items.filter((item) => item.id !== recordingId));
        setSaved((items) => items.filter((item) => item.id !== recordingId));
      }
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
    setSequences([]);
    setError("");
    setNotice("");
    try {
      const next = await inspectFolder(files, limits);
      if (!mounted.current || version !== selectionVersion.current) return;
      const used = new Set(cameraIds);
      setSequences(
        next.map((selection) => {
          const id = uniqueRecordingCameraId(selection.name, used);
          used.add(id);
          return {
            selection,
            id,
            name: selection.name.slice(0, 100),
            fps: String(selection.fps ?? 30),
            included: true,
            imported: false,
          };
        }),
      );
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

  const pending = sequences.filter((item) => item.included && !item.imported);
  const selectedBytes = pending.reduce(
    (total, item) => total + item.selection.totalBytes,
    0,
  );
  const storedBytes = saved.reduce(
    (total, item) => total + (item.total_bytes ?? 0),
    0,
  );
  const capacityError =
    limits.max_total_bytes !== undefined &&
    selectedBytes + storedBytes > limits.max_total_bytes
      ? "The selected sequences exceed available recording storage. Select fewer sequences, remove unused uploads, or increase the deployment's recording storage limit."
      : limits.max_recordings !== undefined &&
          pending.length + saved.length > limits.max_recordings
        ? `The deployment allows ${limits.max_recordings} saved recordings. Select fewer sequences or remove unused uploads.`
        : pending.length + cameraIds.length > 64
          ? "The camera registry allows 64 cameras, including live cameras. Select fewer sequences to fit the remaining capacity."
          : "";

  function updateSequence(directory: string, values: Partial<SequenceDraft>) {
    setSequences((items) =>
      items.map((item) =>
        item.selection.directory === directory ? { ...item, ...values } : item,
      ),
    );
  }

  async function upload() {
    if (!pending.length || job.current) return;
    if (capacityError) {
      setError(capacityError);
      return;
    }
    const used = new Set(cameraIds);
    for (const item of pending) {
      if (
        !item.name.trim() ||
        item.name.trim().length > 100 ||
        !/^[a-z0-9]([a-z0-9-]{0,18}[a-z0-9])?$/.test(item.id)
      ) {
        setError(
          `${item.selection.name}: enter a recording name and a valid camera ID (up to 20 lowercase letters, digits or hyphens).`,
        );
        return;
      }
      if (used.has(item.id)) {
        setError(
          `${item.selection.name}: this camera ID is already in use. Choose a different ID in Settings.`,
        );
        return;
      }
      used.add(item.id);
      if (
        !Number.isFinite(Number(item.fps)) ||
        Number(item.fps) <= 0 ||
        Number(item.fps) > 240
      ) {
        setError(
          `${item.selection.name}: enter a frame rate greater than 0 and no higher than 240 in Settings.`,
        );
        return;
      }
    }
    const active = { controller: new AbortController(), canceled: false };
    job.current = active;
    let completed = sequences.filter((item) => item.imported).length;
    let recordingId: string | null = null;
    let cameraCreated = false;
    let current = "";
    setPhase("uploading");
    setUploaded(0);
    setFileCount(
      pending.reduce((total, item) => total + item.selection.files.length, 0),
    );
    setError("");
    setNotice("");
    const checkCanceled = () => {
      if (active.canceled)
        throw new DOMException("Upload canceled.", "AbortError");
    };
    try {
      for (const item of pending) {
        recordingId = null;
        cameraCreated = false;
        checkCanceled();
        current = item.name.trim();
        if (mounted.current) {
          setCurrentName(current);
          setPhase("uploading");
        }
        // Finish allocation even after cancellation so its ID is available for cleanup.
        const result = await uploadRequest<{ recording: { id: string } }>(
          "/api/recordings",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              name: current,
              fps: Number(item.fps),
              files: item.selection.files.map(({ path, file }) => ({
                path,
                size: file.size,
              })),
            }),
          },
        );
        recordingId = result.recording.id;
        checkCanceled();
        for (const [index, { file }] of item.selection.files.entries()) {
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
          if (mounted.current) setUploaded((count) => count + 1);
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
        // Registration is durable; wait for its response even if the user cancels.
        const resultCamera = await uploadRequest<{ camera: RegisteredCamera }>(
          "/api/registry/cameras",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              id: item.id,
              name: current,
              location: "",
              source_type: "recording",
              recording_id: recordingId,
              enabled: false,
            }),
          },
        );
        cameraCreated = true;
        completed++;
        if (mounted.current) {
          updateSequence(item.selection.directory, { imported: true });
          onCreated(resultCamera.camera);
        }
      }
      if (mounted.current) onComplete(completed);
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
        const retained = completed
          ? ` ${completed} recording${completed === 1 ? " was" : "s were"} added and kept. Upload again to import the remaining selections.`
          : "";
        if (active.canceled && !cleanupFailed)
          setNotice(
            completed
              ? `Upload canceled.${retained}`
              : "Upload canceled. No camera was added.",
          );
        else
          setError(
            `${active.canceled ? "Upload canceled." : `${current}: ${reason instanceof Error ? reason.message : "Upload failed."}`}${retained}${cleanupFailed ? " The unused upload could not be removed. Use Unused uploads when the connection is restored." : ""}`,
          );
      }
    } finally {
      job.current = null;
      if (mounted.current) {
        setPhase("idle");
        setListRefresh((value) => value + 1);
      }
    }
  }

  return (
    <section
      className="cal-panel folder-upload"
      aria-label="Load a recording folder"
    >
      <h2>Load folder</h2>
      <p>
        Choose a full MOT17 dataset, a train or test folder, or one image
        sequence. Each sequence becomes a separate recorded camera. JPEG and PNG
        frames are uploaded; annotation files are ignored.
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
        noValidate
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
        {sequences.length > 0 && (
          <>
            <p>
              {sequences.length} sequence{sequences.length === 1 ? "" : "s"}{" "}
              found · {pending.length} to import ·{" "}
              {(selectedBytes / 1024 / 1024).toFixed(1)} MB
            </p>
            {sequences.length > 1 && (
              <p className="muted">
                Select the sequences to import. MOT detector variants are listed
                separately; choose one variant per scene if you only need one
                copy.
              </p>
            )}
            {capacityError && (
              <p className="notice error" role="alert">
                {capacityError}
              </p>
            )}
            <div
              className={
                sequences.length > 1 ? "recording-sequences" : undefined
              }
            >
              {sequences.map((item) => {
                const settings = (
                  <>
                    <div className="cal-fields">
                      <label>
                        Recording name
                        <input
                          value={item.name}
                          onChange={(event) =>
                            updateSequence(item.selection.directory, {
                              name: event.target.value,
                            })
                          }
                          maxLength={100}
                        />
                      </label>
                      <label>
                        Camera ID
                        <input
                          value={item.id}
                          onChange={(event) =>
                            updateSequence(item.selection.directory, {
                              id: event.target.value,
                            })
                          }
                          maxLength={20}
                        />
                      </label>
                      <label>
                        Frames per second
                        <input
                          type="number"
                          value={item.fps}
                          min="0.01"
                          max="240"
                          step="any"
                          onChange={(event) =>
                            updateSequence(item.selection.directory, {
                              fps: event.target.value,
                            })
                          }
                          disabled={item.selection.fps !== null}
                        />
                      </label>
                    </div>
                    <p className="muted">
                      {item.selection.fps === null
                        ? "No seqinfo.ini found. Enter the original frame rate so dwell times are correct."
                        : "Frame rate read from seqinfo.ini."}
                    </p>
                  </>
                );
                return (
                  <fieldset
                    className="recording-sequence"
                    key={item.selection.directory}
                    disabled={busy || item.imported}
                  >
                    <legend>{item.selection.name}</legend>
                    {sequences.length > 1 && (
                      <label className="recording-include">
                        <input
                          type="checkbox"
                          aria-label={`Import ${item.selection.name}`}
                          checked={item.included}
                          onChange={(event) =>
                            updateSequence(item.selection.directory, {
                              included: event.target.checked,
                            })
                          }
                        />
                        {item.imported ? "Imported" : "Include"}
                      </label>
                    )}
                    <p className="muted recording-path">
                      {item.selection.directory}
                    </p>
                    <p>
                      {item.selection.frameCount.toLocaleString()} frames ·{" "}
                      {(item.selection.totalBytes / 1024 / 1024).toFixed(1)} MB
                      · {item.fps} FPS
                    </p>
                    <fieldset
                      className="recording-settings"
                      disabled={!item.included}
                    >
                      {sequences.length > 1 ? (
                        <details>
                          <summary>Settings</summary>
                          {settings}
                        </details>
                      ) : (
                        settings
                      )}
                    </fieldset>
                  </fieldset>
                );
              })}
            </div>
            {busy && phase !== "reading" && (
              <div role="status">
                <p>
                  {phase === "canceling"
                    ? "Canceling upload…"
                    : phase === "registering"
                      ? `Adding ${currentName} to Cameras…`
                      : `${currentName}: uploading ${uploaded} of ${fileCount} files…`}
                </p>
                <progress
                  aria-label="Folder upload progress"
                  value={uploaded}
                  max={fileCount}
                />
              </div>
            )}
          </>
        )}
        <div className="cal-actions">
          <button
            className="button primary"
            disabled={busy || !pending.length || Boolean(capacityError)}
          >
            Upload folder
          </button>
          {phase === "uploading" ||
          phase === "registering" ||
          phase === "canceling" ? (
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
