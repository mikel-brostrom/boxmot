import { useEffect, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { RegisteredCamera } from "./Cameras";
import { uniqueRecordingCameraId } from "./recordings.ts";

type Sequence = {
  sequence_id: string;
  split: string;
  frame_count: number;
  fps: number | null;
  available?: boolean;
  error?: string;
};
type Build = {
  build_id: string;
  experiment: string;
  dataset: string;
  has_embeddings: boolean;
  sequences: Sequence[];
  available?: boolean;
  error?: string;
};

async function request<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await apiFetch(path, {
    method: body === undefined ? "GET" : "POST",
    cache: "no-store",
    signal,
    ...(body === undefined
      ? {}
      : {
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok)
    throw new Error(result.error || "Materialization storage is unavailable.");
  return result as T;
}

/** Register cached perception as stopped recordings for the normal rules and playback workflow. */
export function MaterializationImport({
  cameraIds,
  onCreated,
  onComplete,
  onClose,
}: {
  cameraIds: string[];
  onCreated: (camera: RegisteredCamera) => void;
  onComplete: (count: number) => void;
  onClose: () => void;
}) {
  const [builds, setBuilds] = useState<Build[]>([]);
  const [buildId, setBuildId] = useState("");
  const [selected, setSelected] = useState<string[]>([]);
  const [added, setAdded] = useState<string[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [current, setCurrent] = useState("");
  // Keep the copied source if camera registration fails, allowing retry without recopying.
  const sources = useRef(new Map<string, string>());
  const active = useRef(true);
  useEffect(() => {
    active.current = true;
    const controller = new AbortController();
    void request<{ builds: Build[] }>(
      "/api/materializations",
      undefined,
      controller.signal,
    )
      .then(({ builds: next }) => {
        if (!controller.signal.aborted) {
          setBuilds(next);
          setBuildId(
            next.find((item) => item.available !== false)?.build_id ||
              next[0]?.build_id ||
              "",
          );
        }
      })
      .catch((reason) => {
        if (!controller.signal.aborted)
          setError(
            reason instanceof Error ? reason.message : "Could not load builds.",
          );
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => {
      active.current = false;
      controller.abort();
    };
  }, []);
  const build = builds.find((item) => item.build_id === buildId);
  const keyOf = (sequence: Sequence) =>
    `${buildId}:${sequence.split}:${sequence.sequence_id}`;

  async function add() {
    if (!build || busy) return;
    setBusy(true);
    setError("");
    setProgress(0);
    const used = new Set(cameraIds);
    let completed = 0;
    try {
      for (const sequence of build.sequences.filter((item) =>
        selected.includes(keyOf(item)),
      )) {
        if (!active.current) break;
        const key = keyOf(sequence);
        setCurrent(sequence.sequence_id);
        let recordingId = sources.current.get(key);
        if (!recordingId) {
          const result = await request<{ recording: { id: string } }>(
            `/api/materializations/${encodeURIComponent(buildId)}/recordings`,
            { sequence_id: sequence.sequence_id, split: sequence.split },
          );
          recordingId = result.recording.id;
          sources.current.set(key, recordingId);
        }
        if (!active.current) break;
        const id = uniqueRecordingCameraId(
          `${sequence.sequence_id}-cached`,
          used,
        );
        const { camera } = await request<{ camera: RegisteredCamera }>(
          "/api/registry/cameras",
          {
            id,
            name: `${sequence.sequence_id} (cached)`.slice(0, 100),
            source_type: "recording",
            recording_id: recordingId,
            enabled: false,
          },
        );
        used.add(id);
        completed += 1;
        if (active.current) {
          onCreated(camera);
          setAdded((items) => [...items, key]);
          setSelected((items) => items.filter((item) => item !== key));
          setProgress(completed);
        }
      }
      if (active.current && completed) onComplete(completed);
    } catch (reason) {
      if (active.current)
        setError(
          reason instanceof Error
            ? reason.message
            : "Could not add materialized recording.",
        );
    } finally {
      if (active.current) setBusy(false);
    }
  }

  return (
    <section className="cal-panel" aria-label="Use materialization">
      <h2>Use materialization</h2>
      <p>
        Reuse saved detections and embeddings. Choose sequences, add rules, then
        process and play the tracking results in Live view.
      </p>
      {loading && <p role="status">Loading available builds…</p>}
      {error && (
        <p className="notice error" role="alert">
          {error}
        </p>
      )}
      {!loading && !builds.length && !error && (
        <p>
          No published builds are available. Add a materialization and its
          source dataset to the configured storage.
        </p>
      )}
      {build && (
        <>
          <label>
            Materialized build
            <select
              value={buildId}
              disabled={busy}
              onChange={(event) => {
                setBuildId(event.target.value);
                setSelected([]);
                setError("");
              }}
            >
              {builds.map((item) => (
                <option key={item.build_id} value={item.build_id}>
                  {item.experiment || item.dataset || "Unavailable build"} ·{" "}
                  {item.build_id.slice(0, 12)} ·{" "}
                  {item.has_embeddings
                    ? "Detections + embeddings"
                    : "Detections"}
                </option>
              ))}
            </select>
          </label>
          {build.available === false && (
            <p className="notice error" role="alert">
              {build.error ||
                "This build is incomplete or invalid. Repair the mounted build before importing it."}
            </p>
          )}
          <p>
            Source images are verified and copied for playback. Processing uses
            this build’s perception settings; the configured tracker and rules
            run on the cached results.
          </p>
          <fieldset disabled={busy || build.available === false}>
            <legend>Sequences</legend>
            <button
              type="button"
              className="button"
              onClick={() =>
                setSelected(
                  build.sequences
                    .filter((sequence) => sequence.available !== false)
                    .map(keyOf)
                    .filter((key) => !added.includes(key)),
                )
              }
            >
              Select all
            </button>
            {build.sequences.map((sequence) => {
              const key = keyOf(sequence);
              return (
                <label key={key} className="materialization-sequence">
                  <input
                    type="checkbox"
                    checked={selected.includes(key)}
                    disabled={
                      added.includes(key) || sequence.available === false
                    }
                    onChange={(event) =>
                      setSelected((items) =>
                        event.target.checked
                          ? [...items, key]
                          : items.filter((item) => item !== key),
                      )
                    }
                  />
                  <span>
                    {sequence.sequence_id} · {sequence.split} ·{" "}
                    {sequence.frame_count.toLocaleString()} frames ·{" "}
                    {sequence.fps === null
                      ? "Unknown"
                      : sequence.fps.toFixed(2).replace(/\.00$/, "")}{" "}
                    FPS
                    {added.includes(key) ? " · Added" : ""}
                    {sequence.error && <small>{sequence.error}</small>}
                  </span>
                </label>
              );
            })}
          </fieldset>
          {busy && (
            <div role="status">
              <p>Verifying and adding {current}…</p>
              <progress
                aria-label="Materialization import progress"
                value={progress}
                max={progress + selected.length || 1}
              />
              <p>
                {progress} sequence{progress === 1 ? "" : "s"} added. Large
                builds can take a few minutes to verify.
              </p>
            </div>
          )}
        </>
      )}
      <div className="cal-actions">
        <button
          className="button"
          disabled={busy || !selected.length}
          onClick={() => void add()}
        >
          Add selected recordings
        </button>
        <button className="button" disabled={busy} onClick={onClose}>
          Close
        </button>
      </div>
    </section>
  );
}
