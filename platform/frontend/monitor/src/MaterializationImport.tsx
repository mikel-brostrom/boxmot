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
  recording_id?: string | null;
  camera_ids?: string[];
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
type SequenceStatistics = Sequence & {
  detection_count: number;
  mean_detections_per_frame: number;
  empty_frame_count: number;
  max_detections_per_frame: number;
  duration_s: number | null;
  width: number;
  height: number;
};
type BuildStatistics = {
  build_id: string;
  created_at: string;
  frame_count: number;
  detection_count: number;
  embedding_count: number;
  embedding_dimension: number | null;
  cache_size_bytes: number;
  artifact_sizes: {
    samples: number;
    detections: number;
    embeddings: number;
    masks: number;
  };
  mean_detections_per_frame: number;
  empty_frame_count: number;
  max_detections_per_frame: number;
  detector: string | null;
  reid: string | null;
  sequences: SequenceStatistics[];
};

const number = (value: number, precision = 0) =>
  value.toLocaleString(undefined, { maximumFractionDigits: precision });
const fps = (value: number | null) =>
  value === null ? "Unknown" : number(value, 2);

function bytes(value: number): string {
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  const unit = Math.min(
    units.length - 1,
    Math.floor(Math.log(Math.max(1, value)) / Math.log(1024)),
  );
  return `${number(value / 1024 ** unit, 1)} ${units[unit]}`;
}

function duration(seconds: number | null): string {
  if (seconds === null) return "Duration unavailable";
  if (seconds < 60) return `${number(seconds, 1)} s`;
  const rounded = Math.round(seconds);
  return `${number(Math.floor(rounded / 60))}m ${rounded % 60}s`;
}

/** Show cache contents separately from the speed of a future tracking run. */
function Statistics({ statistics }: { statistics: BuildStatistics }) {
  const playable = statistics.sequences.filter(
    (sequence) => sequence.available !== false,
  ).length;
  return (
    <section
      className="materialization-statistics"
      aria-label="Build statistics"
    >
      <dl className="materialization-metrics">
        <div>
          <dt>Frames</dt>
          <dd>{number(statistics.frame_count)}</dd>
        </div>
        <div>
          <dt>Detections</dt>
          <dd>{number(statistics.detection_count)}</dd>
        </div>
        <div>
          <dt>Embeddings</dt>
          <dd>
            {number(statistics.embedding_count)}
            <small>
              {statistics.embedding_dimension === null
                ? "Not stored"
                : `${number(statistics.embedding_dimension)} dimensions`}
            </small>
          </dd>
        </div>
        <div>
          <dt>Cache size</dt>
          <dd>{bytes(statistics.cache_size_bytes)}</dd>
        </div>
        <div>
          <dt>Playable sequences</dt>
          <dd>
            {number(playable)} / {number(statistics.sequences.length)}
          </dd>
        </div>
      </dl>
      <p className="materialization-note">
        Cache size excludes source images, model weights and database results.
        Source FPS controls playback timing, not processing speed.
      </p>
      <details className="materialization-details">
        <summary>Build and sequence details</summary>
        <dl className="materialization-build-details">
          <div>
            <dt>Detector</dt>
            <dd>{statistics.detector || "Unknown"}</dd>
          </div>
          <div>
            <dt>Appearance model</dt>
            <dd>{statistics.reid || "None"}</dd>
          </div>
          <div>
            <dt>Detections per frame</dt>
            <dd>
              {number(statistics.mean_detections_per_frame, 1)} mean ·{" "}
              {number(statistics.max_detections_per_frame)} peak
            </dd>
          </div>
          <div>
            <dt>Empty frames</dt>
            <dd>{number(statistics.empty_frame_count)}</dd>
          </div>
          <div>
            <dt>Data sizes</dt>
            <dd>
              Frame metadata {bytes(statistics.artifact_sizes.samples)} ·
              Detections {bytes(statistics.artifact_sizes.detections)} ·{" "}
              Embeddings {bytes(statistics.artifact_sizes.embeddings)} · Masks{" "}
              {bytes(statistics.artifact_sizes.masks)}
            </dd>
          </div>
        </dl>
        <p className="materialization-note">
          An object detected in several frames is counted once per frame.
        </p>
        {statistics.sequences.length > 0 && (
          <div
            className="materialization-table"
            role="region"
            aria-label="Sequence statistics"
            tabIndex={0}
          >
            <table>
              <caption>Detections per sequence</caption>
              <thead>
                <tr>
                  <th scope="col">Sequence</th>
                  <th scope="col">Detections</th>
                  <th scope="col">Mean / peak per frame</th>
                  <th scope="col">Empty frames</th>
                  <th scope="col">Source</th>
                  <th scope="col">Playback</th>
                </tr>
              </thead>
              <tbody>
                {statistics.sequences.map((sequence) => (
                  <tr key={`${sequence.split}:${sequence.sequence_id}`}>
                    <th scope="row">
                      {sequence.sequence_id}
                      <small>
                        {sequence.split} · {number(sequence.frame_count)} frames
                      </small>
                    </th>
                    <td>{number(sequence.detection_count)}</td>
                    <td>
                      {number(sequence.mean_detections_per_frame, 1)} /{" "}
                      {number(sequence.max_detections_per_frame)}
                    </td>
                    <td>{number(sequence.empty_frame_count)}</td>
                    <td>
                      {number(sequence.width)} × {number(sequence.height)}
                      <small>
                        Source FPS: {fps(sequence.fps)} ·{" "}
                        {duration(sequence.duration_s)}
                      </small>
                    </td>
                    <td>
                      {sequence.available === false ? "Unavailable" : "Ready"}
                      {sequence.error && <small>{sequence.error}</small>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </details>
    </section>
  );
}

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
  onComplete: (count: number, reused: number) => void;
  onClose: () => void;
}) {
  const [builds, setBuilds] = useState<Build[]>([]);
  const [buildId, setBuildId] = useState("");
  const [selected, setSelected] = useState<string[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [current, setCurrent] = useState("");
  const [statistics, setStatistics] = useState<BuildStatistics | null>(null);
  const [statisticsError, setStatisticsError] = useState("");
  const [statisticsLoading, setStatisticsLoading] = useState(false);
  const [statisticsRetry, setStatisticsRetry] = useState(0);
  const statisticsRequest = useRef(0);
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
  useEffect(() => {
    const requestId = ++statisticsRequest.current;
    const controller = new AbortController();
    setStatistics(null);
    setStatisticsError("");
    setStatisticsLoading(Boolean(buildId));
    if (buildId) {
      void request<{ statistics: BuildStatistics }>(
        `/api/materializations/${encodeURIComponent(buildId)}/statistics`,
        undefined,
        controller.signal,
      )
        .then(({ statistics: next }) => {
          if (
            controller.signal.aborted ||
            statisticsRequest.current !== requestId
          )
            return;
          if (next?.build_id !== buildId)
            throw new Error("Statistics do not match the selected build.");
          setStatistics(next);
        })
        .catch((reason) => {
          if (
            !controller.signal.aborted &&
            statisticsRequest.current === requestId
          )
            setStatisticsError(
              reason instanceof Error
                ? reason.message
                : "Could not load build statistics.",
            );
        })
        .finally(() => {
          if (
            !controller.signal.aborted &&
            statisticsRequest.current === requestId
          )
            setStatisticsLoading(false);
        });
    }
    return () => controller.abort();
  }, [buildId, statisticsRetry]);
  const build = builds.find((item) => item.build_id === buildId);
  const keyOf = (sequence: Sequence) =>
    `${buildId}:${sequence.split}:${sequence.sequence_id}`;
  const selectable = (sequence: Sequence) =>
    sequence.available !== false && !sequence.camera_ids?.length;

  async function add() {
    if (!build || busy) return;
    setBusy(true);
    setError("");
    setProgress(0);
    const used = new Set(cameraIds);
    let completed = 0;
    let reused = 0;
    try {
      for (const sequence of build.sequences.filter(
        (item) => selectable(item) && selected.includes(keyOf(item)),
      )) {
        if (!active.current) break;
        const key = keyOf(sequence);
        setCurrent(sequence.sequence_id);
        // The server reuses a ready source, including after a lost response or
        // reopening this dialog. A listed source may have since been deleted.
        const { recording } = await request<{ recording: { id: string } }>(
          `/api/materializations/${encodeURIComponent(buildId)}/recordings`,
          { sequence_id: sequence.sequence_id, split: sequence.split },
        );
        if (!active.current) break;
        const { cameras } = await request<{ cameras: RegisteredCamera[] }>(
          "/api/registry/cameras",
        );
        if (!active.current) break;
        for (const camera of cameras) used.add(camera.id);
        const existing = cameras.find(
          (camera) =>
            camera.source_type === "recording" &&
            camera.recording_id === recording.id,
        );
        const id = uniqueRecordingCameraId(
          `${sequence.sequence_id}-cached`,
          used,
        );
        const result = existing
          ? { camera: existing, reused: true }
          : await request<{
              camera: RegisteredCamera;
              reused?: boolean;
            }>("/api/registry/cameras", {
              id,
              name: `${sequence.sequence_id} (cached)`.slice(0, 100),
              source_type: "recording",
              recording_id: recording.id,
              enabled: false,
            });
        const { camera } = result;
        if (result.reused || camera.id !== id || used.has(camera.id))
          reused += 1;
        else completed += 1;
        used.add(camera.id);
        if (active.current) {
          onCreated(camera);
          setBuilds((items) =>
            items.map((item) =>
              item.build_id !== buildId
                ? item
                : {
                    ...item,
                    sequences: item.sequences.map((entry) =>
                      keyOf(entry) !== key
                        ? entry
                        : {
                            ...entry,
                            recording_id: recording.id,
                            camera_ids: [
                              ...new Set([
                                ...(entry.camera_ids || []),
                                camera.id,
                              ]),
                            ],
                          },
                    ),
                  },
            ),
          );
          setSelected((items) => items.filter((item) => item !== key));
          setProgress(completed + reused);
        }
      }
      if (active.current && completed + reused) onComplete(completed, reused);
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
        process and play the tracking results in Recordings.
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
          {statisticsLoading && <p role="status">Loading build statistics…</p>}
          {statisticsError && (
            <div className="materialization-statistics-error">
              <p role="status">
                Statistics unavailable: {statisticsError} You can still add
                recordings.
              </p>
              <button
                type="button"
                className="button"
                onClick={() => setStatisticsRetry((value) => value + 1)}
              >
                Retry statistics
              </button>
            </div>
          )}
          {statistics?.build_id === buildId && (
            <Statistics statistics={statistics} />
          )}
          {build.available === false && (
            <p className="notice error" role="alert">
              {build.error ||
                "This build is incomplete or invalid. Repair the mounted build before importing it."}
            </p>
          )}
          <p>
            Existing imports are reused. New source images are verified and
            copied for playback. Processing uses this build’s perception
            settings; the configured tracker and rules run on the cached
            results.
          </p>
          <fieldset disabled={busy || build.available === false}>
            <legend>Sequences</legend>
            <button
              type="button"
              className="button"
              disabled={!build.sequences.some(selectable)}
              onClick={() =>
                setSelected(build.sequences.filter(selectable).map(keyOf))
              }
            >
              Select all
            </button>
            {!build.sequences.length && (
              <p>This build contains no sequences.</p>
            )}
            {build.sequences.map((sequence) => {
              const key = keyOf(sequence);
              return (
                <label key={key} className="materialization-sequence">
                  <input
                    type="checkbox"
                    checked={selected.includes(key)}
                    disabled={!selectable(sequence)}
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
                    {sequence.frame_count.toLocaleString()} frames · Source FPS:{" "}
                    {fps(sequence.fps)}
                    {sequence.camera_ids?.length ? (
                      <small>
                        Already added · {sequence.camera_ids.join(", ")}
                      </small>
                    ) : sequence.recording_id ? (
                      <small>
                        Saved source · Ready to add without copying again
                      </small>
                    ) : null}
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
                {progress} sequence{progress === 1 ? "" : "s"} ready. Large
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
