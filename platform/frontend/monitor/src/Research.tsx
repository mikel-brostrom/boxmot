import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { apiFetch } from "./auth.ts";
import {
  activeResearchJob,
  matchingGroundTruth,
  researchLink,
  researchMaterializations,
  researchProgress,
  ResearchRequests,
} from "./research.ts";
import type {
  ResearchDataset,
  ResearchJob,
  ResearchJobKind,
  ResearchProfile,
  ResearchRecording,
  ResearchSplit,
  ResearchStatus,
} from "./research.ts";
import "./research.css";

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await apiFetch(path, { cache: "no-store", ...options });
  const value = await response.json().catch(() => ({}));
  if (!response.ok)
    throw new Error(
      value.error || "Research is unavailable. Please try again.",
    );
  return value as T;
}

/** Optional research availability never prevents the camera workspace from loading. */
export function useResearchStatus() {
  const [status, setStatus] = useState<ResearchStatus | null>(null);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    let busy = false;
    async function poll() {
      if (busy) return;
      busy = true;
      try {
        const value = await request<ResearchStatus>("/api/research/status", {
          signal: controller.signal,
        });
        if (typeof value.enabled !== "boolean")
          throw new Error("Could not check Research availability.");
        if (!controller.signal.aborted) {
          setStatus(value);
          setError("");
        }
      } catch {
        if (!controller.signal.aborted)
          setError("Could not check Research availability.");
      } finally {
        busy = false;
      }
    }
    void poll();
    const timer = setInterval(poll, 30000);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [retry]);
  return { status, error, retry: () => setRetry((value) => value + 1) };
}

type Availability = ReturnType<typeof useResearchStatus>;
type Section = "datasets" | "materializations" | "experiments" | "profiles";
const sections: Record<Section, string> = {
  datasets: "Datasets",
  materializations: "Materializations",
  experiments: "Experiments",
  profiles: "Profiles",
};

export function Research({ availability }: { availability: Availability }) {
  if (!availability.status?.enabled)
    return (
      <section className="research-workspace" aria-label="Research workspace">
        <div className="research-panel">
          {availability.error ? (
            <>
              <p role="alert">{availability.error}</p>
              <button className="button" onClick={availability.retry}>
                Retry Research connection
              </button>
            </>
          ) : availability.status ? (
            <p>
              Research is disabled for this deployment. Camera operation is
              available in the Workspace menu.
            </p>
          ) : (
            <p role="status">Checking Research availability…</p>
          )}
        </div>
      </section>
    );
  return <ResearchWorkspace status={availability.status} />;
}

function ResearchWorkspace({ status }: { status: ResearchStatus }) {
  const [section, setSection] = useState<Section>("datasets");
  const [datasets, setDatasets] = useState<ResearchDataset[]>([]);
  const [jobs, setJobs] = useState<ResearchJob[]>([]);
  const [profiles, setProfiles] = useState<ResearchProfile[]>([]);
  const [recordings, setRecordings] = useState<ResearchRecording[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [actionError, setActionError] = useState("");
  const [notice, setNotice] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [busy, setBusy] = useState(false);
  const operations = useRef(new ResearchRequests());
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    let polling = false;
    async function poll() {
      if (polling) return;
      polling = true;
      try {
        const [ds, js, ps, rs] = await Promise.all([
          request<{ datasets: ResearchDataset[] }>("/api/research/datasets", {
            signal: controller.signal,
          }),
          request<{ jobs: ResearchJob[] }>("/api/research/jobs", {
            signal: controller.signal,
          }),
          request<{ profiles: ResearchProfile[] }>("/api/research/profiles", {
            signal: controller.signal,
          }),
          request<{ recordings: ResearchRecording[] }>("/api/recordings", {
            signal: controller.signal,
          }),
        ]);
        if (
          ![ds.datasets, js.jobs, ps.profiles, rs.recordings].every(
            Array.isArray,
          )
        )
          throw new Error("Invalid Research response.");
        if (!controller.signal.aborted) {
          setDatasets(ds.datasets);
          setJobs(js.jobs);
          setProfiles(ps.profiles);
          setRecordings(
            rs.recordings.filter(
              (item) => item.state === "ready" && item.referenced === true,
            ),
          );
          setLoaded(true);
          setLoadError("");
        }
      } catch {
        if (!controller.signal.aborted)
          setLoadError(
            "Could not refresh Research. Displayed results may be out of date.",
          );
      } finally {
        polling = false;
      }
    }
    void poll();
    const timer = setInterval(poll, 5000);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [refresh]);
  async function mutate(
    path: string,
    body: Record<string, unknown>,
    message: string,
    idempotent = true,
  ): Promise<boolean> {
    if (busy) return false;
    setBusy(true);
    setActionError("");
    setNotice("");
    try {
      await request(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(
          idempotent
            ? { ...body, request_id: operations.current.key(path, body) }
            : body,
        ),
      });
      operations.current.complete(path, body);
      if (mounted.current) {
        setNotice(message);
        setRefresh((value) => value + 1);
      }
      return true;
    } catch (error) {
      if (mounted.current)
        setActionError(
          error instanceof Error
            ? error.message
            : "Could not save your request. Retry with the same settings.",
        );
      return false;
    } finally {
      if (mounted.current) setBusy(false);
    }
  }
  const mlflow = researchLink(status.mlflow_ui_url);
  return (
    <section className="research-workspace" aria-label="Research workspace">
      <div className="research-intro">
        <p>
          Register a dataset, reuse detections and embeddings, then compare
          tracker experiments. Saved profiles are available for review and
          reuse.
        </p>
        {mlflow && (
          <a href={mlflow} target="_blank" rel="noopener noreferrer">
            Open in MLflow ↗
          </a>
        )}
      </div>
      <nav className="research-sections" aria-label="Research sections">
        {(Object.keys(sections) as Section[]).map((key) => (
          <button
            key={key}
            aria-current={section === key ? "page" : undefined}
            onClick={() => setSection(key)}
          >
            {sections[key]}
          </button>
        ))}
      </nav>
      {loadError && (
        <div className="notice error" role="alert">
          {loadError}{" "}
          <button
            className="button"
            onClick={() => setRefresh((value) => value + 1)}
          >
            Retry Research data
          </button>
        </div>
      )}
      {actionError && (
        <p className="notice error" role="alert">
          {actionError}
        </p>
      )}
      {notice && (
        <p className="notice" role="status">
          {notice}
        </p>
      )}
      {!loaded ? (
        !loadError && <p role="status">Loading Research…</p>
      ) : (
        <>
          {section === "datasets" && (
            <Datasets
              datasets={datasets}
              recordings={recordings}
              status={status}
              busy={busy}
              mutate={mutate}
            />
          )}
          {(section === "materializations" || section === "experiments") && (
            <>
              <LaunchJob
                key={section}
                materialize={section === "materializations"}
                datasets={datasets}
                jobs={jobs}
                status={status}
                busy={busy}
                mutate={mutate}
              />
              <section
                className="research-panel"
                aria-labelledby="research-jobs-heading"
              >
                <h2 id="research-jobs-heading">
                  {section === "materializations"
                    ? "Materialization jobs"
                    : "Experiment runs"}
                </h2>
                <p>
                  Research uses its own worker queue. Progress updates every
                  five seconds.
                </p>
                <JobList
                  jobs={jobs.filter(
                    (job) =>
                      (job.kind === "materialize") ===
                      (section === "materializations"),
                  )}
                  datasets={datasets}
                  busy={busy}
                  mutate={mutate}
                />
              </section>
            </>
          )}
          {section === "profiles" && (
            <section
              className="research-panel"
              aria-labelledby="research-profiles-heading"
            >
              <h2 id="research-profiles-heading">Saved processing profiles</h2>
              <p>
                Versioned experiment settings for review and reuse. Saving a
                profile does not change any camera.
              </p>
              {!profiles.length && (
                <p>
                  No profiles yet. Save settings from a successful experiment.
                </p>
              )}
              {profiles.map((profile) => (
                <details className="research-profile" key={profile.id}>
                  <summary>
                    {profile.name} · version {profile.version}
                  </summary>
                  <p>Source experiment: {profile.job_id}</p>
                  <pre>{JSON.stringify(profile.settings, null, 2)}</pre>
                </details>
              ))}
            </section>
          )}
        </>
      )}
    </section>
  );
}

type Mutate = (
  path: string,
  body: Record<string, unknown>,
  message: string,
  idempotent?: boolean,
) => Promise<boolean>;
type SequenceDraft = {
  included: boolean;
  name: string;
  split: ResearchSplit;
  groundTruth: string;
};

function Datasets({
  datasets,
  recordings,
  status,
  busy,
  mutate,
}: {
  datasets: ResearchDataset[];
  recordings: ResearchRecording[];
  status: ResearchStatus;
  busy: boolean;
  mutate: Mutate;
}) {
  const [name, setName] = useState("");
  const [drafts, setDrafts] = useState<Record<string, SequenceDraft>>({});
  const [files, setFiles] = useState<Map<string, File>>(new Map());
  const [error, setError] = useState("");
  const [reading, setReading] = useState(false);
  const annotationPicker = useRef<HTMLInputElement>(null);
  const fileVersion = useRef(0);
  useEffect(() => {
    annotationPicker.current?.setAttribute("webkitdirectory", "");
  }, []);
  const draft = (recording: ResearchRecording): SequenceDraft =>
    drafts[recording.id] || {
      included: false,
      name: recording.name,
      split: "train",
      groundTruth: matchingGroundTruth(recording.name, [...files.keys()]),
    };
  const update = (
    recording: ResearchRecording,
    change: Partial<SequenceDraft>,
  ) =>
    setDrafts((value) => ({
      ...value,
      [recording.id]: { ...draft(recording), ...change },
    }));
  async function chooseFiles(selected: File[]) {
    fileVersion.current += 1;
    const found = new Map<string, File>();
    setError("");
    for (const file of selected) {
      const path = file.webkitRelativePath || file.name;
      if (!/(^|\/)gt\/gt\.txt$/i.test(path)) continue;
      if (file.size > (status.max_ground_truth_bytes ?? 16 * 1024 * 1024)) {
        setError(`${path} exceeds the ground-truth file size limit.`);
        return;
      }
      found.set(path, file);
    }
    if (!found.size) {
      setError("Choose a MOT folder containing sequence/gt/gt.txt files.");
      return;
    }
    setFiles(found);
    setDrafts((previous) =>
      Object.fromEntries(
        recordings.map((recording) => [
          recording.id,
          {
            ...(previous[recording.id] || draft(recording)),
            groundTruth: matchingGroundTruth(
              (previous[recording.id] || draft(recording)).name,
              [...found.keys()],
            ),
          },
        ]),
      ),
    );
  }
  async function submit(event: FormEvent) {
    event.preventDefault();
    if (reading || busy) return;
    setError("");
    const selected = recordings.filter(
      (recording) => draft(recording).included,
    );
    if (!selected.length) {
      setError("Select at least one uploaded recording.");
      return;
    }
    if (selected.length > (status.max_dataset_sequences ?? 256)) {
      setError("The dataset contains too many sequences.");
      return;
    }
    const names = selected.map((recording) => draft(recording).name.trim());
    if (new Set(names).size !== names.length) {
      setError("Give each selected sequence a unique name.");
      return;
    }
    const annotationBytes = selected.reduce(
      (total, recording) =>
        total + (files.get(draft(recording).groundTruth)?.size || 0),
      0,
    );
    if (annotationBytes > (status.max_ground_truth_bytes ?? 16 * 1024 * 1024)) {
      setError(
        "The selected ground-truth files exceed the dataset annotation size limit.",
      );
      return;
    }
    const version = fileVersion.current;
    setReading(true);
    try {
      const sequences = await Promise.all(
        selected.map(async (recording) => {
          const value = draft(recording);
          const file = value.groundTruth ? files.get(value.groundTruth) : null;
          if (value.groundTruth && !file)
            throw new Error("Choose the ground-truth folder again.");
          return {
            recording_id: recording.id,
            name: value.name.trim(),
            split: value.split,
            ...(file ? { ground_truth: await file.text() } : {}),
          };
        }),
      );
      if (version !== fileVersion.current)
        throw new Error(
          "The annotation selection changed. Review it and register again.",
        );
      if (
        await mutate(
          "/api/research/datasets",
          { name: name.trim(), sequences },
          "Dataset version registered.",
        )
      ) {
        setName("");
        setDrafts({});
      }
    } catch (error) {
      setError(
        error instanceof Error
          ? error.message
          : "Could not read the annotation files.",
      );
    } finally {
      setReading(false);
    }
  }
  return (
    <>
      <section
        className="research-panel"
        aria-labelledby="research-datasets-heading"
      >
        <h2 id="research-datasets-heading">Dataset versions</h2>
        <p>
          Each version preserves its sequence selection, splits and annotations.
          Register the same dataset name to create another version.
        </p>
        {!datasets.length && <p>No datasets registered yet.</p>}
        {datasets.map((dataset) => (
          <details className="research-profile" key={dataset.id}>
            <summary>
              {dataset.name} · version {dataset.version} ·{" "}
              {dataset.sequences.length} sequences
            </summary>
            <div className="research-table">
              <table>
                <caption>
                  Sequences in {dataset.name} version {dataset.version}
                </caption>
                <thead>
                  <tr>
                    <th>Sequence</th>
                    <th>Split</th>
                    <th>Frames</th>
                    <th>Ground truth</th>
                  </tr>
                </thead>
                <tbody>
                  {dataset.sequences.map((sequence) => (
                    <tr key={sequence.recording_id}>
                      <td>{sequence.name}</td>
                      <td>{sequence.split}</td>
                      <td>{sequence.frame_count.toLocaleString()}</td>
                      <td>
                        {sequence.has_ground_truth
                          ? "Included"
                          : "Not included"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        ))}
      </section>
      <section
        className="research-panel"
        aria-labelledby="research-register-heading"
      >
        <h2 id="research-register-heading">Register a dataset</h2>
        <p>
          Select recordings already uploaded to the platform. For accuracy
          evaluation or tuning, attach their MOT ground truth. Images are
          reused.
        </p>
        {!recordings.length ? (
          <p>
            Upload an image folder in <a href="#recordings">Recordings</a>{" "}
            first.
          </p>
        ) : (
          <form onSubmit={submit} aria-label="Register research dataset">
            <fieldset disabled={busy || reading}>
              <legend className="visually-hidden">Dataset settings</legend>
              <label>
                Dataset name
                <input
                  required
                  maxLength={100}
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  placeholder="MOT17"
                />
              </label>
              <label>
                Ground-truth folder (optional)
                <input
                  ref={annotationPicker}
                  type="file"
                  multiple
                  onChange={(event) =>
                    void chooseFiles(Array.from(event.target.files || []))
                  }
                />
              </label>
              <p className="research-help">
                Only gt/gt.txt files are read. Check the sequence-to-file
                mapping below; unmatched or ambiguous names need your selection.
              </p>
              <div className="research-table">
                <table>
                  <caption>Recordings to register</caption>
                  <thead>
                    <tr>
                      <th>Include</th>
                      <th>Sequence name</th>
                      <th>Split</th>
                      <th>Ground truth</th>
                    </tr>
                  </thead>
                  <tbody>
                    {recordings.map((recording) => {
                      const value = draft(recording);
                      return (
                        <tr key={recording.id}>
                          <td>
                            <input
                              type="checkbox"
                              aria-label={`Include ${recording.name}`}
                              checked={value.included}
                              onChange={(event) =>
                                update(recording, {
                                  included: event.target.checked,
                                })
                              }
                            />
                          </td>
                          <td>
                            <input
                              aria-label={`Sequence name for ${recording.name}`}
                              value={value.name}
                              maxLength={100}
                              required={value.included}
                              onChange={(event) =>
                                update(recording, { name: event.target.value })
                              }
                            />
                          </td>
                          <td>
                            <select
                              aria-label={`Split for ${recording.name}`}
                              value={value.split}
                              onChange={(event) =>
                                update(recording, {
                                  split: event.target.value as ResearchSplit,
                                })
                              }
                            >
                              <option value="train">Train</option>
                              <option value="val">Validation</option>
                              <option value="test">Test</option>
                            </select>
                          </td>
                          <td>
                            <select
                              aria-label={`Ground truth for ${recording.name}`}
                              value={value.groundTruth}
                              onChange={(event) =>
                                update(recording, {
                                  groundTruth: event.target.value,
                                })
                              }
                            >
                              <option value="">No annotations</option>
                              {[...files.keys()].map((path) => (
                                <option key={path} value={path}>
                                  {path}
                                </option>
                              ))}
                            </select>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <button type="submit" className="button primary">
                {reading ? "Registering…" : "Register dataset version"}
              </button>
            </fieldset>
            {error && (
              <p role="alert" className="notice error">
                {error}
              </p>
            )}
          </form>
        )}
      </section>
    </>
  );
}

function LaunchJob({
  materialize,
  datasets,
  jobs,
  status,
  busy,
  mutate,
}: {
  materialize: boolean;
  datasets: ResearchDataset[];
  jobs: ResearchJob[];
  status: ResearchStatus;
  busy: boolean;
  mutate: Mutate;
}) {
  const [datasetId, setDatasetId] = useState("");
  const [split, setSplit] = useState<ResearchSplit>("train");
  const [experiment, setExperiment] = useState(
    status.experiments?.[0] || "mot17/ablation-yolox-lmbn",
  );
  const [tracker, setTracker] = useState("bytetrack");
  const [kind, setKind] = useState<ResearchJobKind>(
    materialize ? "materialize" : "evaluate",
  );
  const [cacheId, setCacheId] = useState("");
  const [trials, setTrials] = useState(Math.min(10, status.max_trials ?? 1000));
  const [seed, setSeed] = useState(0);
  const dataset =
    datasets.find((value) => value.id === datasetId) || datasets[0];
  const selectedSplit = dataset?.splits.includes(split)
    ? split
    : dataset?.splits[0] || "train";
  const caches = dataset
    ? researchMaterializations(jobs, dataset.id, selectedSplit, experiment)
    : [];
  const cache = caches.find((value) => value.id === cacheId) || caches[0];
  const selectedSequences =
    dataset?.sequences.filter((sequence) => sequence.split === selectedSplit) ||
    [];
  const annotated =
    selectedSequences.length > 0 &&
    selectedSequences.every((sequence) => sequence.has_ground_truth);
  const blocked =
    !dataset ||
    (!materialize && (!cache || !annotated)) ||
    (kind === "tune" && selectedSplit === "test");
  async function submit(event: FormEvent) {
    event.preventDefault();
    if (blocked || busy || !dataset) return;
    await mutate(
      "/api/research/jobs",
      {
        dataset_id: dataset.id,
        kind,
        experiment: experiment.trim(),
        tracker,
        split: selectedSplit,
        ...(!materialize && cache ? { materialization_job_id: cache.id } : {}),
        ...(kind === "tune" ? { n_trials: trials, seed } : {}),
      },
      materialize
        ? "Materialization queued. Existing compatible artifacts will be reused."
        : "Experiment queued.",
    );
  }
  return (
    <section
      className="research-panel"
      aria-labelledby="research-launch-heading"
    >
      <h2 id="research-launch-heading">
        {materialize
          ? "Prepare detections and embeddings"
          : "Run an experiment"}
      </h2>
      <p>
        {materialize
          ? "Build a reusable cache for one dataset split. Repeating the same configuration reuses existing artifacts."
          : "Evaluate tracker accuracy or tune parameters using saved detections and embeddings. Ground truth is required for every sequence in the selected split."}
      </p>
      {!dataset ? (
        <p>Register a dataset in the Datasets section first.</p>
      ) : (
        <form
          onSubmit={submit}
          aria-label={
            materialize
              ? "Create research materialization"
              : "Launch research experiment"
          }
        >
          <fieldset disabled={busy}>
            <legend className="visually-hidden">Run settings</legend>
            <div className="research-fields">
              <label>
                Dataset version
                <select
                  value={dataset.id}
                  onChange={(event) => {
                    setDatasetId(event.target.value);
                    setCacheId("");
                  }}
                >
                  {datasets.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name} · version {item.version}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Dataset split
                <select
                  value={selectedSplit}
                  onChange={(event) =>
                    setSplit(event.target.value as ResearchSplit)
                  }
                >
                  {dataset.splits.map((value) => (
                    <option key={value} value={value}>
                      {value === "val"
                        ? "Validation"
                        : value === "train"
                          ? "Train"
                          : "Test"}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Experiment configuration
                {status.experiments?.length ? (
                  <select
                    value={experiment}
                    onChange={(event) => setExperiment(event.target.value)}
                  >
                    {status.experiments.map((value) => (
                      <option key={value}>{value}</option>
                    ))}
                  </select>
                ) : (
                  <input
                    required
                    value={experiment}
                    onChange={(event) => setExperiment(event.target.value)}
                    maxLength={200}
                  />
                )}
              </label>
              <label>
                Tracker
                <select
                  value={tracker}
                  onChange={(event) => setTracker(event.target.value)}
                >
                  {(
                    status.trackers || [
                      "bytetrack",
                      "botsort",
                      "boosttrack",
                      "deepocsort",
                      "ocsort",
                      "strongsort",
                      "hybridsort",
                      "sfsort",
                    ]
                  ).map((value) => (
                    <option key={value}>{value}</option>
                  ))}
                </select>
              </label>
              {!materialize && (
                <>
                  <label>
                    Method
                    <select
                      value={kind}
                      onChange={(event) =>
                        setKind(event.target.value as ResearchJobKind)
                      }
                    >
                      <option value="evaluate">Evaluate</option>
                      <option value="tune">Tune tracker</option>
                    </select>
                  </label>
                  <label>
                    Materialization
                    <select
                      value={cache?.id || ""}
                      disabled={!caches.length}
                      onChange={(event) => setCacheId(event.target.value)}
                    >
                      {!caches.length && (
                        <option value="">No compatible completed cache</option>
                      )}
                      {caches.map((value) => (
                        <option key={value.id} value={value.id}>
                          {value.id.slice(0, 12)} · {value.settings.experiment}
                        </option>
                      ))}
                    </select>
                  </label>
                </>
              )}
              {kind === "tune" && (
                <>
                  <label>
                    Trials
                    <input
                      type="number"
                      min="1"
                      max={status.max_trials ?? 1000}
                      required
                      value={trials}
                      onChange={(event) =>
                        setTrials(Number(event.target.value))
                      }
                    />
                  </label>
                  <label>
                    Random seed
                    <input
                      type="number"
                      min="0"
                      max="2147483647"
                      required
                      value={seed}
                      onChange={(event) => setSeed(Number(event.target.value))}
                    />
                  </label>
                </>
              )}
            </div>
            {!materialize && !cache && (
              <p className="research-help">
                Create a materialization with this dataset version, split and
                experiment configuration first.
              </p>
            )}
            {!materialize && !annotated && (
              <p className="research-help">
                This split is missing ground truth. Register a new dataset
                version with annotations before evaluation or tuning.
              </p>
            )}
            {kind === "tune" && selectedSplit === "test" && (
              <p role="alert">
                Use the train or validation split for tuning. Keep the test
                split for final evaluation.
              </p>
            )}
            <button className="button primary" type="submit" disabled={blocked}>
              {busy
                ? "Submitting…"
                : materialize
                  ? "Create or reuse materialization"
                  : kind === "tune"
                    ? "Start tuning"
                    : "Start evaluation"}
            </button>
          </fieldset>
        </form>
      )}
    </section>
  );
}

function JobList({
  jobs,
  datasets,
  busy,
  mutate,
}: {
  jobs: ResearchJob[];
  datasets: ResearchDataset[];
  busy: boolean;
  mutate: Mutate;
}) {
  return (
    <div className="research-jobs">
      {!jobs.length && <p>No jobs yet.</p>}
      {jobs.map((job) => (
        <Job
          key={job.id}
          job={job}
          dataset={datasets.find((value) => value.id === job.dataset_id)}
          busy={busy}
          mutate={mutate}
        />
      ))}
    </div>
  );
}

function Job({
  job,
  dataset,
  busy,
  mutate,
}: {
  job: ResearchJob;
  dataset?: ResearchDataset;
  busy: boolean;
  mutate: Mutate;
}) {
  const [profileName, setProfileName] = useState("");
  const [savingProfile, setSavingProfile] = useState(false);
  const progress = researchProgress(job);
  const link = researchLink(job.result?.mlflow?.url);
  const metrics = Object.entries(job.result?.metrics || {}).filter(
    ([, value]) => typeof value === "number" && Number.isFinite(value),
  );
  return (
    <article className="research-job" aria-label={`${job.kind} ${job.id}`}>
      <div className="research-job-heading">
        <h3>
          {dataset
            ? `${dataset.name} · v${dataset.version}`
            : "Dataset unavailable"}{" "}
          ·{" "}
          {job.kind === "materialize"
            ? "Materialization"
            : job.kind === "tune"
              ? "Tuning"
              : "Evaluation"}
        </h3>
        <span className="tag">{job.state}</span>
      </div>
      <p>
        {job.settings.tracker || "Detector cache"} · {job.settings.split} ·{" "}
        {job.settings.experiment}
      </p>
      {activeResearchJob(job) && (
        <div className="research-progress">
          <progress
            aria-label={`Progress for ${job.id}`}
            max={1}
            value={progress.value ?? undefined}
          />
          <span>{progress.label}</span>
        </div>
      )}
      {job.error && <p className="notice error">{job.error}</p>}
      {job.result?.warnings?.map((warning, index) => (
        <p className="notice" key={index}>
          {warning}
        </p>
      ))}
      {job.result?.reused && <p>Reused existing materialization artifacts.</p>}
      {!!metrics.length && (
        <dl className="research-metrics">
          {metrics.map(([name, value]) => (
            <div key={name}>
              <dt>{name}</dt>
              <dd>{Number(value.toFixed(4)).toLocaleString()}</dd>
            </div>
          ))}
        </dl>
      )}
      <div className="research-actions">
        {activeResearchJob(job) && (
          <button
            className="button"
            disabled={busy || job.state === "cancelling"}
            onClick={() =>
              void mutate(
                `/api/research/jobs/${encodeURIComponent(job.id)}/cancel`,
                {},
                "Cancellation requested.",
                false,
              )
            }
          >
            {job.state === "cancelling" ? "Cancelling…" : "Cancel job"}
          </button>
        )}
        {link && (
          <a href={link} target="_blank" rel="noopener noreferrer">
            Open in MLflow ↗
          </a>
        )}
        {job.state === "succeeded" &&
          job.kind !== "materialize" &&
          job.result?.profile && (
            <button
              className="button"
              aria-expanded={savingProfile}
              onClick={() => setSavingProfile((value) => !value)}
            >
              Save processing profile
            </button>
          )}
      </div>
      {job.result?.mlflow?.state && !link && (
        <small>
          MLflow: {job.result.mlflow.state}. Results remain available here.
        </small>
      )}
      {savingProfile && (
        <form
          aria-label={`Save profile from ${job.id}`}
          onSubmit={async (event) => {
            event.preventDefault();
            if (
              await mutate(
                "/api/research/profiles",
                { job_id: job.id, name: profileName.trim() },
                "Processing profile saved. Camera settings are unchanged.",
              )
            )
              setSavingProfile(false);
          }}
        >
          <fieldset disabled={busy}>
            <legend className="visually-hidden">
              Save settings as a versioned profile
            </legend>
            <label>
              Profile name
              <input
                value={profileName}
                required
                maxLength={100}
                onChange={(event) => setProfileName(event.target.value)}
              />
            </label>
            <button className="button primary" type="submit">
              Save profile version
            </button>
          </fieldset>
        </form>
      )}
      <details>
        <summary>Run details</summary>
        <p>Job {job.id}</p>
        <pre>{JSON.stringify(job.settings, null, 2)}</pre>
      </details>
    </article>
  );
}
