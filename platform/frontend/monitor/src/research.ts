export type ResearchStatus = {
  enabled: boolean;
  mlflow_ui_url?: string | null;
  max_ground_truth_bytes?: number;
  max_dataset_sequences?: number;
  max_trials?: number;
  experiments?: string[];
  trackers?: string[];
};

export type ResearchSplit = "train" | "val" | "test";
export type ResearchSequence = {
  recording_id: string;
  name: string;
  split: ResearchSplit;
  has_ground_truth: boolean;
  frame_count: number;
};
export type ResearchDataset = {
  id: string;
  name: string;
  version: number;
  created_at: string;
  sequences: ResearchSequence[];
  splits: ResearchSplit[];
};
export type ResearchJobKind = "materialize" | "evaluate" | "tune";
export type ResearchJob = {
  id: string;
  dataset_id: string;
  kind: ResearchJobKind;
  state: string;
  created_at: string;
  progress: Record<string, unknown>;
  settings: {
    experiment: string;
    tracker?: string;
    split: ResearchSplit;
    materialization_job_id?: string;
    n_trials?: number;
  };
  result: {
    metrics?: Record<string, number>;
    profile?: Record<string, unknown>;
    mlflow?: { state?: string; url?: string | null; run_id?: string };
    reused?: boolean;
    warnings?: string[];
    trial_counts?: { requested: number; completed: number; failed: number };
  } | null;
  error?: string | null;
};
export type ResearchProfile = {
  id: string;
  name: string;
  version: number;
  job_id: string;
  settings: Record<string, unknown>;
  created_at: string;
};
export type ResearchRecording = {
  id: string;
  name: string;
  state: string;
  referenced: boolean;
  frame_count?: number;
};

/** Treat links received from the service as data, never executable URLs. */
export function researchLink(value: unknown): string | null {
  if (typeof value !== "string") return null;
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) &&
      !url.username &&
      !url.password
      ? url.href
      : null;
  } catch {
    return null;
  }
}

export function activeResearchJob(job: ResearchJob): boolean {
  return ["queued", "running", "cancelling"].includes(job.state);
}

/** Only compatible completed caches are offered to evaluation and tuning. */
export function researchMaterializations(
  jobs: ResearchJob[],
  datasetId: string,
  split: ResearchSplit,
  experiment: string,
): ResearchJob[] {
  return jobs.filter(
    (job) =>
      job.kind === "materialize" &&
      job.state === "succeeded" &&
      job.dataset_id === datasetId &&
      job.settings.split === split &&
      job.settings.experiment === experiment,
  );
}

/** Keep ambiguous sequence names unresolved so the user can choose the file. */
export function matchingGroundTruth(name: string, paths: string[]): string {
  const matches = paths.filter((path) => {
    const parts = path.split("/");
    return (
      parts.at(-1)?.toLowerCase() === "gt.txt" &&
      parts.at(-2)?.toLowerCase() === "gt" &&
      parts.at(-3) === name
    );
  });
  return matches.length === 1 ? matches[0] : "";
}

export function researchProgress(job: ResearchJob): {
  value: number | null;
  label: string;
} {
  const progress = job.progress || {};
  const done =
    progress.completed ??
    progress.current ??
    progress.completed_trials ??
    progress.completed_frames;
  const total =
    progress.total ?? progress.total_trials ?? progress.total_frames;
  const fraction =
    typeof progress.fraction === "number"
      ? progress.fraction
      : typeof done === "number" && typeof total === "number" && total > 0
        ? done / total
        : null;
  const value =
    fraction !== null && Number.isFinite(fraction)
      ? Math.min(1, Math.max(0, fraction))
      : null;
  const detail =
    typeof progress.message === "string"
      ? progress.message
      : typeof progress.stage === "string"
        ? progress.stage
        : job.state;
  return {
    value,
    label: value === null ? detail : `${detail} · ${Math.round(value * 100)}%`,
  };
}

/** Preserve an operation's idempotency key after an uncertain network response. */
export class ResearchRequests {
  private keys = new Map<string, string>();
  key(path: string, body: unknown): string {
    const fingerprint = JSON.stringify([path, body]);
    let value = this.keys.get(fingerprint);
    if (!value) {
      value = crypto.randomUUID();
      this.keys.set(fingerprint, value);
    }
    return value;
  }
  complete(path: string, body: unknown): void {
    this.keys.delete(JSON.stringify([path, body]));
  }
}
