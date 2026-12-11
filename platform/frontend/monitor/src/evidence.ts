import { identityKey } from "./domain.ts";
import type { Attribute, Frame, Observation } from "./domain.ts";

type Samples = Attribute["samples"];
type Search = (
  path: string,
  signal: AbortSignal,
) => Promise<{ observations: Observation[] }>;

export function sourceSamples(frame: Frame, samples: Samples): Samples {
  return samples.filter(
    (sample) =>
      sample.sample_id &&
      Number.isFinite(sample.timestamp_s) &&
      sample.timestamp_s <= frame.timestamp_s,
  );
}

export function findSupportingObservation(
  rows: Observation[],
  frame: Frame,
  trackId: number,
  samples: Samples,
): Observation | undefined {
  const identity = identityKey({ ...frame, track_id: trackId });
  const sampleIds = new Set(
    sourceSamples(frame, samples).map((s) => s.sample_id),
  );
  return rows.find(
    (row) =>
      identityKey(row) === identity &&
      sampleIds.has(row.sample_id) &&
      row.timestamp_s <= frame.timestamp_s &&
      row.seen <= frame.captured_at_unix_s,
  );
}

export async function lookupSupportingObservation(
  frame: Frame,
  trackId: number,
  samples: Samples,
  search: Search,
  signal: AbortSignal,
): Promise<Observation | undefined> {
  // A narrow window avoids the history endpoint's 250-row cap, even at 5 FPS.
  // Wall time locates candidates; the immutable sample ID verifies the source.
  const offset = frame.captured_at_unix_s - frame.timestamp_s;
  const candidates = sourceSamples(frame, samples).sort(
    (a, b) => b.timestamp_s - a.timestamp_s,
  );
  for (const sample of candidates) {
    signal.throwIfAborted();
    const wall = offset + sample.timestamp_s;
    const params = new URLSearchParams({
      session: frame.session_id,
      generation: String(frame.generation),
      track: String(trackId),
      from: String(wall - 2),
      to: String(Math.min(frame.captured_at_unix_s, wall + 2)),
    });
    const result = await search(
      `/api/cameras/${encodeURIComponent(frame.camera_id)}/search?${params}`,
      signal,
    );
    signal.throwIfAborted();
    const evidence = findSupportingObservation(
      result.observations,
      frame,
      trackId,
      samples,
    );
    if (evidence) return evidence;
  }
  return undefined;
}
