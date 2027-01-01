import { identityKey } from "./domain.ts";
import type { AnalysisCrop, Attribute, Frame, Track } from "./domain.ts";
import { sourceSamples } from "./evidence.ts";

export type CropLookup = {
  crops: AnalysisCrop[];
  missing: number;
  failed: number;
};
type ReadCrops = (
  path: string,
  signal: AbortSignal,
) => Promise<{ crops: AnalysisCrop[] }>;

export function analysisSamples(frame: Frame, attribute: Attribute) {
  const unique = new Map(
    sourceSamples(frame, attribute.samples).map((sample) => [
      sample.sample_id,
      sample,
    ]),
  );
  // The attribute pipeline accepts at most five source crops per batch.
  return [...unique.values()].slice(0, 5);
}

export async function lookupAnalysisCrops(
  frame: Frame,
  track: Track,
  attribute: Attribute,
  read: ReadCrops,
  signal: AbortSignal,
): Promise<CropLookup> {
  const identity = identityKey({ ...frame, track_id: track.track_id });
  const result: CropLookup = { crops: [], missing: 0, failed: 0 };
  for (const sample of analysisSamples(frame, attribute)) {
    signal.throwIfAborted();
    const params = new URLSearchParams({
      session: frame.session_id,
      generation: String(frame.generation),
      track: String(track.track_id),
      sample: sample.sample_id,
    });
    let response: { crops: AnalysisCrop[] };
    try {
      response = await read(
        `/api/cameras/${encodeURIComponent(frame.camera_id)}/crops?${params}`,
        signal,
      );
    } catch {
      signal.throwIfAborted();
      result.failed++;
      continue;
    }
    signal.throwIfAborted();
    const crop = response.crops.find(
      (row) =>
        identityKey(row) === identity &&
        row.class_id === track.class_id &&
        row.model === attribute.model &&
        row.sample_id === sample.sample_id &&
        row.frame_index === sample.frame_index &&
        row.timestamp_s === sample.timestamp_s &&
        row.timestamp_s <= frame.timestamp_s &&
        typeof row.image === "string" &&
        row.image.startsWith("data:image/jpeg;base64,"),
    );
    if (crop) result.crops.push(crop);
    else result.missing++;
  }
  return result;
}
