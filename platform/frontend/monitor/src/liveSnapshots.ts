import type { Frame } from "./domain";
import { cameraTrackPresentation } from "./trackIdentity.ts";

/** Identity changes must reach the object list with the frame that changes its boxes. */
function identityKey(frame: Frame | null, live: boolean): string {
  if (!frame) return "";
  return JSON.stringify([
    frame.camera_id,
    frame.session_id,
    frame.generation,
    [...frame.tracks]
      .sort((left, right) => left.track_id - right.track_id)
      .map((track) => {
        const { globalId } = cameraTrackPresentation(frame, track, "all", live);
        const assignment = globalId ? track.association : null;
        return [
          track.track_id,
          track.class_id,
          track.class_name,
          globalId,
          assignment?.group_id,
          assignment?.calibration_version,
          assignment?.calibration_epoch,
          assignment?.confirmed_timestamp_s,
        ];
      }),
  ]);
}

/** Throttle position-only updates; never leave an older identity beside a new box. */
export class CameraSnapshotCadence {
  private lastIdentity: string | undefined;
  private lastPublished = -Infinity;
  private live: boolean;

  constructor(live: boolean) {
    this.live = live;
  }

  accept(frame: Frame | null, now: number, force = false): boolean {
    const identity = identityKey(frame, this.live);
    if (
      !force &&
      identity === this.lastIdentity &&
      now - this.lastPublished < 1000
    )
      return false;
    this.lastIdentity = identity;
    this.lastPublished = now;
    return true;
  }
}
