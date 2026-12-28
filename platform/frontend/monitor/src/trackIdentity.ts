import type { Frame, Track } from "./domain";
import { associationInScope } from "./groups.ts";
import { globalTrackColor, trackColor } from "./trackColors.ts";

export const globalTrackLabel = (globalId: string): string =>
  `G${globalId.slice(0, 8)}`;

/** Live identity persists with its local track; historical evidence stays time-bounded. */
export function cameraTrackPresentation(
  frame: Frame,
  track: Track,
  scope: string,
  live = false,
): { label: string; color: string; title: string; globalId: string | null } {
  const assignment = associationInScope(track.association, scope);
  const liveIdentity =
    live &&
    Boolean(frame.live_blob) &&
    assignment?.live_identity_confirmed === true;
  if (
    assignment &&
    assignment.camera_id === frame.camera_id &&
    assignment.session_id === frame.session_id &&
    assignment.generation === frame.generation &&
    assignment.track_id === track.track_id &&
    frame.timestamp_s >= assignment.confirmed_timestamp_s &&
    (assignment.ended_timestamp_s == null ||
      frame.timestamp_s < assignment.ended_timestamp_s) &&
    (liveIdentity || frame.timestamp_s <= assignment.last_timestamp_s)
  ) {
    return {
      label: globalTrackLabel(assignment.global_id),
      color: globalTrackColor(assignment.global_id),
      title: `Global track ${assignment.global_id} · ${frame.camera_id} local track ${track.track_id}. Shared motion follows the ground plane; each camera keeps its own bounding box.`,
      globalId: assignment.global_id,
    };
  }
  return {
    label: `L${track.track_id}`,
    color: trackColor(track.track_id),
    title: `${frame.camera_id} local track ${track.track_id}. No confirmed cross-camera link for this observation.`,
    globalId: null,
  };
}
