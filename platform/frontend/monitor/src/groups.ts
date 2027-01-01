import type { AssociationAssignment, Camera } from "./domain";

export type CameraGroup = {
  id: string;
  name: string;
  camera_ids: string[];
  mode: "independent" | "overlapping";
  active_version: string | null;
  invalidated_reason: string | null;
  status: "not_required" | "calibrated" | "invalidated" | "uncalibrated";
};

export const groupScope = (id: string) => `group:${id}`;
export const selectedGroup = (scope: string, groups: CameraGroup[]) =>
  scope.startsWith("group:")
    ? groups.find((group) => group.id === scope.slice(6))
    : undefined;

/** Missing groups remain empty; a vanished scope must never widen to all cameras. */
export function camerasInScope(
  cameras: Camera[],
  groups: CameraGroup[],
  scope: string,
): Camera[] {
  if (scope === "all") return cameras;
  if (scope === "ungrouped") {
    const grouped = new Set(groups.flatMap((group) => group.camera_ids));
    return cameras.filter((camera) => !grouped.has(camera.id));
  }
  const members = new Set(selectedGroup(scope, groups)?.camera_ids || []);
  return cameras.filter((camera) => members.has(camera.id));
}

/** Membership changes invalidate requests and selections just like scope changes. */
export function groupScopeKey(scope: string, groups: CameraGroup[]): string {
  if (scope === "all") return scope;
  const members =
    scope === "ungrouped"
      ? groups.flatMap((group) => group.camera_ids)
      : selectedGroup(scope, groups)?.camera_ids || [];
  return JSON.stringify([scope, [...new Set(members)].sort()]);
}

/** Restrict search on the server before its result limit is applied. */
export function groupSearchParameters(scope: string): Record<string, string> {
  if (scope === "ungrouped") return { ungrouped: "1" };
  if (scope.startsWith("group:")) return { group: scope.slice(6) };
  return {};
}

/** A camera can belong to several groups; its assignment belongs to one. */
export function associationInScope(
  assignment: AssociationAssignment | null | undefined,
  scope: string,
): AssociationAssignment | null {
  if (scope === "all") return assignment || null;
  return scope.startsWith("group:") && assignment?.group_id === scope.slice(6)
    ? assignment
    : null;
}

export const groupStatusLabel = (group: CameraGroup) =>
  group.mode === "independent"
    ? "Calibration not required"
    : {
        not_required: "Calibration not required",
        calibrated: "Calibrated",
        invalidated: "Invalidated",
        uncalibrated: "Needs calibration",
      }[group.status];
