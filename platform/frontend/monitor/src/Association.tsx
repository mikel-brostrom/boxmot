import { useEffect, useState } from "react";
import { apiFetch } from "./auth.ts";
import { identityKey, timeLabel } from "./domain";
import type {
  AssociationAssignment,
  AssociationSighting,
  EvidenceLocation,
  Identity,
} from "./domain";
import type { CameraGroup } from "./groups";
import { globalTrackLabel } from "./trackIdentity";
import { globalTrackColor } from "./trackColors";

type ServiceStatus = {
  available: boolean;
  status: string;
  heartbeat_age_s?: number;
  groups: { id: string; name: string; active_version: string | null }[];
};
type LinkedIdentity = {
  global_id: string;
  members: AssociationSighting[];
  truncated: boolean;
};

async function get<T>(path: string, signal: AbortSignal): Promise<T> {
  const response = await apiFetch(path, { signal, cache: "no-store" });
  if (!response.ok) throw new Error("Association information unavailable.");
  return response.json();
}

export function AssociationStatus({
  group,
  ungrouped = false,
  missingGroup = false,
}: {
  group?: CameraGroup;
  ungrouped?: boolean;
  missingGroup?: boolean;
}) {
  const [status, setStatus] = useState<ServiceStatus | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let active = true;
    let busy = false;
    const controller = new AbortController();
    async function poll() {
      if (busy) return;
      busy = true;
      try {
        const value = await get<ServiceStatus>(
          "/api/association/status",
          controller.signal,
        );
        if (active) {
          setStatus(value);
          setFailed(false);
        }
      } catch {
        if (active) setFailed(true);
      } finally {
        busy = false;
      }
    }
    poll();
    const timer = setInterval(poll, 4000);
    return () => {
      active = false;
      controller.abort();
      clearInterval(timer);
    };
  }, []);
  const labels: Record<string, string> = {
    running: "Associating",
    waiting_for_calibration: "Awaiting calibration",
    standby: "Standby",
    stopped: "Offline",
    offline: "Offline",
    unavailable: "Unavailable",
    disabled: "Inactive",
    not_started: "Inactive",
    group_capacity: "Group capacity reached",
    ambiguous_groups: "Conflicting camera groups",
    invalid_calibration: "Calibration needs review",
    capacity_limited: "Capacity limited",
  };
  const state = missingGroup
    ? "Group unavailable"
    : ungrouped
      ? "Outside camera groups"
      : group?.mode === "independent"
        ? "Independent tracking"
        : group?.status === "invalidated"
          ? "Calibration invalidated"
          : group?.status === "uncalibrated"
            ? "Awaiting calibration"
            : failed
              ? "Unavailable"
              : status
                ? group &&
                  status.available &&
                  status.status === "running" &&
                  !status.groups.some((item) => item.id === group.id)
                  ? "Awaiting group"
                  : labels[status.status] ||
                    (status.available ? "Available" : "Offline")
                : "Checking…";
  const healthy =
    state === "Independent tracking" ||
    (state === "Associating" && status?.available && !failed);
  return (
    <div
      className="association-status"
      aria-label="Cross-camera association status"
      title="G labels and matching colors link confirmed tracks across cameras; L labels are local tracks. Shared motion follows the ground plane; each camera keeps its own bounding box."
    >
      <span className={`connection ${healthy ? "" : "warn"}`} />
      <span>
        Cross-camera · <strong>{state}</strong>
      </span>
    </div>
  );
}

export function GlobalIdentity({
  assignment,
  selection,
  jump,
  cameraIds,
  groupId,
}: {
  assignment: AssociationAssignment;
  selection: Identity;
  jump: (location: EvidenceLocation) => void;
  cameraIds?: string[];
  groupId?: string;
}) {
  const globalId = assignment.global_id;
  const [result, setResult] = useState<LinkedIdentity | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let active = true;
    let busy = false;
    const controller = new AbortController();
    setResult(null);
    setFailed(false);
    async function poll() {
      if (busy) return;
      busy = true;
      try {
        const value = await get<LinkedIdentity>(
          `/api/association/identities/${encodeURIComponent(globalId)}`,
          controller.signal,
        );
        if (active) {
          setResult(value);
          setFailed(false);
        }
      } catch {
        if (active) setFailed(true);
      } finally {
        busy = false;
      }
    }
    poll();
    const timer = setInterval(poll, 4000);
    return () => {
      active = false;
      controller.abort();
      clearInterval(timer);
    };
  }, [globalId]);
  const current = result?.global_id === globalId ? result : null;
  const members =
    current?.members.filter(
      (member) =>
        (!cameraIds || cameraIds.includes(member.camera_id)) &&
        (!groupId || member.group_id === groupId),
    ) || [];
  return (
    <section className="global-identity" aria-label="Global identity">
      <div className="section-heading">
        <h3>Global identity</h3>
        <code
          title={globalId}
          className="mono"
          style={{ color: globalTrackColor(globalId) }}
        >
          {globalTrackLabel(globalId)}
        </code>
      </div>
      <p className="muted">
        Retained association · Confirmed {timeLabel(assignment.confirmed_at)}
      </p>
      {failed && <p role="status">Linked camera tracks are unavailable.</p>}
      {!current && !failed && (
        <p className="muted">Loading linked camera tracks…</p>
      )}
      {current && (
        <>
          <ul className="association-members" aria-label="Linked camera tracks">
            {members.map((member) => {
              const selected =
                identityKey(member) === identityKey(selection) &&
                member.calibration_epoch === assignment.calibration_epoch &&
                member.confirmed_timestamp_s ===
                  assignment.confirmed_timestamp_s;
              const location =
                member.frame_id && member.seen !== null
                  ? { ...member, frame_id: member.frame_id, seen: member.seen }
                  : null;
              const content = (
                <>
                  <span>
                    <strong>{member.camera_id}</strong>
                    <span className="mono">T{member.track_id}</span>
                    {selected && (
                      <span className="association-current">Selected</span>
                    )}
                  </span>
                  <small>
                    {timeLabel(member.first_seen)} –{" "}
                    {timeLabel(member.last_seen)}
                  </small>
                  {!location && <small>No retained frame</small>}
                </>
              );
              return (
                <li
                  key={`${member.calibration_epoch}:${identityKey(member)}:${member.confirmed_timestamp_s}`}
                >
                  {location ? (
                    <button
                      type="button"
                      aria-label={`View ${member.camera_id} track ${member.track_id}`}
                      className={selected ? "selected" : ""}
                      onClick={() => jump(location)}
                    >
                      {content}
                    </button>
                  ) : (
                    <div className="association-missing">{content}</div>
                  )}
                </li>
              );
            })}
          </ul>
          {!members.length && (
            <p className="muted">No linked tracks remain in retention.</p>
          )}
          {current.truncated && (
            <p className="muted">
              Some linked tracks are outside this result limit.
            </p>
          )}
          {members.length !== current.members.length && (
            <p className="muted">
              Linked tracks are shown within this camera group.
            </p>
          )}
        </>
      )}
      <p className="association-note">
        Recorded links may remain available while association is offline.
      </p>
    </section>
  );
}
