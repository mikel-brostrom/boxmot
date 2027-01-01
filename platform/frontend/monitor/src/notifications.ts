import type { IncidentEvent } from "./incidents";
import { mergeIncidentProgress } from "./incidents.ts";

export type IncidentAlert = { event: IncidentEvent; cameraName: string };
export type AlertState = { items: IncidentAlert[]; more: boolean };
export type AlertAction =
  | { type: "reset" }
  | { type: "scope"; cameras: Set<string> }
  | { type: "receive"; fresh: IncidentAlert[]; latest: IncidentAlert[] }
  | { type: "remove"; key: string }
  | { type: "clearMore" };

export const notificationKey = (event: IncidentEvent) =>
  `${event.camera_id}/${event.id}`;

/** Refresh displayed visits while only newly delivered visits create notices. */
export function alertsReducer(
  state: AlertState,
  action: AlertAction,
): AlertState {
  if (action.type === "reset") return { items: [], more: false };
  if (action.type === "clearMore") return { ...state, more: false };
  if (action.type === "scope")
    return {
      ...state,
      items: state.items.filter((alert) =>
        action.cameras.has(alert.event.camera_id),
      ),
    };
  if (action.type === "remove")
    return {
      ...state,
      items: state.items.filter(
        (alert) => notificationKey(alert.event) !== action.key,
      ),
    };
  const latest = new Map(
    action.latest.map((alert) => [notificationKey(alert.event), alert]),
  );
  const current = state.items.flatMap((alert) => {
    const update = latest.get(notificationKey(alert.event));
    if (update?.event.acknowledged_at) return [];
    return [
      {
        cameraName: update?.cameraName || alert.cameraName,
        event: mergeIncidentProgress(alert.event, update?.event),
      },
    ];
  });
  const existing = new Set(
    current.map((alert) => notificationKey(alert.event)),
  );
  const items = [
    ...current,
    ...action.fresh.filter(
      (alert) => !existing.has(notificationKey(alert.event)),
    ),
  ];
  return { items: items.slice(-3), more: state.more || items.length > 3 };
}

/** Remember deliveries across page navigation; a camera's first poll is silent. */
export class IncidentDeliveries {
  private cameras = new Map<string, Set<string>>();

  retain(cameraIds: Set<string>): void {
    for (const id of this.cameras.keys()) {
      if (!cameraIds.has(id)) this.cameras.delete(id);
    }
  }

  receive<T extends { id: string; acknowledged_at: string | null }>(
    cameraId: string,
    events: T[],
  ): T[] {
    const previous = this.cameras.get(cameraId);
    const fresh = previous
      ? events.filter(
          (event) => !previous.has(event.id) && !event.acknowledged_at,
        )
      : [];
    // Keep the latest response plus recent deliveries, bounded per camera.
    const recent = [
      ...new Set([...events.map((event) => event.id), ...(previous || [])]),
    ];
    this.cameras.set(cameraId, new Set(recent.slice(0, 512)));
    return fresh.reverse();
  }
}
