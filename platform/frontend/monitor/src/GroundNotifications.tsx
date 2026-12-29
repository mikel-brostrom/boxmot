import { useEffect, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { CameraGroup } from "./groups";
import { groupScope, groupScopeKey } from "./groups.ts";
import { IncidentDeliveries } from "./notifications.ts";
import {
  groundIncidentDescription,
  groundIncidentTitle,
  mergeGroundIncident,
} from "./groundIncidents.ts";
import type { GroundIncident } from "./groundIncidents";

/** Deliver bounded group notices with the same silent first poll as camera alerts. */
export function GroundNotifications({
  enabled,
  groups,
  scope,
  play,
  view,
}: {
  enabled: boolean;
  groups: CameraGroup[];
  scope: string;
  play: () => void;
  view: (groupId: string, eventId?: string) => void;
}) {
  const deliveries = useRef(new IncidentDeliveries());
  const [alerts, setAlerts] = useState<GroundIncident[]>([]);
  const [error, setError] = useState(false);
  const selected = groups.filter(
    (group) =>
      group.mode === "overlapping" &&
      (scope === "all" || scope === groupScope(group.id)),
  );
  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  const key = groupScopeKey(scope, groups);
  useEffect(() => {
    setAlerts([]);
    setError(false);
    if (!enabled) return;
    const controller = new AbortController();
    let busy = false;
    async function poll() {
      if (busy) return;
      busy = true;
      const current = selectedRef.current;
      deliveries.current.retain(new Set(current.map((group) => group.id)));
      let failed = false;
      let ring = false;
      try {
        for (const group of current) {
          if (controller.signal.aborted) return;
          const timeout = AbortSignal.timeout(10000);
          const abort = new AbortController();
          const cancel = () => abort.abort();
          controller.signal.addEventListener("abort", cancel, { once: true });
          timeout.addEventListener("abort", cancel, { once: true });
          try {
            const response = await apiFetch(
              `/api/incidents/ground-events?group=${encodeURIComponent(group.id)}&state=all`,
              { cache: "no-store", signal: abort.signal },
            );
            if (!response.ok) throw new Error("Unavailable");
            const { events } = (await response.json()) as {
              events: GroundIncident[];
            };
            if (controller.signal.aborted) return;
            const fresh = deliveries.current.receive(group.id, events);
            ring ||= fresh.some((event) => event.zone.notification_sound);
            setAlerts((previous) => {
              const retained = previous
                .map((event) =>
                  mergeGroundIncident(
                    event,
                    events.find((update) => update.id === event.id),
                  ),
                )
                .filter((event) => !event.acknowledged_at);
              const ids = new Set(retained.map((event) => event.id));
              return [
                ...retained,
                ...fresh.filter((event) => !ids.has(event.id)),
              ].slice(-3);
            });
          } catch {
            failed = true;
          } finally {
            controller.signal.removeEventListener("abort", cancel);
            timeout.removeEventListener("abort", cancel);
          }
        }
        if (!controller.signal.aborted) {
          setError(failed);
          if (ring) play();
        }
      } finally {
        busy = false;
      }
    }
    void poll();
    const timer = setInterval(poll, 5000);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [enabled, key, play]);
  return (
    <>
      {error && (
        <p className="notification-message" role="status">
          Some group alerts are unavailable. Retrying…
        </p>
      )}
      {alerts.map((event) => {
        const name =
          groups.find((group) => group.id === event.group_id)?.name ||
          event.group_id;
        const remove = () =>
          setAlerts((previous) =>
            previous.filter((item) => item.id !== event.id),
          );
        return (
          <article
            className="incident-notification"
            aria-label={groundIncidentTitle(event)}
            key={event.id}
          >
            <p className="notification-message">
              {groundIncidentTitle(event)} · {name} ·{" "}
              {groundIncidentDescription(event)}
            </p>
            <button
              className="text-button"
              onClick={() => {
                view(event.group_id, event.id);
                remove();
              }}
            >
              View alert
            </button>
            <button
              className="notification-dismiss"
              aria-label="Dismiss notification"
              onClick={remove}
            >
              ×
            </button>
          </article>
        );
      })}
    </>
  );
}
