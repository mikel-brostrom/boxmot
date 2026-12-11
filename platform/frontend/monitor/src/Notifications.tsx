import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { Camera } from "./domain";
import { timeLabel } from "./domain";
import { IncidentOverlay } from "./IncidentOverlay";
import { camerasInScope, groupScopeKey } from "./groups";
import type { CameraGroup } from "./groups";
import { useIncidentClock } from "./incidentClock";
import { incidentTitle, incidentVisitDescription } from "./incidents";
import type { IncidentEvent } from "./incidents";
import {
  alertsReducer,
  IncidentDeliveries,
  notificationKey,
} from "./notifications";
import type { IncidentAlert } from "./notifications";
import "./notifications.css";

export type IncidentFocus = {
  cameraId: string;
  eventId: string;
  requestId: number;
};
export type RegionConfirmation = { title: string; detail: string };
export type NotificationStatus = { enabled: boolean; error: string };
export type AlertSummary = {
  needs_review: number;
  cameras: Record<string, number>;
};

/** Count all retained alerts independently of live camera-group filters. */
export function useAlertSummary(enabled: boolean, refresh: number) {
  const [summary, setSummary] = useState<AlertSummary | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  useEffect(() => {
    setSummary(null);
    setUnavailable(false);
    if (!enabled) return;
    const controller = new AbortController();
    let busy = false;
    async function poll() {
      if (busy) return;
      busy = true;
      try {
        const result = await request<AlertSummary>(
          "/api/incidents/summary",
          controller.signal,
        );
        if (
          !Number.isSafeInteger(result.needs_review) ||
          result.needs_review < 0 ||
          !result.cameras
        )
          throw new Error("Invalid alert summary");
        if (!controller.signal.aborted) {
          setSummary(result);
          setUnavailable(false);
        }
      } catch {
        if (!controller.signal.aborted) {
          setSummary(null);
          setUnavailable(true);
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
  }, [enabled, refresh]);
  return { summary, unavailable };
}
async function request<T>(
  path: string,
  signal?: AbortSignal,
  body?: unknown,
): Promise<T> {
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal?.addEventListener("abort", abort, { once: true });
  if (signal?.aborted) controller.abort();
  const timeout = setTimeout(abort, 15000);
  try {
    const response = await apiFetch(path, {
      signal: controller.signal,
      cache: "no-store",
      ...(body === undefined
        ? {}
        : {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          }),
    });
    if (!response.ok)
      throw new Error("The alert service is unavailable. Please try again.");
    return await response.json();
  } finally {
    clearTimeout(timeout);
    signal?.removeEventListener("abort", abort);
  }
}

function chime(context: AudioContext): void {
  const oscillator = context.createOscillator();
  const gain = context.createGain();
  oscillator.connect(gain);
  gain.connect(context.destination);
  oscillator.frequency.value = 660;
  gain.gain.setValueAtTime(0, context.currentTime);
  gain.gain.linearRampToValueAtTime(0.08, context.currentTime + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.001, context.currentTime + 0.25);
  oscillator.start();
  oscillator.stop(context.currentTime + 0.26);
  oscillator.onended = () => {
    oscillator.disconnect();
    gain.disconnect();
  };
}

/** Browser audio is activated only by an explicit click, never by polling. */
export function useAlertSound() {
  const audio = useRef<AudioContext | null>(null);
  const allowed = useRef(false);
  const [enabled, setEnabled] = useState(false);
  const [message, setMessage] = useState("");
  useEffect(
    () => () => {
      void audio.current?.close();
    },
    [],
  );
  const enable = useCallback(async () => {
    try {
      const context = audio.current || (audio.current = new AudioContext());
      await context.resume();
      if (context.state !== "running") throw new Error("Audio suspended");
      chime(context);
      allowed.current = true;
      setEnabled(true);
      setMessage("");
      return true;
    } catch {
      allowed.current = false;
      setEnabled(false);
      setMessage(
        "Your browser blocked alert sound. Visual alerts remain on. Try Enable alert sound again.",
      );
      return false;
    }
  }, []);
  const disable = useCallback(() => {
    allowed.current = false;
    setEnabled(false);
    setMessage("");
  }, []);
  const play = useCallback(() => {
    if (!allowed.current) return;
    try {
      if (audio.current?.state !== "running")
        throw new Error("Audio suspended");
      chime(audio.current);
    } catch {
      allowed.current = false;
      setEnabled(false);
      setMessage(
        "Alert sound is paused by your browser. Select Enable alert sound to resume.",
      );
    }
  }, []);
  return { enabled, message, enable, disable, play };
}

function AlertEvidence({ event }: { event: IncidentEvent }) {
  const [detail, setDetail] = useState<IncidentEvent | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 15000);
    request<{ event: IncidentEvent }>(
      `/api/incidents/events/${encodeURIComponent(event.id)}?camera=${encodeURIComponent(event.camera_id)}`,
      controller.signal,
    )
      .then((value) => {
        if (active) {
          setDetail(value.event);
          setFailed(!value.event.image);
        }
      })
      .catch(() => {
        if (active) setFailed(true);
      })
      .finally(() => clearTimeout(timeout));
    return () => {
      active = false;
      controller.abort();
      clearTimeout(timeout);
    };
  }, [event.id, event.camera_id]);
  if (!detail?.image)
    return (
      <small>
        {failed
          ? "Evidence unavailable. Open the alert to retry."
          : "Loading retained evidence…"}
      </small>
    );
  return (
    <svg
      className="notification-evidence"
      viewBox={`0 0 ${detail.width} ${detail.height}`}
      role="img"
      aria-label={
        event.type === "occupancy"
          ? `Alert evidence for ${event.zone_name}, ${event.count} objects`
          : `Alert evidence for ${event.zone_name}, track ${event.track_id}`
      }
    >
      <image href={detail.image} width={detail.width} height={detail.height} />
      <IncidentOverlay event={detail} />
    </svg>
  );
}

function AlertCard({
  alert,
  now,
  view,
  remove,
  onReviewed,
}: {
  alert: IncidentAlert;
  now: number;
  view: () => void;
  remove: () => void;
  onReviewed: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const { event, cameraName } = alert;
  return (
    <article
      className="incident-notification"
      aria-label={incidentTitle(event)}
    >
      <button
        className="notification-dismiss"
        aria-label="Dismiss notification"
        onClick={remove}
      >
        ×
      </button>
      <strong>{incidentTitle(event)}</strong>
      <p>{incidentVisitDescription(event, now)}</p>
      <small>
        {cameraName} · {timeLabel(event.captured_at_unix_s)}
      </small>
      <AlertEvidence event={event} />
      <div className="notification-actions">
        <button className="button primary" onClick={view}>
          View alert
        </button>
        <button
          className="button"
          disabled={busy}
          onClick={async () => {
            setBusy(true);
            setError("");
            try {
              await request(
                `/api/incidents/events/${encodeURIComponent(event.id)}/ack`,
                undefined,
                { camera_id: event.camera_id },
              );
              onReviewed();
              remove();
            } catch {
              setError("Could not mark as reviewed. Please try again.");
            } finally {
              setBusy(false);
            }
          }}
        >
          {busy ? "Reviewing…" : "Mark as reviewed"}
        </button>
      </div>
      {error && (
        <p role="alert" className="notification-error">
          {error}
        </p>
      )}
    </article>
  );
}

export function Notifications({
  scope,
  groups,
  groupsLoaded,
  sound,
  view,
  confirmation,
  onStatus,
  onReviewed,
}: {
  scope: string;
  groups: CameraGroup[];
  groupsLoaded: boolean;
  sound: ReturnType<typeof useAlertSound>;
  view: (event?: IncidentEvent) => void;
  confirmation: RegionConfirmation | null;
  onStatus: (status: NotificationStatus) => void;
  onReviewed: () => void;
}) {
  const deliveries = useRef(new IncidentDeliveries());
  const latestGroups = useRef(groups);
  latestGroups.current = groups;
  const [alerts, dispatch] = useReducer(alertsReducer, {
    items: [],
    more: false,
  });
  const now = useIncidentClock(
    alerts.items.some(({ event }) => event.visit_status === "active"),
  );
  const [enabled, setEnabled] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState<RegionConfirmation | null>(null);
  const scopeKey = groupScopeKey(scope, groups);
  useEffect(() => onStatus({ enabled, error }), [enabled, error, onStatus]);
  useEffect(() => {
    setSaved(confirmation);
    const timer = setTimeout(() => setSaved(null), 8000);
    return () => clearTimeout(timer);
  }, [confirmation]);
  useEffect(() => {
    if (!groupsLoaded) return;
    let active = true;
    let busy = false;
    let available: boolean | undefined;
    const controller = new AbortController();
    let timeout: ReturnType<typeof setTimeout>;
    let pollController: AbortController | null = null;
    dispatch({ type: "reset" });
    async function poll() {
      if (busy) return;
      busy = true;
      pollController = new AbortController();
      const abort = () => pollController?.abort();
      controller.signal.addEventListener("abort", abort, { once: true });
      timeout = setTimeout(abort, 20000);
      try {
        const signal = pollController.signal;
        if (available === undefined) {
          const status = await request<{ enabled: boolean }>(
            "/api/incidents/status",
            signal,
          );
          available = status.enabled;
          if (active) setEnabled(available);
        }
        if (!available) return;
        const { cameras } = await request<{ cameras: Camera[] }>(
          "/api/cameras",
          signal,
        );
        const selected = camerasInScope(cameras, latestGroups.current, scope);
        const cameraIds = new Set(selected.map((camera) => camera.id));
        if (!active) return;
        deliveries.current.retain(cameraIds);
        dispatch({ type: "scope", cameras: cameraIds });
        // Bound parallel camera reads so large deployments do not flood the service.
        let next = 0;
        let failures = 0;
        let ring = false;
        await Promise.all(
          Array.from({ length: Math.min(4, selected.length) }, async () => {
            while (next < selected.length && active) {
              const camera = selected[next++];
              try {
                const { events } = await request<{ events: IncidentEvent[] }>(
                  `/api/incidents/events?camera=${encodeURIComponent(camera.id)}&state=all`,
                  signal,
                );
                if (!active) return;
                const fresh = deliveries.current.receive(camera.id, events);
                if (fresh.some((event) => event.zone.notification_sound))
                  ring = true;
                dispatch({
                  type: "receive",
                  latest: events.map((event) => ({
                    event,
                    cameraName: camera.name || camera.id,
                  })),
                  fresh: fresh.map((event) => ({
                    event,
                    cameraName: camera.name || camera.id,
                  })),
                });
              } catch {
                failures++;
              }
            }
          }),
        );
        if (active) {
          setError(
            failures ? "Some live alerts are unavailable. Retrying…" : "",
          );
          if (ring) sound.play();
        }
      } catch {
        if (active) setError("Live alerts are unavailable. Retrying…");
      } finally {
        clearTimeout(timeout);
        controller.signal.removeEventListener("abort", abort);
        busy = false;
      }
    }
    void poll();
    const timer = setInterval(poll, 5000);
    return () => {
      active = false;
      controller.abort();
      clearTimeout(timeout);
      clearInterval(timer);
    };
  }, [scopeKey, groupsLoaded, sound.play]);
  return (
    <>
      <section
        className="notifications"
        aria-label="Alert notifications"
        aria-live="polite"
        aria-relevant="additions"
      >
        {saved && (
          <div className="region-confirmation" role="status">
            <strong>{saved.title}</strong>
            <p>{saved.detail}</p>
            <button
              className="notification-dismiss"
              aria-label="Dismiss confirmation"
              onClick={() => setSaved(null)}
            >
              ×
            </button>
          </div>
        )}
        {alerts.items.map((alert) => (
          <AlertCard
            key={notificationKey(alert.event)}
            alert={alert}
            now={now}
            onReviewed={onReviewed}
            view={() => view(alert.event)}
            remove={() =>
              dispatch({ type: "remove", key: notificationKey(alert.event) })
            }
          />
        ))}
        {alerts.more && (
          <button
            className="button notification-overflow"
            onClick={() => {
              view();
              dispatch({ type: "clearMore" });
            }}
          >
            More alerts are available in the alert inbox
          </button>
        )}
      </section>
    </>
  );
}

export function AlertSoundControls({
  sound,
  status,
}: {
  sound: ReturnType<typeof useAlertSound>;
  status: NotificationStatus;
}) {
  if (!status.enabled && !status.error) return null;
  return (
    <div className="notification-sound-controls">
      {status.enabled && (
        <>
          <button
            className="text-button"
            onClick={() =>
              sound.enabled ? sound.disable() : void sound.enable()
            }
          >
            {sound.enabled ? "Disable alert sound" : "Enable alert sound"}
          </button>
          <small>Sound applies to regions with sound enabled.</small>
        </>
      )}
      {(sound.message || status.error) && (
        <small role="status">{sound.message || status.error}</small>
      )}
    </div>
  );
}
