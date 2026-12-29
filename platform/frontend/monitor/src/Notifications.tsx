import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { Camera } from "./domain";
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
import { GroundNotifications } from "./GroundNotifications";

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
  groups?: Record<string, number>;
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
async function request<T>(path: string, signal?: AbortSignal): Promise<T> {
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal?.addEventListener("abort", abort, { once: true });
  if (signal?.aborted) controller.abort();
  const timeout = setTimeout(abort, 15000);
  try {
    const response = await apiFetch(path, {
      signal: controller.signal,
      cache: "no-store",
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

/** Keep live notices compact; evidence and review belong in the Alerts workspace. */
function AlertNotification({
  alert,
  now,
  view,
  remove,
}: {
  alert: IncidentAlert;
  now: number;
  view: () => void;
  remove: () => void;
}) {
  const { event, cameraName } = alert;
  const message = `${incidentTitle(event)} · ${cameraName} · ${incidentVisitDescription(event, now)}`;
  return (
    <article
      className="incident-notification"
      aria-label={incidentTitle(event)}
    >
      <p className="notification-message" title={message}>
        {message}
      </p>
      <button className="text-button" onClick={view}>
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
}

export function Notifications({
  scope,
  groups,
  groupsLoaded,
  sound,
  view,
  confirmation,
  onStatus,
  viewGround,
}: {
  scope: string;
  groups: CameraGroup[];
  groupsLoaded: boolean;
  sound: ReturnType<typeof useAlertSound>;
  view: (event?: IncidentEvent) => void;
  viewGround: (groupId: string, eventId?: string) => void;
  confirmation: RegionConfirmation | null;
  onStatus: (status: NotificationStatus) => void;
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
    let nextCameraId: string | null = null;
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
        // Reserve browser connections for video, while continuing fairly after a timeout.
        const start = Math.max(
          0,
          selected.findIndex((camera) => camera.id === nextCameraId),
        );
        let failures = 0;
        let ring = false;
        for (
          let offset = 0;
          offset < selected.length && active && !signal.aborted;
          offset++
        ) {
          const position = (start + offset) % selected.length;
          const camera = selected[position];
          // Advance before the request so a slow camera cannot monopolize every cycle.
          nextCameraId = selected[(position + 1) % selected.length].id;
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
        <GroundNotifications
          enabled={enabled && groupsLoaded}
          groups={groups}
          scope={scope}
          play={sound.play}
          view={viewGround}
        />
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
          <AlertNotification
            key={notificationKey(alert.event)}
            alert={alert}
            now={now}
            view={() => {
              view(alert.event);
              dispatch({ type: "remove", key: notificationKey(alert.event) });
            }}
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
            More alerts in Alerts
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
