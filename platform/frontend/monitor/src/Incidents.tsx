import { useEffect, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { Camera, Frame } from "./domain";
import { timeLabel } from "./domain";
import { Analytics } from "./Analytics";
import { GroundAlerts } from "./GroundAlerts";
import type { GroundIncidentFocus } from "./groundIncidents";
import type { CameraGroup } from "./groups";
import { groupScope } from "./groups";
import { IncidentOverlay, RuleGeometry } from "./IncidentOverlay";
import { useIncidentClock } from "./incidentClock";
import {
  incidentCondition,
  incidentTitle,
  incidentTypes,
  ruleTypes,
  ruleDescriptions,
  dwellDuration,
  incidentSubject,
  incidentVisitDescription,
  mergeIncidentProgress,
  parseClassIds,
  reusableRuleSettings,
  validateIncidentGeometry,
  zoneChange,
  zonePoint,
} from "./incidents";
import type {
  CrossingDirection,
  IncidentEvent,
  IncidentType,
  RuleType,
  IncidentZone,
  ZonePoint,
} from "./incidents";

type IncidentFocus = {
  cameraId: string;
  eventId: string;
  requestId: number;
};
export type AnalyticsFocus = { cameraId: string; requestId: number };
type WorkspaceMode = "analytics" | "incidents";
type RegionNotice = { title: string; detail: string };
type IncidentActions = {
  groups?: CameraGroup[];
  focusGroundIncident?: GroundIncidentFocus;
  openGroundRules?: (groupId: string) => void;
  groupNeedsReview?: Record<string, number>;
  focusIncident?: IncidentFocus;
  focusAnalytics?: AnalyticsFocus;
  configureAnalytics?: (cameraId: string) => void;
  onRegionSaved?: (message: RegionNotice) => void;
  onEnableSound?: () => Promise<boolean>;
  onReviewed?: () => void;
  needsReview?: Record<string, number>;
};

const message = (error: unknown) =>
  error instanceof Error
    ? error.message
    : "The operation could not be completed.";

async function request<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await apiFetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: {
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
    },
    cache: "no-store",
    signal,
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok)
    throw new Error(
      result.error || "The alert service could not complete this operation.",
    );
  return result as T;
}

/** Load source rules only while the user is choosing settings to reuse. */
function ReuseRule({
  cameras,
  targetCameraId,
  onChoose,
  onCancel,
}: {
  cameras: Camera[];
  targetCameraId: string;
  onChoose: (rule: IncidentZone, sourceName: string) => void;
  onCancel: () => void;
}) {
  const [sourceId, setSourceId] = useState(
    cameras.find((camera) => camera.id !== targetCameraId)?.id ??
      targetCameraId,
  );
  const [rules, setRules] = useState<IncidentZone[]>([]);
  const [ruleId, setRuleId] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const panelRef = useRef<HTMLElement>(null);
  const source = cameras.find((camera) => camera.id === sourceId);
  useEffect(() => {
    panelRef.current?.focus();
    panelRef.current?.scrollIntoView({ block: "start", behavior: "smooth" });
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    setRules([]);
    setRuleId("");
    setLoading(true);
    setError("");
    void request<{ zones: IncidentZone[] }>(
      `/api/incidents/zones?camera=${encodeURIComponent(sourceId)}`,
      undefined,
      controller.signal,
    )
      .then(({ zones }) => {
        if (controller.signal.aborted) return;
        setRules(zones);
        setRuleId(zones[0]?.id ?? "");
      })
      .catch((error) => {
        if (!controller.signal.aborted) setError(message(error));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [sourceId, retry]);
  const selected = rules.find((rule) => rule.id === ruleId);
  return (
    <section
      ref={panelRef}
      tabIndex={-1}
      className="cal-panel analysis-reuse"
      aria-label="Reuse rule settings"
    >
      <h2>Reuse an existing rule</h2>
      <p className="cal-hint">
        Copy its settings, then draw on this camera. Each copy can be changed
        independently.
      </p>
      <div className="cal-fields">
        <label>
          Source camera
          <select
            value={sourceId}
            onChange={(event) => {
              setSourceId(event.target.value);
              setRules([]);
              setRuleId("");
              setLoading(true);
            }}
          >
            {cameras.map((camera) => (
              <option key={camera.id} value={camera.id}>
                {camera.name || camera.id}
              </option>
            ))}
          </select>
        </label>
        <label>
          Saved rule
          <select
            value={ruleId}
            disabled={loading || !rules.length}
            onChange={(event) => setRuleId(event.target.value)}
          >
            {!rules.length && (
              <option value="">
                {loading ? "Loading rules…" : "No rules available"}
              </option>
            )}
            {rules.map((rule) => (
              <option key={rule.id} value={rule.id}>
                {rule.name} · {ruleTypes[rule.type ?? "dwell"]}
              </option>
            ))}
          </select>
        </label>
      </div>
      {error && (
        <p className="notice error" role="alert">
          {error}
        </p>
      )}
      {loading && <p role="status">Loading saved rules…</p>}
      {!loading && !error && !rules.length && (
        <p className="cal-hint">
          This camera has no saved rules. Choose another camera or create a new
          rule.
        </p>
      )}
      {selected && <p className="cal-hint">{incidentCondition(selected)}</p>}
      <div className="cal-actions">
        <button
          className="button primary"
          disabled={loading || !selected || !source}
          onClick={() => {
            if (selected && source)
              onChoose(selected, source.name || source.id);
          }}
        >
          Use these settings
        </button>
        {error && (
          <button
            className="button"
            onClick={() => setRetry((value) => value + 1)}
          >
            Retry loading rules
          </button>
        )}
        <button className="button" onClick={onCancel}>
          Cancel reuse
        </button>
      </div>
    </section>
  );
}

function ZoneEditor({
  frame,
  points,
  disabled,
  type,
  onChange,
}: {
  frame: Frame;
  type: RuleType;
  points: ZonePoint[];
  disabled: boolean;
  onChange: (points: ZonePoint[]) => void;
}) {
  const maximum = type === "line_crossing" ? 2 : 32;
  function addPoint(point: ZonePoint) {
    if (!disabled && points.length < maximum) onChange([...points, point]);
  }
  return (
    <>
      <p className="cal-hint" id="incident-drawing-help">
        {type === "line_crossing"
          ? "Draw two endpoints. Side A and side B determine the crossing direction."
          : "Click around the boundary in order. The last point joins the first."}{" "}
        Use the coordinate editor below to draw with a keyboard.
      </p>
      <svg
        className="incident-canvas"
        viewBox={`0 0 ${frame.width} ${frame.height}`}
        role="img"
        aria-label={`Draw a zone on ${frame.camera_id}`}
        aria-describedby="incident-drawing-help"
        onClick={(event) =>
          addPoint(
            zonePoint(
              event.clientX,
              event.clientY,
              event.currentTarget.getBoundingClientRect(),
            ),
          )
        }
      >
        <image href={frame.image} width={frame.width} height={frame.height} />
        <RuleGeometry
          points={points}
          type={type}
          width={frame.width}
          height={frame.height}
        />
        {points.map(([x, y], index) => (
          <g key={index}>
            <circle
              cx={x * frame.width}
              cy={y * frame.height}
              r={frame.width / 100}
              className="incident-vertex"
              vectorEffect="non-scaling-stroke"
            />
            <text
              x={x * frame.width}
              y={y * frame.height}
              fontSize={frame.width / 70}
              textAnchor="middle"
              dominantBaseline="central"
              fill="white"
            >
              {index + 1}
            </text>
          </g>
        ))}
      </svg>
      <div className="cal-actions">
        <span className="tag">
          {points.length} / {maximum} points
        </span>
        <button
          className="button"
          type="button"
          disabled={disabled || !points.length}
          onClick={() => onChange(points.slice(0, -1))}
        >
          Undo point
        </button>
        <button
          className="button"
          type="button"
          disabled={disabled || !points.length}
          onClick={() => onChange([])}
        >
          Clear drawing
        </button>
      </div>
      <details className="incident-coordinates">
        <summary>Edit point coordinates</summary>
        <p className="cal-hint">
          Coordinates are percentages from the left and top of the image.
        </p>
        {points.map((point, index) => (
          <div className="cal-fields" key={index}>
            {([0, 1] as const).map((axis) => (
              <label key={axis}>
                Point {index + 1} {axis === 0 ? "horizontal" : "vertical"} (%)
                <input
                  type="number"
                  min="0"
                  max="100"
                  step="any"
                  disabled={disabled}
                  value={Number((point[axis] * 100).toFixed(4))}
                  onChange={(event) => {
                    const value = event.target.valueAsNumber;
                    if (!Number.isFinite(value) || value < 0 || value > 100)
                      return;
                    onChange(
                      points.map((current, position) =>
                        position === index
                          ? (current.map((n, dimension) =>
                              dimension === axis ? value / 100 : n,
                            ) as ZonePoint)
                          : current,
                      ),
                    );
                  }}
                />
              </label>
            ))}
          </div>
        ))}
        <button
          className="button"
          type="button"
          disabled={disabled || points.length >= maximum}
          onClick={() => addPoint([0.5, 0.5])}
        >
          Add point at centre
        </button>
      </details>
    </>
  );
}

function IncidentEvidence({
  event,
  cameraName,
}: {
  event: IncidentEvent;
  cameraName: string;
}) {
  return (
    <>
      {event.image ? (
        <figure className="incident-evidence">
          <svg
            viewBox={`0 0 ${event.width} ${event.height}`}
            role="img"
            aria-label={
              event.type === "occupancy"
                ? `Alert evidence for ${event.zone_name}, ${event.count} objects`
                : `Alert evidence for ${event.zone_name}, track ${event.track_id}`
            }
          >
            <image
              href={event.image}
              width={event.width}
              height={event.height}
            />
            <IncidentOverlay event={event} />
          </svg>
          <figcaption>
            Retained trigger image · region revision {event.zone_revision}.
            Dashed green: rule geometry · colored boxes: triggering objects,
            with a stable color per track ID.
            {event.evidence_truncated &&
              " Only the first 32 objects are highlighted."}
          </figcaption>
        </figure>
      ) : (
        <p className="cal-hint">The alert image is unavailable.</p>
      )}
      <dl className="camera-facts">
        <div>
          <dt>
            {event.type === "occupancy" ? "Occupancy at alert" : "Object"}
          </dt>
          <dd>{incidentSubject(event)}</dd>
        </div>
        {(event.type === "dwell" || event.type === "occupancy") && (
          <>
            <div>
              <dt>
                {event.type === "occupancy"
                  ? "Time above threshold at alert"
                  : "Time in region at alert"}
              </dt>
              <dd>{dwellDuration(event.dwell_seconds)}</dd>
            </div>
            <div>
              <dt>
                {event.type === "occupancy"
                  ? "Threshold first reached"
                  : "First seen in zone"}
              </dt>
              <dd>{timeLabel(event.started_at_unix_s, true)}</dd>
            </div>
          </>
        )}
        <div>
          <dt>Triggered</dt>
          <dd>{timeLabel(event.captured_at_unix_s, true)}</dd>
        </div>
        {event.timing_source === "recording_media" && (
          <div>
            <dt>Recording position</dt>
            <dd>
              {dwellDuration(event.timestamp_s)} · frame {event.frame_index + 1}
            </dd>
          </div>
        )}
        <div>
          <dt>Rule threshold</dt>
          <dd>
            {event.type === "dwell"
              ? `${event.zone.dwell_seconds} seconds`
              : incidentCondition(event.zone)}
          </dd>
        </div>
        <div>
          <dt>Camera</dt>
          <dd>{cameraName}</dd>
        </div>
      </dl>
      {event.acknowledged_at && (
        <p className="cal-hint" role="status">
          Reviewed {new Date(event.acknowledged_at).toLocaleString()}
        </p>
      )}
    </>
  );
}

function CameraActivity({
  mode,
  cameras,
  cameraId,
  cameraName,
  camera,
  focusIncident,
  onRegionSaved,
  onEnableSound,
  onReviewed,
}: IncidentActions & {
  mode: WorkspaceMode;
  cameras: Camera[];
  cameraId: string;
  cameraName: string;
  camera: Camera;
}) {
  const [zones, setZones] = useState<IncidentZone[]>([]);
  const [events, setEvents] = useState<IncidentEvent[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [state, setState] = useState<"open" | "reviewed" | "all">("open");
  const [eventType, setEventType] = useState<IncidentType | "all">("all");
  const [refresh, setRefresh] = useState(0);
  const [pollError, setPollError] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [frame, setFrame] = useState<Frame | null>(null);
  const [frameError, setFrameError] = useState("");
  const [frameLoading, setFrameLoading] = useState(false);
  const [frameRefresh, setFrameRefresh] = useState(0);
  const [name, setName] = useState("");
  const [seconds, setSeconds] = useState("0");
  const [type, setType] = useState<RuleType>("region_count");
  const [direction, setDirection] = useState<CrossingDirection>("both");
  const [countThreshold, setCountThreshold] = useState("5");
  const [classes, setClasses] = useState("0");
  const [notificationSound, setNotificationSound] = useState(false);
  const [soundFeedback, setSoundFeedback] = useState("");
  const [soundEnabling, setSoundEnabling] = useState(false);
  const [points, setPoints] = useState<ZonePoint[]>([]);
  const [editing, setEditing] = useState<IncidentZone | null>(null);
  const [editorOpen, setEditorOpen] = useState(false);
  const [reusing, setReusing] = useState(false);
  const [reusedFrom, setReusedFrom] = useState("");
  const [draftEnabled, setDraftEnabled] = useState(true);
  const [selectedId, setSelectedId] = useState("");
  const [detail, setDetail] = useState<IncidentEvent | null>(null);
  const [detailError, setDetailError] = useState("");
  const [detailRefresh, setDetailRefresh] = useState(0);
  const detailRef = useRef<HTMLElement>(null);
  const editorRef = useRef<HTMLFormElement>(null);
  const focusedRequest = useRef<number | null>(null);
  const actionController = useRef<AbortController | null>(null);
  useEffect(() => {
    actionController.current = new AbortController();
    return () => actionController.current?.abort();
  }, []);
  const cameraQuery = `camera=${encodeURIComponent(cameraId)}`;
  useEffect(() => {
    if (editorOpen) {
      editorRef.current?.focus();
      editorRef.current?.scrollIntoView({ block: "start", behavior: "smooth" });
    }
  }, [editorOpen]);
  const now = useIncidentClock(
    detail?.visit_status === "active" ||
      events.some((event) => event.visit_status === "active"),
  );

  useEffect(() => {
    if (!focusIncident || focusIncident.cameraId !== cameraId) return;
    setState("all");
    setEventType("all");
    setSelectedId(focusIncident.eventId);
    setDetailRefresh((value) => value + 1);
  }, [cameraId, focusIncident?.eventId, focusIncident?.requestId]);

  useEffect(() => {
    if (
      !focusIncident ||
      focusIncident.cameraId !== cameraId ||
      focusIncident.eventId !== detail?.id ||
      focusedRequest.current === focusIncident.requestId
    )
      return;
    focusedRequest.current = focusIncident.requestId;
    detailRef.current?.focus();
  }, [cameraId, detail, focusIncident]);

  useEffect(() => {
    const controller = new AbortController();
    let polling = false;
    async function poll() {
      if (polling) return;
      polling = true;
      try {
        const [zoneResult, eventResult] = await Promise.all([
          mode === "analytics"
            ? request<{ zones: IncidentZone[] }>(
                `/api/incidents/zones?${cameraQuery}`,
                undefined,
                controller.signal,
              )
            : Promise.resolve({ zones: [] }),
          mode === "incidents"
            ? request<{ events: IncidentEvent[] }>(
                `/api/incidents/events?${cameraQuery}&state=${state}${eventType === "all" ? "" : `&type=${eventType}`}`,
                undefined,
                controller.signal,
              )
            : Promise.resolve({ events: [] }),
        ]);
        if (!controller.signal.aborted) {
          setZones(zoneResult.zones);
          setEvents(eventResult.events);
          setDetail((previous) =>
            previous
              ? mergeIncidentProgress(
                  previous,
                  eventResult.events.find((event) => event.id === previous.id),
                )
              : previous,
          );
          setLoaded(true);
          setPollError("");
        }
      } catch (error) {
        if (!controller.signal.aborted) setPollError(message(error));
      } finally {
        polling = false;
      }
    }
    void poll();
    const timer = setInterval(poll, 5000);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [cameraQuery, state, eventType, refresh, mode]);

  useEffect(() => {
    if (mode !== "analytics") return;
    const controller = new AbortController();
    setFrameLoading(true);
    setFrameError("");
    void request<{ frame: Frame | null }>(
      `/api/cameras/${encodeURIComponent(cameraId)}/frame`,
      undefined,
      controller.signal,
    )
      .then((result) => {
        if (!controller.signal.aborted) setFrame(result.frame);
      })
      .catch((error) => {
        if (!controller.signal.aborted) setFrameError(message(error));
      })
      .finally(() => {
        if (!controller.signal.aborted) setFrameLoading(false);
      });
    return () => controller.abort();
  }, [cameraId, frameRefresh, mode]);

  useEffect(() => {
    setDetail(null);
    setDetailError("");
    if (!selectedId) return;
    let active = true;
    let polling = false;
    let controller: AbortController | null = null;
    let timeout: ReturnType<typeof setTimeout>;
    async function poll() {
      if (polling) return;
      polling = true;
      const current = new AbortController();
      controller = current;
      timeout = setTimeout(() => current.abort(), 15000);
      try {
        const result = await request<{ event: IncidentEvent }>(
          `/api/incidents/events/${encodeURIComponent(selectedId)}?${cameraQuery}`,
          undefined,
          current.signal,
        );
        if (active) {
          setDetail((previous) =>
            previous?.id === result.event.id
              ? mergeIncidentProgress(previous, result.event)
              : result.event,
          );
          setDetailError("");
        }
      } catch (error) {
        if (active) setDetailError(message(error));
      } finally {
        clearTimeout(timeout);
        polling = false;
      }
    }
    void poll();
    const timer = setInterval(poll, 5000);
    return () => {
      active = false;
      controller?.abort();
      clearTimeout(timeout);
      clearInterval(timer);
    };
  }, [selectedId, cameraQuery, detailRefresh]);

  function resetDraft() {
    setEditorOpen(false);
    setReusing(false);
    setReusedFrom("");
    setDraftEnabled(true);
    setEditing(null);
    setName("");
    setSeconds("0");
    setType("region_count");
    setDirection("both");
    setCountThreshold("5");
    setClasses("0");
    setNotificationSound(false);
    setSoundFeedback("");
    setPoints([]);
  }
  function useRule(rule: IncidentZone, sourceName: string) {
    const settings = reusableRuleSettings(rule);
    resetDraft();
    setName(settings.name);
    setType(settings.type);
    setSeconds(String(settings.dwell_seconds));
    setClasses(settings.class_ids.join(", "));
    setDirection(settings.direction ?? "both");
    setCountThreshold(String(settings.count_threshold ?? 5));
    setNotificationSound(settings.notification_sound);
    setDraftEnabled(settings.enabled);
    setReusedFrom(`${sourceName} · ${rule.name}`);
    setEditorOpen(true);
  }
  async function enableSound() {
    setSoundEnabling(true);
    try {
      const enabled = await onEnableSound?.();
      setSoundFeedback(
        enabled
          ? "Test sound played. Keep this dashboard open to hear alerts."
          : "This browser could not play audio. Try Test sound again; visual alerts will still appear.",
      );
    } catch {
      setSoundFeedback(
        "This browser could not play audio. Try Test sound again; visual alerts will still appear.",
      );
    } finally {
      setSoundEnabling(false);
    }
  }
  async function perform(action: () => Promise<void>) {
    if (busy) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await action();
      setRefresh((value) => value + 1);
    } catch (error) {
      setError(message(error));
    } finally {
      setBusy(false);
    }
  }
  const currentDetail =
    detail &&
    mergeIncidentProgress(
      detail,
      events.find((event) => event.id === detail.id),
    );

  return (
    <>
      {(error || pollError) && (
        <div className="notice error" role="alert">
          {error || pollError}
        </div>
      )}
      {notice && (
        <div className="cal-notice" role="status">
          {notice}
        </div>
      )}
      {mode === "analytics" && (
        <>
          <section className="cal-panel" aria-label="Saved analytics rules">
            <div className="section-heading">
              <div>
                <h2>Rules for {cameraName}</h2>
              </div>
              <span className="tag">
                {zones.filter((zone) => zone.enabled).length} enabled
              </span>
            </div>
            <div className="cal-actions analysis-actions">
              <button
                className="button primary"
                disabled={busy || editorOpen || reusing}
                onClick={() => {
                  resetDraft();
                  setEditorOpen(true);
                }}
              >
                New rule
              </button>
              <button
                className="button"
                disabled={busy || editorOpen || reusing}
                onClick={() => {
                  resetDraft();
                  setReusing(true);
                }}
              >
                Reuse rule
              </button>
            </div>
            {!loaded && !pollError && <p role="status">Loading rules…</p>}
            <div className="incident-zones">
              {zones.map((zone) => (
                <article key={zone.id}>
                  <div>
                    <strong>{zone.name}</strong>
                    <p>
                      {ruleTypes[zone.type ?? "dwell"]} ·{" "}
                      {zone.enabled ? "Enabled" : "Disabled"}
                    </p>
                    <p>{incidentCondition(zone)}</p>
                  </div>
                  <div className="cal-actions">
                    <button
                      className="button"
                      disabled={busy}
                      onClick={() => {
                        resetDraft();
                        setEditing(zone);
                        setEditorOpen(true);
                        setDraftEnabled(zone.enabled);
                        setName(zone.name);
                        setSeconds(String(zone.dwell_seconds));
                        setType(zone.type ?? "dwell");
                        setDirection(zone.direction ?? "both");
                        setCountThreshold(String(zone.count_threshold ?? 5));
                        setClasses(zone.class_ids.join(", "));
                        setNotificationSound(zone.notification_sound);
                        setSoundFeedback("");
                        setPoints(zone.polygon.map(([x, y]) => [x, y]));
                        editorRef.current?.focus();
                        editorRef.current?.scrollIntoView({
                          block: "start",
                          behavior: "smooth",
                        });
                      }}
                    >
                      Edit {zone.name}
                    </button>
                    <button
                      className="button"
                      disabled={busy}
                      onClick={() =>
                        void perform(async () => {
                          await request(
                            "/api/incidents/zones",
                            zoneChange(zone, !zone.enabled),
                            actionController.current?.signal,
                          );
                          if (editing?.id === zone.id) resetDraft();
                          setNotice(
                            `${zone.name} ${zone.enabled ? "disabled" : "enabled"}.`,
                          );
                        })
                      }
                    >
                      {zone.enabled ? "Disable" : "Enable"} {zone.name}
                    </button>
                    <button
                      className="text-button"
                      disabled={busy}
                      onClick={() =>
                        void perform(async () => {
                          await request(
                            `/api/incidents/zones/${encodeURIComponent(zone.id)}/delete`,
                            { camera_id: cameraId, revision: zone.revision },
                            actionController.current?.signal,
                          );
                          if (editing?.id === zone.id) resetDraft();
                          setNotice(
                            `${zone.name} deleted. Existing incidents remain available.`,
                          );
                        })
                      }
                    >
                      Delete {zone.name}
                    </button>
                  </div>
                </article>
              ))}
            </div>
            {loaded && !zones.length && (
              <p className="cal-hint">
                No rules yet. Create a rule or reuse settings from another
                camera.
              </p>
            )}
          </section>
          {reusing && (
            <ReuseRule
              cameras={cameras}
              targetCameraId={cameraId}
              onChoose={useRule}
              onCancel={() => setReusing(false)}
            />
          )}
          {editorOpen && (
            <section
              className="cal-panel analytics-rule-editor"
              aria-label="Configure camera analytics"
            >
              <form
                ref={editorRef}
                tabIndex={-1}
                onSubmit={(event) => {
                  event.preventDefault();
                  void perform(async () => {
                    validateIncidentGeometry(points, type);
                    const classIds = parseClassIds(classes);
                    const timed = type === "dwell" || type === "occupancy";
                    const dwellSeconds = timed ? Number(seconds) : 0;
                    const count = Number(countThreshold);
                    if (!name.trim()) throw new Error("Give this rule a name.");
                    if (
                      !Number.isFinite(dwellSeconds) ||
                      dwellSeconds < (type === "dwell" ? 1 : 0) ||
                      dwellSeconds > 86400
                    )
                      throw new Error(
                        `Hold time must be between ${type === "dwell" ? 1 : 0} and 86400 seconds.`,
                      );
                    if (
                      type === "occupancy" &&
                      (!Number.isInteger(count) || count < 1 || count > 4096)
                    )
                      throw new Error(
                        "Occupancy threshold must be between 1 and 4096 objects.",
                      );
                    const rule = {
                      type,
                      class_ids: classIds,
                      dwell_seconds: dwellSeconds,
                      ...(type === "line_crossing" ? { direction } : {}),
                      ...(type === "occupancy"
                        ? { count_threshold: count }
                        : {}),
                    };
                    await request(
                      "/api/incidents/zones",
                      {
                        camera_id: cameraId,
                        name: name.trim(),
                        polygon: points,
                        ...rule,
                        notification_sound:
                          type === "region_count" ? false : notificationSound,
                        enabled: draftEnabled,
                        ...(editing
                          ? { id: editing.id, revision: editing.revision }
                          : {}),
                      },
                      actionController.current?.signal,
                    );
                    if (actionController.current?.signal.aborted) return;
                    const confirmation = {
                      title: `Rule "${name.trim()}" ${editing ? "updated" : "created"}`,
                      detail: `${cameraName} (${cameraId}) · ${incidentCondition(rule)}${!draftEnabled ? " This rule is disabled." : ""}`,
                    };
                    if (onRegionSaved) onRegionSaved(confirmation);
                    else
                      setNotice(
                        `${confirmation.title}. ${confirmation.detail}`,
                      );
                    resetDraft();
                  });
                }}
              >
                <div className="analysis-editor-header">
                  <h2>{editing ? `Edit ${editing.name}` : "New rule"}</h2>
                  <button
                    className="text-button"
                    type="button"
                    disabled={busy}
                    onClick={resetDraft}
                  >
                    Cancel
                  </button>
                </div>
                {reusedFrom && (
                  <p className="cal-notice" role="status">
                    Settings copied from {reusedFrom}. Draw a new area on{" "}
                    {cameraName}. Changes to this copy do not affect the
                    original.
                  </p>
                )}
                <h3 className="analysis-step">1. Choose a rule type</h3>
                <fieldset className="analytics-methods">
                  <legend>Rule type</legend>
                  {(Object.entries(ruleTypes) as [RuleType, string][]).map(
                    ([value, label]) => (
                      <label
                        key={value}
                        className={type === value ? "selected" : ""}
                      >
                        <input
                          type="radio"
                          name="analytics-method"
                          value={value}
                          aria-label={label}
                          checked={type === value}
                          disabled={busy}
                          onChange={() => {
                            if (
                              (type === "line_crossing") !==
                              (value === "line_crossing")
                            )
                              setPoints([]);
                            setType(value);
                            setSeconds(value === "dwell" ? "120" : "0");
                            if (value === "region_count") {
                              setNotificationSound(false);
                              setSoundFeedback("");
                            }
                          }}
                        />
                        <span>
                          <strong>{label}</strong>
                          <small>{ruleDescriptions[value]}</small>
                        </span>
                      </label>
                    ),
                  )}
                </fieldset>
                <div className="cal-fields">
                  {(type === "dwell" || type === "occupancy") && (
                    <label>
                      {type === "dwell"
                        ? "Dwell time (seconds)"
                        : "Hold time (seconds)"}
                      <input
                        type="number"
                        required
                        min={type === "dwell" ? "1" : "0"}
                        max="86400"
                        step="any"
                        value={seconds}
                        onChange={(event) => setSeconds(event.target.value)}
                        disabled={busy}
                      />
                    </label>
                  )}
                  {type === "occupancy" && (
                    <label>
                      Occupancy threshold (objects)
                      <input
                        type="number"
                        min="1"
                        max="4096"
                        step="1"
                        required
                        disabled={busy}
                        value={countThreshold}
                        onChange={(event) =>
                          setCountThreshold(event.target.value)
                        }
                      />
                    </label>
                  )}
                  {type === "line_crossing" && (
                    <label>
                      Crossing direction
                      <select
                        value={direction}
                        disabled={busy}
                        onChange={(event) =>
                          setDirection(event.target.value as CrossingDirection)
                        }
                      >
                        <option value="both">Either direction</option>
                        <option value="a_to_b">A → B</option>
                        <option value="b_to_a">B → A</option>
                      </select>
                    </label>
                  )}
                </div>
                <p className="cal-hint">
                  {classes.trim() === "0"
                    ? "Track people."
                    : `Track object classes ${classes}.`}
                </p>
                <details
                  className="analysis-settings"
                  open={classes.trim() !== "0" || undefined}
                >
                  <summary>Advanced: object classes</summary>
                  <label>
                    Class IDs
                    <input
                      required
                      value={classes}
                      onChange={(event) => setClasses(event.target.value)}
                      disabled={busy}
                      aria-describedby="incident-class-help"
                    />
                  </label>
                  <p className="cal-hint" id="incident-class-help">
                    0 means person with the default detector. For other objects,
                    enter detector class IDs separated by commas.
                  </p>
                </details>
                {type !== "region_count" && (
                  <label className="incident-sound-option">
                    <input
                      type="checkbox"
                      checked={notificationSound}
                      disabled={busy || soundEnabling}
                      onChange={(event) => {
                        setNotificationSound(event.target.checked);
                        setSoundFeedback("");
                        if (event.target.checked) void enableSound();
                      }}
                    />
                    Play notification sound
                  </label>
                )}
                <p className="cal-hint">
                  {type === "region_count"
                    ? "Counting records observed activity without creating alerts or playing sound."
                    : type === "dwell"
                      ? "One alert per continuous visit."
                      : type === "occupancy"
                        ? "One alert while the count stays at or above the threshold. Use a queue region to monitor congestion."
                        : type === "line_crossing"
                          ? "An alert requires an observed crossing of the drawn segment. Tracking gaps do not count as crossings."
                          : "An alert requires an observed transition across the boundary. An object first detected inside is not an entry."}{" "}
                  {type !== "region_count" &&
                    "Sound plays in an open dashboard after audio is enabled in that browser."}
                </p>
                {type !== "region_count" && notificationSound && (
                  <button
                    className="button"
                    type="button"
                    disabled={busy || soundEnabling}
                    onClick={() => void enableSound()}
                  >
                    {soundEnabling ? "Enabling sound…" : "Test sound"}
                  </button>
                )}
                {soundFeedback && (
                  <p className="cal-hint" role="status">
                    {soundFeedback}
                  </p>
                )}
                <h3 className="analysis-step">
                  2. Draw {type === "line_crossing" ? "a line" : "a region"} on{" "}
                  {cameraName}
                </h3>
                <div className="cal-actions">
                  <button
                    type="button"
                    className="button"
                    disabled={frameLoading}
                    onClick={() => setFrameRefresh((value) => value + 1)}
                  >
                    Refresh camera image
                  </button>
                  {frame && (
                    <small className="cal-hint">
                      {frame.timestamp_source === "recording_preview"
                        ? "First recorded frame · ready for rules"
                        : timeLabel(frame.captured_at_unix_s, true)}
                    </small>
                  )}
                </div>
                {frameError && (
                  <p className="notice error" role="alert">
                    {frameError}
                  </p>
                )}
                {frameLoading && <p role="status">Loading camera image…</p>}
                {!frame && !frameLoading && !frameError && (
                  <p className="cal-hint">
                    No retained image is available for this camera yet. Enable
                    tracking in Cameras, then refresh the camera image to draw a
                    rule.
                  </p>
                )}
                {frame && (
                  <ZoneEditor
                    frame={frame}
                    points={points}
                    type={type}
                    disabled={busy}
                    onChange={setPoints}
                  />
                )}
                <h3 className="analysis-step">3. Name and save</h3>
                <label>
                  Rule name
                  <input
                    required
                    maxLength={100}
                    value={name}
                    onChange={(event) => setName(event.target.value)}
                    disabled={busy}
                    placeholder="Loading area"
                  />
                </label>
                <label className="incident-sound-option">
                  <input
                    type="checkbox"
                    checked={draftEnabled}
                    disabled={busy}
                    onChange={(event) => setDraftEnabled(event.target.checked)}
                  />
                  Enable this rule
                </label>
                <p className="analytics-save-target">
                  Save to <strong>{cameraName}</strong>
                </p>
                <div className="cal-actions">
                  <button
                    className="button primary"
                    disabled={
                      busy ||
                      !frame ||
                      points.length < (type === "line_crossing" ? 2 : 3)
                    }
                  >
                    {editing ? "Save rule changes" : "Save rule"}
                  </button>
                </div>
              </form>
            </section>
          )}
          <Analytics camera={camera} frame={frame} zones={zones} />
        </>
      )}
      {mode === "incidents" && (
        <div className="incident-review">
          <section
            className="cal-panel incident-inbox"
            aria-label="Alert inbox"
          >
            <div className="section-heading">
              <div>
                <span className="eyebrow">REVIEW ACTIVITY</span>
                <h2>Alert inbox</h2>
              </div>
              <span className="tag">{events.length}</span>
            </div>
            <div className="cal-actions">
              <label>
                Review status
                <select
                  value={state}
                  onChange={(event) => {
                    setState(event.target.value as typeof state);
                    setEvents([]);
                    setLoaded(false);
                  }}
                >
                  <option value="open">Needs review</option>
                  <option value="reviewed">Reviewed</option>
                  <option value="all">All alerts</option>
                </select>
              </label>
              <label>
                Rule type
                <select
                  value={eventType}
                  onChange={(event) => {
                    setEventType(event.target.value as typeof eventType);
                    setEvents([]);
                    setLoaded(false);
                  }}
                >
                  <option value="all">All rule types</option>
                  {Object.entries(incidentTypes).map(([value, label]) => (
                    <option key={value} value={value}>
                      {label}
                    </option>
                  ))}
                </select>
              </label>
              <button
                className="button"
                onClick={() => setRefresh((value) => value + 1)}
              >
                Refresh inbox
              </button>
            </div>
            <p className="cal-hint">
              Latest 100 alerts matching these filters. Updates every five
              seconds. The sidebar count includes alerts needing review across
              all cameras.
            </p>
            {!loaded && !pollError && <p role="status">Loading alerts…</p>}
            {loaded && !events.length && (
              <p className="cal-hint">
                {state === "open" && eventType === "all"
                  ? "No alerts need review."
                  : "No alerts match these filters."}
              </p>
            )}
            <div className="incident-list">
              {events.map((event) => (
                <button
                  key={event.id}
                  className={selectedId === event.id ? "selected" : ""}
                  onClick={() => setSelectedId(event.id)}
                  aria-pressed={selectedId === event.id}
                >
                  <strong>{incidentTitle(event)}</strong>
                  <span>{incidentVisitDescription(event, now)}</span>
                  <small>
                    {cameraName} · {timeLabel(event.captured_at_unix_s, true)} ·{" "}
                    {event.acknowledged_at ? "Reviewed" : "Needs review"}
                  </small>
                </button>
              ))}
            </div>
            {selectedId && (
              <section
                ref={detailRef}
                tabIndex={-1}
                className="incident-detail"
                aria-label="Selected alert"
              >
                {detailError && (
                  <>
                    <p className="notice error" role="alert">
                      {detailError}
                    </p>
                    <button
                      className="button"
                      onClick={() => setDetailRefresh((value) => value + 1)}
                    >
                      Retry evidence
                    </button>
                  </>
                )}
                {!detail && !detailError && (
                  <p role="status">Loading alert evidence…</p>
                )}
                {currentDetail && (
                  <>
                    <h3>{incidentTitle(currentDetail)}</h3>
                    <p className="incident-summary">
                      {incidentVisitDescription(currentDetail, now)}
                    </p>
                    <IncidentEvidence
                      event={currentDetail}
                      cameraName={cameraName}
                    />
                    <button
                      className="button primary"
                      disabled={busy || Boolean(currentDetail.acknowledged_at)}
                      onClick={() =>
                        void perform(async () => {
                          const result = await request<{
                            event: IncidentEvent;
                          }>(
                            `/api/incidents/events/${encodeURIComponent(currentDetail.id)}/ack`,
                            { camera_id: cameraId },
                            actionController.current?.signal,
                          );
                          setDetail({ ...currentDetail, ...result.event });
                          onReviewed?.();
                          setNotice("Alert marked as reviewed.");
                        })
                      }
                    >
                      {currentDetail.acknowledged_at
                        ? "Reviewed"
                        : "Mark as reviewed"}
                    </button>
                  </>
                )}
              </section>
            )}
          </section>
        </div>
      )}
    </>
  );
}

function ActivityWorkspace({
  cameras,
  mode,
  focusAnalytics,
  configureAnalytics,
  focusIncident,
  onRegionSaved,
  onEnableSound,
  onReviewed,
  needsReview,
  groups = [],
  focusGroundIncident,
  openGroundRules,
  groupNeedsReview,
}: IncidentActions & { cameras: Camera[]; mode: WorkspaceMode }) {
  const [enabled, setEnabled] = useState<boolean | null>(null);
  const [statusRetry, setStatusRetry] = useState(0);
  const preferredCameraId =
    cameras.find((camera) => camera.status === "live")?.id ||
    cameras[0]?.id ||
    "";
  const [cameraId, setCameraId] = useState(preferredCameraId);
  const [error, setError] = useState("");
  const handledFocus = useRef<number | null>(null);
  const selectedCamera = cameras.find((camera) => camera.id === cameraId);
  const groundGroups = groups.filter((group) => group.mode === "overlapping");
  const selectedGroup = groundGroups.find(
    (group) => groupScope(group.id) === cameraId,
  );
  const handledGroundFocus = useRef<number | null>(null);
  const focus = mode === "analytics" ? focusAnalytics : focusIncident;
  useEffect(() => {
    if (
      focus &&
      handledFocus.current !== focus.requestId &&
      cameras.some((camera) => camera.id === focus.cameraId)
    ) {
      handledFocus.current = focus.requestId;
      setCameraId(focus.cameraId);
      return;
    }
    if (!cameras.some((camera) => camera.id === cameraId) && !selectedGroup)
      // Camera data can arrive just before a user chooses a group. Do not let
      // this render's fallback overwrite that newer selection.
      setCameraId((current) =>
        current === cameraId ? preferredCameraId : current,
      );
  }, [cameras, cameraId, selectedGroup, focus?.cameraId, focus?.requestId]);
  useEffect(() => {
    if (
      mode === "incidents" &&
      focusGroundIncident &&
      handledGroundFocus.current !== focusGroundIncident.requestId &&
      groundGroups.some((group) => group.id === focusGroundIncident.groupId)
    ) {
      handledGroundFocus.current = focusGroundIncident.requestId;
      setCameraId(groupScope(focusGroundIncident.groupId));
    }
  }, [mode, groups, focusGroundIncident]);
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    void request<{ enabled: boolean }>(
      "/api/incidents/status",
      undefined,
      controller.signal,
    )
      .then((result) => {
        if (!controller.signal.aborted) setEnabled(result.enabled);
      })
      .catch((error) => {
        if (!controller.signal.aborted) setError(message(error));
      });
    return () => controller.abort();
  }, [statusRetry]);
  return (
    <main className={`calibration-workspace ${mode}-workspace`}>
      {error && (
        <div className="notice error" role="alert">
          {error}
        </div>
      )}
      {enabled === null &&
        (error ? (
          <button
            className="button"
            onClick={() => setStatusRetry((value) => value + 1)}
          >
            Retry alert status
          </button>
        ) : (
          <p role="status">Checking rules…</p>
        ))}
      {enabled === false && (
        <section className="cal-panel">
          <h2>Counting and alerts are not enabled</h2>
          <p>
            Enable incidents for this deployment to draw rules and review
            retained event evidence.
          </p>
        </section>
      )}
      {enabled && (
        <>
          <section
            className="cal-panel analytics-camera-choice"
            aria-label="Selected camera"
          >
            <span className="eyebrow">
              {mode === "analytics" ? "RULES FOR" : "REVIEW BY SOURCE"}
            </span>
            <label>
              {groundGroups.length ? "Camera or group" : "Camera"}
              <select
                value={cameraId}
                disabled={!cameras.length && !groundGroups.length}
                onChange={(event) => setCameraId(event.target.value)}
              >
                {cameras.map((camera) => (
                  <option value={camera.id} key={camera.id}>
                    {camera.name || camera.id} · {camera.status}
                    {mode === "incidents" && (needsReview?.[camera.id] ?? 0) > 0
                      ? ` · ${needsReview![camera.id]} need review`
                      : ""}
                  </option>
                ))}
                {groundGroups.map((group) => (
                  <option key={group.id} value={groupScope(group.id)}>
                    {group.name} · Ground plane
                    {mode === "incidents" &&
                    (groupNeedsReview?.[group.id] ?? 0) > 0
                      ? ` · ${groupNeedsReview![group.id]} need review`
                      : ""}
                  </option>
                ))}
              </select>
            </label>
            {selectedCamera && (
              <p className="cal-hint">
                {mode === "analytics"
                  ? "Create rules for"
                  : "Showing alerts from"}{" "}
                <strong>{selectedCamera.name || cameraId}</strong>.
                {mode === "analytics" &&
                  " Reuse settings from another camera, or start fresh."}
              </p>
            )}
            {mode === "incidents" && selectedCamera && configureAnalytics && (
              <button
                className="button"
                onClick={() => configureAnalytics(cameraId)}
              >
                Edit rules for {selectedCamera.name || cameraId}
              </button>
            )}
          </section>
          {selectedGroup &&
            (mode === "incidents" ? (
              <GroundAlerts
                key={selectedGroup.id}
                group={selectedGroup}
                focus={focusGroundIncident}
                onReviewed={onReviewed}
                editRules={
                  openGroundRules
                    ? () => openGroundRules(selectedGroup.id)
                    : undefined
                }
              />
            ) : (
              <section className="cal-panel" aria-label="Ground-plane rules">
                <h2>{selectedGroup.name} · Ground-plane rules</h2>
                <p>
                  Draw regions and crossing lines on the shared map. Rules count
                  each confirmed global track once across the group.
                </p>
                <p>
                  Rules use metres and the active calibration. Recalibration
                  requires redrawing their boundaries.
                </p>
                {openGroundRules && (
                  <button
                    className="button primary"
                    onClick={() => openGroundRules(selectedGroup.id)}
                  >
                    Edit rules on map
                  </button>
                )}
              </section>
            ))}
          {!cameras.length && !groundGroups.length && (
            <section className="cal-panel">
              <h2>No cameras registered</h2>
              <p>Add a camera in Cameras to create rules and review alerts.</p>
            </section>
          )}
          {mode === "analytics" &&
            selectedCamera?.status !== "live" &&
            selectedCamera && (
              <p className="cal-notice" role="status">
                {selectedCamera.source_type === "recording" ? (
                  selectedCamera.status === "completed" ? (
                    "Processing finished. Play saved results in Live view, or choose Run again in Cameras."
                  ) : (
                    "Recording stopped. Set up rules using its preview, then process the recording in Cameras."
                  )
                ) : (
                  <>
                    This camera is {selectedCamera.status}. You can set up rules
                    with its last saved image. Live results resume when tracking
                    starts.
                  </>
                )}
              </p>
            )}
          {selectedCamera?.health &&
            "incidents" in selectedCamera.health &&
            selectedCamera.health.incidents === null && (
              <p className="cal-notice" role="status">
                Rules are not running on this camera. Saved rules take effect
                when processing starts.
              </p>
            )}
          {selectedCamera && (
            <CameraActivity
              key={`${mode}/${cameraId}`}
              mode={mode}
              cameras={cameras}
              cameraId={cameraId}
              cameraName={selectedCamera.name || cameraId}
              camera={selectedCamera}
              focusIncident={focusIncident}
              onRegionSaved={onRegionSaved}
              onEnableSound={onEnableSound}
              onReviewed={onReviewed}
            />
          )}
        </>
      )}
    </main>
  );
}

/** Configure each camera independently of the monitor's viewing filter. */
export function AnalyticsWorkspace(
  props: IncidentActions & { cameras: Camera[] },
) {
  return <ActivityWorkspace {...props} mode="analytics" />;
}

/** Review immutable evidence and acknowledge incidents for the selected camera. */
export function Incidents(props: IncidentActions & { cameras: Camera[] }) {
  return <ActivityWorkspace {...props} mode="incidents" />;
}
