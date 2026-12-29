import { useEffect, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { GroundPoint } from "./groundView";
import {
  groundLineSides,
  groundRuleDraft,
  groundRuleInScope,
  groundRuleMetric,
  groundRuleMetricLabel,
  validateGroundGeometry,
} from "./groundRules.ts";
import type {
  GroundAnalytics,
  GroundDraft,
  GroundRule,
  GroundRuleScope,
} from "./groundRules";
import { incidentCondition, ruleDescriptions, ruleTypes } from "./incidents.ts";
import type { CrossingDirection, RuleType } from "./incidents";
import "./groundRules.css";

const message = (error: unknown) =>
  error instanceof Error
    ? error.message
    : "Could not update ground-plane rules.";

async function request<T>(
  path: string,
  signal: AbortSignal,
  body?: unknown,
): Promise<T> {
  const response = await apiFetch(path, {
    signal,
    cache: "no-store",
    ...(body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok)
    throw new Error(result.error || "Ground-plane rules are unavailable.");
  return result as T;
}

export function useGroundRules(
  groupId: string,
  scope: GroundRuleScope | null,
  enabled: boolean,
) {
  const key = JSON.stringify([groupId, scope, enabled]);
  const [stored, setStored] = useState<{
    key: string;
    zones: GroundRule[];
    analytics: GroundAnalytics | null;
  } | null>(null);
  const [draft, setDraft] = useState<GroundDraft | null>(null);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [loadError, setLoadError] = useState("");
  const [notice, setNotice] = useState("");
  const [refresh, setRefresh] = useState(0);
  const actions = useRef<AbortController | null>(null);
  const revision = useRef(0);
  useEffect(() => {
    actions.current = new AbortController();
    setDraft(null);
    setOpen(false);
    setBusy(false);
    setError("");
    setNotice("");
    return () => actions.current?.abort();
  }, [key]);
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    let polling = false;
    async function poll() {
      if (polling || document.hidden) return;
      polling = true;
      const currentRevision = revision.current;
      try {
        const [zoneResult, analyticsResult] = await Promise.all([
          request<{ zones: GroundRule[] }>(
            `/api/incidents/ground-zones?group=${encodeURIComponent(groupId)}`,
            controller.signal,
          ),
          request<{ analytics: GroundAnalytics | null }>(
            `/api/incidents/ground-analytics?group=${encodeURIComponent(groupId)}`,
            controller.signal,
          ),
        ]);
        if (controller.signal.aborted || currentRevision !== revision.current)
          return;
        if (
          !Array.isArray(zoneResult.zones) ||
          zoneResult.zones.some((zone) => zone.group_id !== groupId)
        )
          throw new Error("Invalid ground-plane rules response.");
        setStored({
          key,
          zones: zoneResult.zones,
          analytics: analyticsResult.analytics,
        });
        setLoadError("");
      } catch (error) {
        if (!controller.signal.aborted) setLoadError(message(error));
      } finally {
        polling = false;
      }
    }
    void poll();
    const timer = window.setInterval(() => void poll(), 1000);
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [key, refresh]);
  const current = stored?.key === key ? stored : null;
  async function mutate(path: string, body: unknown, success: string) {
    const controller = actions.current;
    if (!controller || controller.signal.aborted || busy) return;
    revision.current += 1;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await request(path, controller.signal, body);
      if (controller.signal.aborted) return;
      setDraft(null);
      setNotice(success);
      setRefresh((value) => value + 1);
    } catch (error) {
      if (!controller.signal.aborted)
        setError(
          `${message(error)} Refresh the rules before retrying if another user changed them.`,
        );
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }
  return {
    zones: current?.zones || [],
    analytics: current?.analytics || null,
    loaded: Boolean(current),
    loadError,
    draft,
    setDraft,
    open,
    setOpen,
    busy,
    error,
    notice,
    refresh: () => setRefresh((value) => value + 1),
    edit: (rule: GroundRule | null) => {
      setError("");
      setNotice("");
      setDraft(groundRuleDraft(rule, scope));
      setOpen(true);
    },
    addPoint: (point: GroundPoint) =>
      setDraft((previous) =>
        previous &&
        !busy &&
        previous.points.length < (previous.type === "line_crossing" ? 2 : 32)
          ? { ...previous, points: [...previous.points, point] }
          : previous,
      ),
    save: async () => {
      if (!draft || !scope) return;
      try {
        validateGroundGeometry(draft.points, draft.type);
        const seconds =
          draft.type === "dwell" || draft.type === "occupancy"
            ? Number(draft.seconds)
            : 0;
        const count = Number(draft.count);
        if (!draft.name.trim()) throw new Error("Enter a rule name.");
        if (
          !Number.isFinite(seconds) ||
          seconds < (draft.type === "dwell" ? 1 : 0) ||
          seconds > 86400
        )
          throw new Error("Enter a valid duration up to 86400 seconds.");
        if (
          draft.type === "occupancy" &&
          (!Number.isInteger(count) || count < 1 || count > 4096)
        )
          throw new Error(
            "Enter an occupancy threshold between 1 and 4096 people.",
          );
        await mutate(
          "/api/incidents/ground-zones",
          {
            ...scope,
            name: draft.name.trim(),
            type: draft.type,
            polygon: draft.points,
            dwell_seconds: seconds,
            class_ids: [0],
            enabled: draft.enabled,
            notification_sound:
              draft.type === "region_count" ? false : draft.sound,
            ...(draft.type === "line_crossing"
              ? { direction: draft.direction }
              : {}),
            ...(draft.type === "occupancy" ? { count_threshold: count } : {}),
            ...(draft.editing
              ? { id: draft.editing.id, revision: draft.editing.revision }
              : {}),
          },
          `Rule “${draft.name.trim()}” saved.`,
        );
      } catch (error) {
        setError(message(error));
      }
    },
    toggle: (rule: GroundRule) =>
      mutate(
        "/api/incidents/ground-zones",
        {
          group_id: rule.group_id,
          calibration_version: rule.calibration_version,
          calibration_epoch: rule.calibration_epoch,
          id: rule.id,
          revision: rule.revision,
          name: rule.name,
          type: rule.type,
          polygon: rule.polygon,
          dwell_seconds: rule.dwell_seconds,
          class_ids: rule.class_ids,
          enabled: !rule.enabled,
          notification_sound: rule.notification_sound,
          ...(rule.type === "line_crossing"
            ? { direction: rule.direction }
            : {}),
          ...(rule.type === "occupancy"
            ? { count_threshold: rule.count_threshold }
            : {}),
        },
        `Rule “${rule.name}” ${rule.enabled ? "disabled" : "enabled"}.`,
      ),
    remove: (rule: GroundRule) =>
      mutate(
        `/api/incidents/ground-zones/${encodeURIComponent(rule.id)}/delete`,
        { group_id: groupId, revision: rule.revision },
        `Rule “${rule.name}” deleted.`,
      ),
  };
}

type RulesController = ReturnType<typeof useGroundRules>;

export function GroundRulesEditor({
  rules,
  scope,
  live,
  onOpenAlerts,
}: {
  rules: RulesController;
  scope: GroundRuleScope | null;
  live: boolean;
  onOpenAlerts?: () => void;
}) {
  const { draft, busy } = rules;
  const change = (patch: Partial<GroundDraft>) =>
    rules.setDraft((previous) =>
      previous ? { ...previous, ...patch } : previous,
    );
  let geometryValid = false;
  if (draft) {
    try {
      validateGroundGeometry(draft.points, draft.type);
      geometryValid = true;
    } catch {
      /* The drawing is still incomplete. */
    }
  }
  return (
    <section className="ground-rules-editor" aria-label="Ground-plane rules">
      <header>
        <h3>Ground-plane rules</h3>
        {onOpenAlerts && (
          <button className="text-button" onClick={onOpenAlerts}>
            View alerts
          </button>
        )}
      </header>
      <p className="cal-hint">
        Rules use metres and confirmed global identities. A person seen by both
        cameras counts once. Alerts appear in Alerts.
      </p>
      {rules.error && (
        <p className="cal-error" role="alert">
          {rules.error}{" "}
          <button
            type="button"
            className="text-button"
            onClick={rules.refresh}
            disabled={busy}
          >
            Refresh rules
          </button>
        </p>
      )}
      {rules.notice && (
        <p className="cal-notice" role="status">
          {rules.notice}
        </p>
      )}
      {rules.loadError && (
        <p className="cal-error" role="alert">
          {rules.loadError}{" "}
          <button type="button" className="text-button" onClick={rules.refresh}>
            Refresh rules
          </button>
        </p>
      )}
      {!draft ? (
        <>
          <ul className="ground-rules-list">
            {rules.zones.map((rule) => {
              const current = groundRuleInScope(rule, scope);
              const metric = live
                ? groundRuleMetric(rule, rules.analytics, scope)
                : null;
              return (
                <li key={rule.id} aria-label={`${rule.name} rule`}>
                  <strong>{rule.name}</strong>
                  <span>
                    {ruleTypes[rule.type]} ·{" "}
                    {!current
                      ? "Needs redraw after calibration change"
                      : rule.enabled
                        ? "Enabled"
                        : "Disabled"}
                  </span>
                  {current && rule.enabled && (
                    <small>{groundRuleMetricLabel(rule, metric)}</small>
                  )}
                  <p>{incidentCondition(rule)}</p>
                  <div className="ground-rule-actions">
                    <button
                      className="text-button"
                      disabled={busy || !scope}
                      aria-label={`Edit ${rule.name}`}
                      onClick={() => rules.edit(rule)}
                    >
                      Edit
                    </button>
                    <button
                      className="text-button"
                      disabled={busy || !current}
                      aria-label={`${rule.enabled ? "Disable" : "Enable"} ${rule.name}`}
                      onClick={() => void rules.toggle(rule)}
                    >
                      {rule.enabled ? "Disable" : "Enable"}
                    </button>
                    <button
                      className="text-button"
                      disabled={busy}
                      aria-label={`Delete ${rule.name}`}
                      onClick={() => void rules.remove(rule)}
                    >
                      Delete
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
          {!rules.zones.length && (
            <p className="cal-hint">
              {rules.loaded ? "No ground-plane rules yet." : "Loading rules…"}
            </p>
          )}
          <button
            type="button"
            className="button primary"
            disabled={!scope || busy}
            onClick={() => rules.edit(null)}
          >
            New rule
          </button>
        </>
      ) : (
        <form
          aria-label="Ground-plane rule editor"
          onSubmit={(event) => {
            event.preventDefault();
            void rules.save();
          }}
        >
          <header>
            <h3>{draft.editing ? `Edit ${draft.editing.name}` : "New rule"}</h3>
            <button
              type="button"
              className="text-button"
              disabled={busy}
              onClick={() => rules.setDraft(null)}
            >
              Cancel
            </button>
          </header>
          {draft.recalibrated && (
            <p className="cal-notice" role="status">
              Calibration changed. Redraw this rule on the current map before
              saving.
            </p>
          )}
          <label>
            Rule type
            <select
              value={draft.type}
              disabled={busy}
              onChange={(event) => {
                const type = event.target.value as RuleType;
                change({
                  type,
                  points:
                    (type === "line_crossing") !==
                    (draft.type === "line_crossing")
                      ? []
                      : draft.points,
                  seconds: type === "dwell" ? "120" : "0",
                });
              }}
            >
              {(Object.entries(ruleTypes) as [RuleType, string][]).map(
                ([type, name]) => (
                  <option value={type} key={type}>
                    {name}
                  </option>
                ),
              )}
            </select>
          </label>
          <p className="cal-hint">{ruleDescriptions[draft.type]}</p>
          <label>
            Rule name
            <input
              value={draft.name}
              maxLength={100}
              required
              disabled={busy}
              onChange={(event) => change({ name: event.target.value })}
            />
          </label>
          {(draft.type === "dwell" || draft.type === "occupancy") && (
            <label>
              {draft.type === "dwell"
                ? "Dwell time (seconds)"
                : "Hold time (seconds)"}
              <input
                type="number"
                min={draft.type === "dwell" ? 1 : 0}
                max="86400"
                step="any"
                required
                disabled={busy}
                value={draft.seconds}
                onChange={(event) => change({ seconds: event.target.value })}
              />
            </label>
          )}
          {draft.type === "occupancy" && (
            <label>
              Occupancy threshold (people)
              <input
                type="number"
                min="1"
                max="4096"
                step="1"
                required
                disabled={busy}
                value={draft.count}
                onChange={(event) => change({ count: event.target.value })}
              />
            </label>
          )}
          {draft.type === "line_crossing" && (
            <label>
              Crossing direction
              <select
                value={draft.direction}
                disabled={busy}
                onChange={(event) =>
                  change({ direction: event.target.value as CrossingDirection })
                }
              >
                <option value="both">Either direction</option>
                <option value="a_to_b">A → B</option>
                <option value="b_to_a">B → A</option>
              </select>
            </label>
          )}
          <fieldset className="ground-rule-coordinates" disabled={busy}>
            <legend>
              Draw {draft.type === "line_crossing" ? "a line" : "a region"}
            </legend>
            <p className="cal-hint">
              Click{" "}
              {draft.type === "line_crossing"
                ? "two points"
                : "around the boundary"}{" "}
              on the map above, or enter coordinates in metres below. X
              increases right; Y increases up.
            </p>
            {draft.points.map(([x, y], index) => (
              <div className="ground-rule-coordinate" key={index}>
                <span>{index + 1}</span>
                {([x, y] as number[]).map((value, axis) => (
                  <label key={axis}>
                    {axis === 0 ? "X" : "Y"} (m)
                    <input
                      type="number"
                      step="any"
                      min="-100000"
                      max="100000"
                      required
                      aria-label={`Point ${index + 1} ${axis === 0 ? "X" : "Y"} (m)`}
                      value={Number.isFinite(value) ? value : ""}
                      onChange={(event) =>
                        change({
                          points: draft.points.map((point, pointIndex) =>
                            pointIndex === index
                              ? (point.map((coordinate, coordinateAxis) =>
                                  coordinateAxis === axis
                                    ? event.target.valueAsNumber
                                    : coordinate,
                                ) as GroundPoint)
                              : point,
                          ),
                        })
                      }
                    />
                  </label>
                ))}
              </div>
            ))}
            <div className="ground-rule-actions">
              <button
                type="button"
                className="button"
                disabled={
                  draft.points.length >=
                  (draft.type === "line_crossing" ? 2 : 32)
                }
                onClick={() => rules.addPoint([0, 0])}
              >
                Add point
              </button>
              <button
                type="button"
                className="text-button"
                disabled={!draft.points.length}
                onClick={() => change({ points: draft.points.slice(0, -1) })}
              >
                Undo point
              </button>
              <button
                type="button"
                className="text-button"
                disabled={!draft.points.length}
                onClick={() => change({ points: [] })}
              >
                Clear drawing
              </button>
            </div>
            <small>
              {draft.points.length} / {draft.type === "line_crossing" ? 2 : 32}{" "}
              points
            </small>
          </fieldset>
          <label className="ground-rule-checkbox">
            <input
              type="checkbox"
              checked={draft.enabled}
              disabled={busy}
              onChange={(event) => change({ enabled: event.target.checked })}
            />
            Enabled
          </label>
          {draft.type !== "region_count" && (
            <label className="ground-rule-checkbox">
              <input
                type="checkbox"
                checked={draft.sound}
                disabled={busy}
                onChange={(event) => change({ sound: event.target.checked })}
              />
              Play notification sound
            </label>
          )}
          {draft.sound && draft.type !== "region_count" && (
            <p className="cal-hint">
              Sound plays in an open dashboard after alert sound is enabled.
            </p>
          )}
          <button
            className="button primary"
            type="submit"
            disabled={busy || !scope || !geometryValid}
          >
            {busy ? "Saving…" : "Save rule"}
          </button>
        </form>
      )}
    </section>
  );
}

export function GroundRuleOverlay({
  rule,
  project,
  label,
  draft = false,
}: {
  rule: { name: string; type: RuleType; polygon: GroundPoint[] };
  project: (point: GroundPoint) => GroundPoint;
  label?: string;
  draft?: boolean;
}) {
  const points = rule.polygon.filter((point) => point.every(Number.isFinite));
  if (!points.length) return null;
  const projected = points.map(project);
  const Shape =
    rule.type === "line_crossing" || points.length < 3 ? "polyline" : "polygon";
  return (
    <g
      className={`ground-rule${draft ? " ground-rule-draft" : ""}`}
      aria-label={
        draft ? "Draft ground-plane rule" : `${rule.name} ground-plane rule`
      }
    >
      <Shape points={projected.map((point) => point.join(",")).join(" ")} />
      {draft &&
        projected.map(([x, y], index) => (
          <circle cx={x} cy={y} r="5" key={index} />
        ))}
      {rule.type === "line_crossing" &&
        groundLineSides(points, project).map(({ label, point: [x, y] }) => (
          <text key={label} x={x} y={y} textAnchor="middle">
            {label}
          </text>
        ))}
      {!draft && (
        <text x={projected[0][0] + 8} y={projected[0][1] - 12}>
          {rule.name}
          {label ? ` · ${label}` : ""}
        </text>
      )}
    </g>
  );
}
