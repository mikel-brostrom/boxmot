import { useEffect, useState, type RefObject } from "react";
import { apiFetch } from "./auth";
import type { Frame } from "./domain";
import { lineSideLabels, type IncidentZone } from "./incidents";
import { ruleFrameCount } from "./rulePreview";

type RulesStatus = "loading" | "ready" | "unavailable";
type RulesState = {
  cameraId: string;
  zones: IncidentZone[];
  status: RulesStatus;
};

/** Refresh current rules only while their enabled video is visible. */
export function useVideoRules(
  cameraId: string,
  enabled: boolean,
  element: RefObject<HTMLElement | null>,
): { zones: IncidentZone[]; status: RulesStatus } {
  const [state, setState] = useState<RulesState>({
    cameraId,
    zones: [],
    status: enabled ? "loading" : "ready",
  });
  useEffect(() => {
    setState({ cameraId, zones: [], status: enabled ? "loading" : "ready" });
    if (!enabled) return;
    let disposed = false;
    let visible = false;
    let requestVersion = 0;
    let controller: AbortController | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const stop = () => {
      clearTimeout(timer);
      requestVersion += 1;
      controller?.abort();
      controller = null;
    };
    const poll = async () => {
      if (disposed || !visible || document.hidden) return;
      const request = new AbortController();
      controller = request;
      const version = ++requestVersion;
      const current = () =>
        !disposed && version === requestVersion && visible && !document.hidden;
      const timeout = setTimeout(() => request.abort(), 10000);
      try {
        const response = await apiFetch(
          `/api/incidents/zones?camera=${encodeURIComponent(cameraId)}`,
          { signal: request.signal, cache: "no-store" },
        );
        if (!response.ok) throw new Error("Rules are unavailable.");
        const result = await response.json();
        if (!Array.isArray(result.zones))
          throw new Error("Rules response is invalid.");
        if (current())
          setState({
            cameraId,
            zones: (result.zones as IncidentZone[]).filter(
              (zone) => zone.camera_id === cameraId && zone.enabled,
            ),
            status: "ready",
          });
      } catch {
        if (current()) setState({ cameraId, zones: [], status: "unavailable" });
      } finally {
        clearTimeout(timeout);
        if (current()) {
          controller = null;
          timer = setTimeout(poll, 5000);
        }
      }
    };
    const resume = () => {
      stop();
      if (visible && !document.hidden) void poll();
    };
    const observer = new IntersectionObserver(([entry]) => {
      if (visible === entry.isIntersecting) return;
      visible = entry.isIntersecting;
      resume();
    });
    if (element.current) observer.observe(element.current);
    document.addEventListener("visibilitychange", resume);
    return () => {
      disposed = true;
      stop();
      observer.disconnect();
      document.removeEventListener("visibilitychange", resume);
    };
  }, [cameraId, enabled, element]);

  if (!enabled) return { zones: [], status: "ready" };
  if (state.cameraId !== cameraId) return { zones: [], status: "loading" };
  return { zones: state.zones, status: state.status };
}

/** Preview current rule geometry and centroid counts on the displayed frame. */
export function VideoRules({
  zones,
  frame,
  imageScale,
}: {
  zones: IncidentZone[];
  frame: Frame;
  imageScale: number;
}) {
  const scale = Number.isFinite(imageScale) && imageScale > 0 ? imageScale : 1;
  const fontSize = 11 / scale;
  const padding = 4 / scale;
  const clampX = (value: number) =>
    Math.max(padding, Math.min(frame.width - padding, value));
  const clampY = (value: number) =>
    Math.max(fontSize + padding, Math.min(frame.height - padding, value));
  return (
    <g className="video-rules" pointerEvents="none">
      {zones
        .filter((zone) => zone.camera_id === frame.camera_id && zone.enabled)
        .map((zone) => {
          const line = zone.type === "line_crossing";
          const count = line ? null : ruleFrameCount(zone, frame);
          const suffix = line ? "" : ` · ${count} inside`;
          const maxName = Math.max(
            1,
            Math.min(
              40,
              Math.floor((frame.width - 2 * padding) / (fontSize * 0.6)) -
                suffix.length,
            ),
          );
          const name =
            zone.name.length > maxName
              ? `${zone.name.slice(0, Math.max(0, maxName - 1))}…`
              : zone.name;
          const text = `${name}${suffix}`;
          const coordinates = zone.polygon.map(([x, y]) => [
            x * frame.width,
            y * frame.height,
          ]);
          if (coordinates.length < (line ? 2 : 3)) return null;
          const points = coordinates.map((point) => point.join(",")).join(" ");
          const left = Math.min(...coordinates.map((point) => point[0]));
          const top = Math.min(...coordinates.map((point) => point[1]));
          const labelX = clampX(
            Math.min(
              left + padding,
              frame.width - padding - text.length * fontSize * 0.6,
            ),
          );
          const labelY = clampY(top + fontSize + padding);
          const centerX = line
            ? (coordinates[0][0] + coordinates[1][0]) / 2
            : 0;
          const centerY = line
            ? (coordinates[0][1] + coordinates[1][1]) / 2
            : 0;
          return (
            <g
              key={zone.id}
              className="video-rule"
              aria-label={`Rule ${zone.name}: ${line ? "line crossing" : `${count} inside`}`}
            >
              {line ? (
                <polyline
                  className="video-rule-line"
                  points={points}
                  vectorEffect="non-scaling-stroke"
                />
              ) : (
                <polygon
                  className="video-rule-region"
                  points={points}
                  vectorEffect="non-scaling-stroke"
                />
              )}
              <text
                className="video-rule-label"
                x={labelX}
                y={labelY}
                fontSize={fontSize}
              >
                {text}
              </text>
              {line &&
                lineSideLabels(zone.polygon, frame.width, frame.height).map(
                  (side) => {
                    const dx = side.x - centerX,
                      dy = side.y - centerY;
                    const length = Math.hypot(dx, dy);
                    return (
                      <text
                        key={side.label}
                        className="video-rule-side"
                        x={clampX(centerX + ((dx / length) * 14) / scale)}
                        y={clampY(centerY + ((dy / length) * 14) / scale)}
                        textAnchor="middle"
                        dominantBaseline="central"
                        fontSize={fontSize}
                      >
                        {side.label}
                      </text>
                    );
                  },
                )}
            </g>
          );
        })}
    </g>
  );
}
