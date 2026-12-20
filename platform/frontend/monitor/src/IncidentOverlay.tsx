import { polygon } from "./domain";
import { incidentTracks, lineSideLabels } from "./incidents";
import type { IncidentEvent, RuleType, ZonePoint } from "./incidents";
import { trackColor } from "./trackColors";

/** Draw normalized rule geometry on either the current frame or retained evidence. */
export function RuleGeometry({
  points,
  type,
  width,
  height,
}: {
  points: ZonePoint[];
  type: RuleType;
  width: number;
  height: number;
}) {
  const coordinates = points
    .map(([x, y]) => `${x * width},${y * height}`)
    .join(" ");
  return (
    <>
      {type === "line_crossing" ? (
        <polyline
          aria-label="Crossing line at the time of the incident"
          className="incident-zone-overlay incident-line-overlay"
          points={coordinates}
          vectorEffect="non-scaling-stroke"
        />
      ) : (
        <polygon
          aria-label="Region at the time of the incident"
          className="incident-zone-overlay"
          points={coordinates}
          vectorEffect="non-scaling-stroke"
        />
      )}
      {type === "line_crossing" &&
        lineSideLabels(points, width, height).map((side) => (
          <text
            key={side.label}
            x={side.x}
            y={side.y}
            textAnchor="middle"
            dominantBaseline="central"
            fontSize={Math.min(width, height) * 0.045}
            className="incident-line-side"
          >
            {side.label}
          </text>
        ))}
    </>
  );
}

/** Show all retained occupancy objects, or the one object that triggered a rule. */
export function IncidentOverlay({ event }: { event: IncidentEvent }) {
  return (
    <>
      <RuleGeometry
        points={event.zone.polygon}
        type={event.type}
        width={event.width}
        height={event.height}
      />
      {incidentTracks(event).map((track, index) => (
        <polygon
          key={`${track.track_id}-${index}`}
          aria-label="Triggering tracked object"
          className="incident-track-overlay"
          style={{ color: trackColor(track.track_id) }}
          vectorEffect="non-scaling-stroke"
          points={polygon(track)
            .map((point) => point.join(","))
            .join(" ")}
        />
      ))}
    </>
  );
}
