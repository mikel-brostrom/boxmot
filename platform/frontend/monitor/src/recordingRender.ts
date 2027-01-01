import { identityKey, label, polygon } from "./domain.ts";
import type { Frame, Identity, Track } from "./domain.ts";
import { heatmapColor } from "./heatmap.ts";
import type { HeatmapSnapshot } from "./heatmap.ts";
import { lineSideLabels } from "./incidents.ts";
import type { IncidentZone } from "./incidents.ts";
import { ruleFrameCount } from "./rulePreview.ts";
import { selectionGuides } from "./selectionGuides.ts";
import { trackColor } from "./trackColors.ts";
import { buildTrajectories, TRAJECTORY_LENGTH } from "./trajectories.ts";
import type { TrajectoryFrame } from "./trajectories.ts";

export type RenderPoint = [number, number];
export type RecordingRenderRequest = {
  id: number;
  frame: Frame;
  history: TrajectoryFrame[];
  zones: IncidentZone[];
  selected: Identity | null;
  showRules: boolean;
  showTrajectories: boolean;
  heatmap?: HeatmapSnapshot;
  width: number;
  height: number;
  pixelRatio: number;
};
export type RecordingRenderSuccess = {
  id: number;
  bitmap: ImageBitmap;
  /** Source-image coordinates; callers map pointer positions through letterboxing. */
  tracks: { trackId: number; points: RenderPoint[] }[];
  ruleLabels: string[];
  trajectoryIds: number[];
};
export type RecordingRenderResponse =
  RecordingRenderSuccess | { id: number; error: string };

type RenderLabel = {
  text: string;
  x: number;
  y: number;
  fontSize: number;
};
type RenderTrack = {
  trackId: number;
  trackIndex: number;
  sourcePoints: RenderPoint[];
  points: RenderPoint[];
  color: string;
  selected: boolean;
  strokeWidth: number;
  label: RenderLabel;
};
type RenderRule = {
  id: string;
  name: string;
  line: boolean;
  count: number | null;
  description: string;
  points: RenderPoint[];
  label: RenderLabel;
  sides: RenderLabel[];
};
export type RecordingScene = {
  width: number;
  height: number;
  pixelWidth: number;
  pixelHeight: number;
  image: { x: number; y: number; width: number; height: number; scale: number };
  heatmap: {
    x: number;
    y: number;
    width: number;
    height: number;
    color: string;
  }[];
  tracks: RenderTrack[];
  rules: RenderRule[];
  guides: { start: RenderPoint; end: RenderPoint; color: string }[];
  trajectories: { trackId: number; points: RenderPoint[]; color: string }[];
};

/** Limit one backing surface to 32 MiB, independently of display pixel density. */
export const MAX_RENDER_PIXELS = 8 * 1024 * 1024;
const MAX_RENDER_SIDE = 4096;
const MAX_HEATMAP_CELLS = 32 * 24;
const FONT = 'Inter, ui-sans-serif, -apple-system, "Segoe UI", sans-serif';

function validTrack(track: Track): boolean {
  const expected =
    track.geometry_mode === "aabb" ? 4 : track.geometry_mode === "obb" ? 5 : 0;
  return (
    Number.isSafeInteger(track.track_id) &&
    expected > 0 &&
    Array.isArray(track.geometry) &&
    track.geometry.length === expected &&
    track.geometry.every(Number.isFinite) &&
    (track.geometry_mode === "aabb"
      ? track.geometry[2] > track.geometry[0] &&
        track.geometry[3] > track.geometry[1]
      : track.geometry[2] > 0 && track.geometry[3] > 0)
  );
}

/** Resolve all overlay geometry in viewport CSS pixels without DOM measurements. */
export function buildRecordingScene(
  request: RecordingRenderRequest,
): RecordingScene {
  const { frame, width, height } = request;
  if (
    ![width, height, frame.width, frame.height, request.pixelRatio].every(
      (value) => Number.isFinite(value) && value > 0,
    ) ||
    width > 16384 ||
    height > 16384
  )
    throw new Error("Invalid recording render dimensions.");
  const density = Math.min(
    request.pixelRatio,
    3,
    MAX_RENDER_SIDE / width,
    MAX_RENDER_SIDE / height,
    Math.sqrt(MAX_RENDER_PIXELS / (width * height)),
  );
  const scale = Math.min(width / frame.width, height / frame.height);
  const image = {
    x: (width - frame.width * scale) / 2,
    y: (height - frame.height * scale) / 2,
    width: frame.width * scale,
    height: frame.height * scale,
    scale,
  };
  const point = ([x, y]: number[]): RenderPoint => [
    image.x + x * scale,
    image.y + y * scale,
  ];
  const heatmap: RecordingScene["heatmap"] = [];
  const activity = request.heatmap;
  if (
    activity &&
    Number.isSafeInteger(activity.columns) &&
    Number.isSafeInteger(activity.rows) &&
    activity.columns > 0 &&
    activity.rows > 0 &&
    activity.columns * activity.rows <= MAX_HEATMAP_CELLS &&
    Array.isArray(activity.cells)
  ) {
    const cellWidth = image.width / activity.columns;
    const cellHeight = image.height / activity.rows;
    const seen = new Set<number>();
    for (const cell of activity.cells.slice(0, MAX_HEATMAP_CELLS)) {
      if (
        !cell ||
        !Number.isSafeInteger(cell.column) ||
        !Number.isSafeInteger(cell.row) ||
        cell.column < 0 ||
        cell.column >= activity.columns ||
        cell.row < 0 ||
        cell.row >= activity.rows ||
        !Number.isFinite(cell.seconds) ||
        cell.seconds <= 0 ||
        !Number.isFinite(cell.intensity) ||
        cell.intensity <= 0 ||
        cell.intensity > 1
      )
        continue;
      const key = cell.row * activity.columns + cell.column;
      if (seen.has(key)) continue;
      seen.add(key);
      heatmap.push({
        x: image.x + cell.column * cellWidth,
        y: image.y + cell.row * cellHeight,
        width: cellWidth,
        height: cellHeight,
        color: heatmapColor(cell.intensity),
      });
    }
  }
  const tracks: RenderTrack[] = [];
  const guides: RecordingScene["guides"] = [];
  frame.tracks.slice(0, 4096).forEach((track, trackIndex) => {
    if (!validTrack(track)) return;
    const sourcePoints = polygon(track) as RenderPoint[];
    if (!sourcePoints.every((value) => value.every(Number.isFinite))) return;
    const points = sourcePoints.map(point);
    const selected = Boolean(
      request.selected &&
      identityKey(request.selected) ===
        identityKey({
          ...frame,
          track_id: track.track_id,
        }),
    );
    const color = trackColor(track.track_id);
    const [a, b, c, d] = track.geometry;
    const boxWidth = track.geometry_mode === "obb" ? c : c - a;
    const boxHeight = track.geometry_mode === "obb" ? d : d - b;
    const fontSize = Math.min(
      14,
      Math.max(10, Math.sqrt(boxWidth * boxHeight) * scale * 0.12),
    );
    const padding = fontSize * 0.2;
    const text = `${label(track)} · ${track.track_id}`;
    tracks.push({
      trackId: track.track_id,
      trackIndex,
      sourcePoints,
      points,
      color,
      selected,
      strokeWidth:
        Math.max(2, frame.width / 450) * scale * (selected ? 1.75 : 1),
      label: {
        text,
        fontSize,
        x: Math.max(
          image.x + padding,
          Math.min(
            Math.min(...points.map(([x]) => x)) + padding,
            image.x + image.width - text.length * fontSize * 0.65 - padding,
          ),
        ),
        y: Math.min(
          image.y + image.height - padding - fontSize * 0.25,
          Math.max(
            image.y + fontSize + padding,
            Math.min(...points.map(([, y]) => y)) - padding,
          ),
        ),
      },
    });
    if (selected) {
      for (const guide of selectionGuides(track, frame)) {
        guides.push({
          start: point(guide.start),
          end: point(guide.end),
          color,
        });
      }
    }
  });
  const rules: RenderRule[] = [];
  if (request.showRules) {
    for (const zone of request.zones) {
      const line = zone.type === "line_crossing";
      if (
        !zone.enabled ||
        zone.camera_id !== frame.camera_id ||
        zone.polygon.length < (line ? 2 : 3) ||
        zone.polygon.length > 32 ||
        !zone.polygon.every(
          (value) =>
            value.length === 2 &&
            value.every(
              (coordinate) =>
                Number.isFinite(coordinate) &&
                coordinate >= 0 &&
                coordinate <= 1,
            ),
        )
      )
        continue;
      const points = zone.polygon.map(([x, y]) =>
        point([x * frame.width, y * frame.height]),
      );
      const fontSize = 11,
        padding = 4;
      const clampX = (x: number) =>
        Math.max(
          image.x + padding,
          Math.min(image.x + image.width - padding, x),
        );
      const clampY = (y: number) =>
        Math.max(
          image.y + fontSize + padding,
          Math.min(image.y + image.height - padding, y),
        );
      const count = line ? null : ruleFrameCount(zone, frame);
      const suffix = line ? "" : ` · ${count} inside`;
      const maxName = Math.max(
        1,
        Math.min(
          40,
          Math.floor((image.width - 2 * padding) / (fontSize * 0.6)) -
            suffix.length,
        ),
      );
      const name =
        zone.name.length > maxName
          ? `${zone.name.slice(0, Math.max(0, maxName - 1))}…`
          : zone.name;
      const text = `${name}${suffix}`;
      const center: RenderPoint = [
        (points[0][0] + points[1][0]) / 2,
        (points[0][1] + points[1][1]) / 2,
      ];
      const sides = line
        ? lineSideLabels(zone.polygon, frame.width, frame.height).flatMap(
            (side) => {
              const [x, y] = point([side.x, side.y]);
              const dx = x - center[0],
                dy = y - center[1],
                length = Math.hypot(dx, dy);
              return length > 0
                ? [
                    {
                      text: side.label,
                      fontSize,
                      x: clampX(center[0] + (dx / length) * 14),
                      y: clampY(center[1] + (dy / length) * 14),
                    },
                  ]
                : [];
            },
          )
        : [];
      rules.push({
        id: zone.id,
        name: zone.name,
        line,
        count,
        points,
        sides,
        description: `Rule ${zone.name}: ${line ? "line crossing" : `${count} inside`}`,
        label: {
          text,
          fontSize,
          x: clampX(
            Math.min(
              Math.min(...points.map(([x]) => x)) + padding,
              image.x + image.width - padding - text.length * fontSize * 0.6,
            ),
          ),
          y: clampY(Math.min(...points.map(([, y]) => y)) + fontSize + padding),
        },
      });
    }
  }
  const trajectories = request.showTrajectories
    ? buildTrajectories(
        request.history.slice(-TRAJECTORY_LENGTH).map((value) => ({
          ...value,
          tracks: value.tracks.slice(0, 4096).filter(validTrack),
        })),
        { ...frame, tracks: frame.tracks.slice(0, 4096).filter(validTrack) },
      ).map((trail) => ({
        trackId: trail.trackId,
        color: trackColor(trail.trackId),
        points: trail.points.map(point),
      }))
    : [];
  return {
    width,
    height,
    pixelWidth: Math.max(1, Math.floor(width * density)),
    pixelHeight: Math.max(1, Math.floor(height * density)),
    image,
    heatmap,
    tracks,
    rules,
    guides,
    trajectories,
  };
}

type RenderContext =
  OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D;

function path(
  context: RenderContext,
  points: RenderPoint[],
  closed = false,
): void {
  context.beginPath();
  if (!points.length) return;
  context.moveTo(...points[0]);
  for (const point of points.slice(1)) context.lineTo(...point);
  if (closed) context.closePath();
}

function text(
  context: RenderContext,
  value: RenderLabel,
  color: string,
  side = false,
  stroke = 2.5,
): void {
  context.font = `500 ${value.fontSize}px ${FONT}`;
  context.textAlign = side ? "center" : "left";
  context.textBaseline = side ? "middle" : "alphabetic";
  context.lineJoin = "round";
  context.lineWidth = stroke;
  context.strokeStyle = side || color === "#fff3cc" ? "#132321" : "#142820";
  context.fillStyle = color;
  context.strokeText(value.text, value.x, value.y);
  context.fillText(value.text, value.x, value.y);
}

/** Paint one atomic source/overlay pair, using the same layering and colors as the SVG view. */
export function drawRecordingScene(
  context: RenderContext,
  source: CanvasImageSource,
  scene: RecordingScene,
): void {
  context.save();
  try {
    context.setTransform(
      scene.pixelWidth / scene.width,
      0,
      0,
      scene.pixelHeight / scene.height,
      0,
      0,
    );
    context.globalAlpha = 1;
    context.fillStyle = "#162420";
    context.fillRect(0, 0, scene.width, scene.height);
    const image = scene.image;
    context.beginPath();
    context.rect(image.x, image.y, image.width, image.height);
    context.clip();
    context.drawImage(source, image.x, image.y, image.width, image.height);
    for (const cell of scene.heatmap) {
      context.fillStyle = cell.color;
      context.fillRect(cell.x, cell.y, cell.width, cell.height);
    }
    for (const rule of scene.rules) {
      path(context, rule.points, !rule.line);
      if (!rule.line) {
        context.globalAlpha = 0.06;
        context.fillStyle = "#f7d676";
        context.fill();
        context.globalAlpha = 1;
      }
      context.lineWidth = 1.5;
      context.lineJoin = "round";
      context.strokeStyle = "#f7d676";
      context.stroke();
      text(context, rule.label, "#fff3cc");
      for (const side of rule.sides) text(context, side, "#fff3cc", true);
    }
    for (const guide of scene.guides) {
      path(context, [guide.start, guide.end]);
      context.globalAlpha = 0.7;
      context.strokeStyle = guide.color;
      context.lineWidth = 1;
      context.stroke();
    }
    for (const trail of scene.trajectories) {
      path(context, trail.points);
      context.globalAlpha = 0.75;
      context.strokeStyle = trail.color;
      context.lineWidth = 2;
      context.lineJoin = "round";
      context.lineCap = "round";
      context.stroke();
      context.globalAlpha = 1;
      context.beginPath();
      context.arc(
        ...trail.points[trail.points.length - 1],
        2.5,
        0,
        Math.PI * 2,
      );
      context.fillStyle = trail.color;
      context.fill();
    }
    context.lineCap = "butt";
    for (const track of scene.tracks) {
      path(context, track.points, true);
      if (track.selected) {
        context.globalAlpha = 0.12;
        context.fillStyle = track.color;
        context.fill();
      }
      context.globalAlpha = 1;
      context.strokeStyle = track.color;
      context.lineWidth = track.strokeWidth;
      context.stroke();
      text(
        context,
        track.label,
        track.color,
        false,
        track.label.fontSize * 0.1,
      );
    }
  } finally {
    context.restore();
  }
}
