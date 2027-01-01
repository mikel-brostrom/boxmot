import { heatmapColor } from "./heatmap";
import type { HeatmapSnapshot } from "./heatmap";

/** Decorative grid in the image coordinate system, below interactive overlays. */
export function HeatmapOverlay({
  heatmap,
  width,
  height,
  label,
}: {
  heatmap: HeatmapSnapshot;
  width: number;
  height: number;
  label: string;
}) {
  return (
    <g
      className="camera-heatmap"
      role="img"
      aria-label={label}
      pointerEvents="none"
    >
      <title>
        Observed object time over the last 60 seconds of source time
      </title>
      {heatmap.cells.map((cell) => (
        <rect
          key={`${cell.column}:${cell.row}`}
          x={(cell.column * width) / heatmap.columns}
          y={(cell.row * height) / heatmap.rows}
          width={width / heatmap.columns}
          height={height / heatmap.rows}
          fill={heatmapColor(cell.intensity)}
          data-seconds={cell.seconds}
        >
          <title>{cell.seconds.toFixed(2)} object-seconds</title>
        </rect>
      ))}
    </g>
  );
}
