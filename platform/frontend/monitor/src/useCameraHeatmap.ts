import { useCallback, useEffect, useRef, useState } from "react";
import type { Frame } from "./domain";
import { cameraHeatmapPoints, emptyHeatmap, HeatmapHistory } from "./heatmap";

/** Accumulate source-time activity with each submitted frame, never render ticks. */
export function useCameraHeatmap(
  enabled: boolean,
  frame: Frame | null,
  maxGapSeconds = 5,
) {
  const history = useRef(new HeatmapHistory());
  const [heatmap, setHeatmap] = useState(emptyHeatmap);
  const settings = useRef({ enabled, frame, maxGapSeconds });
  settings.current = { enabled, frame, maxGapSeconds };
  const updateHeatmap = useCallback((next: Frame | null) => {
    if (!settings.current.enabled || !next) {
      history.current.clear();
      setHeatmap((previous) =>
        previous.cells.length ? emptyHeatmap() : previous,
      );
      return;
    }
    const scope = JSON.stringify([
      next.camera_id,
      next.session_id,
      next.generation,
      next.width,
      next.height,
    ]);
    setHeatmap(
      history.current.push(
        scope,
        next.timestamp_s,
        cameraHeatmapPoints(next),
        settings.current.maxGapSeconds,
      ),
    );
  }, []);
  useEffect(() => {
    history.current.clear();
    updateHeatmap(enabled ? settings.current.frame : null);
  }, [enabled, updateHeatmap]);
  return { heatmap, updateHeatmap };
}
