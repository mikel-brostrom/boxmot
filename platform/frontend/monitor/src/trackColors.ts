/**
 * Match boxmot.engine.tracking.sinks._track_color for stable identity colors.
 * Python returns OpenCV BGR; CSS needs RGB. Both truncate channels to bytes.
 */
export function trackColor(trackId: number): string {
  const remainder = (trackId * 0.618033988749895) % 1;
  const hue = remainder < 0 ? remainder + 1 : remainder;
  const saturation = 0.75;
  const value = 0.95;
  const sector = Math.floor(hue * 6);
  const fraction = hue * 6 - sector;
  const p = value * (1 - saturation);
  const q = value * (1 - saturation * fraction);
  const t = value * (1 - saturation * (1 - fraction));
  const rgb = [
    [value, t, p],
    [q, value, p],
    [p, value, t],
    [p, q, value],
    [t, p, value],
    [value, p, q],
  ][sector % 6];
  return `#${rgb
    .map((channel) =>
      Math.floor(channel * 255)
        .toString(16)
        .padStart(2, "0"),
    )
    .join("")}`;
}
