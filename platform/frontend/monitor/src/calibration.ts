export type XY = [number, number];
export type Landmark = { image: XY; world: XY; role: "fit" | "check" };
export type Lens = {
  camera_matrix: number[][];
  distortion: number[];
  width: number;
  height: number;
};

/** Translate a click on the displayed image into original source pixels. */
export function imagePoint(
  x: number,
  y: number,
  bounds: { left: number; top: number; width: number; height: number },
  width: number,
  height: number,
): XY {
  if (bounds.width <= 0 || bounds.height <= 0 || width <= 0 || height <= 0)
    throw new Error("The image dimensions are unavailable.");
  return [
    Math.round(
      Math.max(
        0,
        Math.min(width - 1, ((x - bounds.left) / bounds.width) * width),
      ) * 100,
    ) / 100,
    Math.round(
      Math.max(
        0,
        Math.min(height - 1, ((y - bounds.top) / bounds.height) * height),
      ) * 100,
    ) / 100,
  ];
}

export function parseLens(text: string, width: number, height: number): Lens {
  const value = JSON.parse(text) as Lens;
  if (
    value?.width !== width ||
    value?.height !== height ||
    !Array.isArray(value.camera_matrix) ||
    value.camera_matrix.length !== 3 ||
    value.camera_matrix.some(
      (row) =>
        !Array.isArray(row) ||
        row.length !== 3 ||
        row.some((n) => typeof n !== "number" || !Number.isFinite(n)),
    ) ||
    !Array.isArray(value.distortion) ||
    ![4, 5, 8, 12, 14].includes(value.distortion.length) ||
    value.distortion.some((n) => typeof n !== "number" || !Number.isFinite(n))
  )
    throw new Error(
      "Lens JSON must match the original image dimensions and contain a 3 × 3 camera_matrix and 4, 5, 8, 12, or 14 distortion coefficients.",
    );
  return value;
}

export function landmarkCounts(points: Landmark[]) {
  return {
    fit: points.filter((point) => point.role === "fit").length,
    check: points.filter((point) => point.role === "check").length,
  };
}
