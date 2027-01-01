export type CamerasPerRow = "auto" | 1 | 2 | 3 | 4;
export type LiveLayout = { showMap: boolean; camerasPerRow: CamerasPerRow };
export const liveLayoutStorageKey = "boxmot.live-layout";

/** Invalid or unavailable browser preferences cannot prevent the live view opening. */
export function loadLiveLayout(): LiveLayout {
  const defaults: LiveLayout = { showMap: false, camerasPerRow: "auto" };
  try {
    const stored = JSON.parse(
      localStorage.getItem(liveLayoutStorageKey) || "null",
    );
    if (!stored || typeof stored !== "object") return defaults;
    return {
      showMap:
        typeof stored.showMap === "boolean" ? stored.showMap : defaults.showMap,
      camerasPerRow: ["auto", 1, 2, 3, 4].includes(stored.camerasPerRow)
        ? stored.camerasPerRow
        : defaults.camerasPerRow,
    };
  } catch {
    return defaults;
  }
}
