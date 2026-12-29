import { BirdsEyeView } from "./BirdsEyeView";
import type { Camera } from "./domain";
import type { CameraGroup } from "./groups";
import { groupStatusLabel } from "./groups";
import "./liveGroupView.css";

/** Switch the live workspace without adding another top-level navigation item. */
export function LiveViewControls({
  value,
  onChange,
}: {
  value: "cameras" | "ground";
  onChange: (value: "cameras" | "ground") => void;
}) {
  return (
    <div
      className="live-view-controls"
      role="group"
      aria-label="Live view mode"
    >
      <button
        aria-pressed={value === "cameras"}
        onClick={() => onChange("cameras")}
      >
        Camera feeds
      </button>
      <button
        aria-pressed={value === "ground"}
        onClick={() => onChange("ground")}
      >
        Bird’s-eye view
      </button>
    </div>
  );
}

/** Groups own separate coordinate systems; never combine unrelated maps. */
export function LiveGroupView({
  group,
  groups,
  cameras,
  loading,
  unavailable,
  selectGroup,
  onCalibrate,
  onManageGroups,
  onShowCameras,
}: {
  group?: CameraGroup;
  groups: CameraGroup[];
  cameras: Camera[];
  loading: boolean;
  unavailable: boolean;
  selectGroup: (id: string) => void;
  onCalibrate: () => void;
  onManageGroups: () => void;
  onShowCameras: () => void;
}) {
  const overlapping = groups.filter((item) => item.mode === "overlapping");
  return (
    <main className="live-ground-workspace">
      {group ? (
        <BirdsEyeView
          key={JSON.stringify([
            group.id,
            group.active_version,
            group.status,
            group.camera_ids,
          ])}
          group={group}
          cameras={cameras}
          onCalibrate={onCalibrate}
          onShowCameras={onShowCameras}
        />
      ) : (
        <section
          className="ground-group-picker"
          aria-label="Choose a ground-plane view"
        >
          <h2>Choose a camera group</h2>
          <p>
            See overlapping cameras together on one ground plane. Each group has
            its own map.
          </p>
          {loading ? (
            <p role="status">Loading camera groups…</p>
          ) : unavailable ? (
            <p role="status">
              Camera groups are unavailable. Use Retry camera groups above.
            </p>
          ) : overlapping.length ? (
            <ul>
              {overlapping.map((item) => (
                <li key={item.id}>
                  <button onClick={() => selectGroup(item.id)}>
                    <strong>{item.name}</strong>
                    <span>
                      {item.camera_ids.length} cameras ·{" "}
                      {groupStatusLabel(item)}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <>
              <p>
                Create an overlapping camera group, then calibrate its shared
                ground plane.
              </p>
              <button className="button" onClick={onManageGroups}>
                Manage camera groups
              </button>
            </>
          )}
        </section>
      )}
    </main>
  );
}
