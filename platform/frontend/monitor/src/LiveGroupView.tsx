import { BirdsEyeView } from "./BirdsEyeView";
import type { Camera } from "./domain";
import type { CameraGroup } from "./groups";
import { groupStatusLabel } from "./groups";
import type { CamerasPerRow } from "./liveLayout";
import type { GlobalTrackSelection } from "./trackIdentity.ts";
import "./liveGroupView.css";

/** Keep camera and map layout choices together in the live workspace. */
export function LiveViewControls({
  showMap,
  onShowMapChange,
  camerasPerRow,
  onCamerasPerRowChange,
}: {
  showMap: boolean;
  onShowMapChange: (value: boolean) => void;
  camerasPerRow: CamerasPerRow;
  onCamerasPerRowChange: (value: CamerasPerRow) => void;
}) {
  return (
    <div
      className="live-view-controls"
      role="group"
      aria-label="Live view layout"
    >
      <label className="live-map-toggle">
        <input
          type="checkbox"
          checked={showMap}
          onChange={(event) => onShowMapChange(event.target.checked)}
        />
        Show map
      </label>
      <label className="live-camera-columns">
        <span>Cameras per row</span>
        <select
          title="Adapts to the available screen width"
          value={camerasPerRow}
          onChange={(event) =>
            onCamerasPerRowChange(
              event.target.value === "auto"
                ? "auto"
                : (Number(event.target.value) as CamerasPerRow),
            )
          }
        >
          <option value="auto">Auto</option>
          {[1, 2, 3, 4].map((count) => (
            <option key={count} value={count}>
              {count}
            </option>
          ))}
        </select>
      </label>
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
  expanded,
  onExpandedChange,
  selection,
  onSelect,
  onOpenAlerts,
  rulesEditorRequest,
  rulesEnabled,
}: {
  onOpenAlerts?: () => void;
  rulesEditorRequest?: number;
  rulesEnabled: boolean;
  group?: CameraGroup;
  groups: CameraGroup[];
  cameras: Camera[];
  loading: boolean;
  unavailable: boolean;
  selectGroup: (id: string) => void;
  onCalibrate: () => void;
  onManageGroups: () => void;
  expanded: boolean;
  onExpandedChange: (expanded: boolean) => void;
  selection: GlobalTrackSelection | null;
  onSelect: (selection: GlobalTrackSelection | null) => void;
}) {
  const overlapping = groups.filter((item) => item.mode === "overlapping");
  return (
    <div className="live-ground-workspace">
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
          expanded={expanded}
          onExpandedChange={onExpandedChange}
          selection={selection}
          onSelect={onSelect}
          onOpenAlerts={onOpenAlerts}
          rulesEditorRequest={rulesEditorRequest}
          rulesEnabled={rulesEnabled}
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
    </div>
  );
}
