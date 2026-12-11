import { useEffect, useRef, useState } from "react";
import { apiFetch } from "./auth.ts";
import type { Camera, Frame } from "./domain";
import { imagePoint, landmarkCounts, parseLens } from "./calibration";
import type { Landmark, Lens, XY } from "./calibration";

type Group = {
  id: string;
  name: string;
  camera_ids: string[];
  mode: "independent" | "overlapping";
  active_version: string | null;
  invalidated_reason?: string | null;
};
type Capture = {
  id: string;
  camera_id: string;
  width: number;
  height: number;
  encoded_width: number;
  encoded_height: number;
  created_at: number | string;
  expires_at: number | string;
  image?: string;
};
type CameraReport = {
  camera_id: string;
  accepted: boolean;
  fit_points: number;
  check_points: number;
  inliers: number;
  errors: { rms_m: number; max_m: number; rms_px: number; max_px: number };
  warnings: string[];
};
type Version = {
  id: string;
  label: string;
  status: string;
  created_at: number | string;
  document?: unknown;
  report?: { accepted: boolean; cameras: CameraReport[] } | null;
  error?: string | null;
};
type Detail = {
  group: Group;
  versions: Version[];
  captures: Capture[];
  activation_history?: unknown[];
};
type CameraDraft = {
  capture: Capture | null;
  points: Landmark[];
  region: XY[];
  lens: Lens | null;
  lensChoice: "" | "none" | "import";
};
const emptyCamera = (): CameraDraft => ({
  capture: null,
  points: [],
  region: [],
  lens: null,
  lensChoice: "",
});
const dateLabel = (value: number | string) =>
  new Date(typeof value === "number" ? value * 1000 : value).toLocaleString();
const message = (error: unknown) =>
  error instanceof Error
    ? error.message
    : "The operation could not be completed.";

async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await apiFetch(`/api/calibration${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: {
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
    },
    cache: "no-store",
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok)
    throw new Error(
      result.error ||
        "The calibration service could not complete this operation.",
    );
  return result as T;
}

function CoordinateInput({
  label,
  value,
  onValue,
}: {
  label: string;
  value: number;
  onValue: (value: number) => void;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  return (
    <input
      type="number"
      step="any"
      aria-label={label}
      value={text}
      onChange={(event) => {
        const next = event.target.value;
        setText(next);
        if (next.trim() && Number.isFinite(Number(next))) onValue(Number(next));
      }}
      onBlur={() => setText(String(value))}
    />
  );
}

function CaptureEditor({
  cameraId,
  draft,
  captures,
  busy,
  update,
  captureFrame,
  upload,
  selectCapture,
  reportError,
}: {
  cameraId: string;
  draft: CameraDraft;
  captures: Capture[];
  busy: boolean;
  update: (draft: CameraDraft) => void;
  captureFrame: () => Promise<void>;
  upload: (image: string, width: number, height: number) => Promise<void>;
  selectCapture: (id: string) => Promise<void>;
  reportError: (error: string) => void;
}) {
  const [mode, setMode] = useState<"fit" | "check" | "region">("fit");
  const [pendingImage, setPendingImage] = useState<string | null>(null);
  const [uploadWidth, setUploadWidth] = useState(0);
  const [uploadHeight, setUploadHeight] = useState(0);
  const [lensText, setLensText] = useState("");
  const { capture, points, region } = draft;
  const counts = landmarkCounts(points);
  function addPoint(point: XY) {
    if (mode === "region") update({ ...draft, region: [...region, point] });
    else
      update({
        ...draft,
        points: [...points, { image: point, world: [0, 0], role: mode }],
      });
  }
  function editPoint(
    index: number,
    part: "image" | "world",
    axis: number,
    coordinate: number,
  ) {
    update({
      ...draft,
      points: points.map((point, i) =>
        i === index
          ? {
              ...point,
              [part]: point[part].map((n, a) =>
                a === axis ? coordinate : n,
              ) as XY,
            }
          : point,
      ),
    });
  }
  async function readImage(file: File | undefined) {
    if (!file) return;
    if (file.type !== "image/jpeg" || file.size > 4 * 1024 * 1024) {
      reportError("Choose a JPEG file no larger than 4 MiB.");
      return;
    }
    try {
      const image = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(new Error("The JPEG could not be read."));
        reader.readAsDataURL(file);
      });
      const dimensions = await new Promise<{ width: number; height: number }>(
        (resolve, reject) => {
          const element = new Image();
          element.onload = () =>
            resolve({
              width: element.naturalWidth,
              height: element.naturalHeight,
            });
          element.onerror = () =>
            reject(new Error("The JPEG could not be decoded."));
          element.src = image;
        },
      );
      if (
        dimensions.width > 4096 ||
        dimensions.height > 4096 ||
        dimensions.width * dimensions.height > 8_000_000
      )
        throw new Error(
          "Resize the JPEG to at most 4096 pixels per side and 8 megapixels. You can still enter its original camera resolution.",
        );
      setPendingImage(image);
      setUploadWidth(dimensions.width);
      setUploadHeight(dimensions.height);
    } catch (error) {
      reportError(message(error));
    }
  }
  return (
    <section className="cal-camera" aria-label={`Calibrate ${cameraId}`}>
      <div className="section-heading">
        <div>
          <span className="eyebrow">CAMERA GEOMETRY</span>
          <h3>{cameraId}</h3>
        </div>
        <span className="tag">
          {counts.fit} fit · {counts.check} check
        </span>
      </div>
      <div className="cal-actions">
        <button className="button" disabled={busy} onClick={captureFrame}>
          Freeze latest retained frame
        </button>
        <label className="cal-file">
          Upload JPEG
          <input
            type="file"
            accept="image/jpeg"
            disabled={busy}
            onChange={(event) => {
              void readImage(event.target.files?.[0]);
              event.target.value = "";
            }}
          />
        </label>
        {captures.length > 0 && (
          <label>
            Saved capture
            <select
              aria-label={`Saved capture for ${cameraId}`}
              value={capture?.id || ""}
              disabled={busy}
              onChange={(event) => {
                if (event.target.value) void selectCapture(event.target.value);
              }}
            >
              <option value="">Choose a capture</option>
              {captures.map((item) => (
                <option key={item.id} value={item.id}>
                  {dateLabel(item.created_at)} · {item.width} × {item.height}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      {pendingImage && (
        <div className="cal-upload">
          <img src={pendingImage} alt={`JPEG selected for ${cameraId}`} />
          <p>
            Use the original camera resolution. If this JPEG was resized, enter
            the source dimensions before saving. It must show the same complete
            view as the deployed feed, with no additional crop or rotation.
          </p>
          <div className="cal-fields">
            <label>
              Original width
              <input
                type="number"
                min="1"
                max="16384"
                value={uploadWidth}
                onChange={(event) => setUploadWidth(Number(event.target.value))}
              />
            </label>
            <label>
              Original height
              <input
                type="number"
                min="1"
                max="16384"
                value={uploadHeight}
                onChange={(event) =>
                  setUploadHeight(Number(event.target.value))
                }
              />
            </label>
          </div>
          <div className="cal-actions">
            <button
              className="button primary"
              disabled={busy || uploadWidth <= 0 || uploadHeight <= 0}
              onClick={async () => {
                await upload(pendingImage, uploadWidth, uploadHeight);
                setPendingImage(null);
              }}
            >
              Save calibration capture
            </button>
            <button
              className="text-button"
              onClick={() => setPendingImage(null)}
            >
              Cancel upload
            </button>
          </div>
        </div>
      )}
      {!capture ? (
        <p className="cal-hint">
          Freeze an available frame or upload a camera image to begin. Saved
          captures support setup while cameras are offline.
        </p>
      ) : (
        <>
          <p className="cal-hint">
            Original {capture.width} × {capture.height} pixels · JPEG{" "}
            {capture.encoded_width} × {capture.encoded_height} · Capture expires{" "}
            {dateLabel(capture.expires_at)}. Changing the capture clears its
            landmarks and region.
          </p>
          {(counts.fit < 8 || counts.check < 4) && (
            <p className="cal-hint">
              For stronger coverage, aim for 8–12 fit landmarks and 4–6
              independent check landmarks across the near, far, and overlap
              areas. Four fit and two check landmarks remain the minimum.
            </p>
          )}
          <div
            className="cal-mode"
            role="group"
            aria-label={`Drawing tool for ${cameraId}`}
          >
            {(["fit", "check", "region"] as const).map((tool) => (
              <button
                key={tool}
                aria-pressed={mode === tool}
                className={mode === tool ? "selected" : ""}
                onClick={() => setMode(tool)}
              >
                {tool === "fit"
                  ? "Fit landmark"
                  : tool === "check"
                    ? "Check landmark"
                    : "Region vertex"}
              </button>
            ))}
          </div>
          <p className="cal-hint">
            Click the image to place{" "}
            {mode === "region"
              ? "vertices around the valid floor area"
              : `${mode} landmarks`}
            . Use the numeric fields below for keyboard entry. Check landmarks
            are withheld from fitting.
          </p>
          <div className="cal-image">
            <img
              src={capture.image}
              alt={`Calibration capture for ${cameraId}`}
              draggable={false}
              onClick={(event) =>
                addPoint(
                  imagePoint(
                    event.clientX,
                    event.clientY,
                    event.currentTarget.getBoundingClientRect(),
                    capture.width,
                    capture.height,
                  ),
                )
              }
            />
            <svg
              viewBox={`0 0 ${capture.width} ${capture.height}`}
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              {region.length > 1 && (
                <polygon
                  className="cal-region"
                  points={region.map((point) => point.join(",")).join(" ")}
                />
              )}
              {region.map((point, index) => (
                <circle
                  key={`region-${index}`}
                  className="cal-vertex"
                  cx={point[0]}
                  cy={point[1]}
                  r={capture.width / 140}
                />
              ))}
              {points.map((point, index) => (
                <g key={index} className={`cal-point ${point.role}`}>
                  <circle
                    cx={point.image[0]}
                    cy={point.image[1]}
                    r={capture.width / 65}
                  />
                  <text
                    x={point.image[0]}
                    y={point.image[1]}
                    dy=".35em"
                    fontSize={capture.width / 60}
                  >
                    {index + 1}
                  </text>
                </g>
              ))}
            </svg>
          </div>
          <div className="cal-actions">
            <button
              className="text-button"
              onClick={() =>
                addPoint([
                  Math.round(capture.width / 2),
                  Math.round(capture.height / 2),
                ])
              }
            >
              Add {mode === "region" ? "region vertex" : "landmark"} at centre
            </button>
            <button
              className="text-button"
              onClick={() =>
                update({
                  ...draft,
                  region: [
                    [0, 0],
                    [capture.width - 1, 0],
                    [capture.width - 1, capture.height - 1],
                    [0, capture.height - 1],
                  ],
                })
              }
            >
              Use full image as valid region
            </button>
            <button
              className="text-button"
              disabled={!region.length}
              onClick={() => update({ ...draft, region: [] })}
            >
              Clear region
            </button>
          </div>
          <div className="cal-table-scroll">
            <table className="cal-landmarks">
              <caption>
                Landmarks · original pixels and shared floor metres
              </caption>
              <thead>
                <tr>
                  <th>Point</th>
                  <th>Role</th>
                  <th>Image X</th>
                  <th>Image Y</th>
                  <th>World X (m)</th>
                  <th>World Y (m)</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {points.map((point, index) => (
                  <tr key={index}>
                    <td>{index + 1}</td>
                    <td>
                      <select
                        aria-label={`Point ${index + 1} role`}
                        value={point.role}
                        onChange={(event) =>
                          update({
                            ...draft,
                            points: points.map((p, i) =>
                              i === index
                                ? {
                                    ...p,
                                    role: event.target
                                      .value as Landmark["role"],
                                  }
                                : p,
                            ),
                          })
                        }
                      >
                        <option value="fit">Fit</option>
                        <option value="check">Check</option>
                      </select>
                    </td>
                    {(["image", "world"] as const).flatMap((part) =>
                      [0, 1].map((axis) => (
                        <td key={`${part}-${axis}`}>
                          <CoordinateInput
                            label={`Point ${index + 1} ${part} ${axis === 0 ? "X" : "Y"}`}
                            value={point[part][axis]}
                            onValue={(value) =>
                              editPoint(index, part, axis, value)
                            }
                          />
                        </td>
                      )),
                    )}
                    <td>
                      <button
                        className="text-button"
                        aria-label={`Remove point ${index + 1}`}
                        onClick={() =>
                          update({
                            ...draft,
                            points: points.filter((_, i) => i !== index),
                          })
                        }
                      >
                        Remove
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {region.length > 0 && (
            <details className="cal-region-editor">
              <summary>Valid region · {region.length} vertices</summary>
              {region.map((point, index) => (
                <div className="cal-fields" key={index}>
                  {[0, 1].map((axis) => (
                    <label key={axis}>
                      Vertex {index + 1} {axis === 0 ? "X" : "Y"}
                      <CoordinateInput
                        label={`Vertex ${index + 1} ${axis === 0 ? "X" : "Y"}`}
                        value={point[axis]}
                        onValue={(value) =>
                          update({
                            ...draft,
                            region: region.map((p, i) =>
                              i === index
                                ? (p.map((n, a) =>
                                    a === axis ? value : n,
                                  ) as XY)
                                : p,
                            ),
                          })
                        }
                      />
                    </label>
                  ))}
                  <button
                    className="text-button"
                    onClick={() =>
                      update({
                        ...draft,
                        region: region.filter((_, i) => i !== index),
                      })
                    }
                  >
                    Remove vertex {index + 1}
                  </button>
                </div>
              ))}
            </details>
          )}
          <fieldset className="cal-lens">
            <legend>Lens correction</legend>
            <p className="cal-hint">
              Import OpenCV pinhole parameters measured for this resolution,
              zoom, and focus. Fisheye coefficients use a different model.
              Already corrected images should use no additional lens correction.
            </p>
            <label className="cal-choice">
              <input
                type="radio"
                name={`lens-${cameraId}`}
                checked={draft.lensChoice === "none"}
                onChange={() =>
                  update({ ...draft, lensChoice: "none", lens: null })
                }
              />
              Use image without lens correction
            </label>
            <label className="cal-choice">
              <input
                type="radio"
                name={`lens-${cameraId}`}
                checked={draft.lensChoice === "import"}
                onChange={() => update({ ...draft, lensChoice: "import" })}
              />
              Import lens parameters for this resolution
            </label>
            {draft.lensChoice === "none" && (
              <small>
                Suitable only when distortion is negligible or images are
                already corrected. Validation must pass on held-out points.
              </small>
            )}
            {draft.lensChoice === "import" && (
              <>
                <label>
                  Lens JSON
                  <textarea
                    rows={5}
                    value={lensText}
                    placeholder={
                      '{"camera_matrix":[[fx,0,cx],[0,fy,cy],[0,0,1]],"distortion":[0,0,0,0,0],"width":1920,"height":1080}'
                    }
                    onChange={(event) => {
                      setLensText(event.target.value);
                      update({ ...draft, lens: null });
                    }}
                  />
                </label>
                <div className="cal-actions">
                  <label className="cal-file">
                    Choose JSON file
                    <input
                      type="file"
                      accept="application/json,.json"
                      onChange={async (event) => {
                        const file = event.target.files?.[0];
                        if (file) {
                          if (file.size > 65536)
                            reportError(
                              "Lens JSON must be smaller than 64 KiB.",
                            );
                          else {
                            setLensText(await file.text());
                            update({ ...draft, lens: null });
                          }
                        }
                      }}
                    />
                  </label>
                  <button
                    className="button"
                    onClick={() => {
                      try {
                        update({
                          ...draft,
                          lens: parseLens(
                            lensText,
                            capture.width,
                            capture.height,
                          ),
                        });
                        reportError("");
                      } catch (error) {
                        reportError(message(error));
                      }
                    }}
                  >
                    Check lens JSON
                  </button>
                  {draft.lens && (
                    <span className="tag">Lens parameters checked</span>
                  )}
                </div>
              </>
            )}
          </fieldset>
        </>
      )}
    </section>
  );
}

export function Calibration({
  cameras,
  initialGroupId,
}: {
  cameras: Camera[];
  initialGroupId?: string;
}) {
  const [enabled, setEnabled] = useState<boolean | null>(null);
  const [groupsLoaded, setGroupsLoaded] = useState(false);
  const [groupsRetry, setGroupsRetry] = useState(0);
  const [groups, setGroups] = useState<Group[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [detail, setDetail] = useState<Detail | null>(null);
  const [groupId, setGroupId] = useState("");
  const [groupName, setGroupName] = useState("");
  const [cameraIds, setCameraIds] = useState<string[]>([]);
  const [drafts, setDrafts] = useState<Record<string, CameraDraft>>({});
  const [versionLabel, setVersionLabel] = useState("");
  const [errorMetres, setErrorMetres] = useState(0.25);
  const [errorPixels, setErrorPixels] = useState(5);
  const [selectedVersionId, setSelectedVersionId] = useState("");
  const [selectedVersion, setSelectedVersion] = useState<Version | null>(null);
  const [invalidateReason, setInvalidateReason] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const generation = useRef(0);
  const activeVersion = detail?.versions.find(
    (version) => version.id === detail.group.active_version,
  );
  const selectedVersionStatus = detail?.versions.find(
    (version) => version.id === selectedVersionId,
  )?.status;
  const running = detail?.versions.some((version) =>
    ["queued", "validating"].includes(version.status),
  );
  const groupPath = `/groups/${encodeURIComponent(selectedId)}`;

  useEffect(() => {
    const controller = new AbortController();
    apiFetch("/api/calibration/status", {
      signal: controller.signal,
      cache: "no-store",
    })
      .then(async (response) => {
        if (!response.ok)
          throw new Error("Calibration status could not be loaded.");
        return response.json();
      })
      .then((result) => setEnabled(Boolean(result.enabled)))
      .catch((error) => {
        if (!controller.signal.aborted) setError(message(error));
      });
    return () => {
      controller.abort();
      generation.current++;
    };
  }, []);
  useEffect(() => {
    if (!enabled) return;
    let active = true;
    setError("");
    void request<{ groups: Group[] }>("/groups")
      .then((result) => {
        if (!active) return;
        const available = result.groups.filter(
          (group) => group.mode === "overlapping",
        );
        setGroups(available);
        if (initialGroupId) {
          const requested = available.find(
            (group) => group.id === initialGroupId,
          );
          setSelectedId(requested?.id || "");
          if (!requested)
            setNotice(
              "The requested camera group is no longer available. Choose another group.",
            );
        } else setSelectedId(available[0]?.id || "");
        setGroupsLoaded(true);
      })
      .catch((error) => {
        if (active) setError(message(error));
      });
    return () => {
      active = false;
    };
  }, [enabled, initialGroupId, groupsRetry]);
  useEffect(() => {
    const current = ++generation.current;
    setDetail(null);
    setDrafts({});
    setSelectedVersionId("");
    if (!enabled || !selectedId) return;
    request<Detail>(`/groups/${encodeURIComponent(selectedId)}`)
      .then((result) => {
        if (current === generation.current) setDetail(result);
      })
      .catch((error) => {
        if (current === generation.current) setError(message(error));
      });
  }, [enabled, selectedId]);
  useEffect(() => {
    setSelectedVersion(null);
    if (!enabled || !selectedId || !selectedVersionId) return;
    let active = true;
    request<{ version: Version }>(
      `${groupPath}/versions/${encodeURIComponent(selectedVersionId)}`,
    )
      .then((result) => {
        if (active) setSelectedVersion(result.version);
      })
      .catch((error) => {
        if (active) setError(message(error));
      });
    return () => {
      active = false;
    };
  }, [enabled, selectedId, selectedVersionId, selectedVersionStatus]);
  useEffect(() => {
    if (!enabled || !selectedId || !running) return;
    const current = generation.current;
    let pending = false;
    const interval = setInterval(async () => {
      if (pending) return;
      pending = true;
      try {
        const result = await request<Detail>(groupPath);
        if (current === generation.current) setDetail(result);
      } catch (error) {
        if (current === generation.current) setError(message(error));
      } finally {
        pending = false;
      }
    }, 2000);
    return () => clearInterval(interval);
  }, [enabled, selectedId, running]);

  async function perform(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await action();
    } catch (error) {
      setError(message(error));
    } finally {
      setBusy(false);
    }
  }
  async function refresh() {
    const result = await request<Detail>(groupPath);
    setDetail(result);
    setGroups((items) =>
      items.map((group) =>
        group.id === result.group.id ? result.group : group,
      ),
    );
    return result;
  }
  async function useCapture(cameraId: string, id: string) {
    const result = await request<{ capture: Capture }>(
      `/captures/${encodeURIComponent(id)}`,
    );
    setDrafts((items) => ({
      ...items,
      [cameraId]: { ...emptyCamera(), capture: result.capture },
    }));
  }
  async function saveCapture(cameraId: string, body: unknown) {
    const result = await request<{ capture: Capture }>(
      `${groupPath}/captures`,
      body,
    );
    await useCapture(cameraId, result.capture.id);
    await refresh();
  }
  function exportVersion(version: Version) {
    const artifact = {
      format: "boxmot-calibration-export-v1",
      group: detail!.group,
      version,
      activation_history: detail!.activation_history || [],
    };
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(artifact, null, 2)], {
        type: "application/json",
      }),
    );
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${detail!.group.id}-${version.id}.json`;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  const ready = detail?.group.camera_ids.every((id) => {
    const draft = drafts[id];
    if (
      !draft?.capture ||
      !draft.lensChoice ||
      (draft.lensChoice === "import" && !draft.lens)
    )
      return false;
    const counts = landmarkCounts(draft.points);
    return counts.fit >= 4 && counts.check >= 2 && draft.region.length >= 3;
  });
  return (
    <main className="calibration-workspace">
      <div className="cal-intro">
        <span className="tag">Shared floor geometry</span>
        <p>
          Map fixed cameras to one measured floor plane. This workspace
          configures spatial calibration for the optional cross-camera
          association service. Camera delays require separate time alignment.
        </p>
      </div>
      {error && (
        <div className="notice error" role="alert">
          {error}
        </div>
      )}
      {notice && (
        <div className="cal-notice" role="status">
          {notice}
        </div>
      )}
      {enabled === null && !error && (
        <p role="status">Checking calibration availability…</p>
      )}
      {enabled === false && (
        <section className="cal-panel">
          <h2>Calibration is not enabled</h2>
          <p>Enable calibration in the deployment to use this workspace.</p>
        </section>
      )}
      {enabled &&
        !groupsLoaded &&
        (error ? (
          <button
            className="button"
            onClick={() => setGroupsRetry((value) => value + 1)}
          >
            Retry camera groups
          </button>
        ) : (
          <p role="status">Loading camera groups…</p>
        ))}
      {enabled && groupsLoaded && (
        <>
          <div className="cal-toolbar">
            <label>
              Camera group
              <select
                value={selectedId}
                disabled={busy}
                onChange={(event) => {
                  setSelectedId(event.target.value);
                  setError("");
                  setNotice("");
                }}
              >
                <option value="">Create a group</option>
                {groups.map((group) => (
                  <option key={group.id} value={group.id}>
                    {group.name}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <details className="cal-panel" open={!selectedId}>
            <summary>Create camera group</summary>
            <form
              onSubmit={(event) => {
                event.preventDefault();
                void perform(async () => {
                  const result = await request<{ group: Group }>("/groups", {
                    id: groupId,
                    name: groupName,
                    camera_ids: cameraIds,
                    mode: "overlapping",
                  });
                  setGroups((items) => [...items, result.group]);
                  setSelectedId(result.group.id);
                  setGroupId("");
                  setGroupName("");
                  setCameraIds([]);
                });
              }}
            >
              <p>
                Choose cameras watching the same floor. You can prepare one
                camera first. Use a common origin, metre scale, and axis
                directions for every camera.
              </p>
              <div className="cal-fields">
                <label>
                  Group ID
                  <input
                    value={groupId}
                    onChange={(event) => setGroupId(event.target.value)}
                    placeholder="ground-floor"
                    pattern="[a-z0-9][a-z0-9-]{0,63}"
                    maxLength={64}
                    required
                  />
                </label>
                <label>
                  Group name
                  <input
                    value={groupName}
                    onChange={(event) => setGroupName(event.target.value)}
                    placeholder="Ground floor overlap"
                    maxLength={120}
                    required
                  />
                </label>
              </div>
              <fieldset className="cal-camera-choice">
                <legend>Configured cameras</legend>
                {cameras.length ? (
                  cameras.map((camera) => (
                    <label key={camera.id} className="cal-choice">
                      <input
                        type="checkbox"
                        checked={cameraIds.includes(camera.id)}
                        onChange={(event) =>
                          setCameraIds((items) =>
                            event.target.checked
                              ? [...items, camera.id]
                              : items.filter((id) => id !== camera.id),
                          )
                        }
                      />
                      {camera.id}
                      <span className="muted">{camera.status}</span>
                    </label>
                  ))
                ) : (
                  <p>Waiting for configured cameras.</p>
                )}
              </fieldset>
              <button
                className="button primary"
                disabled={busy || cameraIds.length < 1 || cameraIds.length > 16}
              >
                Create group
              </button>
            </form>
          </details>
          {selectedId && !detail && <p role="status">Loading group…</p>}
          {detail && (
            <>
              <section className="cal-panel cal-group-status">
                <div>
                  <span className="eyebrow">{detail.group.name}</span>
                  <h2>
                    {detail.group.invalidated_reason
                      ? "Calibration needs validation"
                      : activeVersion
                        ? `Active: ${activeVersion.label}`
                        : "No active calibration"}
                  </h2>
                  <p>
                    {detail.group.invalidated_reason ||
                      "Activate a complete validated camera bundle after reviewing the held-out errors."}
                  </p>
                </div>
                <span
                  className={`tag ${detail.group.invalidated_reason ? "cal-warning" : ""}`}
                >
                  {detail.group.camera_ids.length} cameras
                </span>
              </section>
              <section className="cal-panel">
                <span className="eyebrow">NEW IMMUTABLE VERSION</span>
                <h2>Mark the shared floor</h2>
                <p>
                  Use the same measured origin, axes, and metres for every
                  camera. Spread landmarks across the near, far, and overlap
                  areas, with separate points reserved for checking the result.
                  Draw the valid region around the flat floor where people’s
                  feet are visible; exclude stairs, raised surfaces, and
                  uncertain areas.
                </p>
                <details className="cal-guidance">
                  <summary>Before you capture</summary>
                  <ul>
                    <li>
                      Secure each camera and keep its resolution, crop, zoom,
                      focus, and image orientation fixed during operation.
                    </li>
                    <li>
                      Use clearly visible floor markings with measured
                      coordinates. Keep fit and check landmarks distinct.
                    </li>
                    <li>
                      Prefer a capture from the deployed feed. Import matching
                      lens parameters when distortion is significant.
                    </li>
                    <li>
                      Check that overlapping views show people’s feet.
                      Association uses the bottom centre of each person’s box.
                    </li>
                  </ul>
                </details>
                <p className="cal-hint">
                  Captures are saved immediately. Landmark, region, and lens
                  edits stay in this browser until you submit a version;
                  switching groups, leaving this workspace, or reloading clears
                  those edits.
                </p>
              </section>
              {detail.group.camera_ids.map((cameraId) => (
                <CaptureEditor
                  key={`${selectedId}-${cameraId}`}
                  cameraId={cameraId}
                  draft={drafts[cameraId] || emptyCamera()}
                  captures={detail.captures.filter(
                    (capture) => capture.camera_id === cameraId,
                  )}
                  busy={busy}
                  update={(draft) =>
                    setDrafts((items) => ({ ...items, [cameraId]: draft }))
                  }
                  reportError={setError}
                  selectCapture={(id) =>
                    perform(() => useCapture(cameraId, id))
                  }
                  upload={(image, width, height) =>
                    perform(() =>
                      saveCapture(cameraId, {
                        camera_id: cameraId,
                        image,
                        width,
                        height,
                      }),
                    )
                  }
                  captureFrame={() =>
                    perform(async () => {
                      const response = await apiFetch(
                        `/api/cameras/${encodeURIComponent(cameraId)}/frame`,
                        { cache: "no-store" },
                      );
                      if (!response.ok)
                        throw new Error(
                          "This camera frame could not be loaded. Upload a JPEG or try again.",
                        );
                      const result = (await response.json()) as {
                        frame: Frame | null;
                      };
                      if (!result.frame)
                        throw new Error(
                          "No retained frame is available. Upload a JPEG from this camera.",
                        );
                      await saveCapture(cameraId, {
                        camera_id: cameraId,
                        frame_id: result.frame.id,
                      });
                    })
                  }
                />
              ))}
              <form
                className="cal-panel"
                onSubmit={(event) => {
                  event.preventDefault();
                  void perform(async () => {
                    const result = await request<{ version: Version }>(
                      `${groupPath}/versions`,
                      {
                        label: versionLabel,
                        cameras: detail.group.camera_ids.map((camera_id) => {
                          const draft = drafts[camera_id];
                          return {
                            camera_id,
                            capture_id: draft.capture!.id,
                            lens: draft.lens,
                            points: draft.points,
                            region: draft.region,
                          };
                        }),
                        thresholds: {
                          max_error_m: errorMetres,
                          max_error_px: errorPixels,
                        },
                      },
                    );
                    setSelectedVersionId(result.version.id);
                    await refresh();
                    setNotice(
                      "Version submitted. Validation runs in the background; review the results before activation.",
                    );
                  });
                }}
              >
                <h2>Validate camera bundle</h2>
                <p>
                  The maximum error on independent check landmarks must pass
                  both the distance and image limits for every camera. Review
                  the worst errors as well as the average. Submitted versions
                  cannot be edited; corrections create another version.
                </p>
                <p className="cal-hint" id="calibration-quality-targets">
                  Start with a maximum distance error of 0.15–0.25 m and an
                  image error of 5 pixels at the original camera resolution.
                  These are adjustable starting targets for pedestrian tracking.
                  Recheck measurements and floor coverage before relaxing them.
                </p>
                <div className="cal-fields">
                  <label>
                    Version label
                    <input
                      required
                      maxLength={120}
                      value={versionLabel}
                      onChange={(event) => setVersionLabel(event.target.value)}
                      placeholder="Ground floor · initial survey"
                    />
                  </label>
                  <label>
                    Maximum check error (m)
                    <input
                      type="number"
                      min="0.001"
                      max="100"
                      step="any"
                      required
                      aria-describedby="calibration-quality-targets"
                      value={errorMetres}
                      onChange={(event) =>
                        setErrorMetres(Number(event.target.value))
                      }
                    />
                  </label>
                  <label>
                    Maximum check error (pixels)
                    <input
                      type="number"
                      min="0.001"
                      max="1000"
                      step="any"
                      required
                      aria-describedby="calibration-quality-targets"
                      value={errorPixels}
                      onChange={(event) =>
                        setErrorPixels(Number(event.target.value))
                      }
                    />
                  </label>
                </div>
                {(errorMetres > 0.25 || errorPixels > 5) && (
                  <p className="cal-hint">
                    These limits exceed the recommended starting targets.
                    Confirm that the resulting position error is acceptable in
                    your overlap areas before activating this version.
                  </p>
                )}
                <button
                  className="button primary"
                  disabled={busy || !ready || !versionLabel.trim()}
                >
                  Submit for validation
                </button>
                {!ready && (
                  <small>
                    Every camera needs a capture, an explicit lens choice, at
                    least four fit and two check landmarks, and a valid region.
                  </small>
                )}
              </form>
              <details className="cal-panel cal-guidance">
                <summary>Commissioning checklist</summary>
                <ul>
                  <li>
                    Measure delay between camera feeds and configure timing
                    offsets and remaining uncertainty. Synchronized host clocks
                    alone do not remove video buffering delays.
                  </li>
                  <li>
                    Start with two cameras and 5 Hz association publication,
                    bounded by their processed FPS. Check dropped observations
                    and processing load before increasing the rate or enabling
                    appearance embeddings.
                  </li>
                  <li>
                    Follow people through the overlap, then test crossings,
                    brief occlusions, boundaries, and different lighting. Record
                    incorrect links, missed links, and confirmation delays.
                  </li>
                  <li>
                    Each camera must belong to exactly one active association
                    group. Previously separate global identities are not merged
                    when they later enter the overlap.
                  </li>
                  <li>
                    Mark calibration invalid after a camera moves or its view
                    changes. Activation and rollback start a new global identity
                    namespace; local track IDs are unchanged.
                  </li>
                </ul>
              </details>
              <section className="cal-panel">
                <div className="section-heading">
                  <div>
                    <span className="eyebrow">REVIEW & ACTIVATE</span>
                    <h2>Calibration versions</h2>
                  </div>
                  <button
                    className="text-button"
                    disabled={busy}
                    onClick={() =>
                      void perform(async () => {
                        await refresh();
                      })
                    }
                  >
                    Refresh versions
                  </button>
                </div>
                {!detail.versions.length ? (
                  <p>No versions have been submitted.</p>
                ) : (
                  <>
                    <label>
                      Version to review
                      <select
                        value={selectedVersionId}
                        onChange={(event) =>
                          setSelectedVersionId(event.target.value)
                        }
                      >
                        <option value="">Choose a version</option>
                        {detail.versions.map((version) => (
                          <option key={version.id} value={version.id}>
                            {version.label} · {version.status}
                            {version.id === detail.group.active_version
                              ? " · active"
                              : ""}
                          </option>
                        ))}
                      </select>
                    </label>
                    {selectedVersionId && !selectedVersion && (
                      <p role="status">Loading version details…</p>
                    )}
                    {selectedVersion && (
                      <div className="cal-version">
                        <div className="cal-actions">
                          <strong>{selectedVersion.label}</strong>
                          <span className="tag" role="status">
                            {selectedVersion.status}
                          </span>
                          <span className="muted">
                            {dateLabel(selectedVersion.created_at)}
                          </span>
                        </div>
                        {selectedVersion.error && (
                          <p role="alert">{selectedVersion.error}</p>
                        )}
                        {["queued", "validating"].includes(
                          selectedVersion.status,
                        ) && (
                          <p role="status">
                            Validation is running. Results refresh
                            automatically.
                          </p>
                        )}
                        {selectedVersion.report?.cameras.map((report) => (
                          <div key={report.camera_id} className="cal-report">
                            <h3>
                              {report.camera_id} ·{" "}
                              {report.accepted
                                ? "Checks passed"
                                : "Checks failed"}
                            </h3>
                            <p>
                              {report.fit_points} fit points ·{" "}
                              {report.check_points} held-out points ·{" "}
                              {report.inliers} fit inliers
                            </p>
                            <dl>
                              <dt>Held-out RMS distance</dt>
                              <dd>{report.errors.rms_m.toFixed(3)} m</dd>
                              <dt>Held-out maximum distance</dt>
                              <dd>{report.errors.max_m.toFixed(3)} m</dd>
                              <dt>Held-out RMS image error</dt>
                              <dd>{report.errors.rms_px.toFixed(2)} px</dd>
                              <dt>Held-out maximum image error</dt>
                              <dd>{report.errors.max_px.toFixed(2)} px</dd>
                            </dl>
                            {report.warnings.map((warning, index) => (
                              <p key={index} className="cal-warning">
                                {warning}
                              </p>
                            ))}
                          </div>
                        ))}
                        <div className="cal-actions">
                          <button
                            className="button primary"
                            disabled={
                              busy ||
                              selectedVersion.status !== "valid" ||
                              (selectedVersion.id ===
                                detail.group.active_version &&
                                !detail.group.invalidated_reason)
                            }
                            onClick={() =>
                              void perform(async () => {
                                await request(`${groupPath}/activate`, {
                                  version_id: selectedVersion.id,
                                  expected_active_version:
                                    detail.group.active_version,
                                });
                                await refresh();
                                setNotice(
                                  "The camera-group calibration is now active. The association service will use this version when enabled.",
                                );
                              })
                            }
                          >
                            {selectedVersion.id === detail.group.active_version
                              ? "Reactivate reviewed version"
                              : "Activate this version"}
                          </button>
                          <button
                            className="button"
                            onClick={() => exportVersion(selectedVersion)}
                          >
                            Export version JSON
                          </button>
                        </div>
                        <p className="cal-hint">
                          To roll back, review a previous validated version and
                          activate it. All cameras switch together. A version
                          from before a physical camera move must be revalidated
                          against current geometry.
                        </p>
                        <details>
                          <summary>
                            Parameters, source provenance and validation report
                          </summary>
                          <pre>{JSON.stringify(selectedVersion, null, 2)}</pre>
                        </details>
                      </div>
                    )}
                  </>
                )}
              </section>
              <section className="cal-panel">
                <h2>Camera moved or optics changed?</h2>
                <p>
                  Mark the group as needing validation so its geometry is no
                  longer considered active. Local tracking can continue.
                </p>
                <form
                  onSubmit={(event) => {
                    event.preventDefault();
                    void perform(async () => {
                      await request(`${groupPath}/invalidate`, {
                        reason: invalidateReason,
                        expected_active_version: detail.group.active_version,
                      });
                      await refresh();
                      setInvalidateReason("");
                      setNotice(
                        "Calibration invalidated. Create and validate a new bundle for the current camera setup.",
                      );
                    });
                  }}
                >
                  <label>
                    Reason for invalidation
                    <input
                      value={invalidateReason}
                      onChange={(event) =>
                        setInvalidateReason(event.target.value)
                      }
                      required
                      maxLength={500}
                      placeholder="Camera north-gate moved during maintenance"
                    />
                  </label>
                  <button
                    className="button"
                    disabled={
                      busy ||
                      !detail.group.active_version ||
                      !invalidateReason.trim()
                    }
                  >
                    Mark calibration invalid
                  </button>
                </form>
              </section>
            </>
          )}
        </>
      )}
    </main>
  );
}
