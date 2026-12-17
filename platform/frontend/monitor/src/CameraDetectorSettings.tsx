import { useEffect, useRef, useState } from "react";
import type { RegisteredCamera } from "./Cameras";

type DetectorProfile = {
  id: string;
  label: string;
  geometry: "aabb" | "obb";
  classes: Record<string, string>;
  image_size: [number, number];
  confidence_threshold: number;
};
type RegistryRequest = <T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
) => Promise<T>;

/** Apply an explicit detector choice without mixing it with connection edits. */
export function CameraDetectorSettings({
  camera,
  disabled,
  request,
  onSaved,
}: {
  camera: RegisteredCamera;
  disabled: boolean;
  request: RegistryRequest;
  onSaved: (camera: RegisteredCamera) => void;
}) {
  const [open, setOpen] = useState(false);
  const [profiles, setProfiles] = useState<DetectorProfile[]>([]);
  const [catalogError, setCatalogError] = useState("");
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [retry, setRetry] = useState(0);
  const [baseline, setBaseline] = useState(camera);
  const [draft, setDraft] = useState(camera.detector || "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const pendingRequest = useRef<AbortController | null>(null);
  const dirty = draft !== (baseline.detector || "");
  const stale = camera.revision !== baseline.revision;

  useEffect(() => () => pendingRequest.current?.abort(), []);
  useEffect(() => {
    if (!dirty && !busy) {
      setBaseline(camera);
      setDraft(camera.detector || "");
    }
  }, [camera, dirty, busy]);

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setCatalogLoading(true);
    setCatalogError("");
    void request<{ detectors: DetectorProfile[] }>(
      "/api/registry/detectors",
      undefined,
      controller.signal,
    )
      .then((result) => {
        if (!Array.isArray(result.detectors))
          throw new Error("Detector choices could not be loaded.");
        if (!controller.signal.aborted) setProfiles(result.detectors);
      })
      .catch(() => {
        if (!controller.signal.aborted)
          setCatalogError(
            "Detector choices could not be loaded. You can still restore the deployment default.",
          );
      })
      .finally(() => {
        if (!controller.signal.aborted) setCatalogLoading(false);
      });
    return () => controller.abort();
  }, [open, retry, request]);

  const detectorLabel = (id: string | null | undefined) =>
    id
      ? profiles.find((profile) => profile.id === id)?.label || id
      : "Deployment default";
  const selected = profiles.find((profile) => profile.id === draft);
  const ready =
    camera.enabled &&
    camera.status.phase === "ready" &&
    camera.status.observed_revision === camera.revision;
  const unlisted = [
    ...new Set([camera.detector, baseline.detector, draft]),
  ].filter(
    (id): id is string =>
      Boolean(id) && !profiles.some((profile) => profile.id === id),
  );

  async function save(reload = false) {
    if (busy || disabled || (!reload && (!dirty || stale))) return;
    const controller = new AbortController();
    pendingRequest.current = controller;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const updated = reload
        ? (
            await request<{ cameras: RegisteredCamera[] }>(
              "/api/registry/cameras",
              undefined,
              controller.signal,
            )
          ).cameras.find((item) => item.id === camera.id)
        : (
            await request<{ camera: RegisteredCamera }>(
              `/api/registry/cameras/${encodeURIComponent(camera.id)}`,
              { revision: baseline.revision, detector: draft || null },
              controller.signal,
            )
          ).camera;
      if (controller.signal.aborted) return;
      if (!updated || updated.id !== camera.id)
        throw new Error(
          "This camera is no longer available. Reload the camera list.",
        );
      setBaseline(updated);
      setDraft(updated.detector || "");
      onSaved(updated);
      setNotice(
        reload
          ? "Latest detector setting loaded."
          : updated.enabled
            ? "Detector change requested."
            : "Detector setting saved for the next tracking start.",
      );
    } catch (reason) {
      if (!controller.signal.aborted)
        setError(
          reason instanceof Error
            ? reason.message
            : "The detector setting could not be saved.",
        );
    } finally {
      if (!controller.signal.aborted) setBusy(false);
      if (pendingRequest.current === controller) pendingRequest.current = null;
    }
  }

  return (
    <details onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>Detector</summary>
      <p>
        {ready
          ? "Running detector"
          : camera.enabled
            ? "Requested detector"
            : "Configured detector"}
        : {detectorLabel(camera.detector)}
      </p>
      {camera.enabled && !ready && (
        <p role="status">The camera has not confirmed this detector setting.</p>
      )}
      <label>
        Detector
        <select
          aria-label={`Detector for ${camera.id}`}
          value={draft}
          disabled={busy || disabled}
          onChange={(event) => {
            setDraft(event.target.value);
            setNotice("");
          }}
        >
          <option value="">Deployment default</option>
          {profiles.map((profile) => (
            <option key={profile.id} value={profile.id}>
              {profile.label}
            </option>
          ))}
          {unlisted.map((id) => (
            <option key={id} value={id}>
              {id} (saved setting)
            </option>
          ))}
        </select>
      </label>
      {catalogLoading && <p role="status">Loading detector choices…</p>}
      {catalogError && (
        <p role="alert">
          {catalogError}{" "}
          <button
            type="button"
            className="button"
            onClick={() => setRetry((value) => value + 1)}
          >
            Retry detector choices
          </button>
        </p>
      )}
      {selected && (
        <p>
          {selected.image_size?.length
            ? `Image size ${selected.image_size.join(" × ")}. `
            : ""}
          {selected.confidence_threshold == null
            ? "Uses the detector’s default confidence threshold."
            : `Confidence threshold ${selected.confidence_threshold}.`}
        </p>
      )}
      <p className="muted">
        Applying to an enabled camera restarts only this camera and resets its
        track IDs and dwell timers. Model weights may need downloading. The
        chosen profile sets image size and confidence; the camera’s tracker and
        classes stay the same.
      </p>
      {stale && dirty && (
        <p role="alert">
          Camera settings changed. Reload the detector setting before applying.
        </p>
      )}
      {error && <p role="alert">{error}</p>}
      {notice && <p role="status">{notice}</p>}
      <div className="cal-actions">
        <button
          type="button"
          className="button primary"
          disabled={busy || disabled || !dirty || stale}
          onClick={() => void save()}
        >
          {busy ? "Applying…" : "Apply detector"}
        </button>
        {(error || stale || dirty) && (
          <button
            type="button"
            className="button"
            disabled={busy || disabled}
            onClick={() => void save(true)}
          >
            Reload detector setting
          </button>
        )}
      </div>
    </details>
  );
}
