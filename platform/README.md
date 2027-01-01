# BoxMOT Platform

Camera workers, cross-camera association, durable attribute storage, monitoring,
and HTTP tracking services built on the [BoxMOT tracking library](../README.md).
The platform is a separate `boxmot-platform` distribution under
[AGPL-3.0-or-later](LICENSE). The core library and local tracking CLI remain in
`boxmot/` under their existing permissive licenses.

## Install from source

Run from the repository root with Python 3.11:

```bash
pip install "uv==0.13.7"
uv sync --extra cpu --extra yolo --group platform
uv run --no-sync boxmot-platform --help
```

Replace `--extra cpu` with `--extra cu130` for CUDA 13.0. Include
`--group platform` on later syncs to keep the platform installed.

```bash
uv run --no-sync boxmot-platform stream --config camera.yaml
uv run --no-sync boxmot-platform monitor --config monitor.yaml
uv run --no-sync python -m boxmot_platform.engine.service
```

Use `boxmot track`, `boxmot eval`, and `boxmot tune` for core local workflows.
Attribute extraction is also available independently through
`boxmot track --source video.mp4 --attributes person-appearance-vllm-cpu` and
`boxmot.engine.tracking.workflow.run_track`. Install `boxmot[attributes]` for
standalone use; no platform or database is required. The platform reuses these
clients and the profiles in `boxmot/configs/attributes/` with durable camera storage.

## Layout

- `boxmot_platform/`: platform Python package, command adapters, and config assets.
- `frontend/monitor/`: browser application; its build writes assets into the platform package.
- `docker/`: platform image definitions and dependency-cache tooling.
- `deploy/`: Kubernetes and Helm deployments.

The platform depends on `boxmot`; the core package does not import the platform.
Both projects share the repository's uv lockfile and PyTorch profiles.

## Build

Build the monitor before packaging the platform so its wheel includes the browser UI:

```bash
npm --prefix platform/frontend/monitor ci
npm --prefix platform/frontend/monitor run build
uv build --package boxmot-platform --no-sources --out-dir dist/platform
```

`uv build --no-sources` at the repository root builds only the core distribution.
See [Docker](docker/README.md), [Helm](deploy/helm/README.md), and
[platform installation](../docs/getting-started/installation.md#online-platform)
for deployment instructions.

## Camera workflows and attributes

For continuous network cameras, see the [Kubernetes deployment guide](../docs/integrations/kubernetes.md)
and `boxmot-platform stream --config PATH`. CPU and GPU examples use shared model serving,
PostgreSQL ownership leases, and durable JSON metadata with seven-day retention.
Enable the optional [Monitor dashboard](../docs/integrations/kubernetes.md#dashboard-workflows)
for selectable camera tracks, time-aware attributes, search, and bounded sampled-frame playback.
Use named camera groups to monitor and investigate each area separately.
The dashboard is open by default. Configure optional
[OIDC sign-in](../docs/integrations/kubernetes.md#optional-oidc-sign-in) to protect
its workspaces and APIs with an existing identity provider. All signed-in users
have the same permissions; camera workers and the separate inference service
remain private machine endpoints.
The [live-view configuration](deploy/helm/examples/live.yaml) adds independent,
on-demand tracked previews without database reads, latency metrics and an optional
WebRTC relay. Retained playback keeps its exact sampled frames and overlays.
The optional [Cameras registry](../docs/integrations/kubernetes.md#register-cameras-in-the-platform)
registers feeds and manages their Kubernetes workers. Independent cameras and
groups need no calibration; stream credentials remain in Kubernetes Secrets.
Select **FFmpeg** or **GStreamer** independently for each camera. The choice is
saved in PostgreSQL; stop tracking before editing it. Both CLI images include
the capture dependencies, and FFmpeg remains the default.
For registered live cameras, open **Cameras → select a camera → Tracking → Detector**
to select an authored detector profile and **Apply detector**. PostgreSQL retains
this per-camera choice. Applying it restarts only that camera's worker, resetting
track IDs, live counts and dwell timers; saved rules and evidence remain. Initial
model downloads can extend the pause. The profile supplies its image size and
confidence threshold; the camera retains its tracker, device and class filter.
Incompatible geometry or class meanings are rejected before changing the worker.
Choose **Deployment default** to restore the administrator's original settings.
Recordings continue to use their processing configuration and materializations.
Enable [recording uploads](../docs/integrations/kubernetes.md#upload-recorded-image-sequences)
to import image sequences or a complete MOT dataset folder. **Process recording**
saves every frame's tracking results in PostgreSQL. **Recordings** plays the saved
results with overlays, seeking, frame stepping and speed controls, even after the
worker stops. Progress bars show saved frames, with measured processing throughput
and estimated remaining time. Processing runs as fast as available resources allow;
source FPS controls timestamps and buffered playback. **Run again** creates a
separate run. Source images remain on the
recordings volume; saved results have independent per-camera retention limits.
Playing recordings share bounded image buffers. When the browser is busy, the player
waits for each frame by default. Recordings have no shared frame-rate cap and use
separate browser rendering workers where supported. Choose **Adaptive preview**
in **Playback details** to allow frame sampling for that video. Seeking and
stepping always expose every saved frame.
Enable [materialization reuse](../docs/integrations/kubernetes.md#run-existing-materializations)
to run trackers and rules on existing cached detections and embeddings. In
**Cameras → Use materialization**, compare frame counts, detections, embeddings,
storage size and per-sequence statistics before importing. Sources are copied for
playback; cached arrays remain on read-only storage. Imported cameras start stopped
so rules can be configured before processing.
Importing the same build, split and sequence reuses its saved source and camera.
The picker marks these sequences **Already added**. Use **Run again** on the
existing camera for another tracking run; a different build can be added separately.
Camera tracking defaults to the `mot17/ablation-yolox-lmbn` experiment, including
its detector, ReID, image size, confidence and class defaults. Select another
experiment or state the default explicitly in the camera configuration:

```yaml
tracking:
  experiment: mot17/ablation-yolox-lmbn
  tracker: bytetrack
  device: cpu
```

Experiments define the perception setup. The selected tracker uses its canonical
parameters from `boxmot/configs/trackers/`; use `tracking.tracker_config` to select
a tuned preset or supply explicit parameters. Explicit tracking settings override
experiment defaults. This MOT17 experiment uses YOLOX-X at 800 × 1440, which can
take longer to process on CPU; source FPS does not limit processing speed. Each
saved run retains the settings it actually used. Changing configuration applies
to new processing runs and does not change existing results.
Set `tracking.experiment: null` to configure detector and ReID profiles directly.

The optional [Calibration workspace](../docs/integrations/kubernetes.md#camera-calibration)
adds manual floor mapping, imported lens parameters, validation and version activation
independently for each group of fixed cameras.
Enable [cross-camera association](../docs/integrations/kubernetes.md#cross-camera-association)
to link camera-local person tracks through calibrated floor positions and a separate
PostgreSQL-backed worker. Each global identity carries a shared floor-plane Kalman
state for position and velocity, including uncertainty, to support bounded handoffs
between views. Camera-local bounding-box filters remain independent; an optional
projection helper translates world motion and covariance into target-camera pixels
without injecting state into those local trackers. Ambiguous matches remain unresolved.
Confirmed links in **Live view** share a global `G…` label and color across
cameras; `L…` labels identify camera-local tracks without a confirmed link.
Choose a camera group in **Live view**, then enable **Show map** to see its
calibrated ground coverage alongside the camera feeds, with one position per
confirmed global identity. **Cameras per row** offers Auto or one to four
cameras, adapting to the available screen width. Both layout choices are
remembered in your browser. The map appears below the feeds on smaller screens;
use **Expand map** for a larger view and **Collapse map** to restore the layout.
The map uses the same IDs and colors as the video overlays, with coordinates
in metres. Select a marker or camera bounding box to highlight the same global
identity in both views. Selecting a marker also shows which cameras currently
observe it. Enable **Trajectories** below the map to show up to ten seconds
of live movement in each global identity’s color. The toggle is remembered in
your browser. Trails use only live observations received while the map is open,
with at most 50 points per identity; no recordings or ground-truth data are needed.
Trails restart after a tracking interruption, a group or calibration change, or
when reopening the map. These
are ground-plane estimates from the existing global tracker, not a stitched
aerial image. A valid active calibration and fresh association data are
required; stale positions are removed. Disable **Show map** to focus on the
feeds. The map pauses while reviewing sampled camera history, so live positions
are never displayed beside historical video.
Videos and the map keep **Rules**, **Trajectories** and **Edit rules** together
below the image. From the map, choose **Edit rules** to draw a region or line in
metres, or select the group in **Rules** and choose **Edit rules on map**.
Ground rules support region counting, directional line crossing, occupancy/queue,
dwell, entry and exit. They currently support people (class 0) and count a confirmed
global identity once, even when both cameras observe it. Position comes from the
shared ground tracker, based on projected foot positions; camera rules continue
to use bounding-box centroids.

Ground rules and their evaluation state are saved in PostgreSQL (schema 14).
The association worker evaluates every accepted source observation, including
frames processed in the same batch, without requiring an open dashboard.
Tracking gaps interrupt visits instead of adding unobserved dwell time.
Each rule belongs to a camera group and calibration epoch; recalibration suspends
old geometry until it is redrawn and saved. **Rules** toggles visibility only.
Group events appear in **Alerts**, with review status and retained ground-position,
rule and camera-track evidence. These events do not include an image snapshot.
Retention is bounded to 5,000 events, 16 MiB and 30 days per group. Sound follows
the rule setting and the browser's **Enable alert sound** control.

The object list and inspector use the same shared ID. Repeated evidence of a
local tracker switching people can start a new identity interval while preserving
the earlier person's history; uncertain changes remain unresolved.
An established link stays with the same local track through gaps in motion
updates. The monitor revalidates its calibration epoch and allows at most two
seconds without a successful refresh; historical evidence stays time-bounded.
[Synchronized video replay](../docs/integrations/kubernetes.md#testing-with-synchronized-video-replay)
can exercise this with EPFL Terrace views; use the correct Tsai rectification and
measure feed timing before interpreting identity continuity.
Enable [incident rules and analytics](../docs/integrations/kubernetes.md#incident-rules-and-analytics)
and use **Rules** to create rules or reuse another camera's settings, with a
separate drawing and independent edits for each camera. Region
counting tracks occupancy without alerts; dwell, entry/exit, directional crossing
and occupancy rules create alerts with retained trigger evidence in **Alerts**.
Each tracked video shows its enabled regions and crossing lines; use the per-video
**Rules** toggle to hide them or **Edit rules** to configure that camera. Region
labels count observed object centroids inside the displayed frame. Saved playback
previews the camera's current rules on saved tracks; it does not recreate historical
rule state or generate alerts. Set up rules before processing a recording, or use
**Run again** in **Cameras** to evaluate new or changed rules. Alert evidence retains
the rule revision and geometry that triggered it.
Selecting an object draws thin guides from its box side midpoints to the image
edges. The guides follow the selected object and use its track color.
The Alerts navigation badge counts retained alerts needing review across all configured
cameras and refreshes every five seconds (99+ for larger counts; hover for the
exact total). Choose a camera,
rule type and review status to filter its inbox. Live region counts, queue dwell
statistics and a time-weighted activity heatmap use the same observed tracks.
The [incident overlay](deploy/helm/examples/incidents.yaml)
sets independent per-camera age, count and byte limits; existing databases need
the explicit schema upgrade (currently version 13).

<table>
  <thead>
    <tr>
      <th>Provider</th>
      <th>Description</th>
      <th>Pros</th>
      <th>Cons</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">
        <a href="https://ollama.com">
          <picture>
            <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ollama/ollama/main/docs/images/logo-dark.png">
            <img src="https://raw.githubusercontent.com/ollama/ollama/main/docs/images/logo.png" alt="Ollama" height="48">
          </picture>
        </a>
      </td>
      <td>Easily run vision models locally, with straightforward installation, model downloads, and API access.</td>
      <td>Simple setup; images stay on your machine when using local models.</td>
      <td>Large models need substantial RAM/VRAM and disk space; speed depends on your hardware.</td>
    </tr>
    <tr>
      <td align="center">
        <a href="https://vllm.ai">
          <picture>
            <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/media-kit/main/vLLM-Full-Dark-Mode-Logo.svg">
            <img src="https://raw.githubusercontent.com/vllm-project/media-kit/main/vLLM-Full-Logo.svg" alt="vLLM" height="48">
          </picture>
        </a>
      </td>
      <td>Serve vision-language models on your own infrastructure, with more configuration options for handling many requests efficiently.</td>
      <td>Efficient batching for concurrent requests; control over models and infrastructure.</td>
      <td>More setup, tuning, and maintenance; you provide the hardware to run the models.</td>
    </tr>
  </tbody>
</table>

Add clothing, footwear, and pose descriptions to person tracks with
**[Ollama](https://ollama.com)** or **[vLLM](https://vllm.ai)**.
Display attributes alongside track IDs
and export structured JSON results.
Platform camera workers use PostgreSQL for their queues and retained results;
the Helm chart can start a local database or connect to managed PostgreSQL.
Standalone `boxmot track --attributes ...` runs use a temporary local disk queue
and write `attributes.jsonl`.
The optional Helm dashboard stores sampled frames and exact analysis crops in
that same database, with per-camera time and size retention limits.

See the [Track Attributes guide](../docs/config/attributes.md) for setup,
configuration, and examples. To run detection, ReID, and the VLM on NVIDIA GPUs,
use the [Helm GPU deployment settings](../docs/integrations/kubernetes.md#storage-scheduling-and-cloud-deployment).
