# Continuous cameras on Kubernetes

`boxmot-platform stream` runs one network camera with embedded attribute extraction,
shared model serving, and PostgreSQL. The Helm chart in `platform/deploy/helm/boxmot`
generates one worker and output-maintenance job per camera, with optional vLLM,
local PostgreSQL and a dashboard. Workers export JSON metadata; the optional
dashboard archive also retains sampled images and successful analysis crops.
The finite `boxmot track` workflow remains available for files and previews.

These services are part of the AGPL-3.0-or-later online platform. The PyPI
wheel and source distribution contain the Apache-2.0 library and local CLI;
deploy the platform images built from this repository, or use an
[editable source checkout](../getting-started/installation.md#online-platform).
Use `--group platform` to install the separate platform package from this workspace.

Helm is the supported deployment path for Minikube, AKS and EKS. Compose and
Kustomize manifests have been retired. Existing installations keep their data;
see [Migrate an existing deployment](#migrate-an-existing-deployment) before switching.

## Architecture and data flow

![BoxMOT Helm architecture: camera pod contents, shared model serving, PostgreSQL, persistent storage, and temporary maintenance pods](architecture.svg)

[Open the full-size architecture diagram](architecture.svg).

Each camera pod contains one container running capture, detection, tracking,
attribute scheduling, and export. Capture uses a child process and one replaceable
frame slot; inference consumes the latest available frame. ReID runs only when
the selected tracker requires it. The asynchronous attribute worker is a thread
inside this same container.

1. The network camera supplies frames to the detector and tracker, which produce boxes and track IDs. The worker writes frame metadata directly to `tracks-*.jsonl` on its output volume.
2. The worker samples eligible tracks, encodes crops, and persists bounded attribute jobs in PostgreSQL. Sampling and these database writes occur on the tracking path.
3. The background attribute worker claims jobs and sends crops with a prompt/schema to shared vLLM. It validates and persists the returned attributes; vLLM does not connect to PostgreSQL. Attribute requests have their own cadence, independent of tracking FPS.
4. Successful attribute results and their retained input crops commit atomically in PostgreSQL when the dashboard archive is enabled. Retention limits can evict crops immediately; database failures roll back the result, crop retention and removal of queued work together. The exporter synchronizes `attributes-*.jsonl` before acknowledging durable result events. Consumers deduplicate replayed results by `event_id`.
5. Scheduled maintenance pods clean database history and camera output files. Output maintenance can export abandoned outcomes while holding camera ownership. Completed outcomes survive restarts; abandoned inference jobs are cancelled with explicit events.

With **N active cameras**, bundled vLLM, and bundled PostgreSQL, there are
**N + 2 steady application pods**, plus Job pods that run maintenance or migration;
completed Job history may remain. External PostgreSQL and external model serving
each remove one bundled pod. The chart creates no
Prometheus installation or camera relay. Services, ConfigMaps, Secrets, and PVCs
are separate Kubernetes resources, not additional pods.

## Requirements

- Kubernetes, `kubectl`, Helm with OCI registry support, and a registry accessible to the nodes.
- PostgreSQL 16 or newer, reachable from camera, monitor and maintenance pods. Use the optional bundled database for local validation, and an externally managed database for production.
- RWX output storage with durable file and directory `fsync` and atomic rename; RWO model caches. The single-node Minikube example uses RWO outputs.
- Network routes from pods to cameras and the model server, plus model-repository access during preparation.
- Images from this implementation, pinned by digest. Older BoxMOT images may not contain `stream`.

The CPU defaults use the `cli-cpu` BoxMOT target, a pinned x86-64 vLLM CPU
image, and a pinned revision of `Qwen/Qwen3.5-0.8B`. Verify the serving image's
CPU instruction requirements on your nodes. CPU inference is useful for
functional validation and low frame rates; measure your workload before sizing
production resources.

## Build once and identify a release

Build the camera image from the code you intend to deploy. Replace the registry
and candidate tag, then record the resulting digest:

```bash
docker buildx build -f platform/docker/Dockerfile --target cli-cpu \
  -t registry.example.com/boxmot:stream-candidate --push .
docker buildx imagetools inspect registry.example.com/boxmot:stream-candidate
```

The chart requires `image: repository@sha256:<64 hex digits>`; it has no default
camera image. Save that reference in a release values file:

```yaml
# release-images.yaml: replace this placeholder with your published digest.
image: registry.example.com/boxmot@sha256:YOUR_64_HEX_DIGEST
```

Record any overrides to `vllm.image`, `vllm.model`, `vllm.revision` and
`postgres.image` in the same file. The chart pins its default serving/database
images and model revision. An image digest does not pin downloaded weights.
Keep these five identities with each deployment:

| Identity | Purpose |
| --- | --- |
| Chart version | Kubernetes templates and values interface; versioned independently. |
| `appVersion` | Informational BoxMOT application version; never substitutes for an image digest. |
| Image digests | Exact camera, serving and optional database container artifacts. |
| Model revision | Exact Hugging Face model snapshot served by vLLM. |
| Environment values commit | Camera IDs, resources, storage, scheduling and Secret references. |

Promote the same tested digests from local validation to staging and production.
Environment tags are convenient pointers; keep digest references in Helm values.
The image-promotion workflow retags the BoxMOT image from a successful
integration run and retains the serving/model identities without rebuilding.
It does not apply a Helm release to a cloud cluster.

Maintainers can start CPU validation and then promote its successful run:

```bash
gh workflow run helm.yml -f image='boxmot/boxmot@sha256:YOUR_64_HEX_DIGEST'
gh workflow run promote-images.yml -f validation_run_id=SUCCESSFUL_RUN_ID \
  -f environment=staging
```

Use `environment=production` for the subsequent promotion. The workflow records
the tested image/model identities and chart source commit, and verifies that
the promoted image digest matches. The chart commit does not establish the
source commit of an independently supplied image; retain its build provenance
as well. Promotion requires the repository's Docker Hub credentials; configure
GitHub environments if deployment approval gates are required.

Scheduled validation needs repository variable `BOXMOT_HELM_IMAGE`, with optional
`BOXMOT_HELM_VLLM_IMAGE` and `BOXMOT_HELM_RUNNER`. Its runner must have Docker,
8 CPUs, at least 16 GiB RAM and 25 GiB free disk for the isolated cluster and
model downloads. GPU execution remains a hardware-specific check.

Chart releases use tags `boxmot-chart-X.Y.Z` and publish to
`oci://ghcr.io/<repository-owner>/charts/boxmot`. Select an explicit chart
version when consuming a published package:

```bash
helm upgrade --install boxmot oci://ghcr.io/YOUR_OWNER/charts/boxmot \
  --version X.Y.Z --namespace boxmot-streams --create-namespace \
  -f environment.yaml -f release-images.yaml --wait --timeout 30m
```

Do not assume a chart package exists until its release workflow has succeeded.
The publishing workflow requires the tag to match `Chart.yaml` and a commit on
the default branch; it refuses to replace an existing chart version. Increase
the chart version when releasing template, default-value or application-version
metadata changes. Package release preparation synchronizes `appVersion` with
the package version; it leaves the chart version independently managed.
The source-chart commands below work before publication. Registry credentials
belong in the cluster's image-pull configuration, referenced with
`imagePullSecrets` when necessary.

## Start on Minikube

Use an existing cluster or create a separate development profile. The example
budgets suit an initial one-camera trial on an 8-CPU, 10-GiB node; reserve host
memory and disk for the cluster, downloaded weights and retained metadata.

```bash
minikube start -p boxmot-helm --cpus 8 --memory 10240
kubectl create namespace boxmot-helm
cp platform/deploy/helm/examples/minikube.yaml environment.yaml
```

The Minikube example reads its credentials from one Secret, `boxmot-local`.
Create an ignored local `.env` from the `platform/.env.example`, preserving an
existing file:

```bash
cp -n platform/.env.example .env
chmod 600 .env
```

Edit `CAMERA_01_URL`, `POSTGRES_PASSWORD`, and `DATABASE_URL` before importing
them. Use a network camera URL reachable from the cluster. For release `boxmot`,
the database URL is
`postgresql://boxmot:PERCENT_ENCODED_PASSWORD@boxmot-postgres:5432/boxmot`;
its password must match `POSTGRES_PASSWORD`. Use the current password if reusing
an initialized PostgreSQL volume: changing the Secret does not change that
database's password.

Use plain `KEY=value` lines. `kubectl` reads values literally: omit shell quotes,
`export`, variable substitutions, and inline comments. Helm does not read `.env`
itself; this command imports it into the Secret. Each container receives only
the keys it needs. In production, use a secret manager to supply the referenced
Kubernetes Secrets.

Keep retention limits in Helm values, not `.env`: they are non-secret policy,
and the workers and maintenance Jobs must receive the same settings. The
`platform/deploy/helm/examples/retention.yaml` overlay documents time and byte budgets
for frames, completed analysis crops, exported JSONL and database results.
Pass it with `-f` when installing or upgrading; importing the Secret alone does
not apply retention changes.

```bash
kubectl -n boxmot-helm create secret generic boxmot-local \
  --from-env-file=.env --dry-run=client -o yaml | \
  kubectl -n boxmot-helm apply --server-side --field-manager=boxmot-local-env -f -
helm lint platform/deploy/helm/boxmot -f environment.yaml -f release-images.yaml
helm template boxmot platform/deploy/helm/boxmot --namespace boxmot-helm \
  -f environment.yaml -f release-images.yaml > /tmp/boxmot-helm.yaml
kubectl -n boxmot-helm apply --dry-run=server -f /tmp/boxmot-helm.yaml
helm upgrade --install boxmot platform/deploy/helm/boxmot --namespace boxmot-helm \
  -f environment.yaml -f release-images.yaml --wait --timeout 30m
kubectl -n boxmot-helm rollout status deployment/boxmot-camera-01 --timeout=1800s
```

After editing `.env`, repeat the Secret import. Existing pods retain their old
environment until restarted; increment `secretRevision` in `environment.yaml`
and run the Helm upgrade again. This is credential injection, not a database
password-rotation procedure.

An existing schema version 1–12 database needs the [explicit upgrade](#upgrade-the-schema-and-install)
before camera clients start. A new database initializes automatically. The
PostgreSQL role must be able to create the `boxmot_attributes` schema and
read/write its tables and sequences.

Network camera URLs include RTSP and HTTP. USB camera indices and local files
belong to `track`; publish a built-in webcam as a network stream reachable from
the cluster before using it here. The CPU integration harness supplies its own
bundled fixture camera for repeatable validation.

## Configure cameras and dependencies

Choose one camera owner: the Helm `cameras` map below, or the optional
[camera registry](#register-cameras-in-the-platform). The chart rejects combining
both modes.

Camera map keys are stable IDs, using lowercase DNS labels of at most 20
characters. Release names or `fullnameOverride` must be DNS labels of at most
30 characters; the release/fullname and camera ID lengths combined must not
exceed 44, so generated CronJob names fit Kubernetes limits. The chart rejects
invalid IDs instead of truncating them. A
second camera requires a Secret and another map entry:

```yaml
cameras:
  camera-01:
    sourceSecret: {name: boxmot-local, key: CAMERA_01_URL}
  loading-bay:
    sourceSecret: {name: loading-bay-camera, key: stream-url}
    config:
      tracking:
        experiment: mot17/ablation-yolox-lmbn
        tracker: bytetrack
        device: cpu
      retention_days: 7
    resources:
      requests: {cpu: "2", memory: 2Gi}
      limits: {cpu: "4", memory: 4Gi}
```

Each entry produces its Deployment, ConfigMap, output/model claim references
and output-maintenance CronJob. Settings merge over `cameraDefaults`; set an
unwanted default camera entry to `null` when layering values. The chart owns
`camera_id`, `source_url_env`, `attributes_host`, `output_dir` and `health_port`.
Other supported stream settings belong in `config`. Detector/ReID profiles and
tracker settings use the normal engine configuration resolution; custom paths
must already exist in the selected image.

`config.tracking.experiment` selects an authored experiment from
`boxmot/configs/experiments/`, defaulting to `mot17/ablation-yolox-lmbn` when
omitted. It supplies detector and ReID profiles, detector
image size and confidence, geometry, and the experiment's selected classes.
Experiments describe the perception setup; the selected tracker uses its own
canonical parameters from `boxmot/configs/trackers/`. Select a tuned tracker preset
or provide parameter overrides with `config.tracking.tracker_config`.

Explicit tracking settings take precedence over experiment defaults, including
values inherited from `cameraDefaults.config.tracking`. Remove inherited
detector, ReID or image-size overrides when switching to an experiment whose
defaults should be used. The MOT17 example above selects YOLOX-X at 800 × 1440;
allow more CPU time and model memory than for the small YOLO26n profile. Uploaded
recordings process as fast as available resources allow. Their source FPS controls
timestamps and playback, rather than throttling inference. Each saved run keeps
its actual resolved settings; a configuration change affects future processing
runs without altering historical results.

To configure detector and ReID profiles directly, disable experiment inheritance:

```yaml
cameraDefaults:
  config:
    tracking:
      experiment: null
      detector: yolo26n
      reid: osnet-x0-25-msmt17
      tracker: bytetrack
      device: cpu
```

Select capture independently for each camera with `config.capture_backend`:

```yaml
cameras:
  camera-01:
    sourceSecret: {name: boxmot-local, key: CAMERA_01_URL}
    config:
      capture_backend: ffmpeg
  loading-bay:
    sourceSecret: {name: loading-bay-camera, key: stream-url}
    config:
      capture_backend: gstreamer
```

FFmpeg is the default. GStreamer supports HTTP MJPEG and RTSP video through
the installed decoders; both backends deliver BGR frames to the same tracking,
attribute and incident pipeline. Each worker uses one backend at a time.
Capture timeouts, reconnects and latest-frame buffering apply to both. The CLI
Docker images include both backends; source installations need the
[GStreamer dependencies](../getting-started/installation.md#gstreamer-capture).
A missing GStreamer dependency causes an explicit startup error.

Use the default `timestamp_source: capture` for MJPEG feeds without presentation
timestamps. `timestamp_source: media` requires valid source timestamps and
disconnects when they are missing. RTSP decoding can initially produce incomplete
frames until the next keyframe arrives.

Keep each camera at one replica with `Recreate`. Stable IDs identify PostgreSQL
leases across releases and namespaces: two releases sharing a database and
camera ID compete for the same camera. Use a separate database for staging or
validation. Do not attach an HPA to camera Deployments.

The default vLLM service is internal. For a separately operated server, omit the
bundled deployment and supply its reachable endpoint:

```yaml
vllm:
  enabled: false
  externalEndpoint: https://vlm.internal.example
postgres:
  enabled: false
database:
  existingSecret: production-attributes-database
  urlKey: url
```

Selecting both bundled vLLM and an external endpoint is rejected. For external
Ollama, additionally set `cameraDefaults.config.attributes` to
`person-appearance-ollama` and prepare that profile's model on the server. The
external server operator owns its image and model revision. Camera credentials
and database URLs are injected by individual Secret keys; the chart does not
store them in Helm values or ConfigMaps.

For authenticated model serving, `cameraDefaults.secretEnv` (or a per-camera
`secretEnv`) injects individual Secret keys. The attribute configuration must
also select that environment variable through `api_key_env`; the built-in
profiles do not enable API-key authentication. This complete inline example
uses the existing Secret `model-api`, key `token`, for both client and bundled
vLLM server, and extracts one clothing field:

```yaml
cameraDefaults:
  secretEnv:
    ATTRIBUTE_API_TOKEN: {name: model-api, key: token}
  config:
    attributes:
      backend: vllm
      model: Qwen/Qwen3.5-0.8B
      api_key_env: ATTRIBUTE_API_TOKEN
      class_ids: [0]
      sample_every: 30
      batch_size: 1
      request_timeout_s: 600
      prompt: Describe visible upper-body clothing and its main color. Use Unknown if unclear.
      schema:
        type: object
        additionalProperties: false
        required: [upper_body_clothing]
        properties:
          upper_body_clothing: {type: string, minLength: 1, maxLength: 80}
vllm:
  secretEnv:
    VLLM_API_KEY: {name: model-api, key: token}
```

`VLLM_API_KEY` enables [vLLM API-key authentication](https://docs.vllm.ai/en/stable/getting_started/quickstart/).
For an external server, apply the client portion and configure authentication
on that server separately. Keep literal secrets out of `env`, values files and
command arguments. `env` and `secretEnv` cannot define the same variable;
chart-owned variables cannot be overridden. Set an inherited `secretEnv` entry
to `null` to remove it.

With bundled vLLM, the camera's attribute model must match `vllm.model`.
The default `person-appearance-vllm-cpu` profile expects `Qwen/Qwen3.5-0.8B`;
`person-appearance-vllm` expects `Qwen/Qwen3.5-9B`. Changing the served model
requires a matching profile or complete inline attribute configuration, a
real revision belonging to that model, and suitable serving resources.
The chart rejects known profile/backend mismatches and model-name overrides in
`vllm.args`. A custom attribute file must already exist in the image and contain
the matching model/backend and, when needed, `api_key_env`; Helm cannot inspect
that file's contents.

Config changes update a checksum and restart the affected camera. External
Secret content is not visible to Helm: after rotation, increment
`cameras.<id>.secretRevision` for a camera URL, or root `secretRevision` for
shared database/model credentials, then upgrade. Coordinate PostgreSQL password
rotation with the database itself; changing a Secret does not change the
password in an already initialized database.

## Storage, scheduling and cloud deployment

Every persistence block supports `storageClass`, `size`, `accessModes`,
`existingClaim` and `retain`. Empty `storageClass` uses the cluster default;
`"-"` explicitly requests no class. Default capacities are 20 GiB of output
and 10 GiB of models per camera, plus 20 GiB for vLLM. A pre-existing claim is
referenced without being created or deleted. Chart-created PVCs default to
`retain: true` and are kept on uninstall; changing that policy requires an
explicit data-lifecycle decision. Retained claims remain your responsibility
and should be deliberately reused with `existingClaim` when reinstalling.

Camera workers use UID/GID 10001. Ensure their volumes are writable and support
durable file/directory `fsync` and atomic rename. Output maintenance shares the
camera claim, so production output storage needs RWX across nodes. RWO output
claims are suitable for the single-node Minikube example; multi-node RWO use
requires an explicit placement/storage design for both workloads. PVC access
modes alone do not establish filesystem durability.

Camera, vLLM, PostgreSQL and maintenance each accept independent `resources`,
`nodeSelector`, `tolerations`, `affinity`, `runtimeClassName`, `serviceAccount`,
`podLabels` and `podAnnotations`. Service-account tokens are not automatically
mounted. Create or reference accounts and add provider annotations/labels as
needed; cloud identity associations and permissions are provisioned separately.

Size PostgreSQL for image writes and dashboard reads as well as attribute jobs.
A local synthetic pressure run with eight cameras at five sampled frames per
second each exhausted a 256 MiB PostgreSQL container limit (`OOMKilled`). The
Minikube example now requests 256 MiB and permits 512 MiB. The
[validation record](https://github.com/mikel-brostrom/boxmot/blob/master/platform/deploy/kubernetes/VALIDATION.md)
records the follow-up with a 512 MiB limit. These fixture results do not establish
production capacity; measure your image sizes, retention and query workload.

Start an AKS or EKS environment from `platform/deploy/helm/examples/aks.yaml` or
`eks.yaml`, replacing the referenced storage and Secrets with provisioned
resources. Those examples use an external PostgreSQL URL and existing RWX
output claims. Set up node pools, CSI drivers, managed database backups, TLS,
private camera connectivity and cloud identity outside Helm. Check actual
storage-class names and availability in your cluster before installation. The
AKS example uses [Azure Disk model caches](https://learn.microsoft.com/en-us/azure/aks/create-volume-azure-disk)
and an operator-provisioned [Azure Files output claim](https://learn.microsoft.com/azure/aks/create-volume-azure-files).
The EKS example uses [EBS model caches](https://docs.aws.amazon.com/eks/latest/userguide/ebs-csi.html)
and an existing [EFS output claim](https://docs.aws.amazon.com/eks/latest/userguide/efs-csi.html).
EKS Auto Mode uses a different EBS provisioner from the standard CSI driver;
configure the referenced storage class for your node type.
Remote cameras need a reachable private route or an appropriately secured
publisher; a laptop's device path cannot be mounted into a cloud node.

GPU serving and GPU tracking are independent. Add
`platform/deploy/helm/examples/gpu-vllm.yaml` after your environment values and supply a
compatible CUDA `vllm.image` digest to keep camera tracking on CPU while vLLM
requests one GPU. For GPU tracking, use a `cli-gpu` BoxMOT image, set the camera's
`config.tracking.device: "0"`, and add `nvidia.com/gpu: 1` to that camera's
resource requests and limits. One GPU camera plus one GPU vLLM server needs
two allocatable GPUs. Configure NVIDIA drivers, runtime/device plugin,
selectors and tolerations for the chosen pools; verify device assignment on
real hardware.

The chart can enable ingress policies with `networkPolicy.enabled: true` on a
cluster whose CNI enforces NetworkPolicy. They restrict bundled PostgreSQL to
this release's database clients and bundled vLLM to its camera workers.
`networkPolicy.additionalVllmIngress` admits explicitly selected extra clients,
such as a metrics scraper. These policies do not restrict egress, secure an
external server, or establish private cloud connectivity.
Enabling [dashboard OIDC](#optional-oidc-sign-in) also creates a camera-worker
ingress policy, independently of `networkPolicy.enabled`. It admits the monitor
on TCP 8080. Use `networkPolicy.additionalCameraIngress` for trusted metrics
scrapers; that permission also grants access to the worker's live-frame endpoints
because they share the same port.

If Prometheus Operator and its `ServiceMonitor` CRD already exist, set
`monitoring.serviceMonitor.enabled: true` to scrape bundled vLLM's `/metrics`.
Configure `monitoring.serviceMonitor.labels` for your Prometheus selector, and
allow the scraper through `additionalVllmIngress` when ingress policies are
enabled. Prometheus itself is not installed by this chart.

Camera workers expose `/metrics` on the existing health port. Enable their
`PodMonitor` and optional alert rules separately; match the labels selected by
your Prometheus installation:

```yaml
monitoring:
  podMonitor:
    enabled: true
    labels: {release: prometheus}
  rules:
    enabled: true
    labels: {release: prometheus}
    for: 5m
    maxBacklogAgeSeconds: 300
    maxDroppedFrameRatio: 0.5
```

This requires the `PodMonitor` and `PrometheusRule` CRDs. Rules report unavailable
cameras, failed scrapes, aging attribute backlogs, high frame-drop ratios and
failed attribute outcomes. Tune thresholds against your camera FPS and latency
requirements. `boxmot_stream_frames_total` and
`boxmot_stream_dropped_frames_total` are process counters; use `rate(...[5m])`
to compare processed FPS with decoded frames discarded before tracking.
`boxmot_stream_oldest_batch_age_seconds`, `pending_batches` and
`queued_crop_bytes` describe backlog. `boxmot_stream_frame_processing_mean_seconds`
covers the last 300 processed frames. Attribute outcome counters measure
acknowledged exports, including replay from earlier sessions; use persisted
event IDs for unique counts. They do not measure model request latency. Monitor
vLLM latency and database/PVC growth separately.

## Prepare models

Camera profiles download detector/ReID checkpoints into `/opt/boxmot/models`;
vLLM uses `HF_HOME=/models/huggingface`. Persist these caches before admitting
production traffic. Startup probes allow thirty minutes for loading and first
downloads. Prepare caches using the exact images and hardware being deployed.

In restricted networks, stage the checkpoints selected by the camera's experiment
and explicit detector/ReID overrides, using a temporary preparation pod. Detector
and ReID profiles under `boxmot/configs/detectors/` and `boxmot/configs/reid/` name
the required files and download locations. For example, the MOT17 experiment above
selects `yolox-x-mot17.yaml` with its `ablation` checkpoint and `lmbn-n-duke.yaml`.
Stage the complete Hugging Face snapshot selected by `vllm.model` and
`vllm.revision` into its cache with the serving image's `hf download` command
and `--revision`. Use UID 10001 for camera files, and stop preparation pods
before starting Deployments that use the same RWO claims. Private repositories
can use `vllm.hfTokenSecret: {name: model-token, key: token}`. The chart passes the
pinned revision as both model and tokenizer revisions to `vllm serve`; weights
and credentials are not in the chart.

## Upgrade the schema and install

Schema version 13 adds time-bounded cross-camera identity assignments so a local
tracker ID can be reassigned without rewriting its earlier person history.
Version 12 added independent detector selections for registered live cameras;
existing cameras retain deployment defaults. Version 11 added the materialization
catalog and recording bindings;
artifacts remain on shared storage. Version 10 added saved recording runs,
per-frame tracking results and explicit processing requests. Version 9 introduced
uploaded recording sources.
Version 8 added the per-camera capture backend and preserved FFmpeg for
existing cameras. Version 7 introduced camera zones, dwell rules, incident
snapshots and acknowledgement records; version 6 introduced camera registration,
controller ownership and independent group modes. The additive
upgrade preserves runs, outcomes, sampled frames/crops, calibration and registry records.
New databases initialize automatically; existing version 1–12 databases
need an explicit additive upgrade before updated clients start, even when
incidents, registration and association are disabled. Existing groups retain overlapping mode
and their saved calibration. Helm never runs
migrations as an install/upgrade hook. The SQL upgrade does not import prior
filesystem preview archives.

1. Stop every database client, including finite `track` jobs, the dashboard, association service and other releases. Suspend camera Deployments and maintenance schedules first. Suspending a CronJob does not stop a Job already running; wait for those Jobs and camera pods to finish.
2. Back up PostgreSQL using your managed database's backup procedure or `pg_dump`. Verify the backup is restorable before proceeding.
3. Enable the one-off migration with a unique operation ID and wait for completion.
4. Archive its logs, disable migration, and restore the camera/maintenance settings.

For the one-camera example, use the same environment and release-image files
for every phase. Explicitly suspend any additional camera with a per-camera
`suspend: false` override as well:

```bash
helm upgrade --install boxmot platform/deploy/helm/boxmot --namespace boxmot-helm \
  -f environment.yaml -f release-images.yaml \
  --set cameraDefaults.suspend=true --set maintenance.suspend=true \
  --set dashboard.calibration.enabled=false --set dashboard.incidents.enabled=false \
  --set dashboard.enabled=false \
  --set recordings.enabled=false --set materializations.enabled=false \
  --set association.enabled=false
kubectl -n boxmot-helm get pods,jobs
```

After all clients stop, back up the bundled local database; store backups
outside the cluster and protect them as application data:

```bash
umask 077
kubectl -n boxmot-helm exec deployment/boxmot-postgres -- \
  pg_dump -U boxmot -d boxmot --format=custom > boxmot-before-upgrade.dump
helm upgrade boxmot platform/deploy/helm/boxmot --namespace boxmot-helm \
  -f environment.yaml -f release-images.yaml \
  --set cameraDefaults.suspend=true --set maintenance.suspend=true \
  --set dashboard.calibration.enabled=false --set dashboard.incidents.enabled=false \
  --set dashboard.enabled=false \
  --set recordings.enabled=false --set materializations.enabled=false \
  --set association.enabled=false \
  --set migration.enabled=true --set-string migration.id=v13-001
kubectl -n boxmot-helm wait --for=condition=complete \
  job/boxmot-db-upgrade-v13-001 --timeout=900s
kubectl -n boxmot-helm logs job/boxmot-db-upgrade-v13-001 > schema-upgrade.log
helm upgrade boxmot platform/deploy/helm/boxmot --namespace boxmot-helm \
  -f environment.yaml -f release-images.yaml \
  --set migration.enabled=false --wait --timeout 30m
```

The chart rejects migration mode if any configured camera or maintenance
schedule is not suspended, or the dashboard or association service is enabled.
For registry-managed cameras, first disable every registered camera and wait for
its pods to stop. Set `maintenance.suspend=true` while the controller is still
running, and verify that it has suspended every generated output CronJob and
that previous Jobs have finished. Then set `cameraRegistry.suspend=true` and
disable the dashboard, calibration, incidents and association services before enabling the
migration Job. Keep `cameraDefaults.suspend=false` in registry mode; desired
camera state lives in the registry. Resume the controller before re-enabling
individual cameras after the upgrade.
Include your normal calibration, incidents and association overlays again when restoring
the deployment. This validates desired
configuration; it cannot prove other clients have stopped. The Job runs
`boxmot-platform stream-db upgrade`, which
is idempotent, with a fifteen-minute deadline. SQL statements allow ten minutes
and lock acquisition thirty seconds. Plan larger histories explicitly; use a
new migration ID for each operation so immutable Job templates do not block it.

Keep the previous chart, values and image digests for rollback. `helm rollback`
restores Kubernetes configuration; it cannot reverse a database migration.
Version 1–7 clients reject version 8 and need their matching database backup
restored before application rollback. Releases supporting the same schema can
retain the database. Avoid automatic rollback during an explicit migration.

## Migrate an existing deployment

The repository no longer ships Compose or Kustomize manifests, launchers or CI
jobs. Dockerfiles remain for building the images Helm runs and for standalone
finite tracking jobs. Removing source files does not stop any existing
containers or delete Docker volumes, Kubernetes resources or database records.
The historical [Kubernetes validation record](https://github.com/mikel-brostrom/boxmot/blob/master/platform/deploy/kubernetes/VALIDATION.md)
remains available as evidence for its recorded revision.

1. Record the old source revision, camera IDs, image/model identities, database URL Secret, output/model locations and retention policy. Preserve the old manifests outside the new checkout for recovery.
2. Validate the Helm release against a separate namespace and fresh database first. Use the recovery harness below; never use its disposable database for production data.
3. Stop the old camera clients and suspend their maintenance schedules. Wait for active Jobs, workers and finite attribute clients to exit. Back up PostgreSQL and output files before cutover; verify the backup is restorable.
4. For an existing Kubernetes database, reuse its URL Secret and set `postgres.enabled: false`. Reuse each output/model PVC through `existingClaim` in the **same namespace**. Helm does not adopt or move old resources. For a new namespace or cluster, restore the database and copy outputs to provisioned claims, preserving camera/session paths and UID/GID 10001 ownership.
5. For Compose, restore its PostgreSQL backup into the target database, copy persistent output files from Docker volumes/bind mounts, and reference those new claims and Secrets. Docker named volumes cannot be mounted as Kubernetes PVCs. Model caches may be copied or downloaded again using the pinned revisions.
6. Render the full Helm values with cameras and maintenance suspended. Run the explicit schema upgrade only if required, then enable the cameras. Confirm fresh sessions, completed attributes and exports before removing the old stopped workloads. Retain backups and old volumes until the cutover has been accepted.

Do not run old and new workers for the same camera/database simultaneously.
Keep database retention consistent across releases sharing that database. The
new `stream-db maintain` performs only global database cleanup;
`stream-outputs maintain --camera-id ID --output-dir /outputs --retention-days N`
handles one camera's export reconciliation and file retention. Custom cron
commands using the old combined flags must be updated.

Chart 0.2.0 requires an application image containing `stream-outputs`, live
`timestamp_source` selection, and the camera metrics endpoint. Build and test
that image from the same checkout; an older digest with the same application
version cannot supply these changes.

## Ownership and failure behavior

Each camera uses one Deployment replica with `Recreate`. PostgreSQL leases
renew every five seconds and expire after thirty seconds according to database
time. A dedicated connection renews ownership; streaming database transactions
check the current owner and epoch. Failed renewal stops admission and publishing
and terminates the worker. Acquisition cancels abandoned pending/running jobs,
releases their crops, and retains completed outcomes. Late obsolete responses
cannot commit.

This controls persisted work. During network partitions, two processes may
temporarily access the physical camera. Unique session directories prevent
writers from appending to each other's files; a file segment from an obsolete
owner can exist even though its database acknowledgment is fenced.

Capture runs in a killable subprocess with one replaceable frame slot, bounded
to 32 MiB by default (`max_frame_bytes`). Source indices and elapsed time survive dropped frames.
`timestamp_source: capture` is the live default: monotonic time at decoder
receipt, relative to the current connection. This avoids fictitious FPS/PTS
reported by some MJPEG backends. It is arrival timing, not sensor exposure
time. Use `timestamp_source: media` only when the source provides verified,
strictly increasing presentation timestamps; missing, reset or invalid PTS
causes a reconnect and fresh tracking session. Nominal camera FPS is never a
fallback for live timestamps. Offline video timing is unchanged. Tracker
`variable_dt` remains an explicit opt-in. OpenCV's FFmpeg backend receives ten-second
[open/read timeouts](https://docs.opencv.org/4.11.0/d4/d15/group__videoio__flags__base.html).
The supervisor replaces stuck processes and reconnects indefinitely with
exponential backoff, jitter and a thirty-second cap. Every reconnection resets
the tracker and starts a new attribute session.

`/healthz` reports supervisor progress; `/readyz` additionally requires ownership
and recently completed frames. Camera outages make the pod unready while it
reconnects. Database and output failures terminate the process. Model failures
produce explicit failed events after bounded retries while tracking continues.
Model availability is not reported as camera availability.

SIGTERM/SIGINT stop capture and submissions, cancel inference, and flush
committed results. A twenty-second watchdog bounds application shutdown; pod
termination grace is thirty seconds. If cleanup cannot finish, unacknowledged
events remain in PostgreSQL for the next owner or maintenance.

## Dashboard workflows

The optional React/TypeScript dashboard runs inside the Helm deployment.

The left navigation separates daily work from configuration:

| Group | Page | Use it to |
| --- | --- | --- |
| Workspace | Live view | Watch camera feeds and inspect tracked objects. |
| Workspace | Recordings | Play uploaded sequences with saved tracking overlays. |
| Workspace | Alerts | Review alerts, inspect evidence and mark alerts as reviewed. |
| Workspace | Search | Find retained observations by time, camera or attributes. |
| Setup | Cameras | Connect feeds, start tracking and organize camera groups. |
| Setup | Rules | Create counting and alert rules, or reuse another camera's settings. |
| Advanced | Calibration | Align overlapping cameras for shared object identities. |

Start in **Cameras**, enable tracking, then choose **Set up rules** for that
camera. Select a camera to see its connection and tracking status; choose
**Edit connection** to change it, then save or cancel. Capture backends are under
**Advanced capture settings**. Recordings show their saved source instead of
stream connection fields. Use **Live view** for monitoring, **Recordings** for
playback and **Alerts** for review. Calibration
is optional for rules that run on a single camera.

**Live view** shows a camera grid, selectable tracking boxes, an object list and
one shared inspector. Camera feeds stay here even when disconnected. Uploaded
sequences appear under **Recordings**, with Play, speed and a seek timeline
below each video. **Playback details** contains frame stepping, result-run
selection and run settings. Processing progress appears while a run is active.
**Search** searches retained observations by camera,
time, class ID, keywords, or an attribute key/value. Both retain the selected
camera/session/generation/track identity. Equal track IDs across cameras or
sessions do not identify the same object. Optional [cross-camera association](#cross-camera-association)
adds a separate global ID and links to retained camera-track sightings in the
inspector; the selected local identity remains explicit.

In **Live view**, confirmed cross-camera links show `G` followed by a short
global ID and share one color across cameras. Tracks without a confirmed link
show `L` followed by the camera-local ID. The inspector retains both identities;
the object list and inspector use that same shared ID as their primary label.
Camera-local IDs remain secondary details. Labels do not imply that one camera's
box geometry was transferred to another.
Live links are checked against the exact camera, session, generation and track,
and the active calibration epoch. Once confirmed, the same local track keeps
its global label and color even when motion updates pause or it leaves the
calibrated region. This does not confirm new tracks or extend motion prediction.
The monitor revalidates the binding in the database; a pending or failed refresh
can retain the last verified binding for at most two seconds. An authoritative
invalidation clears it when received. A new session, generation or calibration
epoch requires its own confirmed binding. If two visible local tracks in one
camera claim the same global identity, both show local labels until resolved.
Historical frames keep the strict saved observation interval.

Local tracking boxes and labels use a stable color per local track ID, matching
the Python video renderer. Saved playback and alert evidence keep local colors.
Video labels scale with the box size and stay between 10 and 14 screen
pixels when you resize or enlarge a camera, keeping small objects readable.
Selection adds a thicker outline; keyboard focus also adds a dashed outline.
Selected boxes also show thin guides from each side's midpoint to the image
boundary, in the track's color. The guides follow the displayed box, rotate with
oriented boxes, and disappear when the selected identity is absent or cleared.
Colors repeat for the same ID across cameras and sessions, so use the full
identity when comparing objects.

Use **Trajectories** below a video to show recent movement for that camera.
It is off by default. Trails connect up to 50 box-centroid positions in the
track's color, with a dot at the current position. Only currently visible
tracks are drawn. A missing object or a new tracking session starts a new trail.
Saved recordings use the preceding result frames, including after a seek;
live previews accumulate incoming observations while the view is active.
Raw **Live video** and individual frames on the shared archive timeline do not
provide trajectory overlays. Switch to tracked frames for live trajectories.

Use **Camera group** to choose **All cameras**, a named group or **Ungrouped
cameras** when available. Groups are the same saved camera sets used by the
[Calibration workspace](#camera-calibration). The choice carries between Live view, Recordings
and Search until you reload, limiting cameras, object history, search and
linked sightings to that scope. Changing groups clears the selected object and
search results so each area can be checked separately.

The group badge shows **Calibrated**, **Not calibrated** or **Invalidated**.
When calibration editing is enabled, choose **Calibrate group** to open that
group's workspace directly. Selecting a viewing
group does not start or stop camera workers or activate a calibration.
Saved groups remain available when calibration editing
is disabled; a group appears only when all its cameras are configured in this
dashboard. **Ungrouped cameras** contains configured cameras outside those visible
groups.

Build and publish an updated `cli-cpu` or `cli-gpu` image using
`platform/docker/Dockerfile` as described above. Its Node build stage adds the UI
to the platform image alongside the source checkout. Keep your existing
environment values, Secret references,
and immutable image digest, and add the monitor overlay to the upgrade:

```bash
helm upgrade --install boxmot platform/deploy/helm/boxmot --namespace boxmot-helm \
  -f platform/deploy/helm/examples/minikube.yaml \
  -f platform/deploy/helm/examples/monitor.yaml \
  --set-string image="$CAMERA_IMAGE"
kubectl --namespace boxmot-helm port-forward service/boxmot-monitor 8090:80
```

Open `http://localhost:8090`. Substitute your environment's existing values file
for `minikube.yaml`. The chart exposes a ClusterIP service, without an Ingress or
public load balancer. The gateway receives the database URL through the existing
database Secret and reads evidence directly from PostgreSQL using read-only
connections. It receives no camera source credentials and contacts only the
configured camera services' health and transient live-frame endpoints. Database URLs are never sent to
the browser. By default, all enabled workspaces and their read/write APIs are
open, including camera registration, calibration and incidents. Enable
[optional OIDC sign-in](#optional-oidc-sign-in) to require authentication across
the dashboard gateway.
If you have additional ingress policies, permit
monitor-to-camera
TCP 8080 traffic and monitor-to-PostgreSQL TCP 5432 traffic. Camera services
retain unready endpoints for health reporting. Retained images, crops, attributes,
search and playback remain accessible when a camera worker is stopped; only live
health and live tracking imagery depend on that worker. A database outage returns a controlled unavailable
response without exposing connection details.

Enabling `dashboard.enabled` enables sampled previews for each camera. Per-camera
`config.preview` overrides `dashboard.preview`, including `enabled: false`.
The default archive records at most **one processed frame per second**, keeping
up to **1,800 frames**, **one hour**, or **128 MiB of image/metadata payloads**,
whichever limit is reached first. At 1 FPS, the default frame count allows about
30 minutes; the retention overlay raises it to 3,600 for a one-hour target.
JPEG encoding and storage use a bounded background queue; overload drops preview
work instead of waiting in the tracker.
Inspect `/api/cameras` for archive drops/failures and camera health.

Samples contain the exact image, original geometry and timestamp from the same
tracking update. The shared timeline chooses the latest retained sample at or
before the requested wall time for each camera; it does not interpolate across
gaps. Capture receipt time is not sensor exposure time, so cross-camera playback
can have source/network skew. This is **sampled image playback**, not full-rate
video or audio recording. Preview sampling may reduce tracking throughput;
measure the deployed FPS again after enabling it.

Attributes appear only at or after the latest source timestamp in their batch.
The inspector separates observation time from result completion time, keeps
unknown values distinct from `false`, and exposes model/provenance in Diagnostics.
An exact supporting source image is available only when that frame was sampled
and remains retained. **View analysis crops** independently retrieves the exact
JPEG input crops retained after a successful analysis, including when the full
source frame was never sampled or has expired. Crop storage defaults to one day
from its retention timestamp and 128 MiB per camera; either limit can remove
evidence sooner. The retention timestamp is recorded in the same PostgreSQL
transaction as the successful result and exact input JPEGs. Image evidence uses
`boxmot_attributes.frames` and `boxmot_attributes.retained_crops`, separately from
temporary inference jobs and their queued crops. Previously completed crops cannot be
recovered retroactively. The inspector reports unavailable evidence explicitly.
Search returns a matching observation per camera-local track, with a maximum of
250 results per camera and 500 across cameras; narrow filters if results are truncated.

PostgreSQL owns all dashboard evidence and the canonical attribute events; there
is no separate event index or per-camera image database on output PVCs. The
gateway associates events with sampled tracks by camera, session, generation,
track and source time. Event and image retention are independent: an attribute
event can expire before its crop, and longer crop retention does not extend
sampled playback. The inspector needs retained observations and attribute source
metadata to locate an analysis crop.

Sampled full frames use a bounded background queue and remain best-effort;
overload, abrupt termination or storage failure can lose a sample. Check the
worker's preview `committed`, `dropped` and `failures` counters in `/api/cameras`.
Successful result/crop persistence is atomic, subject to immediate age/size
eviction, and does not use that preview queue. Evidence cleanup runs on writes,
policy application and the database maintenance schedule. Persisted per-camera
policies allow maintenance to clean stopped cameras too; reads exclude expired
images even between cleanup runs. PostgreSQL reuses freed space rather than
immediately shrinking files; allow headroom for database allocation, indexes and WAL.

For local UI development, use Node 22.12+ and an
[editable platform checkout](../getting-started/installation.md#online-platform):

```bash
cd platform/frontend/monitor
npm ci
npm run build
cd ../..
# Set BOXMOT_ATTRIBUTES_DATABASE_URL to the deployment database through your
# local secret provider before starting the gateway.
uv run --no-sync python -m boxmot_platform.engine.cli monitor --config monitor.yaml \
  --database-url-env BOXMOT_ATTRIBUTES_DATABASE_URL
```

The configuration contains only internal camera origins, for example:

```yaml
cameras:
  camera-01: http://127.0.0.1:8080
```

Set `live.enabled: true` on the monitor and workers for transient live imagery;
set `preview.enabled: true` on workers for retained playback. `npm run dev` in
`platform/frontend/monitor` proxies `/api` to the local monitor on port 8090. Run
`npm test` for identity/geometry contracts and `npm run test:browser` for the
synthetic fixture workflow after `npx playwright install chromium`. Platform
images include the built UI; PyPI wheels and source distributions do not. Browser
tests use synthetic images with real PostgreSQL archive and gateway code; they
need a dedicated test database but no cameras or models. Create an empty test
database, supply its URL through your local secret provider or replace the test
placeholders below, then run:

```bash
export BOXMOT_TEST_POSTGRES_URL='postgresql://TEST_USER:TEST_PASSWORD@127.0.0.1:5432/boxmot_monitor_test'
cd platform/frontend/monitor
BOXMOT_MONITOR_TEST_PORT=8091 npm run test:browser
BOXMOT_MONITOR_TEST_PORT=8091 BOXMOT_MONITOR_TEST_REGISTRY=1 \
  npm run test:browser -- registry-live.spec.ts
```

The fixture initializes a fresh schema and removes only its reserved camera
records on graceful shutdown. Use a fresh database if reserved fixture IDs already
exist. The second command exercises registration against the real gateway and
PostgreSQL without Kubernetes provisioning. Port 8091 avoids a local dashboard
already using port 8090.

## Optional OIDC sign-in

OIDC is disabled by default. Existing configurations remain open and need no
identity provider. When enabled, the dashboard and its gateway APIs require a
signed-in session, including camera registration, calibration, analytics,
incident acknowledgements, retained evidence and live-video signaling.

Register a confidential web application with your OpenID Connect provider using
the authorization-code flow and PKCE S256. Set its redirect URI to exactly
`https://cameras.example.com/auth/callback`, substituting your dashboard origin.
Restrict membership in the provider's application: every admitted user has the
same platform permissions. This integration does not define reader/admin roles
or accept bearer tokens for machine clients.

Copy and edit `platform/deploy/helm/examples/oidc.yaml`:

```yaml
dashboard:
  enabled: true
  oidc:
    enabled: true
    issuerUrl: https://identity.example.com/realms/cameras
    clientId: boxmot-platform
    publicUrl: https://cameras.example.com
    clientSecret: {name: boxmot-oidc, key: client-secret}
    sessionTtlSeconds: 28800
```

Create the referenced Kubernetes Secret in the release namespace with the
provider-issued client secret under `client-secret`. Keep credentials out of
values files; the chart injects only the selected Secret key into the monitor's
`BOXMOT_OIDC_CLIENT_SECRET` environment variable. Layer your OIDC values after
the deployment's existing values on `helm upgrade --install`. Configuration
changes restart the monitor; increment the existing `secretRevision` value after
rotating the Secret. Incomplete enabled settings fail validation instead of
starting an open dashboard.

The chart still exposes only a ClusterIP service. Configure your own HTTPS
Ingress or gateway to forward the complete dashboard origin, including `/auth`
and `/api`, to `<release>-monitor:80`. `publicUrl` must be that canonical external
origin without a path. Configure a matching exact callback at the provider;
the application does not derive it from forwarded headers. The monitor needs
outbound HTTPS access to provider discovery, token and signing-key endpoints.
No identity provider, TLS certificate or public Ingress is installed by the chart.

OIDC protects the dashboard gateway. Camera-worker HTTP endpoints and the
separate inference HTTP service do not use browser authentication; keep them
private and publish only the monitor. OIDC automatically adds a NetworkPolicy
restricting camera HTTP access to the monitor and any explicit
`networkPolicy.additionalCameraIngress` rules. Your CNI must enforce
NetworkPolicy; Kubernetes administrators and direct port-forward access remain
outside this application boundary. Other permissive NetworkPolicies can add
access, so review their combined rules. Keep the database, model server and
relay control services private as well.

Sessions live in bounded monitor memory and expire after `sessionTtlSeconds`
(60–86,400 seconds), or earlier at the ID token's expiry. The existing monitor
Deployment uses one replica; a restart signs everyone out. Tokens remain on the
server. **Sign out** ends the local platform session, without signing out of
other applications at the identity provider. A new sign-in may reuse the
provider's existing session. There is no automatic token refresh or shared
session store.

WebRTC relay sessions belong to the browser's authenticated session. Sign-out
and reauthentication queue their relay connections for teardown immediately;
expiry is checked every second, even without another browser request. Four
cleanup workers send relay DELETE requests with five-second HTTP timeouts.
Failed deletions retain their capacity and retry, so an unavailable relay control
endpoint can delay teardown and keep already-established media flowing. Keep
that control path reachable; logout and expiry always block further gateway
requests. Monitor shutdown makes a bounded, best-effort cleanup attempt.

For source development, add this block to `monitor.yaml` and provide the secret
through the named environment variable before starting the monitor:

```yaml
oidc:
  enabled: true
  issuer_url: https://identity.example.com/realms/cameras
  client_id: boxmot-platform
  public_url: http://localhost:8090
  client_secret_env: BOXMOT_OIDC_CLIENT_SECRET
  session_ttl_s: 28800
```

Register `http://localhost:8090/auth/callback` for that development application.
Plain HTTP is accepted only for loopback origins such as `localhost`,
`127.0.0.1` and `[::1]`; production dashboard and provider URLs require HTTPS.

## Incident rules and analytics

Use **Rules** to choose a camera, configure a counting or alert rule, draw its
region or line, and review live activity. Use **Alerts** to inspect retained
trigger evidence and mark it as reviewed. Each camera keeps its own rules and
counts. Rules run in its worker using existing observed tracks; they require no
floor calibration, cross-camera association or attribute-model result.

| Rule | Behavior | Example |
| --- | --- | --- |
| Region counting | Counts observed objects inside a region without creating alerts. | Monitor the number of people in a lobby. |
| Dwell | One tracked object stays inside a region for the configured duration. | A person remains at an entrance for 30 seconds. |
| Region entry | An observed centroid moves from outside to inside. | A person enters a restricted area. |
| Region exit | An observed centroid moves from inside to outside. | A vehicle leaves a loading bay. |
| Line crossing | A centroid crosses the finite drawn line in an allowed direction. | Count passage through a doorway and alert on reverse travel. |
| Occupancy | The observed count meets or exceeds a threshold for the configured hold time. | At least five people remain in a waiting area for ten seconds. |

Occupancy and dwell rules can be combined for queues: occupancy monitors the
number waiting, while dwell alerts on an individual staying too long. Use the
detector's vehicle class IDs for a loading or parking region. These rules
measure observed presence in the drawn area.

Upgrade existing databases to [schema version 13](#upgrade-the-schema-and-install)
first. Layer the incident example onto your existing camera and image settings:

```bash
helm upgrade --install boxmot platform/deploy/helm/boxmot --namespace boxmot-helm \
  -f environment.yaml -f release-images.yaml \
  -f platform/deploy/helm/examples/incidents.yaml
```

The overlay enables the monitor workspace, retained preview frames for drawing,
and rule evaluation on cameras. Each camera keeps these independent incident
limits:

```yaml
cameraDefaults:
  config:
    incidents:
      enabled: true
      max_gap_s: 2
      retention_seconds: 604800
      max_events: 1000
      max_bytes: 134217728
      width: 1280
```

Override `cameras.<id>.config.incidents` to tune a single camera; registered
cameras inherit `cameraDefaults`. `dashboard.incidents.enabled` controls the
workspace separately from worker evaluation. Disabling the workspace alone
does not stop enabled camera rules. The enabled workspace and incident APIs
are available directly without a token.

1. Open **Rules** and choose a camera to load its retained frame and rules.
   This camera selector includes every camera in the deployment, independently
   of the live view's camera group. You can also use **Set up rules** from a
   selected camera in **Cameras**.
2. Choose **New rule**, then **Region counting**, **Line crossing**, or another rule type. Draw a
   polygon, or two endpoints for a counting line.
   Give the rule a name. People are selected by default; use the advanced object
   class settings for other detector class IDs. Set its duration, count threshold or direction as
   appropriate. Alert rules can optionally play a notification sound.
3. Choose **Save rule** to apply it to the selected camera. A confirmation
   describes the saved rule and camera. Switch cameras to configure another
   view; each has independent drawings, settings and live results.
   Geometry uses normalized image coordinates, so a change in display
   resolution does not move it.
4. Review counts and activity in **Rules**. Region counting has no duration
   threshold and creates no alerts. For alert rules, open
   **Alerts**, choose the camera, and select its inbox entry to inspect the retained snapshot,
   rule and trigger metadata. Occupancy evidence describes the aggregate count
   and highlights up to 32 contributing tracks.
5. Choose **Mark as reviewed**. This records
   review state; it does not extend retention.

To reuse a rule, select the destination camera and choose **Reuse rule**.
Choose a source camera and one of its saved rules. The rule type, object
classes, duration, count threshold, direction and sound settings become a new
draft. Draw the region or line on the destination camera, then save. Camera
viewpoints differ, so the source drawing is not copied. The saved rule is
independent: changing it does not change the source or any other camera. Repeat
for additional rules; each camera can keep a different combination. Existing
rules on the destination remain unchanged.

Disabled or offline cameras can have saved rules. Drawing requires a retained
camera frame; enable tracking in **Cameras** to capture one if none is available.
Saved rules run when camera tracking and incident processing are enabled. Missing
live measurements are shown as unavailable, rather than zero.

The **Alerts** navigation badge counts retained alerts that need review across
all configured cameras, independently of the selected camera group or inbox
filters. It refreshes every five seconds, as does the inbox. Counts above 99
appear as **99+**; hover or use the accessible description for the exact total.
Reviewed and expired alerts do not contribute to the count. A **?** means the
count is temporarily unavailable and will be retried.

The inbox initially shows **Needs review**. Use **Camera** to choose a single
camera, **Rule type** to select an alert rule, and **Review status** to switch
between all alerts, **Needs review** and **Reviewed**. Rule-type filtering runs
on the server; region counting is excluded because it creates no alerts.
The camera selector includes all configured cameras, independently of the live
view's camera group. Existing rules can be edited, disabled or deleted in
**Rules**. Use **Edit point coordinates** to enter region vertices or line
endpoints with the keyboard.

For dwell and occupancy alerts, the observed condition duration continues
updating after review. Dwell stops at the last in-region observation;
occupancy stops at the last observation meeting its count threshold. Tracking
interruptions stop both. Entry, exit and crossing alerts describe a single
transition. The retained image and original trigger metadata remain immutable.
Older alerts without continued observations show their duration **at alert**;
the dashboard does not estimate an unrecorded stay from the current clock.

New alerts also appear as compact text notifications while another monitor
workspace is open. Each notification identifies the rule, camera and observed
condition. **View alert** clears the notification and opens its camera and exact
event in **Alerts**, where retained evidence, full details and **Mark as reviewed**
are available. Evidence loads when you open the alert.
Notifications follow the selected camera group in **Live view**, **Recordings** and **Search**.
In **Rules**, **Alerts**, **Cameras** and **Calibration**, notifications
cover all cameras and the dashboard labels that scope. Initial loading does not replay
the existing inbox as alerts; polling and workspace navigation do not repeat
an already displayed alert. Opening or dismissing a notification leaves the alert
needing review in the inbox. Notifications remain until opened, dismissed or
reviewed, subject to camera scope and the display limit. Up to three are shown;
**More alerts in Alerts** opens the inbox when more alerts arrive.

Sound is optional per region and off by default. Select **Enable alert sound**
to allow chimes in the current browser page, then enable sound on the regions
that should use it. A blocked or muted chime does not hide the visual alert.
These are in-page notifications, not operating-system
push notifications, and require the page to remain open. Browser background
tab throttling and the polling interval can delay their appearance.

The activity panel shows each region's current and peak count, observed entries
and exits, and mean/longest dwell among its current occupants. Line rules show
both directional crossing totals; the selected direction controls which
crossings create alerts. Counts cover the current tracking interval and
reset on reconnects or tracking gaps. Editing a rule starts new statistics for
that rule revision. Offline or stale measurements are marked unavailable.

The heatmap shows centroid activity across all observed tracked classes over the
last 60 seconds. Its 32×18 grid measures **object-seconds**, so different frame
rates do not change the meaning of its intensity. It uses one-second buckets
and prorates the oldest partial bucket. It counts time confirmed by consecutive
observations, not time inferred during a tracking outage. This is activity
density, not a count of unique visitors. Analytics remain in worker memory and
are exposed through camera health; retained alerts remain in PostgreSQL.

All region membership uses the bounding-box centroid for both axis-aligned and
oriented boxes; polygon boundaries count as inside. Predicted-only tracks do
not contribute. Entry and exit require consecutive observations on opposite
sides of a boundary: an initial sighting inside is not an entry, and losing a
track is not an exit. Line crossing requires passage across the finite segment,
with a small deadband to suppress jitter. The editor labels sides **A** and **B**;
the signed side of the directed endpoint 1→2 line defines A as negative and B
as positive.

Dwell emits once per continuous visit; occupancy emits once per continuous
threshold episode. Missing detections, a gap longer than `max_gap_s`, or a camera
reconnect reset track continuity. A new local track ID starts a new visit.
Polygon rules accept 3–32 vertices; line rules require two distinct endpoints.
Dwell thresholds range from 1 second to 24 hours. Occupancy accepts 1–4,096
objects and a hold time from 0 seconds to 24 hours. Each camera supports at most
64 rules. Camera movement requires reviewing their geometry.

Evaluation considers at most 4,096 tracks and creates at most 128 incident
payloads per frame. Two triggering frames can wait for persistence. Worker
health reports `ignored_tracks`, `dropped`, and `failures` when these limits or
storage outages prevent evidence from being retained. Rule refresh failures
suspend evaluation until the rules are available again.

Each event retains one JPEG from the triggering frame and its trigger metadata.
This evidence is independent of sampled-preview retention. This milestone does
not record video clips or deliver webhooks. Alerts, including reviewed
ones, expire at the configured age or are evicted oldest-first to satisfy the
event-count and payload-byte budgets. These are maximum retention limits;
storage pressure can remove an event sooner. Budget for PostgreSQL indexes,
allocation and WAL in addition to the logical payload limit.
Restarting a worker with incident processing disabled still applies its updated
retention settings. Scheduled maintenance also removes expired evidence from
stopped cameras.

For local development, set `incidents: {enabled: true}` in the monitor YAML and
the corresponding `incidents` policy in each stream YAML. Set
`preview.enabled: true` on cameras to provide a frame for drawing.

## Live viewing and capture latency

The **Live view** grid updates cameras independently. Live tracking images and their
exact overlays come from a bounded in-memory worker buffer, through the monitor
gateway; live refreshes do not write to or read images from PostgreSQL. A slow
camera cannot hold back other tiles. Offscreen tiles and hidden browser tabs
stop live subscriptions. Retained playback continues to use the database archive.

The chart enables this path with the dashboard. Use the live overlay to also
select conservative capture freshness settings:

```bash
helm upgrade --install boxmot platform/deploy/helm/boxmot --namespace boxmot-helm \
  -f platform/deploy/helm/examples/minikube.yaml \
  -f platform/deploy/helm/examples/live.yaml \
  --set-string image="$CAMERA_IMAGE"
```

Replace the Minikube values with your existing environment values. These settings
are independent of archive retention and sampled playback FPS:

| Setting | Default | Effect |
| --- | --- | --- |
| `dashboard.live.enabled` | `true` | Enable transient exact tracking images when the dashboard is enabled. |
| `dashboard.live.fps` | `5` | Maximum live sampling rate per worker; viewers share encoded frames. |
| `dashboard.live.width` | `640` | Maximum JPEG width; original tracking coordinates remain attached. |
| `dashboard.live.max_age_s` | `2` | Expire old live images instead of presenting them as current. |
| `cameraDefaults.config.max_frame_age_s` | `0` | Reject frames older than this decoder-receipt age before inference; zero disables rejection. |
| `cameraDefaults.config.capture_backend` | `ffmpeg` | Select `ffmpeg` or `gstreamer` per camera. Registry cameras choose this in Cameras. |
| `cameraDefaults.config.rtsp_transport` | `auto` | Select `auto`, `tcp` or `udp` for direct RTSP capture. |
| `cameraDefaults.config.decoder_buffering` | `default` | Select `low_latency` for reduced FFmpeg demuxer buffering or GStreamer RTSP jitter buffering. |

Per-camera `cameras.<id>.config.live` overrides the shared live profile. Registry
cameras inherit `cameraDefaults`. Live JPEG sampling is bounded at 15 FPS and
1920 pixels; increase either only after measuring encoding and network cost.
The example selects a 0.5-second age cutoff, TCP and low-latency demuxing, while
chart defaults preserve existing capture behavior. Lower buffering reduces
tolerance for reordered/delayed packets. Compare decoder failures, reconnects,
drops and tracking quality before adopting it on a lossy network. This uses the
existing isolated OpenCV/FFmpeg decoder, not a new GStreamer dependency.

The decoder already retains only the newest decoded frame. The age cutoff cannot
remove delay accumulated inside the camera encoder, network or decoder before
receipt. Configure camera resolution, frame rate, GOP and encoder buffering for
the workload. Timestamp-aware Kalman prediction remains opt-in through
`config.tracking.variable_dt: true`; it does not convert tracker lifetime buffers
from update counts to seconds. Both live viewing and retention can consume CPU;
measure the complete deployed workload, including attributes and all viewers.

### Optional raw WebRTC video

For browser video independent of tracking completion, enable the optional shared
MediaMTX relay. The chart pins the [1.21.4 release](https://github.com/bluenviron/mediamtx/releases/tag/v1.21.4)
by its verified multi-platform container digest. Workers register their existing
RTSP source Secret with the relay and decode its internal RTSP path. Source
credentials remain server-side, and the camera mapping is automatic for static
Helm cameras and platform-registered cameras. There is one upstream stream per
camera path; viewers share it. The relay does not transcode or generate camera
substreams. Choose a browser-compatible source codec, typically H.264 without
B-frames, and verify your browsers against the [MediaMTX WebRTC guidance](https://mediamtx.org/docs/features/webrtc-specific-features).

Create the referenced `media-access` Secret with a randomly generated token of at
least 32 characters through your normal Secret-management process. Do not put
its value in Helm values. Then configure reachable media transport, for example:

```yaml
mediaRelay:
  enabled: true
  tokenSecret: {name: media-access, key: token}
  additionalHosts: [192.0.2.10] # Replace with the browser-reachable node address.
  service:
    type: NodePort
    udpPort: 31889
    nodePort: 31889
```

Replace the documentation address and allow UDP 31889 through the relevant
firewalls. NodePort and listener ports must match because MediaMTX advertises the
listener port in ICE candidates. For a UDP LoadBalancer, select `type:
LoadBalancer`, leave `nodePort: 0`, and advertise the load balancer's reachable
address. ClusterIP requires browser routing into the cluster. `additionalHosts`
must contain plain DNS names or IP addresses, without schemes or ports.

HTTP ingress and `kubectl port-forward` do **not** carry WebRTC UDP. The chart does
not provide TURN, NAT discovery or a public media gateway. Keep the existing
authenticated reverse proxy in front of the dashboard when serving untrusted
networks. API, internal RTSP and WHEP signaling remain on a private ClusterIP;
the monitor proxies WHEP signaling on its own origin without exposing the relay
token. Only the media UDP Service may be externally exposed. Optional chart
NetworkPolicies allow workers to relay TCP 9997/8554, the monitor to TCP 8889 and
clients to the configured UDP port. Additional cluster policies must also permit
relay-to-camera egress and ordinary monitor-to-worker traffic. The relay uses a
single Recreate Deployment, so a relay restart temporarily interrupts these feeds.
Rotate its token using the Secret and increment `secretRevision` to restart clients.

Raw video deliberately has **no tracking overlays**: its frames are not yet mapped
to the tracker's source timeline. Use the exact tracking view for selectable
boxes, and retained playback for historical evidence. Lowering a raw video tile's
CSS dimensions does not reduce its decode or bandwidth cost. Use camera groups
and visible tiles to bound the number of active video decoders; lower-resolution
substream selection and multiple encoded renditions are not implemented.

### Measure freshness and load

Use the worker health timing quantiles and Prometheus histograms to inspect
decoder-receipt-to-inference age, receipt-to-completion age, time between processed
frames and processing duration. These durations use a monotonic clock. They
exclude unknown camera encoding and network delay before decoder receipt and
are not camera-to-screen latency. Browser delivery adds another stage; measure
true end-to-end delay with source timestamps or an external visual timing test.

Compare p50/p95/p99 timing, processing FPS, stale-frame rejects, decoded-frame
drops, live encoding drops and resource use while increasing camera and viewer
counts. Viewer refreshes should principally increase media delivery work. If
viewers lower tracking FPS, check JPEG sampling/encoding, relay bandwidth and
shared CPU limits before increasing queues. Attribute jobs and calibration jobs
must fit the same resource budget. The implementation preserves synchronous
track-output durability and attribute transactions; this change does not weaken
their guarantees to improve benchmark throughput.

## Upload recorded image sequences

With camera registration enabled, add the `platform/deploy/helm/examples/recordings.yaml`
overlay to enable **Cameras → Load folder**. This creates retained storage for
uploaded sources. The example uses `ReadWriteOnce` for single-node Minikube;
multi-node installations need shared `ReadWriteMany` storage accessible to the
monitor and camera workers. Workers mount recordings read-only. Source uploads
are separate from the existing retention budgets for generated evidence.

1. Open **Cameras → Load folder** and choose a full dataset folder such as
   `MOT17`, its `train` or `test` folder, one sequence such as `MOT17-04-FRCNN`,
   or a folder of JPEG/PNG frames. The importer finds image sequences in nested
   folders and pairs each with its own `seqinfo.ini`. Ground-truth and detection
   files are not uploaded.
2. Review the discovered sequences and uncheck any you do not want. Confirm
   their names and camera IDs. Each sequence uses its own FPS from MOT metadata;
   enter a frame rate for sequences without metadata. Detector variants such as
   `DPM`, `FRCNN` and `SDP` remain separate choices, even when they contain copies
   of the same frames. Uncheck duplicates you do not need.
3. Upload the selected sequences. They upload one at a time, each becoming a
   separate stopped camera. If an upload fails or you cancel, cameras already
   created remain available; retry the remaining sequences. Open **Rules** to
   draw regions or crossing lines on a camera's first frame, then select
   **Process recording** in **Cameras**.
4. Review counts and **Alerts** as usual. Processing handles every frame in order
   and uses recording time for dwell. Each run saves its frame-by-frame tracks,
   media timestamps and processing settings in PostgreSQL, including frames
   with no detections. Source images stay on the recordings volume. Progress bars
   in **Cameras** and, while processing, **Recordings** show saved frames against the sequence total.
   While processing, the detail view estimates throughput and remaining time from
   observed progress; the FPS in `seqinfo.ini` does not limit processing speed.
   Registry-managed recordings wait in a processing queue when the configured
   concurrency limit is reached. Completed workers stop automatically; this
   does not remove their saved results or source images.
5. Open **Recordings** to play saved results with matching tracking overlays.
   Play or pause, seek to a frame, or change playback speed. Open **Playback
   details** to select a run or step forward and backward. Playback works after processing finishes and with the camera
   stopped; it does not run inference again. A processing or interrupted run
   exposes the frames already saved.
6. Select **Run again** to process from the first frame in a new tracking session.
   Earlier runs remain selectable until their retention limit is reached. A
   completed registry-managed run is not repeated when its worker restarts;
   **Run again** explicitly requests the next run.

Processing speed follows available compute; playback follows the recording's
FPS and the chosen playback speed. **Every frame** is the default playback mode:
each saved frame is presented in order, and multiple recordings have no shared
frame-rate cap. Each playing recording uses a separate browser worker for image
rendering, track geometry, rule counts and trajectories where supported. Image
and overlays are presented together before playback advances. Unsupported
browsers or worker failures use the regular renderer. Paused inspection retains
exact frame stepping and mouse/keyboard object selection.

If the browser cannot keep up, **Every frame** slows playback rather than skipping
frames. For time-based previews, select **Adaptive preview** in **Playback
details**. Only that recording may sample display frames when it falls behind;
its setting does not reduce other recordings' frame rates. Each player starts at
full source FPS, and pausing resets its adaptive limit. **Playback details** shows
the preview rate alongside source FPS; this is the scheduled rate, not a measured
throughput guarantee. Extra server CPU does not allocate cores to the browser.
Decoded lookahead targets 192 MiB shared and 96 MiB per player, with a minimum of
two frames per player even for very large images. If required images are not
available, playback holds the current image and overlays, pauses the media clock,
and shows **Buffering** until it can resume. Seeking and frame stepping always
expose the exact saved frame, including frames skipped during preview playback.
Saved results are separate from sampled live
preview history and alert evidence. The platform retains at most 20 runs and
256 MiB of logical result data per camera, removing the oldest finished runs as
needed. A run that exceeds this byte budget stops with its saved frames intact.
Results created before this feature require a new processing run; existing
JSONL files are not imported automatically. Video-file upload is not provided.
Recorded sources do not participate in live cross-camera association. Alert
evidence remains subject to its configured sampling and retention limits.

Default upload limits are 10,000 frames, 16 MiB per file, 2 GiB per sequence,
10 GiB total reserved source storage, and 64 recordings. Selecting a dataset
folder does not bypass these limits; all selected detector variants also consume
storage. The camera registry has a separate limit of 64 cameras, including live
cameras. Incomplete uploads count toward storage limits and can be removed from
the upload panel. A recording in use by a registered camera cannot be removed.
Upload endpoints use the dashboard's existing optional OIDC authentication and
same-origin write protection.

For a larger dataset, set the byte budgets and provision enough storage in your
Helm values. For example, this allows up to 8 GiB per sequence and 80 GiB total:

```yaml
recordings:
  enabled: true
  maxUploadBytes: 8589934592
  maxTotalBytes: 85899345920
  persistence:
    size: 100Gi
```

`maxUploadBytes` cannot exceed `maxTotalBytes`. Raising these budgets does not
expand the underlying volume; ensure an existing PVC has sufficient capacity
before importing. When using `persistence.existingClaim`, provision or expand
that claim separately. Keep the appropriate access mode from the recordings
overlay for your cluster.

Existing installations must upgrade to database schema 13 with the documented
`stream-db upgrade` procedure before starting the new application version.
Network-camera records, rules and evidence are retained by the upgrade.

## Run existing materializations

Use **Cameras → Use materialization** to run trackers and rules on a completed
BoxMOT materialization. The platform reuses its detections and available
embeddings. It saves each tracking run in PostgreSQL for the same progress and
playback workflow as uploaded sequences. Parquet artifacts stay on shared
storage; PostgreSQL holds their catalog and run provenance.

An administrator first provisions and populates a PVC with this layout:

```text
builds/
  <build-id>/
    manifest.json
    ...published materialization artifacts...
datasets/
  MOT17/
    ...the original dataset and its split folders...
```

Copy complete published build directories from `runs/materializations/`, keeping
their build IDs and contents unchanged. Copy the corresponding original source
dataset under `datasets/`, preserving the layout used by the experiment. The
importer validates the published artifacts and checks the original source
catalog before accepting a sequence; a folder name alone does not establish a
match. The complete original split must match, including its annotations,
`seqinfo.ini` files and any timestamp sidecars. Do not copy `.staging` or `.cache`
directories. Mounts are read-only to platform workloads; update this storage
outside the platform.

This import supports dataset materializations authored by installed BoxMOT
experiments, with JPEG/PNG source images. Builds from custom external experiments
or local file/video sources are not supported. The picker reports unavailable or
invalid builds instead of using them without validation.

Sequences must have a uniform frame cadence so saved-result playback stays in
sync. Uniformly sampled builds are supported; sequences with irregular media
timestamps are rejected during import.

Enable the feature alongside camera registration and recording storage:

```yaml
materializations:
  enabled: true
  existingClaim: boxmot-materializations
  mountPath: /materializations
```

The `platform/deploy/helm/examples/materializations.yaml` overlay contains these
settings. Apply it after the `camera-registry.yaml` and `recordings.yaml`
overlays, with `existingClaim` set to the populated PVC. The chart does not
create or populate that claim. Use storage accessible to the monitor and
recorded workers: `ReadWriteOnce` is suitable on single-node Minikube, while a
multi-node deployment needs shared storage. Files must be readable by UID/GID
10001. The monitor receives both `builds/` and `datasets/`; recorded workers
receive only `builds/`. Network-camera workers receive neither.

1. Open **Cameras → Use materialization**, choose a build, and select its
   sequences. Importing makes a source-image copy in recording storage and keeps
   a reference to the published cached outputs.
2. Add the imported sequences as cameras. Draw regions or lines in **Rules**,
   then select **Process recording**.
3. Review progress in **Cameras** and play the saved overlays in **Recordings**.
   **Run again** creates another tracking run using the same cached perception.

Each build, split and sequence combination is imported once. Repeating an import
reuses its saved images and registered camera, including after a retry or from
another browser tab. The picker marks registered sequences **Already added**;
if only the saved source exists, adding it registers a camera without copying
the images again. Existing camera settings, rules and results stay unchanged.
A different build remains a separate selection, even when its sequence name
matches. Use **Run again** on the existing camera to create another tracking run.

The build picker shows frame, detection and embedding counts, embedding dimensions,
and cached-data size. Sequence statistics show detections, source FPS, duration,
resolution, and average/peak detections per frame, including frames with no
detections. Counts include repeated observations of the same person across frames.
Cached-data size covers published artifacts and excludes source images, model
weights and the database. Source FPS describes playback timing; materialization
inference speed is not recorded. Statistics are loaded on demand without reading
embedding vectors or creating recordings.

Recording storage limits also apply to imported images. Retain the referenced
build while any camera needs to process it again. Removing a recording does not
delete the administrator's original dataset or materialization.

The selected build supplies the detector and ReID provenance for a cached run;
the camera's current experiment still supplies tracker defaults and overrides.
Choose a build with compatible geometry and all payloads required by that
tracker. ByteTrack can use detections alone. A tracker requiring embeddings or
masks needs a build that publishes those payloads. Missing payloads or additional
inference requirements, such as EdgeTAM mask guidance, stop the run with an error;
cached processing does not silently load a detector or compute missing features.
Saved run settings identify the build, sequence, source catalog and reused
payloads, independently of the current detector defaults.

For a non-Helm installation, set the administrator-owned paths in the monitor
configuration and give recorded workers read-only access to the build root:

```yaml
recordings:
  enabled: true
  root: /recordings
  materializations_root: /materializations/builds
  materialization_data_root: /materializations/datasets
```

Set the worker's `materializations_root` to `/materializations/builds` as well.
Paths are deployment configuration, never browser input. Both monitor paths
must be configured together; ordinary folder upload
and network-camera operation remain available without enabling materializations.

## Register cameras in the platform

The **Cameras** workspace separates registration, groups and calibration.
Independent tracking, attributes and retained evidence need no calibration.
Groups can organize non-overlapping cameras and show **Calibration not required**.
Select **Overlapping** only when preparing a group for the existing geometric
cross-camera association workflow. Brief motion-supported handoffs within its
calibrated floor are bounded; choosing a group does not enable unrestricted
identity matching between disconnected areas.

Registration is opt-in. Helm installs the dashboard, controller and an
administrator-defined processing profile from `cameraDefaults`; PostgreSQL
stores camera identities and desired state. The controller creates each camera's
Deployment, Service, configuration, dedicated model/output claims and output
retention schedule. The dashboard discovers cameras from the registry.

For a new installation, add this overlay to your normal environment and immutable
image values. Remove every inherited camera entry; `camera-01: null` removes the
chart's default:

```yaml
cameraRegistry:
  enabled: true
dashboard:
  enabled: true
  calibration:
    enabled: false
cameras:
  camera-01: null
```

Stream URLs stay in separately managed Kubernetes Secrets in the release
namespace. Neither the registry nor its controller reads Secret values; camera
pods receive the selected key. Do not put stream credentials in Helm values.
The Cameras workspace and registry API are open by default when registration is
enabled, or require sign-in when [OIDC is enabled](#optional-oidc-sign-in).

Open the dashboard through its existing port-forward, then:

1. Open **Cameras**.
2. Register a stable ID, display name, location and stream Secret name/key. Select **FFmpeg** or **GStreamer** under **Capture backend**. IDs are lowercase DNS labels of at most 20 characters; `monitor`, `postgres`, `vllm`, `maintenance`, `association` and `camera-registry` are reserved. The camera starts disabled.
3. Enable the camera. Check provisioning and connection status, then inspect the retained preview, original resolution and measured processed FPS. Allow time for scheduling and first-time model preparation. A ready Deployment alone does not establish a healthy feed.
4. Create an **Independent** group for ordinary monitoring, or an **Overlapping** group for shared floor tracking. Enable calibration separately before measuring and activating an overlapping group.

The registry supports up to 64 cameras with shared administrator-configured
tracking/storage defaults and separate compute budgets for live cameras,
recording inference and cached materializations. Disable a camera to stop processing; its registration,
volumes and retained evidence remain, subject to normal retention. Deletion is
not exposed. Each camera's capture backend is saved in PostgreSQL and overrides
the shared profile. Stop tracking before changing the backend, save the edit,
then start tracking to apply it. The registry API accepts
`"capture_backend": "ffmpeg"` or `"capture_backend": "gstreamer"` in camera
create/update payloads. Concurrent edits use revisions: reload after a conflict. Invalidate
active calibration before changing a camera's source reference. Also invalidate
it after moving the camera, changing optics, or replacing the feed behind the
same Secret key; Secret contents are outside the registry's visibility.

For a registered live camera, expand **Tracking → Detector**, choose an authored
model/checkpoint and select **Apply detector**. This persists an independent
selection in PostgreSQL and restarts only that camera's worker. Track IDs, current
counts and dwell timers restart; saved rules and evidence remain. Model download
and startup time determine the pause. **Deployment default** clears the override.
Recordings use their existing processing configuration and cached model provenance.

The selected profile supplies confidence and input image size. The deployment
still controls tracker, ReID, hardware and class filters. Geometry and active class
IDs must retain their meanings; incompatible choices are reported without changing
the running worker. Unknown custom base-model metadata also requires administrator
configuration before switching. A failed model download or insufficient resources
can keep the camera unavailable; choose its previous model or **Deployment default**
and apply again. Models are loaded by the worker, not by the dashboard catalog.

The read-only `GET /api/registry/detectors` endpoint lists authored selections and
metadata. Update a live camera through its usual revision-checked API:

```json
{"revision": 4, "detector": "yolo26n/default"}
```

Send `"detector": null` to restore deployment defaults. Installations upgrading from
an earlier version must run the explicit [schema 13 upgrade](#upgrade-the-schema-and-install)
with application clients stopped before starting the new version.

Registry mode needs a release/fullname of at most 24 characters so all generated
resource names fit. Keep its registry scope, namespace and resource prefix
stable. The controller records that binding and refuses a different destination
or resources owned by another controller/release. It uses namespace-scoped RBAC;
camera pods retain their existing unprivileged execution settings.

Switching a running Helm-owned camera to registry ownership is an explicit
operational migration. Disable and drain its old worker first, preserve its
evidence and claims, and plan workload names and storage ownership. This release
does not automatically adopt existing camera resources. Use a fresh release for
evaluating registration. With registry mode disabled, Cameras displays existing
Helm-managed feeds; their provisioning remains in deployment configuration.

### Compute profiles and the recording queue

`cameraRegistry.computeProfiles.live`, `.recording` and `.materialized` each
merge `resources` and `env` over `cameraDefaults`. They cannot override camera
identity, credentials, storage or tracking configuration. Empty profiles inherit
the shared budget, and static Helm cameras continue using `cameras.<id>` and
`cameraDefaults`. A verified recording materialization binding selects the
cached profile automatically; an ordinary recording uses the inference profile.

Use `cameraRegistry.liveTracking` for explicit tracking overrides on registered
live cameras. It defaults to `{}` and merges over
`cameraDefaults.config.tracking`. For example,
`liveTracking: {reid: osnet-x0-25-msmt17}` selects a smaller appearance encoder
for live feeds while recordings and cached materializations retain their shared
experiment settings. Static Helm cameras continue using their existing tracking
configuration. Benchmark the accuracy and latency tradeoff before changing the
encoder; compute profiles remain limited to resources and environment variables.
When publishing association embeddings, also update
`association.publisher.embedding_model` to identify the selected checkpoint and
preprocessing consistently across the camera group.

Use `cameraRegistry.liveKalmanProfiles` to apply a calibrated motion filter to
specific live camera IDs. Each entry contains only the `tracker`, `kalman` and
`calibration` sections from the selected calibration YAML. Keep the calibration
metadata intact: the controller checks its tracker, geometry, backend and time
units. Association thresholds remain at their existing defaults. This setting
cannot be combined with an existing `tracking.tracker_config` preset.

For example, create a values file from a selected profile:

```python
from pathlib import Path
import yaml

selected = yaml.safe_load(Path("selected.yaml").read_text())
profile = {key: selected[key] for key in ("tracker", "kalman", "calibration")}
values = {"cameraRegistry": {"liveKalmanProfiles": {
    "terrace-c0": profile,
    "terrace-c1": profile,
}}}
Path("live-kalman.yaml").write_text(yaml.safe_dump(values))
```

Include `live-kalman.yaml` in the release's Helm values. The controller mounts
each selected profile at `/etc/boxmot/kalman.yaml`, uses its timing mode, and
restarts the affected worker when the profile changes. Unlisted live cameras,
recordings and materialized replays retain their existing settings. The map
defaults to `{}`; it is administrator configuration, separate from the camera
registration API.

`cameraRegistry.maxConcurrentRecordings` defaults to `1` (range `1`–`64`). It
limits recording processing across the registry scope, including materialized
runs. Requests wait in submission order, which persists through camera renames
and controller restarts. Live cameras do not consume queue slots. Completed,
failed or interrupted workers scale to zero, and the controller checks that
their Pods have exited before admitting replacement work. Saved recordings,
runs and evidence remain subject to their
existing retention policies. Playback does not need a recording worker.
Failed/interrupted runs require an explicit retry. Lowering the concurrency
limit lets already-admitted work finish while blocking further admissions until
the active count falls below the new limit.

For a single-node trial, the Minikube overlay reserves 2 CPUs per live camera
with a 3-CPU limit and two OMP/MKL threads; recording inference requests and is
limited to 2 CPUs with two threads; cached materializations request and are
limited to 1 CPU with one thread. OpenBLAS remains limited to one thread. These
are starting budgets, not FPS guarantees. Include the dashboard, database,
attribute inference and operating system in the host budget before increasing
the recording concurrency limit or enabling more live cameras.

CPU requests protect scheduling capacity; CPU limits can throttle execution.
The queue uses a fixed concurrency limit, not node utilization or measured FPS.
It does not pin threads, assign exclusive cores, preempt work or enable
autoscaling. Keep live requests realistic and measure processed FPS,
receipt-to-result latency and throttling under concurrent load before raising
thread counts. Use separate deployments or node scheduling for stronger workload
isolation when needed.


## Camera calibration

The optional **Calibration** workspace manages fixed cameras on a shared floor
plane. It supports manual floor landmarks, imported lens parameters, held-out
validation, version activation, rollback, invalidation and JSON export. Camera
tracking continues independently. The optional association service below consumes
active versions. Calibration does not synchronize camera clocks or estimate lens
parameters from a ChArUco board.

Upgrade existing databases to schema version 13 using the procedure above, and
build an image containing the calibration UI and backend:

```bash
helm upgrade --install boxmot platform/deploy/helm/boxmot --namespace boxmot-helm \
  -f environment.yaml -f release-images.yaml \
  -f platform/deploy/helm/examples/calibration.yaml \
  --wait --timeout 30m
kubectl -n boxmot-helm port-forward service/boxmot-monitor 8090:80
```

Open `http://localhost:8090` and select **Calibration**. Calibration documents,
captures and write APIs are available directly when the workspace is enabled.

Create a named group for each set of fixed cameras sharing a floor coordinate
system, such as **Lobby** and **Loading bay**. A group contains 1–16 configured
cameras; the platform supports up to 128 groups. Select a group in Calibration
to work on its captures, landmarks, validation reports and active version.
Each group has independent versions and activation history, so calibrating or
invalidating one group does not change another group's calibration.

To calibrate a group:

1. Choose **Create camera group**, selecting the configured cameras and a common floor coordinate system in metres. You can prepare one camera first; overlapping-camera calibration requires multiple views.
2. Choose **Freeze latest retained frame**, select a saved capture, or **Upload JPEG** for each operating view. Import lens intrinsics and distortion coefficients with their matching image dimensions, or explicitly choose **Use image without lens correction**. Captures must match the deployed resolution and optical configuration.
3. Mark at least four **Fit landmark** points and two independent **Check landmark** points per camera. Enter the corresponding measured floor coordinates and draw the valid floor region with **Region vertex**. Spread points over the working area; exclude stairs and raised surfaces. The editor records original image pixels, independently of preview scaling.
4. Choose **Submit for validation**. A bounded background worker in the monitor estimates the floor homography and reports pixel and metric errors on held-out points. The camera workers remain available while it runs. Review the errors and configured acceptance thresholds before activation.
5. Choose **Activate this version** to activate the validated group together. Fitted versions are immutable; create another draft to change them. Activating a previous validated version performs a rollback. Use **Mark calibration invalid** after a camera moves or its zoom/resolution changes. **Export version JSON** preserves the reviewed document, report and activation history.

Unsaved landmark, region and lens edits remain only in the browser until
**Submit for validation**. Changing groups, leaving the workspace or reloading
clears those edits. Saved captures and submitted version documents remain
available in PostgreSQL.

PostgreSQL stores group names and membership alongside captures, submitted
documents, fitted parameters and activation history. Create groups in the platform,
not in `.env` or Helm values. Group creation and version activation do not require
a Helm redeployment. Helm controls workspace availability and capture
retention; `.env` does not need new non-secret calibration settings.
Calibration capture JPEGs have an independent lifetime per capture and a shared
logical-byte budget per camera group:

```yaml
dashboard:
  enabled: true
  calibration:
    enabled: true
    captureRetentionSeconds: 86400
    captureMaxBytes: 67108864
```

Either budget can expire images before a draft is completed. Fitted parameters
and activation history survive image cleanup. These are payload budgets, not
PostgreSQL/PVC allocation limits; reserve headroom for indexes and WAL. The
initial implementation runs its bounded validation worker in the monitor
Deployment, with the existing `dashboard.resources` limits.

For local monitor development, the equivalent optional configuration is:

```yaml
cameras:
  camera-01: http://127.0.0.1:8080
calibration:
  enabled: true
  capture_retention_seconds: 86400
  capture_max_bytes: 67108864
```

Start the monitor with `boxmot-platform monitor --config monitor.yaml`.

### Calibration quality and commissioning

Start with two cameras and validate geometry, timing and identity behavior before
adding cameras or increasing publication rates:

1. **Measure one shared floor coordinate system.** Use the same origin, axis
   directions and metres for every camera in a group. Measure physical floor
   landmarks; exclude stairs, platforms and other elevations from the valid
   region. Each camera must belong to exactly one active association group.
2. **Keep the operating view fixed.** Secure mounts and preserve resolution,
   crop, zoom, focus and orientation. Import measured OpenCV pinhole lens
   parameters for that exact image configuration; fisheye coefficients are not
   interchangeable. Annotate original image pixels: the platform corrects point
   coordinates internally, without undistorting the displayed capture. Avoid
   applying the same lens correction twice to an already corrected feed.
3. **Use distributed, independent landmarks.** A practical starting recommendation
   is 8–12 fit points and 4–6 check points per camera, beyond the enforced minimum
   of four and two. Cover near and far areas, edges and camera overlaps. Reserve
   check points for validation; do not reuse fit points or cluster landmarks in
   one corner.
4. **Review maximum held-out errors.** For overlapping pedestrian tracking, aim
   initially for a maximum metric error of 0.15–0.25 m and a maximum pixel error
   of 5 pixels. The editor starts at 0.25 m and 5 pixels; saved versions retain
   their submitted thresholds. These are commissioning targets, not universal
   accuracy guarantees. Both limits must pass; a low average is insufficient.
   Correct measurements or narrow the valid region before relaxing acceptance
   thresholds.
5. **Keep feet visible.** Association projects the bottom centre of each person's
   bounding box. Restrict the valid region to places where that point reliably
   represents floor contact; avoid frame-edge clipping and persistent occlusion.
6. **Measure feed timing.** Synchronize host clocks, then measure relative delay
   with an event visible in both feeds. Set `time_offset_s` and estimate residual
   `timing_uncertainty_s` from measurements. Clock synchronization does not remove
   stream buffering; declaring a smaller uncertainty does not improve actual
   synchronization. Recheck after transport, buffering or FPS changes.
7. **Begin at 5 Hz publication and three confirmation observations.** Publication
   cannot exceed processed tracking FPS. Under sustained load, inspect dropped
   observations, processing failures, database performance and CPU throttling
   before raising rates. Extra association replicas are standbys. Optional ReID
   computes embeddings on every tracking frame, so measure its cost separately.
8. **Test crossings before relying on identity links.** Check one person,
   crossing people, brief occlusion, overlap boundaries and different lighting;
   record wrong links, missed links and confirmation delay. Published global
   identity history is not merged later. Invalidate calibration after camera
   movement or optical changes and validate a replacement; activation, rollback
   or invalidation starts a new association namespace.

## Cross-camera association

Enable the separate association worker after upgrading the database and
activating a validated calibration group:

```bash
helm upgrade --install boxmot platform/deploy/helm/boxmot --namespace boxmot-helm \
  -f environment.yaml -f release-images.yaml \
  -f platform/deploy/helm/examples/calibration.yaml \
  -f platform/deploy/helm/examples/association.yaml
```

Each camera pod keeps its detector and local tracker. A bounded background
publisher sends compact tracking observations to PostgreSQL independently of
the preview archive. The CPU-only `<release>-association` Deployment reads this
queue, projects observations through active calibration, and persists global
identity mappings. Local IDs remain `(camera_id, session_id, generation, track_id)`;
a global ID can link simultaneous local tracks in different cameras. There is no
pod-to-pod transfer of image-space Kalman state or JPEG frames.

Each confirmed global identity also has a shared floor-plane Kalman state
`[x, y, vx, vy]` in metres and metres per second, with a full 4×4 covariance.
The association worker compares views at a common time by predicting forward
within the configured timing and uncertainty limits. Slightly out-of-order camera
updates do not create a new identity merely because the shared filter is newer;
the worker never updates that filter backwards in time. It corrects the shared
state with calibrated foot positions. Incoming measurements can correct a broad
prior at low processing rates without discarding its velocity history. Predictions
used to propose identities still obey the configured uncertainty limit, and
incompatible measurement innovations remain rejected. State and uncertainty are persisted
with the identity. Camera-local bounding-box filters continue independently:
their pixel velocities, box sizes and covariance cannot be copied between views.
Fresh overlapping views are linked using independent motion estimates from both
cameras. The shared world filter is used for bounded handoffs after a view
becomes stale; it cannot replace independent evidence from a current camera.
For integrations, `boxmot_platform.calibration.geometry.project_world_motion`
projects floor position, velocity and covariance through the target camera's
homography and lens model. It returns a ground-contact pixel state inside that
camera's valid region; it does not initialize its local bounding-box tracker.

The worker discovers active groups automatically and remains idle when none is
active. Each participating camera must belong to exactly one active group;
ambiguous membership prevents association. Global identities are scoped to a
group and calibration epoch; identity continuity between groups is not supported.
The first version supports people (class 0), axis-aligned boxes, fixed cameras
and a common flat floor. It projects
the bottom centre of each box, applies lens correction, and checks the calibrated
image dimensions and valid region. Observations outside that contract cannot
produce a global assignment. Stairs, elevated objects, occluded feet and crowded
crossings need additional validation before deployment.

When a camera-local ID switches to another person, strong independent opposing
evidence from another camera can close the old identity interval. Repeated fresh
agreement is required before confirming a replacement.
The local track stays unresolved while the change is uncertain. Earlier retained
frames keep their earlier global ID; later frames use the new confirmed interval.
This does not merge the two people or combine their Kalman filters. A brief
position fluctuation or an ambiguous crossing is not enough to reassign an ID.
When two local tracks swap people simultaneously, the worker can quarantine both
intervals together if fresh independent views and established world motion agree
on the reciprocal swap. Both tracks must then pass the usual confirmation delay.
Missing, stale or uncertain world motion cannot authorize this correction.
Geometry alone cannot always determine which camera's tracker switched people.

The association algorithm uses time, position and covariance-aware motion gates,
repeated observations and an ambiguity margin. New identities wait for enough evidence;
uncertain matches stay unresolved. It links a new or pending camera-local track
to an existing global identity in the overlap. A brief gap can retain identity
when the destination track independently confirms consistent movement and the
prediction stays within time and uncertainty limits. By default, extrapolation
stops after two seconds or when position standard deviation exceeds one metre;
stationary proximity alone does not confirm a stale-source handoff. These bounds
do not guarantee identity recovery after occlusion.

For overlapping views, the worker jointly matches all boxes in the incoming
camera observation against each other camera's latest consumed near-time observation.
Only tracks present in that exact latest frame participate. Empty frames, frames
with unusable image geometry and camera-session changes invalidate previous
boxes as current overlap evidence. Calibrated ground positions and independent motion
define the costs, with appearance acting as an additional gate when available.
The one-to-one assignment allows objects to remain unmatched. A proposed pair
must beat the best complete alternative assignment by `ambiguity_margin_m`,
including the alternative of leaving objects unmatched. An isolated pair must
be closer than `max_distance_m`; input box order and global UUIDs do not choose
the match. Conflicting identity proposals from different cameras remain unresolved.

Confirmation requires advancing observations from both cameras. Repeated frames
from one camera cannot turn a frozen observation in the other into additional
overlap evidence, even when their velocities agree. Matching runs after the
existing queue reorder window; it does not invent synchronized frames or repair
incorrect timestamps. The solver bounds work to 65,536 possible pairs per camera
pair and 64 objects per connected candidate component. Oversized cases abstain
from new links and expose `joint_oversized_components`; established identities
remain intact. The component limit applies after cheap geometry and appearance
gates, before expensive motion comparisons, so a crowded component can abstain
even if later motion gates might have split it. This is pairwise joint assignment, not a simultaneous optimization
over every camera in a group.

If the cameras independently published separate identities for the same person,
the worker can link their future observations after reciprocal, unambiguous
joint matching. Each identity must have exactly one fresh local owner. Current
appearance from the same encoder must agree, the raw ground positions must be
within `max_distance_m`, and both cameras must provide enough fresh observations
over the confirmation delay. An ambiguous neighbor or another active owner
blocks this correction. The lower global UUID is retained; the other local
track starts a new interval at confirmation. Previous intervals and global IDs
are preserved, and missing appearance cannot authorize this correction. This
does not merge historical identities or guarantee every cross-camera handoff.
Optional appearance comparison uses a canonical upstream ReID encoder. Set
`include_embeddings: true`, a matching `embedding_model` encoder/version
identifier, and `cameras.<id>.config.tracking.reid` for participating cameras
(or the shared `cameraDefaults.config.tracking.reid`). Use the same encoder,
weights and version in all participating cameras. This computes embeddings for
every tracking frame, even when publication samples at a lower FPS, so measure
the extra CPU/GPU cost before enabling it. Private tracker state is not exchanged.
See `platform/deploy/helm/examples/association.yaml` for configuration.
Appearance is useful when people
cross close together: a position match alone cannot distinguish them. Current
descriptors also check an existing identity; missing or incompatible descriptors
do not prove an identity switch, and an earlier person's descriptor is not reused
when a current observation has none.
Descriptors support up to 4,096 values, including LMBN's 3,584-value output.
Each observation message is limited to 1 MiB; the configured queue byte limit
still bounds total pending metadata.
The default is geometry-only matching; it should not be
interpreted as unrestricted person re-identification across a site.

Timing is explicit. Published common time equals decoder receipt wall time plus
`time_offset_s`; a negative offset compensates for estimated source delay.
`timing_uncertainty_s` bounds the remaining timing error. Measure these values
for each camera, keep host clocks synchronized, and recheck them after changing
transport, buffering or FPS. Neither the calibration workflow nor a zero offset
establishes sensor synchronization. The existing source-relative `timestamp_s`
continues to drive local tracking.

```yaml
association:
  enabled: true
  publisher:
    fps: 5
    max_queue_age_s: 30
    max_queue_rows: 10000
    max_queue_bytes: 16777216
  config:
    reorder_delay_s: 0.3
    max_lag_s: 5
    retention_days: 7
    max_assignments: 100000
    max_assignment_bytes: 67108864
    algorithm:
      max_distance_m: 0.75
      max_time_skew_s: 0.5
      max_timing_uncertainty_s: 0.25
      confirmation_observations: 3
      max_handoff_s: 2.0
      position_noise_m: 0.15
      acceleration_noise_m_s2: 1.0
      max_position_std_m: 1.0
      mahalanobis_limit: 9.21  # Squared Mahalanobis distance.
      handoff_min_speed_m_s: 0.2
cameras:
  camera-02:
    sourceSecret: {name: camera-02, key: url}
    config:
      association:
        time_offset_s: -0.12
        timing_uncertainty_s: 0.05
```

These example offsets are illustrative; measure the deployed feeds. The service
holds observations briefly for reordering and rejects data beyond its lag
budget. Publication defaults to at most five observations per second per camera;
it cannot exceed the camera's processed FPS. Its in-memory queue and PostgreSQL
queue have independent finite bounds. Publication failures or overload can discard
uncommitted work or evict stale observations. Publication remains nonblocking,
and an association-worker outage does not stop local tracking. Publication
counters and association status expose the gap. The camera's existing ownership
lease and attribute path still depend on shared PostgreSQL availability; a
database outage can therefore stop a camera worker. The queue is durable after
commit, not an unlimited video or metadata archive.

For cameras created through the registry, apply measured timing to specific
live camera IDs with `cameraRegistry.liveAssociationTiming`:

```yaml
cameraRegistry:
  liveAssociationTiming:
    camera-02:
      time_offset_s: -0.12
      timing_uncertainty_s: 0.05
```

Only `time_offset_s` and `timing_uncertainty_s` are accepted; omitted fields
inherit the live camera profile. The default map is empty. Updating an entry
restarts that camera's worker through its configuration checksum. Other live
cameras, recordings, tracker settings and appearance settings stay unchanged.
Timing overrides do not enable association publication. Use a smaller uncertainty
bound only after measuring the source and transport timing; it tightens the
physical matching gate and cannot compensate for inaccurate timestamps.

The worker commits consumed observations, state and assignments atomically.
Database ownership prevents two workers from updating the same association
state concurrently. There is one active owner per database, serving all discovered
groups; additional instances remain standbys. Releases sharing a database also
share association ownership and policy. The chart uses one replica and does not
support an HPA for this service. Restart recovery uses persisted state. Calibration activation,
rollback or invalidation starts a new association namespace; existing camera-local
IDs are unchanged, and continuity between calibration versions is not asserted.
Out-of-order observations cannot move the shared filter clock backwards. A
reconnect or long observation gap can retain a published identity while expired
motion is refitted; old velocity is not extrapolated indefinitely.

Assignment retention has independent age, row-count and logical-byte budgets
across the shared database. Queue row and byte limits apply per camera.
The byte limit covers serialized assignment payloads rather than total PostgreSQL
allocation; reserve space for state, indexes, WAL and image evidence too. Set
these operational settings in Helm values. `.env` continues to supply the
existing database Secret, with no new association credentials.

For local service development, place the contents of `association.config` in a
YAML file and run `boxmot-platform associate --config association.yaml`. The default
database environment variable is `BOXMOT_ATTRIBUTES_DATABASE_URL`; health and
readiness endpoints listen on port 8080. Configure each local `boxmot-platform stream`
file with its own `association: {enabled: true, ...}` block. Publication is
independent of `preview.enabled`.

### Testing with synchronized video replay

[EPFL Terrace sequence 1](https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/)
provides overlapping, synchronized camera views, Tsai calibration and pedestrian
ground truth. Two views can be published as network-camera feeds for **Live view**:
decode matching frame indices, pace both from one 25 FPS clock, and publish each
pair together. Keep a gap longer than the configured track lifetime between
loops, or explicitly reset the source generation, so the end of one traversal
does not join the beginning of another.

Terrace's Tsai calibration uses 720×576 coordinates while these AVI videos are
360×288. Scale image coordinates, convert its world millimetres to metres, and
preserve the same world axes for both views. Tsai distortion coefficients are
not OpenCV coefficients: rectify frames using the Tsai model before publication,
then calibrate those rectified pixels with zero lens distortion. Ground-truth
positions use 0.25 m cells. Landmarks generated from the published calibration
can check conversion consistency, but cannot independently establish its accuracy.

A common replay clock aligns source frames, not decoder receipt times. Measure
the deployed feeds' delay and remaining uncertainty after decoding and transport;
the association time settings above still apply. Use the same-frame ground-truth
overlays to check geometry, then inspect global identities through crossings and
handoffs to assess tracking behavior separately.

Live view aligns the displayed tracking previews of visible cameras in an
overlapping group within 100 ms of decoder receipt time. Faster views wait for
their peers in a bounded in-memory queue; a missing matching frame produces a
waiting status and stale pairs expire. Hidden cameras, individual expanded views,
recordings and independent groups keep their own playback. This aligns received
observations; it does not establish exact source-frame or sensor synchronization.
Use the common-clock replay publisher and measure decoder delay separately.

For CPU demonstrations, `cameraRegistry.liveTracking.reid: osnet-x0-25-msmt17`
selects a smaller appearance encoder without changing recording experiment
defaults. Set `association.publisher.embedding_model` to the same canonical
model/checkpoint fingerprint for every associated camera. Benchmark the resulting
tracking rate and association accuracy; model changes can alter both.

## Outputs and retention

Files live under `/outputs/<camera_id>/<session_id>/`, with separate
`tracks-*.jsonl` and `attributes-*.jsonl` segments. Identity is the combination
of camera, session, generation and track ID. Attribute values appear in the
attribute event segments instead of being repeated in every track frame.
Capture wall time is exported as
`captured_at_unix_s`; `timestamp_s` follows the configured capture/media
timestamp policy. Without the optional dashboard archive or incident capture, no videos or images
are retained; attribute crops are transient database queue payloads and disappear
after completion, terminal failure or cancellation. With the archive enabled,
successful analysis inputs move into PostgreSQL's independently bounded retained
crop store in the same transaction as their result. Retention may immediately
evict inputs that exceed their budget. Earlier completed requests cannot recover
their deleted crops retroactively. Dashboard images live in PostgreSQL,
not these JSONL segments.

Segments rotate before the next write after 64 MiB or one hour. Open segments
end in `.jsonl.open`; clean close synchronizes and renames them. Read complete
newline-terminated records from orphaned `.open` files after a crash and ignore
an incomplete final line. Synchronized records may exist in either suffix.

Attribute events have stable `event_id` values. Export writes and synchronizes
the JSONL batch before acknowledging it in PostgreSQL. A crash after sync and
before acknowledgment replays the same IDs into new segments; consumers **must
deduplicate by event ID**. Track metadata has no replay queue; its
`camera_id/session_id/sample_id` provenance identifies each processed frame.

Each camera defaults to 1,000 outstanding attribute batches and 256 MiB of
queued crops (`max_pending_jobs`, `max_crop_bytes`). Overflow cancels the oldest
pending batches with an explicit capacity reason. Accepted work is never
silently dropped. These limits bound the inference backlog; events waiting for
successful export remain durable.

### Configure time and size limits

Apply the retention overlay alongside your existing environment and image values:

```bash
helm upgrade --install boxmot platform/deploy/helm/boxmot --namespace boxmot-helm \
  -f environment.yaml -f release-images.yaml \
  -f platform/deploy/helm/examples/retention.yaml
```

The overlay enables the dashboard archive. Adjust these non-secret values to
your storage budget; limits apply independently to each camera:

| Data | Time setting | Byte setting | Retention overlay |
| --- | --- | --- | --- |
| Sampled frames | `dashboard.preview.retention_seconds` | `dashboard.preview.max_bytes` | 1 hour / 128 MiB, also capped at 3,600 frames |
| Successful analysis crops | `dashboard.preview.crop_retention_seconds` | `dashboard.preview.crop_max_bytes` | 1 day from retention timestamp / 128 MiB |
| JSONL exports | `cameraDefaults.config.retention_days` | `cameraDefaults.config.max_output_bytes` | 7 days / 512 MiB |
| PostgreSQL result history | `maintenance.retentionDays` | `maintenance.maxHistoryBytes` | 7 days / 64 MiB |

The separate [incident overlay](#incident-rules-and-analytics) enables trigger snapshots
with `cameraDefaults.config.incidents.retention_seconds`, `max_events` and
`max_bytes`: seven days, 1,000 events and 128 MiB per camera by default.
Reviewed alerts obey the same limits; these budgets do not change
sampled-frame, crop or attribute-result retention.

Cleanup removes expired data, then the oldest eligible data until the byte
budget is met. Time limits are maximum retention targets, not a promise to keep
data that long: size pressure can remove newer data. For camera-specific frame,
crop and file policies, override `cameras.<id>.config.preview` and
`cameras.<id>.config.max_output_bytes` / `retention_days`.

These are logical payload budgets, not physical database or PVC quotas. The
result-history budget counts serialized event payloads across the camera's sessions,
including undelivered events; it excludes track state, indexes, WAL and queued
crops. The JSONL budget counts recognized track and attribute segments across
that camera's sessions, including protected open/active files. Undelivered
events and protected files are never deleted to meet their byte limits, so they
can exceed the configured cap. Unrelated files and symlinks are not pruned.
Frame and crop image/metadata payloads have their separate budgets above.
PostgreSQL reuses freed pages and does not immediately shrink its files. Leave
storage headroom and monitor database/PVC free space.

`maintenance.retentionDays` and `maintenance.maxHistoryBytes` control database
history retention, with the byte budget applied per camera across sessions.
Each camera's `config.retention_days` and `max_output_bytes` control its files. The
per-camera job never scans or deletes global database history. Agree on one
database policy for all releases sharing the same database; use separate
databases when different history retention is required.

`<release>-db-gc` runs every five minutes. It abandons expired sessions
and removes expired or over-budget acknowledged history, preserving active track
state, pending jobs and unacknowledged events. It also prunes retained frames and
crops using persisted camera policies, including cameras without a running
worker. `<release>-<camera>-out-gc`
runs hourly, including when that camera never restarts. For an offline camera,
it briefly acquires ownership and exports abandoned outcomes, so cleanup does
not depend on another camera connection. A worker restarting during that short
lease may need to retry acquisition. Maintenance conservatively skips file
deletion while any camera event remains unacknowledged and protects open files
while a session is active. The running camera also prunes closed historical
segments approximately every minute while processing frames. Size budgets are
enforced at these cleanup intervals, not on every byte written. Monitor failed
maintenance Jobs.

## Validate capacity and recovery

Increase serving capacity based on measured backlog age before adding cameras.
Tracking FPS and attribute requests per second are separate measurements: the
attribute worker samples tracks and completes requests asynchronously. Camera
readiness does not establish attribute generation latency or accuracy.

The health JSON, Prometheus endpoint and thirty-second status logs include processed/dropped frames,
reconnects, pending batches, queued crop bytes, oldest batch age, and mean frame
time over a fixed 300-frame window. Queue aggregates refresh at most every
five seconds after processed frames; scrapes do not query PostgreSQL. Streaming does not retain lifetime sets of
track IDs or profiler samples. Supplied ByteTrack and BoT-SORT implementations
bound removed-track archives; validate memory behavior separately for custom
trackers.

Before production, run a CPU soak with representative cameras for at least
24 hours. Observe pod RSS, frame progress, queue age, database/PVC growth, and
maintenance completion. Interrupt the camera, model service and database, then
delete a camera pod during inference and verify fresh sessions and event replay.
Test competing owners and storage failures. Check that queues stay within their
caps and memory stabilizes after warmup. Test retention against aged fixtures
before relying on seven-day cleanup.

Chart contract tests render CPU, GPU and external-service configurations and
reject invalid values. Use server dry-run against the target cluster as well.
The real CPU integration harness installs a fixture camera, checks persisted
attributes and metadata, upgrades the release and checks recovery. Run it with
a tested image from this checkout:

```bash
uv run --no-sync python -m tests.e2e.helm_streaming --help
uv run --no-sync python -m tests.e2e.helm_capacity --help
```

The independent capacity scenario loops moving bundled video frames across
multiple camera workers. It waits for real attributes from every camera,
then measures processed FPS, dropped frames, completed attribute events and
backlog over the selected interval. Increase from two to four cameras with
identical image/resources to compare runs. See the
[E2E guide](https://github.com/mikel-brostrom/boxmot/blob/master/tests/e2e/README.md)
for commands, thresholds and recorded evidence. A short looping fixture is a
repeatable load test; it does not establish real-camera accuracy or production
capacity.

On GPU hardware verify that requested devices are available and both models
start. Cluster provisioning, managed database failover, network routes and the
monitoring stack remain operator responsibilities. Validate the chart's
optional ingress policies and ServiceMonitor against your CNI and Prometheus
configuration before production traffic.

## Command reference

::: mkdocs-click
    :module: boxmot_platform.engine.commands.stream
    :command: stream
    :prog_name: boxmot-platform stream
    :depth: 1
