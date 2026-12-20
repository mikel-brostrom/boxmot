# BoxMOT Helm deployment

The chart in `boxmot/` deploys continuous camera workers, their maintenance
Jobs and storage, with optional vLLM, PostgreSQL, a dashboard and MediaMTX relay. Follow the
[Kubernetes guide](../../../docs/integrations/kubernetes.md) for installation,
schema upgrades, camera ownership, outputs, and production preparation.

This chart and its services belong to the AGPL-3.0-or-later online platform;
the root [LICENSE](../../LICENSE) defines the component scope. Build platform
images from this repository. PyPI wheels and source distributions contain the
Apache-2.0 tracker library and local CLI only. The separate `boxmot-platform`
package owns camera workers and platform commands.

The chart requires an explicit BoxMOT image digest. It does not contain camera
URLs or database passwords; create the referenced Secrets separately.
For Minikube, copy the `platform/.env.example` to ignored `.env` and follow the
guide's [local Secret import](../../../docs/integrations/kubernetes.md#start-on-minikube).
The Minikube example selects individual keys from the resulting `boxmot-local` Secret.
See the [validation record](VALIDATION.md) for the local install/upgrade/recovery
results and remaining cloud/GPU checks.
Model API keys can use `cameraDefaults.secretEnv` and `vllm.secretEnv`; configure
the matching `api_key_env` in the client's full attribute configuration. See the
guide's complete example. Changing `vllm.model` also requires a matching client
profile and model revision.

The dashboard reads sampled frames, retained analysis crops and canonical
attribute events directly from PostgreSQL. It receives the database URL through
the configured Secret and uses read-only connections for evidence; camera services supply
live health and transient exact tracking frames independently of PostgreSQL.
Retained history remains accessible while a camera worker is
stopped. No camera source credentials or database URLs reach the browser.

Existing schema version 1–11 databases need the guide's explicit additive
upgrade to **schema version 12** before starting updated clients, even when
association is disabled. Stop every database client before upgrading, including
the dashboard, calibration worker and association service. Use a unique migration ID such as
`v12-001`; the chart does not run upgrade hooks. The upgrade
preserves PostgreSQL records and does not import previous filesystem preview
archives.

```bash
export CAMERA_IMAGE='your-registry/boxmot@sha256:YOUR_64_HEX_DIGEST'
helm lint platform/deploy/helm/boxmot -f platform/deploy/helm/examples/minikube.yaml \
  --set-string image="$CAMERA_IMAGE"
helm template boxmot platform/deploy/helm/boxmot --namespace boxmot-helm \
  -f platform/deploy/helm/examples/minikube.yaml --set-string image="$CAMERA_IMAGE"
```

Examples are overlays on the chart defaults:

| File | Purpose |
| --- | --- |
| `examples/minikube.yaml` | One CPU camera, local PostgreSQL, CPU vLLM and single-node storage. |
| `examples/aks.yaml` | Existing PostgreSQL and RWX output claim, with AKS model-cache storage. |
| `examples/eks.yaml` | Existing PostgreSQL and RWX output claim, with a provisioned EBS storage class. |
| `examples/gpu-vllm.yaml` | GPU model serving while camera tracking remains on CPU. |
| `examples/camera-registry.yaml` | Camera registration and a namespace-scoped workload controller. |
| `examples/recordings.yaml` | Shared source-image storage for folder uploads and recorded playback. |
| `examples/research.yaml` | Optional dataset registration, materialization, evaluation/tuning worker and MLflow integration. |
| `examples/materializations.yaml` | Read-only access to existing materialized builds and original datasets for recorded tracking. |
| `examples/monitor.yaml` | Monitor/Investigate dashboard with bounded sampled imagery. |
| `examples/oidc.yaml` | Optional OIDC sign-in for the dashboard and its APIs, using an existing identity provider. |
| `examples/live.yaml` | Independent live tracking frames, capture freshness controls and optional WebRTC relay. |
| `examples/calibration.yaml` | Floor calibration, validation and version activation. |
| `examples/incidents.yaml` | Camera zone dwell rules, retained trigger snapshots and incident acknowledgement. |
| `examples/association.yaml` | Separate cross-camera identity worker and bounded metadata publication. |
| `examples/retention.yaml` | Time and byte budgets for frames, exact analysis crops, JSONL exports and result history. |

The dashboard stays open by default. To require sign-in, configure
`dashboard.oidc` with the provider issuer, client ID, canonical HTTPS dashboard
origin and an existing client-secret Secret. Register exactly
`<publicUrl>/auth/callback` with the provider and route your HTTPS gateway to the
monitor ClusterIP service. The chart installs neither an identity provider nor
an Ingress. All admitted users have the same permissions; restrict application
membership at the provider. See [OIDC setup](../../../docs/integrations/kubernetes.md#optional-oidc-sign-in)
for the complete Helm and local configuration, session expiry and Secret rotation.
Authenticated WebRTC sessions are revoked on sign-out or session expiry; relay
teardown retries on failure and requires a reachable relay control endpoint.

`dashboard.live` enables in-memory exact tracking frames at up to 5 FPS and 640
pixels wide by default, expiring after two seconds. Each camera can override
`config.live`; `dashboard.preview` continues to control retained evidence only.
The monitor reads live frames directly from camera workers; it does not query
the archive for every live tile refresh. Camera groups and visible-tile
subscriptions bound browser work. Live FPS limits preview sampling independently
of detector/tracker throughput; increasing it does not allocate inference CPU.

For optional raw WebRTC video, enable `mediaRelay` in `examples/live.yaml`, create
its token Secret, and supply browser-reachable `additionalHosts`. The chart pins
MediaMTX 1.21.4 by its multi-platform image digest. Existing camera Secret URLs
are registered by their workers; no second camera map or source URLs enter Helm
values. The relay configuration containing credentials is generated into a
memory volume by an unprivileged init container. Only camera workers and the
monitor receive the relay token; same-origin signaling keeps it out of browsers.

The relay's API, RTSP and WHEP signaling Service stays ClusterIP. A separate
`<release>-media-udp` Service carries WebRTC media. Its `udpPort` must be reachable
at the addresses in `additionalHosts`; for NodePort, `nodePort` must equal
`udpPort` because that is the advertised ICE port. HTTP ingress or `kubectl
port-forward` alone does not provide this UDP path. Use a reachable NodePort,
UDP LoadBalancer or routed ClusterIP; configure network/firewall access explicitly.
The optional ingress NetworkPolicy admits camera API/RTSP, monitor signaling
and client UDP, without restricting relay egress to cameras. There is no bundled
TURN service. Raw video has no tracking overlays because a shared source-time
mapping is not available; exact overlays remain in the tracking view. The relay
does not generate lower-resolution renditions or transcode unsupported codecs.
See the [live viewing guide](../../../docs/integrations/kubernetes.md#live-viewing-and-capture-latency)
for codec, timing and capacity checks.

Camera registration is an opt-in alternative to Helm's `cameras` map. Layer
`examples/camera-registry.yaml` after the hardware/storage overlay and remove
every static camera entry (`camera-01: null` removes the default). Keep the
release/fullname to 24 characters or fewer. Existing Helm workloads are never
adopted; stop and retire them explicitly before switching ownership. The Cameras
workspace and registry API are open by default, with optional OIDC sign-in. The separate controller receives
a namespace-scoped Kubernetes service-account token. Its Role can get, create and
update Deployments, ConfigMaps, Services, PVCs and output-retention CronJobs, and
get/list Pods to verify that stopped recording workers have exited. It
cannot read/write Secrets, delete resources or manage cluster-wide objects.

Use **Cameras** to register an ID, name, location and an existing stream Secret's
name/key. New records start disabled; enabling tracking provisions the worker
and verifies the feed through its normal readiness and preview path. Source
credentials remain in Kubernetes Secrets. All cameras inherit the administrator's
`cameraDefaults` processing/storage profile. `cameraRegistry.computeProfiles`
overrides `resources` and `env` separately for `live`, `recording` and
`materialized` workers; each profile merges directly over `cameraDefaults`.
Empty profiles retain the shared defaults. The UI cannot submit pod
specifications. Keep `cameraDefaults.serviceAccount.create=false`, use dedicated
per-camera volumes (`existingClaim` empty), and change `secretRevision` after
rotating referenced Secrets. Display-name/location edits do not restart tracking.

The registry, workload status and an immutable scope-to-namespace/prefix binding
live in PostgreSQL. Retain the same scope, namespace and fullname across upgrades.
A PostgreSQL session lock permits one active controller per scope. The controller
refuses ownership conflicts and repairs drift after restart. Disabling a camera
scales its Deployment to zero and preserves evidence, output/model PVCs and
retention jobs. The **stopping** state remains until Kubernetes has observed zero
replicas. Removing or suspending the controller, or uninstalling its Helm release,
does not stop or delete the independently managed camera resources; disable and
verify cameras first. There is no registry camera deletion or automatic PVC
resizing in this version. Optional PodMonitor selection and PostgreSQL/model
NetworkPolicies include dynamic workers through the existing release labels.

For a later database upgrade with registry mode enabled:

1. Disable every registered camera and wait for **disabled**. Set
   `maintenance.suspend=true` while leaving the controller running; wait until
   its output CronJobs have reconciled to `spec.suspend=true`, and wait for active
   maintenance Jobs to finish. Verify these states with `kubectl`.
2. Set `cameraRegistry.suspend=true`, `dashboard.enabled=false`,
   `dashboard.calibration.enabled=false`, `dashboard.incidents.enabled=false`
   and `association.enabled=false`. Verify
   the controller, dashboard, association and camera pods have stopped, then back
   up PostgreSQL. Keep `cameraRegistry.enabled=true` and `cameras` empty.
3. Enable the explicit `migration` Job using a fresh ID, wait for success, then
   disable migration and restore the controller/dashboard/maintenance settings.
   Enable cameras individually after checking the registry and feed health.

The [calibration workspace](../../../docs/integrations/kubernetes.md#camera-calibration)
uses the same PostgreSQL database for captures, submitted versions and
activation history. The workspace and APIs are open by default, with optional OIDC sign-in.
`dashboard.calibration` controls availability and independent capture retention;
approved versions are activated through the UI without redeploying Helm.
Validation runs in a bounded monitor background worker, using
`dashboard.resources`.

The [Analytics and Incidents workspaces](../../../docs/integrations/kubernetes.md#incident-rules-and-analytics)
use `dashboard.incidents` to enable direct access to per-camera rules, counts and acknowledgements.
Enable worker
evaluation with `cameraDefaults.config.incidents.enabled` and retained previews
for drawing camera regions and lines, as in `examples/incidents.yaml`. Rules use
observed bounding-box centroids for count-only regions, dwell, entry/exit, directional line crossing
and sustained occupancy thresholds. Live counts, dwell statistics and the
60-second activity heatmap are exposed through camera health; tracking gaps and
reconnects reset their observation interval. Each event
stores a trigger JPEG and metadata in PostgreSQL under independent per-camera
age, event-count and payload-byte limits. Acknowledgement does not extend those
limits. This milestone provides an inbox and snapshots, without video clips or
webhook delivery.

The [association service](../../../docs/integrations/kubernetes.md#cross-camera-association)
uses active calibration groups and the same database to link camera-local person
tracks. It runs in its own CPU pod; each camera retains its detector and local
tracker. Publication has independent sampling and bounded queues, so sampled
frame retention does not control identity exchange. Configure timing corrections
at `cameras.<id>.config.association`, with shared defaults in
`association.publisher`. `association.config` controls matching, lag and retained
assignment budgets. No additional Secret is needed. The worker waits when no
group has an active calibration. Calibrate and measure timing before relying on
global identities; decoder receipt timestamps are not camera exposure timestamps.

Retention belongs in Helm values; `.env` supplies the referenced Secrets only.
The retention overlay enables the dashboard archive and removes the oldest
eligible data when either its age or size budget is reached. PostgreSQL stores
per-camera image policies so database maintenance also cleans stopped cameras.
Sampled full frames use a bounded background queue; successful attribute results
and their exact input crops commit in one database transaction, subject to
immediate retention eviction. Event history and image evidence have independent
lifetimes. Active files and undelivered events remain protected; leave storage
headroom for those, queued inference crops, indexes and WAL. Byte limits measure
payloads rather than physical database or PVC allocation.

Size PostgreSQL for image storage and dashboard queries too. An eight-camera
synthetic run at five sampled frames per second each exhausted a 256 MiB
database container limit. The Minikube example now requests 256 MiB and permits
512 MiB; the [trial record](../kubernetes/VALIDATION.md) records the follow-up.
Measure your workload before choosing production resources.

Registry-managed recordings share a bounded processing queue, including runs
that reuse cached detections and embeddings. `cameraRegistry.maxConcurrentRecordings`
defaults to `1` and accepts `1`–`64`. Live cameras are independent of this queue.
Requests enter in submission order; renaming a camera does not reorder them.
Completed, failed or interrupted recording workers scale to zero; source images,
saved tracks and retained evidence remain available for playback. The controller waits for
the previous Pods to exit before reusing a recording slot. This is a fixed
concurrency cap, not automatic capacity detection or CPU pinning. Lowering the
limit allows already-admitted work to finish and blocks new admissions until
capacity becomes available. Failed/interrupted runs require an explicit retry.

The Minikube overlay supplies these registry compute budgets:

| Profile | CPU request / limit | OMP / MKL threads |
| --- | --- | --- |
| Live camera | 2 / 3 | 2 |
| Recording inference | 2 / 2 | 2 |
| Cached materialization | 1 / 1 | 1 |

These profiles apply only with registry mode enabled; static `cameras` keep their
existing budgets. Reserve enough node capacity for the live requests, one admitted
recording, the dashboard, database and any attribute-model service. Kubernetes CPU
requests reserve scheduling capacity and limits bound CPU consumption; the queue
does not preempt existing work or provide dedicated cores. A cached profile is
selected from a verified materialization binding, not a browser-supplied setting.

Camera workers default `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
`OPENBLAS_NUM_THREADS` to `"1"` through `cameraDefaults.env`. These control
math-library parallelism, independently of Kubernetes CPU requests and limits.
Benchmark tracking throughput, receipt-to-result latency and CPU throttling
under the actual Pod CPU quota before increasing them. Change
`cameraDefaults.env` for shared defaults, `cameraRegistry.computeProfiles.<profile>.env`
for registered workloads, or `cameras.<id>.env` for an individual static camera.
Keep the values quoted as strings. Increasing thread counts does not allocate more CPU; adjust resource
requests and limits separately when the node has capacity.

Local dashboard browser tests require an isolated PostgreSQL database through
`BOXMOT_TEST_POSTGRES_URL`. From `platform/frontend/monitor`, run
`BOXMOT_MONITOR_TEST_PORT=8091 npm run test:browser` to avoid a dashboard already
using port 8090. The [development instructions](../../../docs/integrations/kubernetes.md#dashboard-workflows)
include setup and the synthetic fixture's cleanup behavior.

Cloud examples require operator-provisioned Secrets, storage, node pools,
networking and images. They do not create an AKS/EKS cluster or managed database.
Review the comments before using them. Keep the selected chart version, image
digests, model revision and environment values together in version control.

`values.schema.json` validates the values structure; template checks reject
incompatible dependency, migration and camera settings. Tests additionally
render multiple cameras, CPU/GPU combinations, external services and upgrades.

Optional ingress NetworkPolicies restrict the bundled database and model server.
Enabling OIDC also adds a camera-worker ingress policy permitting the monitor,
independently of `networkPolicy.enabled`. It requires an enforcing CNI. Use
`networkPolicy.additionalCameraIngress` only for trusted peers: access to the
metrics port also permits worker live-frame endpoints. Keep worker, inference,
database and relay-control endpoints private; OIDC covers the monitor gateway.
The optional vLLM ServiceMonitor requires an existing Prometheus Operator CRD
and appropriate scraper access. Neither feature provisions the cluster's
networking or monitoring stack.
