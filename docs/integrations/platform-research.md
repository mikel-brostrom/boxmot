# Research workspace

The optional **Research** menu connects uploaded recordings to BoxMOT's
materialization, evaluation and tuning APIs. It is disabled by default. Camera
workers and the core `boxmot` package do not depend on it or on MLflow.

## Workflow

1. Import an image sequence or full MOT17 folder through **Cameras → Load folder**.
   Register the recordings; they can remain stopped.
2. Open **Research → Datasets**. Name the dataset, choose recordings, assign
   sequence names and `train`, `val` or `test` splits, and optionally select a
   folder containing each sequence's `gt/gt.txt`.
3. Open **Materializations**. Choose a dataset version, split and authored
   experiment, then create cached detections and embeddings. Identical successful
   requests reuse the existing build.
4. Open **Experiments**. Select a completed materialization and tracker, then
   evaluate it or run a bounded tuning search. Evaluation and tuning require
   ground truth. Tuning accepts `train` or `val`, never the held-out `test` split.
5. Review progress, metrics and errors in the platform. Cancel queued or running
   work from its job row. If MLflow is configured, **Open in MLflow** opens the
   detailed run in its own UI.
6. Save a successful experiment as a named processing profile. Profiles retain
   versioned settings and run provenance for review and reuse. Saving one does
   not apply it to a camera; production rollout remains a separate decision.

Dataset IDs cover frame contents, source timing, annotations and split assignments.
Changing those inputs registers a new immutable version. Frames are hardlinked
on the recordings volume, so dataset registration does not copy video bytes.
Ground truth is validated as MOT pedestrian annotations, including frame ranges,
unique track/frame pairs, finite geometry, classes and visibility. Missing
annotations differ from an explicitly empty annotation file.

The default authored experiment is `mot17/ablation-yolox-lmbn`, including its
detector, ReID and inference settings. Administrators control the permitted
experiment catalog. Users cannot submit arbitrary configuration paths or change
the worker's resource budget. Cache compatibility is checked by the core APIs.

## Enable with Helm

Build the separate CPU research image with the repository's locked dependencies:

```bash
docker build -f platform/docker/Dockerfile --target research-cpu -t YOUR_RESEARCH_IMAGE .
```

Use the [research values example](https://github.com/mikel-brostrom/boxmot/blob/master/platform/deploy/helm/examples/research.yaml)
alongside the camera-registry and recording-upload values, and set
`research.image` to the pushed image's immutable digest. The monitor image must
also contain the Research API and UI from the same revision.

```yaml
research:
  enabled: true
  image: YOUR_REGISTRY/boxmot-research@sha256:YOUR_DIGEST
  config:
    inference_threads: 2
    max_trials: 20
    job_timeout_seconds: 3600
  resources:
    requests: {cpu: "1", memory: 1Gi}
    limits: {cpu: "2", memory: 4Gi}
```

One independent worker claims one research job per registry scope. Kubernetes
reserves its CPU/memory separately from cameras; native inference thread counts
are bounded. A job runs in a child process group, so cancellation and deadlines
also stop its subprocesses. Restarted workers mark abandoned jobs interrupted;
users explicitly create a retry. The worker does not scale camera deployments.

Research creates its own additive PostgreSQL schema, `boxmot_research`, through
an idempotent init container. It does not migrate or replace camera tables.
For deployment without Helm, use the same monitor YAML configuration:

```bash
boxmot-platform research init --config monitor.yaml
boxmot-platform research worker --config monitor.yaml
boxmot-platform research health --config monitor.yaml
```

Mount the recordings volume read/write in the monitor and research worker.
Use `ReadWriteMany` across nodes, or keep these workloads on the same node with
`ReadWriteOnce`. Research manifests, cached builds, model downloads, logs and
result files live under `/recordings/.research/<registry-scope>/`. Back up this
directory together with the research database. Dataset/job/trial limits and
the total artifact budget bound retained research work; storage is not silently
deleted when a budget is reached. Administrative archival is required to free it.

## Optional MLflow

MLflow provides a separate UI for comparing runs, parameters, metrics, dataset
lineage and artifacts. BoxMOT retains the canonical recording and dataset
versions; MLflow receives their manifest and content identity, run settings,
metrics, trial summaries and bounded result artifacts. It does not become the
camera database or store a second copy of the images.

For a managed MLflow service:

```yaml
research:
  mlflow:
    trackingUri: https://mlflow.internal.example
    publicUrl: https://mlflow.example
    experimentName: boxmot-research
    tokenSecret: {name: mlflow-access, key: token}
```

The tracking server must support proxied artifact uploads (`--serve-artifacts`).
Keep credentials in the selected Kubernetes Secret. The integration uses HTTP
APIs and does not add the MLflow SDK to camera workers or the core package.
If the server is unavailable, processing results remain in BoxMOT and the worker
retries pending MLflow synchronization without rerunning the experiment.

For local use, the chart can deploy an optional, pinned MLflow server with a
retained SQLite/artifact PVC:

```yaml
research:
  mlflow:
    publicUrl: http://127.0.0.1:5000
    server:
      enabled: true
```

```bash
kubectl port-forward service/RELEASE-mlflow 5000:5000
```

The bundled server is a private ClusterIP service for local use. Platform OIDC
does not sign users into a separate MLflow server. For shared production use,
configure MLflow's own authentication and durable database/object storage.
See the [official hosting guide](https://mlflow.org/docs/latest/self-hosting/)
and [artifact storage documentation](https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/).

This first workspace supports MOT image sequences and AABB pedestrian trackers.
It does not train detector/ReID weights, implement a general dataset annotation
tool, or automatically promote research settings to production cameras.
