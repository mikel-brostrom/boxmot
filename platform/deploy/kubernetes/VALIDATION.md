# Local validation

> Access update (2026-12-11): enabled platform workspaces and APIs now open directly
> without operator tokens. Authentication checks below describe historical deployments.

The newer [Helm validation record](../helm/VALIDATION.md) covers chart rendering,
an isolated installation and upgrade, recovery, and persistent-volume retention.

## Camera groups — 2026-11-24

**Deployed to the local trial at revision 13.** The image is
`boxmot/boxmot@sha256:4748a43b76d7892fdcf834a00ed514f909e1d491a2418fc5d723e232088f9f80`.
Release `boxmot-ui` in context `boxmot-local`, namespace `boxmot-ui-trial`, completed
an image-only upgrade at 14:56 CET. This change reuses existing PostgreSQL groups
and schema version 5, with no migration, Helm setting or `.env` variable. Existing
group membership, captures and independent calibration versions remain the source
of truth.

Monitor and Investigate share **All cameras**, named groups and **Ungrouped
cameras** choices. The selected scope limits camera views and retained evidence;
changing groups resets the previous object, playback and search state. Search
applies group membership on the server before limiting results. Unknown groups
fail closed, and only groups wholly inside the monitor's configured camera set
are visible. Ungrouped cameras are configured cameras outside those visible groups.
Read-only group metadata does not require a calibration token; calibration details
and mutations retain operator authentication. **Calibrate group** opens the chosen
group after unlocking the workspace.

The isolated PostgreSQL API selection initially returned **49 passed, 1 failed**,
including all 32 existing API cases. The new outage case exposed HTTP 400 instead
of 503; after correcting that translation, all **18 camera-group cases passed**.
Commands loaded disposable database credentials through the subprocess environment:

```bash
.venv/bin/python -m pytest tests/unit/engine/streaming/test_camera_groups_api.py tests/unit/engine/streaming/test_monitor.py tests/unit/engine/streaming/test_calibration_api.py tests/unit/engine/streaming/test_association_api.py -q
.venv/bin/python -m pytest tests/unit/engine/streaming/test_camera_groups_api.py -q
```

All five frontend test files passed, and
`npm --prefix platform/frontend/monitor run build` generated `index-Csi1LlEb.js` and
`index-B_lO5BoT.css`. All **12 browser flows passed** in 1.4 minutes: the nine
existing monitor/calibration/association flows and three group flows. The wrapper
below supplied the isolated fixture database and port 8091:

```bash
.venv/bin/python runs/camera-groups-20261124/run_checks.py browser platform/frontend/monitor/node_modules/.bin/playwright test --config platform/frontend/monitor/playwright.config.ts
```

Reviewed desktop and 760-pixel screenshots are saved as `groups-desktop.png` and
`groups-mobile.png` under ignored `runs/camera-groups-20261124/`. Ruff and whitespace
checks passed. The image passed offline smoke checks as UID 10001 for schema 5,
the group reader and packaged assets. Two disposable databases, roles and credential
files were removed and their temporary database tunnel stopped.

Monitor, association and PostgreSQL were ready at 1/1. Both camera workers were
initialized but offline after the previously announced host publisher expired at
14:55:52 CET; retained frames remained viewable. The UI forward at
`http://localhost:8090` was restored. Standalone live API checks returned existing
group `123`, its two cameras and four observations; public group metadata matched
the operator-protected group list. Blank/unknown group filters returned 400,
unauthenticated calibration access returned 401, and schema remained version 5.
The deployed browser preserved group scope between Monitor and Investigate with
zero JavaScript errors.

**Observed limit:** during simultaneous live API and browser verification, two
retained-object search queries with source-time attribute joins reached the existing
three-second PostgreSQL statement timeout, returning HTTP 503. Group metadata was
unaffected; subsequent standalone search passed. A CPU cause was not established,
and timeout, resource and source settings were unchanged. Evidence is recorded in
`runs/camera-groups-20261124/search-timeout-diagnosis.json`; this run does not establish
reliable search latency under concurrent dashboard use.

## Cross-camera association — 2026-11-24

**Deployed to the local trial at revision 12.** The image is
`boxmot/boxmot@sha256:6173ee42928977a67d1f39f77715e9f3b1fc1d2ae5e39aaf04fdfdd55a2c92d0`.
It passed an offline smoke check as UID/GID 10001. Release `boxmot-ui`, context
`boxmot-local`, namespace `boxmot-ui-trial`, was quiesced at revision 10, explicitly
migrated from PostgreSQL schema 4 to 5 at revision 11, then resumed at 12.

The protected 2,820,643-byte backup was restored and verified before migration;
its hash and counts are in `backup-verification.json`. It contains 6 runs, 18 tracks,
38 events, 10 counters, 2 camera leases, 125 frames, 10 retained crops, 2 archive
policies and the existing calibration group with 2 captures; other tables were
empty. All 14 existing table counts matched after migration; the five new tables
were empty before resume. The disposable restore database was removed.

All five deployments passed readiness checks. Both camera frame counters advanced;
publishers had zero failures and no pending metadata. The existing 10 FPS webcam
publisher was restored for this bounded trial, expiring at **14:55:52 CET**.
The UI at `http://localhost:8090` rendered current assets and images without JavaScript
errors. Read-only API checks retrieved frames from both cameras and counted 10 crops.
Calibration returned 401 without the operator token and the existing group with it.
Association is ready with zero failures and reports **Awaiting calibration** because
the group has no active version. Four test databases, roles and credential files,
plus their database tunnel, were removed; the live UI forward remains available.

Camera pods retain their detector and local tracker. A separate CPU worker consumes
bounded PostgreSQL metadata queues and persists global IDs beside local IDs using
active calibrations. Atomic acknowledgement, ownership fencing, replay, recovery,
calibration epochs and time/row/byte retention were exercised. The UI shows status
and retained linked tracks, including offline or expired frames; preview is independent.

### Metadata load measurements

The [harness](../../../tests/benchmarks/association.py) used seeded, separated synthetic
people, three-centimetre spatial noise and five-millisecond clock jitter. Cases
cover four authored seconds at five updates per second per camera. Publications
run concurrently per time step; the worker drains each batch before the next step.
These are **accelerated metadata batch measurements**, not video FPS or sustained
streams. Replay uses `reorder_delay_s=0`, `max_lag_s=3600`, retries and a worker/state
restart in every case.

The host client used a kubectl database tunnel. The in-cluster Job used the same
image and database, with a 1 CPU/512 MiB limit and 100m CPU/128 MiB requests;
PostgreSQL was limited to 500m CPU/512 MiB. Installed code and mounted harness
hashes matched the host. Latencies are p95 milliseconds per complete camera batch.

| Cameras | People per camera | Algorithm only, host | PostgreSQL, host tunnel | PostgreSQL, in cluster |
| --- | --- | --- | --- | --- |
| 2 | 10 | 2.24 | 123.91 | 54.91 |
| 2 | 50 | 8.26 | 123.21 | 83.37 |
| 8 | 10 | 6.24 | 216.76 | 153.67 |
| 8 | 50 | 45.42 | 312.33 | 201.94 |
| 16 | 10 | 22.65 | 827.87 | Not tested |
| 16 | 50 | 138.95 | 1849.14 | Not tested |

All six host cases and four cluster cases produced the authored identities with
zero false merges, fragmented people or same-camera conflicts. PostgreSQL queues
drained with no publication drops or stale observations. The cluster run covered
400 camera observations and 12,000 track observations, including 84 duplicate
replays and four restarts. Client RSS was 96.6 MB. The eight-camera/fifty-person
cluster case narrowly exceeded the 200 ms batch budget at five updates per second.
Client placement and CPU limits differed, so improvement cannot be attributed
solely to removing the tunnel.

The runs exclude capture, detector/local tracking, ReID/VLM inference, JPEG archival,
browser rendering and physical calibration accuracy. Appearance embeddings have a
synthetic pipeline test, without real-model performance measurement. These runs
establish neither production capacity nor retention soak results. Reproduce with a
disposable `boxmot_association_*` database in `BOXMOT_ATTRIBUTES_DATABASE_URL`:

```bash
.venv/bin/python -m tests.benchmarks.association --mode algorithm --seconds 4 --output algorithm-benchmark.json
.venv/bin/python -m tests.benchmarks.association --mode postgres --seconds 4 --output postgres-benchmark.json
# Cluster Job uses the latter command with --cameras 2,8 and the image above.
```

### Focused verification

Python checks used isolated PostgreSQL databases with required database tests.
These commands passed; overlapping selections must not be summed into a unique total:

```bash
# 221 passed: publication, gateway/archive, health/configuration and CLI callers.
.venv/bin/python -m pytest tests/unit/engine/streaming/test_association_api.py tests/unit/engine/streaming/test_association_publisher.py tests/unit/engine/streaming/test_preview.py tests/unit/engine/streaming/test_monitor.py tests/unit/engine/streaming/test_health_config.py tests/unit/engine/test_cli_v24.py -q
# 14 passed after the publisher ownership-loss fix; final API scope selection: 3 passed.
.venv/bin/python -m pytest tests/unit/engine/streaming/test_association_publisher.py -q
.venv/bin/python -m pytest tests/unit/engine/streaming/test_association_api.py -q
# 37 passed in parallel before the third API case was added.
.venv/bin/python -m pytest tests/unit/engine/association/test_store.py tests/unit/engine/streaming/test_association_api.py tests/unit/engine/streaming/test_association_publisher.py -n 4 --dist worksteal -q
# 39 passed: matching and calibrated projection contracts.
.venv/bin/python -m pytest tests/unit/association/test_engine.py tests/unit/engine/calibration/test_site_geometry.py -q
# 2 passed: association service supervision; 44 passed: workflow/embedding contracts.
.venv/bin/python -m pytest tests/unit/engine/association/test_runtime.py -q
.venv/bin/python -m pytest tests/unit/engine/test_tracking_workflow_live_reid.py tests/unit/engine/test_workflow_keyword_api.py -q
# 14 association Helm cases passed; complete chart rendering contract also passed.
PATH=/tmp/boxmot-ui-helm/linux-amd64:$PATH .venv/bin/python -m pytest tests/unit/engine/streaming/test_helm_configs.py -q -k association
PATH=/tmp/boxmot-ui-helm/linux-amd64:$PATH .venv/bin/python -m tests.ci.helm_contract
```

All 38 streaming/migration cases passed in
`.venv/bin/python -m pytest tests/unit/engine/association/test_store.py tests/unit/attributes/test_streams.py -q`;
that initial mixed run had a storage timing-test failure. Corrected assumptions
about immediate lock release and short wall-clock reorder windows passed focused
reruns; the final parallel selection covered all 21 storage cases. Camera reconnect
and SIGTERM smoke tests passed. Database-wide test policies use a PostgreSQL session
lock. TypeScript/Vite, four frontend test files and nine browser scenarios passed:
five monitor, two calibration and two association flows. Loaded calibration tests
initially exceeded a five-second refresh wait; they now await activation/invalidation
HTTP responses before checking state. Strict MkDocs passed; later prose edits
passed whitespace review.

**Limits:** this version associates person-class axis-aligned boxes on a calibrated
flat floor. Timing offsets estimate decoder delay; they do not synchronize camera
exposures. Published global identities are not merged when independently assigned
tracks later enter overlap. Calibration changes start a new association namespace.
Real-camera accuracy, crowded crossings and continuous video throughput remain
unmeasured. No calibration or identity results were fabricated in the live trial.
Sanitized benchmark reports, source hashes and reviewed desktop/mobile screenshots
are under ignored `runs/association-platform-20261124/`.

## Platform calibration — 2026-11-24

**Implemented and deployed to the local trial.** The `boxmot-ui` release in
context `boxmot-local`, namespace `boxmot-ui-trial`, reached revision **9** with
image `boxmot/boxmot@sha256:f3ac21097f35e949c7fa03679786fec6220b8d8732e4f7f393fb70c9a9fd7861`.
The dashboard at `http://localhost:8090` now includes an authenticated Calibration
workspace. This section supersedes the schema version in the consolidation
record below; all observation and calibration data share PostgreSQL schema
`boxmot_attributes:4`.

The first version supports camera groups, retained-frame captures or JPEG upload,
manual floor landmarks, imported pinhole lens parameters, a valid floor region,
independent check points, immutable submitted versions, atomic group activation,
rollback, invalidation and JSON export. The monitor runs a bounded background
validation worker; queued work survives restarts. Unsaved editor changes remain
in browser memory until submission. Cross-camera identity association,
automatic board-based lens calibration and clock synchronization are not
implemented by this change.

The trial uses a Kubernetes Secret for the operator token. Unauthenticated
calibration reads and writes return HTTP 401; the public status endpoint only
reports whether calibration is enabled. The browser keeps the token in memory.
The [calibration overlay](../helm/examples/calibration.yaml) sets capture retention
to 24 hours and 64 MiB of JPEG payloads per group. Captures may expire while
versions, fitted geometry and activation history remain available. Scheduled
database maintenance also removes expired captures when the monitor is stopped.

### Data preservation and live checks

All trial clients and maintenance schedules were stopped before upgrading.
The backup guard initially refused to proceed while a client was disconnecting;
after confirming zero sessions, a protected 32,529,976-byte PostgreSQL backup
was restored into a disposable database and checked successfully. The explicit
version 3 → 4 upgrade preserved every existing table count: four runs, sixteen
tracks, thirty-four events, eight counters, two camera leases, 1,648 sampled
frames, ten retained crops and two archive policies. Queued jobs/crops remained
empty, and the four new calibration tables started empty.

The rebuilt wheel includes the calibration backend and final frontend assets.
Its image passed an import/schema/asset smoke check as UID/GID 10001 with
networking disabled. The live dashboard serves the matching built index,
accepts the operator token, rejects unauthenticated calibration requests and
can still read camera evidence. Both camera feeds reported offline at the final
check; retained-frame counts were 817 and 831. No real camera calibration was
fabricated or activated. Physical accuracy requires measured landmarks from
the actual installation.

### Focused verification

The following Python checks ran from the repository root. Database tests used
three isolated PostgreSQL databases with `BOXMOT_REQUIRE_POSTGRES_TESTS=1`;
their databases, roles, temporary credential files and database tunnel were
removed after testing.

```bash
# 17 passed: fitting, held-out errors, lens correction and invalid geometry.
.venv/bin/python -m pytest tests/unit/engine/calibration/test_site_geometry.py -q

# 29 passed together, then the 14 calibration tests passed after the outage-response fix.
.venv/bin/python -m pytest tests/unit/engine/streaming/test_calibration_api.py tests/unit/engine/streaming/test_monitor.py -q
.venv/bin/python -m pytest tests/unit/engine/streaming/test_calibration_api.py -q

# 56 passed: existing preview, maintenance and schema contracts.
.venv/bin/python -m pytest tests/unit/engine/streaming/test_preview.py tests/unit/attributes/test_streams.py -q

# PostgreSQL selections passed 15, 4 and 3 cases respectively; these overlap.
.venv/bin/python -m pytest tests/unit/engine/calibration/test_site_store.py tests/unit/attributes/test_streams.py -q -k 'site_store or additive_upgrade or upgrade_timeout'
.venv/bin/python -m pytest tests/unit/engine/calibration/test_site_store.py -q -k 'rotated_exif or disjoint_monitor or maintenance_purges or group_activation'
.venv/bin/python -m pytest tests/unit/engine/calibration/test_site_store.py tests/unit/attributes/test_streams.py -q -k 'persisted_job_queue or jpeg_header_bound or (additive_upgrade and 3)'

# 16 passed, plus the complete Helm rendering contract.
PATH=/tmp/boxmot-ui-helm/linux-amd64:$PATH .venv/bin/python -m pytest tests/unit/engine/streaming/test_helm_configs.py -q
PATH=/tmp/boxmot-ui-helm/linux-amd64:$PATH .venv/bin/python -m tests.ci.helm_contract

.venv/bin/python -m boxmot_platform.engine.cli monitor --help
```

TypeScript/Vite and four frontend test files passed. All seven browser flows
were verified across full and targeted runs: five existing Monitor/Investigate
flows, the complete two-camera calibration/activation/rollback/export flow,
and offline JPEG upload with source-resolution and lens import. Initial new
browser tests failed on overly strict pointer rounding and a controlled-textarea
selector; corrected targeted checks passed. Desktop and 390-pixel layouts were
inspected. Live operator unlock/lock was also checked without writing calibration
data. Ruff, formatting and whitespace checks passed. The strict documentation
build passed before final prose-only validation notes.

Sanitized reports, the protected backup and deployment values are under ignored
`runs/calibration-platform-20261124/`; browser details and synthetic screenshots
are under `runs/calibration-ui-20261124/`. These checks validate the workflow and
data contracts, not real-camera calibration accuracy or production throughput.

## PostgreSQL consolidation and load measurement — 2026-11-24

**Deployed to the local trial.** This section supersedes the SQLite storage and
undeployed-retention descriptions in the historical checks below. Sampled frames,
exact successful-analysis crops and canonical attribute history now share
PostgreSQL schema `boxmot_attributes:3`. The dashboard reads PostgreSQL directly,
including when camera workers are stopped. Result insertion, retained crop
insertion and queued-job removal commit atomically; sampled frames still use a
bounded asynchronous queue and can be dropped under load. Database maintenance
also enforces persisted frame/crop policies for offline cameras.

### Measured load

The [reproducible harness](../../../tests/benchmarks/monitor_storage.py) exercised
Python ByteTrack with twenty synthetic detections and ten offered updates per
second per camera, 640 × 480 JPEGs, one real attribute-spool completion per
second per camera and five direct archive reads per second per camera. Model
responses were deterministic fixtures. Each normal/pressure run had five seconds
of warmup followed by sixty measured seconds; retention runs used twenty
measured seconds with deliberately small time/count/byte limits.

These are the final indexed PostgreSQL results. FPS describes stored sampled
frames, not detector or camera throughput. Latencies are p95 in milliseconds.

| Scenario | DB memory limit | Stored FPS, total (per camera) | Frame drops | Frame write | Frame read | Search | Atomic crop/result completion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 cameras, 1 FPS sampling cap each | 256 MiB | 1.90 (0.95) | 0 | 73.3 | 44.2 | 48.2 | 110.2 |
| 8 cameras, 5 FPS sampling cap each | 512 MiB | 26.62 (3.33) | 272 | 386.9 | 151.9 | 289.5 | 640.7 |

Sampled-frame submission p95 was 0.93 ms and 11.55 ms respectively. Both runs
drained successfully with no reported operation errors. Across all eight
successful baseline/final runs, retained counts and bytes stayed within the
configured limits and 724 exact crop JPEG byte comparisons passed.

The first final-code eight-camera attempt **failed**: PostgreSQL exceeded its
256 MiB container limit and was OOMKilled at `2026-11-24T11:55:40Z`. Its connection
failed during the final snapshot, so it has no complete result metrics. Increasing
only the database memory request/limit from 128/256 MiB to 256/512 MiB allowed the
retry above to complete. The replacement pod recorded a 257.0 MiB memory peak,
zero OOM events and zero restarts. These counters cover that pod's lifetime,
including setup; CPU remained limited to 500 millicores. The
[Minikube overlay](../helm/examples/minikube.yaml) now uses the measured larger
memory allocation.

The initial SQLite/PostgreSQL comparison stored 1.90/1.90 FPS with no drops at
two cameras. At eight cameras it stored 18.97/20.90 FPS, with 598/544 drops and
375/278 ms frame-read p95. Those initial runs preceded the history-index fix.
The [full sanitized report](../../../tests/benchmarks/results/monitor-storage-20261124.json)
records the initial results, final reruns, failed attempt, source hashes,
retention checks and resource measurements.

A separate [long-history probe](../../../tests/benchmarks/results/monitor-history-20261124.json)
used 120 retained frames, twenty tracks and 1,000 canonical results per track
(20,000 results, 9.90 MiB of payloads). Before adding a source-time expression
index, all five broad-search requests hit the database's three-second statement
timeout. With the index, all five succeeded: search median/p95 was 164/178 ms,
frame-read median/p95 12.9/13.1 ms, and track-history median/p95 32.7/46.5 ms.
The index preserves the rule that a frame only shows attribute evidence from
its own camera/session/generation/track and no later than that frame's source time.

**Scope:** all camera clients ran in one Python process on the host and reached
Minikube PostgreSQL 17.12 through a port-forward. This does not represent eight
independent worker pods. Viewer measurements exclude HTTP serialization and
browser rendering; camera capture, detector, ReID and VLM inference were excluded.
Existing workloads, including the VLM server, remained running and competed for
memory. Host swapping and available RAM varied substantially between runs, so
the later improvement cannot be attributed solely to the index or memory limit.
SQLite result acknowledgement also preceded asynchronous crop archival, whereas
PostgreSQL completion includes the durable crop transaction. These single runs
are not a production capacity or seven-day retention soak test.

Start this local deployment at **one sampled frame per second per camera**.
Eight cameras at a five-FPS cap were not sustained. Policy remains in Helm and
credentials/source URLs in `.env`. The applied retention overlay limits each
camera to one hour/128 MiB/3,600 sampled frames, one day/128 MiB of successful
analysis crops, seven days/64 MiB of event payloads and seven days/512 MiB of
JSONL exports. Byte budgets are logical payload limits: PostgreSQL tables,
indexes, WAL and queued jobs require additional capacity. The trial's 1 GiB
database PVC is not a production sizing recommendation.

To reproduce a scenario, provide `BOXMOT_BENCH_DATABASE_URL` for a disposable
database whose name starts with `boxmot_bench_`, then run from the repository root:

```bash
uv run --no-sync python -m tests.benchmarks.monitor_storage \
  --backend postgres --scenario normal --duration 60 --warmup 5 \
  --output runs/monitor-storage-normal.json
```

Use `--scenario pressure` or `--scenario retention` for the other workloads.
Keep the database isolated from camera data. Raw local reports and the captured
SQLite baseline are under ignored `runs/monitor-storage-benchmark/`; the history
probe is under `runs/postgres-history-probe-20261124/`.

### Deployment and data preservation

The `boxmot-ui` release in context `boxmot-local`, namespace `boxmot-ui-trial`,
reached Helm revision **5**, using image
`boxmot/boxmot@sha256:eb2abd104c2ac326c4a26d6409569744e01949a3836eca8a639f425aeff6651a`.
Camera workers, the dashboard and scheduled maintenance were stopped before
schema migration. A protected PostgreSQL backup was restored into a disposable
database and its schema/counts verified before the actual version 2 → 3 upgrade.
The upgrade preserved two runs, eight tracks and twenty canonical events.

A one-time import preserved **415 existing frames**: 209 for `webcam-01` and 206
for `webcam-02`. Every JPEG, overlay metadata record, original timestamp and
identity was checked against the source snapshots. The SQLite event copies
matched the existing canonical PostgreSQL records. No retained crops existed in
the old camera archives, so none were fabricated during import. The old SQLite
archives and temporary camera-image snapshots were removed after verification.

With both worker Deployments still scaled to zero, the deployed dashboard API
returned each camera's imported JPEGs with matching overlays, searchable tracks
and attribute history. This verified that playback no longer depends on worker
availability. Both workers were then restored, initialized and acquired their
leases. Their feeds remain offline because the earlier scheduled webcam
publisher ended at **12:14:03 CET**; it was not restarted. Accordingly, the
workers' liveness checks pass but readiness awaits fresh camera frames. No live
camera FPS was measured during this rollout.

The UI remains available at **<http://localhost:8090>**. Imported frames retain
their original timestamps and naturally expire under the one-hour policy;
their visibility is not extended by migration. The deployed maintenance Job
`boxmot-ui-db-gc-v3-check` completed at `2026-11-24T12:05:51Z`. Isolated test
databases/roles, temporary credentials and the database test tunnel were removed;
the UI tunnel remains running. The original `boxmot-streams` namespace was not
changed. Local backup verification, import verification, offline API checks,
resource evidence and rollout records are under ignored
`runs/postgres-consolidation-20261124/`.

### Validation commands

Python execution used 3.11 with the existing CPU environment and isolated
PostgreSQL databases. The commands below ran from the repository root; reruns
overlap earlier selections and should not be added as distinct test coverage.

```bash
# 73 passed: schema, atomic evidence, spool and session integration.
.venv/bin/python -m pytest tests/unit/attributes/test_evidence_callback.py \
  tests/unit/attributes/test_streams.py tests/unit/attributes/test_spool.py \
  tests/unit/attributes/test_session.py -q

# After bounding individual retained images: 4 passed, 7 deselected.
.venv/bin/python -m pytest tests/unit/attributes/test_evidence_callback.py \
  -q -k 'success_commits or crop_size_retention or oversized_evidence'

# Final migration/source-time index: 4 passed, 32 deselected.
.venv/bin/python -m pytest tests/unit/attributes/test_streams.py \
  -q -k 'additive_upgrade or source_time_lookup or upgrade_timeout'

# Final reader/writer: 19 passed, including concurrent cleanup snapshots.
.venv/bin/python -m pytest tests/unit/engine/streaming/test_preview.py -q

# Gateway and Helm unit contracts: 22 passed.
UV_CACHE_DIR=/tmp/boxmot-ui-uv-cache PATH=/tmp/boxmot-ui-helm/linux-amd64:$PATH \
  /home/mikel/.local/bin/uv run --no-sync python -m pytest \
  tests/unit/engine/streaming/test_monitor.py \
  tests/unit/engine/streaming/test_helm_configs.py -q

# Full chart contracts, including the migration/dashboard guard: passed.
UV_CACHE_DIR=/tmp/boxmot-ui-uv-cache PATH=/tmp/boxmot-ui-helm/linux-amd64:$PATH \
  /home/mikel/.local/bin/uv run --no-sync python -m tests.ci.helm_contract

# Strict documentation build: passed.
UV_CACHE_DIR=/tmp/boxmot-ui-uv-cache /home/mikel/.local/bin/uv run --no-sync \
  python -m mkdocs build --strict --site-dir /tmp/boxmot-consolidation-docs
```

Browser checks ran in `platform/frontend/monitor` with the isolated PostgreSQL environment,
`BOXMOT_MONITOR_TEST_PORT=8091`, `PLAYWRIGHT_BROWSERS_PATH=/tmp/boxmot-ui-browsers`
and `/tmp/boxmot-ui-node/current/bin` prepended to `PATH`:

```bash
npm run test:browser
npm run test:browser -- --grep 'missing analysis crops'
```

The full browser run passed four cases and failed one asynchronous navigation
assertion. After fixing that test's wait and graceful fixture shutdown, the
targeted rerun passed. All five flows were therefore validated across the two
runs, including offline-worker playback; no subsequent full five-case run was
performed. Fixture teardown was verified to remove its owned database rows.
CLI help locally and inside the built image, Ruff, benchmark report JSON parsing
and whitespace checks passed. Python 3.10 syntax parsing passed for eleven
consolidation modules; execution across the full supported version range remains
with CI.

## Retention policy and exact analysis crops — 2026-11-24

These are source, configuration, isolated-database and synthetic-browser checks
of the new policy.
The changes have **not been rolled out to the running Minikube release**. They
are separate from the earlier live-camera trials and do not establish deployed
storage growth, a retention soak, or model accuracy. The scheduled webcam
publisher was not restarted for these checks.

The [retention overlay](../helm/examples/retention.yaml) keeps policy in Helm
values, while `.env` supplies camera URLs and credentials. It configures limits
independently per camera: sampled frames up to one hour/128 MiB/3,600 frames,
successful analysis crops up to one day/128 MiB, JSONL exports up to seven
days/512 MiB, and PostgreSQL event payload history up to seven days/64 MiB.
The normal chart default remains 1,800 preview frames, about 30 minutes at 1 FPS.

| Check | Verified result |
| --- | --- |
| `tests/unit/engine/streaming/test_outputs.py` | 10 passed: age and oldest-first byte cleanup, combined limits, protected active/open files, unrelated files, symlinks and competing cleanup |
| `tests/unit/engine/streaming/test_preview.py` | 16 passed: archive identity, matching image/metadata snapshots, retention limits and independent exact crop storage |
| `tests/unit/engine/streaming/test_health_config.py` | 12 passed: health/configuration contracts and policy validation |
| `tests/unit/engine/streaming/test_helm_configs.py` | 7 passed: policy reaches camera workers and maintenance commands, alongside existing chart contracts |
| `tests/unit/engine/streaming/test_monitor.py` | 10 passed: gateway contracts, including exact crop proxying with scoped identity |
| `tests/unit/attributes/test_streams.py` | 33 passed initially; one fixture corrected to use a generated JSONL filename and its case passed on rerun |
| `npm run test` in `platform/frontend/monitor` | All three TypeScript test files passed, including stale crop response rejection, identity/source checks and partial failures |
| `npm run build` in `platform/frontend/monitor` | Type checking and production asset build passed |
| `BOXMOT_MONITOR_TEST_PORT=8091 npm run test:browser` in `platform/frontend/monitor` | All four Chromium flows passed; the existing live UI port was left untouched |
| `uv run --no-sync python -m mkdocs build --strict --site-dir /tmp/boxmot-retention-docs` | Strict documentation build passed |

Python checks used `uv run --no-sync python -m pytest` with Python 3.11.
The Helm check used the local Helm executable on `PATH`. An initial rendering
failure exposed scientific notation in a byte-limit argument; integer
formatting fixed it, and the seven Helm cases passed on rerun. The ten monitor
cases had already passed and were unchanged by that fix.
CLI help for `stream-db maintain` and `stream-outputs maintain`, Ruff on the
changed Python files and whitespace checks also passed.
Python 3.10 syntax parsing passed for eleven changed modules; execution used
Python 3.11. The full supported interpreter matrix remains a CI check.

The PostgreSQL stream checks use an isolated test database, including simulated
age/byte pressure, per-camera limits, protected undelivered events and concurrent
admission. The targeted rerun was
`tests/unit/attributes/test_streams.py::test_output_maintenance_exports_and_cleans_camera_that_never_restarts`.
The existing fixture had named its segment `tracks-old.jsonl`; retention now
accepts only the generated track/attribute segment pattern, so the fixture was
updated to `tracks-1-1234abcd.jsonl` without weakening that boundary.
The PostgreSQL driver was missing from the local environment. A full dependency
sync stalled; `uv pip install 'psycopg[binary]==3.2.12'` supplied the driver while
preserving the existing CPU PyTorch profile. Subsequent checks used `--no-sync`.

The browser fixture uses synthetic imagery, the real SQLite archive, worker
HTTP handler and dashboard gateway. For `north-gate`, source frame 10 is absent
from sampled playback while its exact 73 × 230 JPEG analysis crop is retained.
The browser verified no crop request occurs before selection of **View analysis
crops**, the displayed image equals the returned JPEG, and its decoded
dimensions match. For `loading-bay`, the full supporting frame remains while
its analysis crop is missing; the inspector reports that state and full-frame
navigation still works. Earlier selection, playback, search, offline-camera,
keyboard and narrow-viewport cases also passed. No webcam screenshots were
captured by these tests.

Crop retention is best-effort: the PostgreSQL result commits before its JPEGs
enter the bounded archive queue. A successful result can lack retained crops
after overload, storage failure or abrupt termination. Frame/crop cleanup runs
while the worker is active and on restart, so an offline archive is not purged
by the database or JSONL maintenance Jobs. The preview attribute index has its
own bounded history; longer crop retention does not extend sampled playback.

The byte limits cover logical payloads, not physical database or PVC usage.
Undelivered PostgreSQL events and protected JSONL segments count toward their
budgets but cannot be deleted to meet them. Space for those protected records,
queued inference crops, SQLite allocation, PostgreSQL indexes and WAL remains
necessary.

The final integration selection passed **34 tests in 202.67 seconds** against
the isolated PostgreSQL database, with `BOXMOT_REQUIRE_POSTGRES_TESTS=1`:

```bash
.venv/bin/python -m pytest \
  tests/unit/attributes/test_evidence_callback.py \
  tests/unit/attributes/test_spool.py \
  tests/unit/attributes/test_session.py \
  tests/unit/engine/streaming/test_runtime.py -q
```

This includes exact crop handoff after commit, callback failure isolation,
failed/cancelled analyses, the existing 2,001-track overload case, reconnects
and bounded shutdown. An earlier run of the session/runtime selection without
the test database URL skipped 24 cases; the final database run executed them.
The isolated database, test role, temporary credentials and PostgreSQL tunnel
were removed after validation. The live release and UI tunnel were unchanged.

## Built-in webcam on Minikube — 2026-11-20

The existing `boxmot-local` profile was restarted and tested with the host's
integrated `/dev/video0` camera. FFmpeg captured 640 × 480 MJPEG at 30 FPS and
supplied a temporary HTTP MJPEG relay at **5 FPS**. The relay bound only the
private Minikube Docker bridge address, `192.168.49.1:18090`; the camera pod
successfully reached it. No audio or video recording was enabled. BoxMOT wrote
its usual track/attribute metadata and temporarily stored queued person crops.

Only the `camera-01` source Secret and its rollout were changed. Images, model
revision, detector settings, attribute profile, CPU limits and PVCs were the
same as the November 18 deployment below. The original source was backed up
privately before switching. DNS and database startup failures during cluster
resume recovered before the measurement windows.

Two separate windows were measured: approximately **09:26:57–09:31:59 UTC**,
including the first attribute request, then **09:37:38–09:39:40 UTC**
after repeated attribute completions. Capture continued between the windows.

| Measurement | Initial five-minute window | Warm two-minute window |
| --- | --- | --- |
| Tracking throughput | 1,161 frames / 300.00 seconds: **3.87 FPS** | 392 frames / 119.94 seconds: **3.27 FPS** |
| Capture frames dropped | 339, **22.6%** | 208, **34.7%** |
| Ready samples | 61/61 | 25/25 |
| Reconnects / workload restarts / OOM events | 0 / 0 / 0 | 0 / 0 / 0 |
| Completed attributes during window | 1 | 2 |
| Mean vLLM request latency | **280.16 seconds**, first request | **61.64 seconds**, two requests |
| Mean capture-to-persist latency | **284.96 seconds**, first result | **63.91 seconds**, two results |
| Camera mean CPU use | 2.00 cores | 2.00 cores |
| vLLM mean CPU use | 2.11 cores | 3.85 cores |

The webcam session produced **nine successful attribute results for one tracked
identity** by the final database snapshot. All nine contained attribute values,
all nine exactly matched their exported JSONL payloads, and none was awaiting
export. The session export contained 2,727 frame records with one track per
record, without duplicate samples or conflicting payloads. Counts are scoped
to the webcam session; the database also contains earlier fixture runs. The
broader consistency check matched all 45 historical-plus-webcam snapshot events.
This verifies persistence and export, not the semantic accuracy of the model's
descriptions or general tracking accuracy.

After the first result, the next eight results arrived roughly once per minute;
their mean capture-to-persist latency was **67.68 seconds**, range
**62.01–74.97 seconds**. Mean database-to-export delay across all nine results
was 0.199 seconds. Attributes are asynchronous per-track analyses, not generated
for every processed frame. Warm vLLM requests spent 42.53 seconds in prefill and
19.10 seconds in decode on average.

CPU means use cgroup deltas. In the warm window, camera and vLLM used about
439.8 MiB and 5.97 GiB of sampled memory respectively, from three metrics-server
samples. The camera exhausted its two-core quota and was throttled in 99.7% of
active CFS periods; vLLM was throttled in 42.1%. These are scheduling-period
fractions, not wall-time fractions. The deployment therefore did not sustain
the 5 FPS input under concurrent inference. This webcam workload differs from
the repeated 200 × 360 fixture, so the FPS difference is not evidence of an
optimization.

After verification, the original fixture URL was restored, `camera-01` rolled
out successfully, and all four deployments were available. The webcam session
closed, with its completed attributes preserved. The host webcam relay,
FFmpeg process and both temporary port forwards were stopped. Minikube remains
running on the fixture source.

Ignored local artifacts are under `runs/webcam-20261120/`: `measurements/` holds
the first window; `warm-measurements/` holds the second window, the session-only
summary and output verification. The relay, reversible source switch, cleanup
wrapper and reproduction notes are retained there. The source Secret backup
and actual webcam metadata remain local; no images or attribute values are
included in this validation record. This check covers one built-in camera on
one local CPU node, not GPU execution, cloud networking or a long-running soak.

## CPU tuning experiments — 2026-11-20

These are **host-only detector measurements**, not a new Kubernetes deployment
benchmark. The `boxmot-local` API returned `no route to host`, and Docker socket
access was denied. No deployment settings were changed. The missing Python
3.11.15 interpreter was restored with uv 0.12.4 into its original `/tmp` location,
reusing the existing locked CPU environment without resynchronizing packages.

The canonical BoxMOT detector used the same cached YOLO26n model and 200 × 360
fixture as the deployment. Each configuration ran three randomized rounds of
20 measured predictions after five warm-up predictions per round. Timing
excludes capture, tracking, PostgreSQL, vLLM, output synchronization and startup.
Normal execution mode was retained. The environment was Python 3.11.15,
Torch 2.12.1+cpu, Ultralytics 8.4.58 and OpenCV 4.11.0.

With process affinity restricted to logical CPUs `0,2` (two distinct physical
cores), the focused six-versus-two-thread comparison produced:

| Detector size | Torch threads | Mean prediction time | Mean CPU time per prediction |
| --- | --- | --- | --- |
| 640 | 6 | 94.72 ms | 138.63 ms |
| 640 | 2 | 61.47 ms | 122.86 ms |
| 480 | 6 | 61.61 ms | 89.75 ms |
| 480 | 2 | 35.17 ms | 70.32 ms |

Affinity is not a Kubernetes CFS quota and does not reproduce concurrent VLM
load. In a separate unrestricted-host comparison, six threads were faster at
640 pixels (39.87 ms versus 58.08 ms for two threads), but consumed substantially
more CPU time (239.19 ms versus 116.14 ms). Thread allocation therefore needs
validation against the actual container budget; these timings must not be
reported as improved streaming FPS.

The focused comparison preserved detector outputs exactly across thread counts
at each size. At 480 pixels, all five person detections in this fixture remained;
the highest-confidence person's box had 0.975 IoU with the 640-pixel reference
and confidence 0.849 versus 0.844. These detector counts include low-confidence
background people and are different from the single confirmed track in the
deployment. An initial 320-pixel experiment reduced detections from five to
three, so it is not the preferred first size change. One repeated image cannot
establish production recall or tracking accuracy.

The source-level hypothesis that Ultralytics forces eight threads was rejected:
BoxMOT passes a `torch.device`, which takes an early return before that setting.
Fresh detector initialization retained six Torch threads on the unrestricted
host and two with two-core affinity. The actual deployed thread count remains
unmeasured. Explicit `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2` also retained two
Torch threads after detector initialization in a separate local smoke check.

Further analysis of the November 18 Prometheus snapshots separated the six
completed warm attribute requests: **32.89 seconds prefill**, **22.52 seconds
decode**, and **0.00135 seconds server queue** on average, with 625 input and 149
output tokens per completed request. These use completed-request histogram
deltas; token-counter and first-token deltas have different boundary semantics.
The measurements prioritize model compute over server-queue tuning.

The next live experiments should change one factor at a time: camera thread
allocation, then detector size 480; separately test a shorter attribute prompt
while retaining structured-output validation, a lower vision minimum pixel
budget, or vLLM CPU quota 4 → 5 with existing binding unchanged. These VLM changes
are hypotheses, not measured improvements. Check attribute correctness as well
as latency, and keep database/export consistency checks in each live run.

The ignored `runs/deployment_tuning_20261120/` directory contains the benchmark,
logs, raw timings, input hashes and candidate camera patches. All **1,020 timed
predictions** across the three experiments completed. Reproduction commands:

```bash
UV_CACHE_DIR=/tmp/boxmot-review-uv uv run --no-sync python \
  -m runs.deployment_tuning_20261120.detector_benchmark \
  --cpus 0,2 --samples 20 --output /tmp/boxmot-detector-grid.json
UV_CACHE_DIR=/tmp/boxmot-review-uv uv run --no-sync python \
  -m runs.deployment_tuning_20261120.detector_benchmark \
  --sizes 640 480 --threads 6 2 --samples 20 \
  --output /tmp/boxmot-detector-host.json
UV_CACHE_DIR=/tmp/boxmot-review-uv uv run --no-sync python \
  -m runs.deployment_tuning_20261120.detector_benchmark \
  --cpus 0,2 --sizes 640 480 --threads 6 2 --samples 20 \
  --output /tmp/boxmot-detector-two-cores.json
```

## Minikube CPU deployment — 2026-11-18

The solution was deployed to the isolated `boxmot-local` Minikube profile,
namespace `boxmot-streams`, with real detector, attribute-model and PostgreSQL
execution. This supersedes the earlier limitation that no Kubernetes cluster
had been exercised. Existing application databases were not used.

The host is an AMD Ryzen 5 4600H with 6 cores/12 threads and approximately
15 GiB RAM. Minikube 1.39.0 runs Kubernetes/kubectl 1.37.2 using Docker and
containerd, with local container limits of 8 CPU and 10000 MB memory. The local
deployment uses a dedicated PostgreSQL 17 database and four `standard`
ReadWriteOnce hostPath PVCs. These are single-node storage, and their requested
capacities are not enforced filesystem quotas.

The BoxMOT image is the previously validated Compose build; its application
code has not changed. Images were imported locally and selected by digest:

- BoxMOT: `boxmot/boxmot@sha256:66df3468dfa1b707f442491de7250893b2eca929889bcfb5d5764ebacd82e268`.
- vLLM: `vllm/vllm-openai-cpu@sha256:4154467a886f8b7ffa9dbab32f873f5ca4528409d042a6ec866e8888223263d3`.
- PostgreSQL: `postgres@sha256:0d938e975177bef9f1f61f3f9dbcf2e0aa0a139568f66d3415ed8892eb97f6ac`.

Tracking uses YOLO26n and ByteTrack on CPU. vLLM serves
`Qwen/Qwen3.5-0.8B` in BF16 at model revision
`2fc06364715b967f1860aea9cf38778875588b17`. The camera fixture repeats one
200 × 360 JPEG over HTTP MJPEG at a nominal 5 FPS. This is a functional workload,
not an accuracy evaluation or a representative camera-capacity benchmark.
The camera requests 1 CPU/1 GiB and is limited to 2 CPU/2 GiB; vLLM requests
2 CPU/4 GiB and is limited to 4 CPU/8 GiB.

The first vLLM startup exposed a Kubernetes-specific defect: the Service named
`vllm` injected `VLLM_PORT=tcp://...`, while vLLM expects a numeric port. The
worker exited with a configuration error, not an OOM kill. The shared pod
template now sets `enableServiceLinks: false`; both CPU and GPU rendered
contracts verify it. The focused Kubernetes tests passed **3 tests**. Separately,
the local vLLM memory limit was raised from 6 to 8 GiB after startup diagnostics
reported no headroom at the lower limit.

With images and models cached, the corrected vLLM pod reached Ready **81 seconds**
after creation; the camera pod reached Ready after **16 seconds**. These are pod
creation-to-readiness intervals, not first attribute-result latency.

The five-minute measurement ran from approximately **19:30:07 to 19:35:09 UTC**
while tracking and attribute inference were both active:

| Measurement | Observed result |
| --- | --- |
| Tracking throughput | 905 frames over 299.97 seconds: **3.02 FPS** |
| Capture frames dropped | 593, or **39.6%** of processed plus dropped frames |
| Availability | 61/61 ready samples; zero reconnects or workload restarts |
| Successful attributes | Six during the window; seven total at the database snapshot |
| vLLM request latency | **55.43 seconds mean**, six completed requests |
| Capture-to-persisted attribute latency | **62.21 seconds mean**, range 58.75–67.34 seconds, six window results |
| First attribute result | **263.51 seconds** after its source capture, before the measurement window |
| Camera CPU and memory | 1.99 CPU cores mean; 422.9 MiB sampled mean memory |
| vLLM CPU and memory | 3.96 CPU cores mean; 5.98 GiB sampled mean memory |
| Container lifetime memory peaks | Camera 704.9 MiB; vLLM 6.19 GiB, including startup |
| Database/export consistency | All seven snapshot events matched exported JSONL payloads; none awaiting export |
| Backlog at final database snapshot | One running batch, age 53.11 seconds; 6,048 bytes of crops; no pending batches |

CPU means come from cgroup counter deltas; memory means use six distinct
metrics-server samples. Neither worker had an OOM event during the window.
The camera and vLLM were throttled in 97.4% and 58.1% of active CFS scheduling
periods respectively. Those percentages describe scheduling periods. Both
workers used nearly their full CPU quotas, and this configuration did not
sustain the fixture's nominal 5 FPS. Capture-to-result latency includes
application scheduling and inference; the database-to-export delay averaged
0.184 seconds across all seven completed events.

The standalone local measurement and verification scripts were run as follows,
with loopback port forwards already active:

```bash
.venv/bin/python runs/minikube-20261118T191126Z/collect_metrics.py \
  --duration 300 --interval 5 \
  --camera-url http://127.0.0.1:18080 --vlm-url http://127.0.0.1:18000 \
  > runs/minikube-20261118T191126Z/measurement.log 2>&1
.venv/bin/python runs/minikube-20261118T191126Z/verify_outputs.py
kubectl --context boxmot-local -n boxmot-streams get pods -o json
```

Local manifests, startup logs, model references and measurement tools are
retained under `runs/minikube-20261118T191126Z/`. These ignored artifacts are not
committed. In particular, `vllm-startup-failure.log` preserves the original error,
and `deployment-summary.json` records the local configuration. Measurements are
in `measurements/report.json`; raw health/resource samples, PostgreSQL snapshots
and vLLM metrics are retained alongside it. The export check in
`measurements/output-snapshot/verification.json` has `verified: true`, with seven
matching events and no missing acknowledged events or payload mismatches.

This run does not cover GPU inference, a physical camera, multiple Kubernetes
nodes, or a 24-hour soak. The earlier remaining checks still apply to those
areas.

## Compose reliability follow-up — 2026-11-18

The Compose defaults now pin the previously validated CPU vLLM image and
Hugging Face revision `2fc06364715b967f1860aea9cf38778875588b17`. The model cache
uses a Docker volume, prefilled for this check from a read-only host mount.
The GPU vLLM 0.33.0 and Ollama image digests were checked against their registry
manifests; their inference remains untested on this host. The Ollama overlay
checks the installed model's full manifest digest before tracking starts.

The updated checkout was rebuilt and passed **all nine real CPU integration
stages** with the pinned model and named cache:

```bash
UV_CACHE_DIR=/tmp/boxmot-review-uv uv run --no-sync python -m tests.e2e.compose_attributes --profile cpu
```

Image: `boxmot/boxmot:boxmot-e2e-c13c965779`. Evidence:
`runs/boxmot-e2e-c13c965779/result.json` and its command logs and exports.
The report has `error: null` and no cleanup errors. The finite video produced
real tracks and completed attributes in PostgreSQL and JSONL. Streaming
inference, ownership exclusion, camera reconnection, cancellation during
inference, database outage/recovery and acknowledged export consistency all
passed. Service startup took 131 seconds and the finite pipeline 236 seconds.
All test containers were removed; the test database and model cache volumes
remain for inspection and reuse.

The commands below used Python 3.11 and `UV_CACHE_DIR=/tmp/boxmot-review-uv`:

```bash
uv run --no-sync python -m tests.ci.compose_contract
uv run --no-sync python -m pytest tests/unit/engine/test_attributes.py \
  tests/unit/engine/test_prompted_tracking.py tests/unit/engine/test_runner_sinks_v24.py -q
uv run --no-sync python -m pytest tests/unit/engine/test_cli_v24.py \
  tests/unit/test_compose_contract.py tests/unit/test_docker_webcam_launcher.py \
  tests/unit/engine/streaming/test_compose_cleanup.py -q
uv run --no-sync python -m pytest tests/unit/test_docker_cache_layers.py \
  tests/unit/test_docker_dependency_manifest.py tests/unit/test_docker_native_runtime.py \
  tests/unit/test_docker_workflow_v24.py -q
uv run --no-sync python -m pytest tests/unit/engine/test_prompted_tracking.py -k prompted_attributes -q
uv run --no-sync python -m boxmot.engine.cli track --help
uv run --no-sync python -m tests.e2e.compose_attributes --profile gpu --prepare-only
uv run --no-sync mkdocs build --strict
bash -n platform/docker/webcam.sh
git diff --check
```

All six actual Compose merges passed (CPU/GPU/Ollama, with and without webcam).
The first pytest selection passed 74 tests with two PostgreSQL-fixture skips
because `BOXMOT_TEST_POSTGRES_URL` was unset. The other selections passed 182,
76 and 2 tests respectively. The final two tests additionally exercise prompted
tracking with its default JSON sink and shared attribute directory; one replaces
a case in the first selection. CLI help, GPU preparation, shell syntax, Ruff on
all changed Python files, whitespace and the strict documentation build passed.
GPU preparation evidence is in `runs/boxmot-e2e-d39d16548c/`.

The documented backup and upgrade commands were also run against an isolated
PostgreSQL 17 database containing version-1 tracks and completed attributes.
The custom-format archive was readable, the one-off `stream-db upgrade` command
succeeded twice and preserved both latest attributes and events, and restoring
the backup into a separate database preserved the original version-1 schema
and values. Commands and results are in
`runs/boxmot-e2e-upgrade-70e4763b/result.json`; its containers and database volume
were removed. No existing application database was upgraded.

## Docker and PostgreSQL 17 checks — 2026-11-18

Docker access was enabled for this session. The CPU CLI image was built from
the checkout, and real YOLO detection, vLLM inference and PostgreSQL were
exercised in isolated Compose projects. Existing application databases and
unrelated containers were left unchanged.

### Environment and reproducibility

- Python 3.11.15, uv 0.12.4, Docker 29.1.3, Compose 2.40.3.
- AMD Ryzen 5 4600H, 6 cores/12 threads, approximately 15 GiB RAM. This CPU
  has AVX2 but no AVX512-BF16 acceleration.
- Built BoxMOT image: `boxmot/boxmot:boxmot-e2e-08f69c407b` (`cli-cpu`).
- vLLM 0.33.0, `vllm/vllm-openai-cpu:latest-x86_64`, image digest
  `sha256:4154467a886f8b7ffa9dbab32f873f5ca4528409d042a6ec866e8888223263d3`.
- Qwen/Qwen3.5-0.8B, BF16; real model weights were already cached.
- PostgreSQL 17.12 in a dedicated test volume.

The Python environment was restored with the locked dependency set:

```bash
UV_CACHE_DIR=/tmp/boxmot-uv-cache UV_PYTHON_INSTALL_DIR=/tmp/boxmot-python \
  uv sync --frozen --python 3.11 --extra cpu --extra yolo --extra evolve \
  --group platform --group dev --group test --group docs
```

The reusable [Compose test](../../../tests/e2e/README.md) builds the current image
by default:

```bash
uv run --no-sync python -m tests.e2e.compose_attributes --profile cpu
```

Subsequent test iterations reused the successfully built image with
`--image boxmot/boxmot:boxmot-e2e-08f69c407b`; no runtime Python source changed
after that build. The test uses a bundled pedestrian fixture as both a short
video and a repeating HTTP MJPEG camera. It does not measure model accuracy
or physical-camera compatibility.

### Completed real-model run

The fresh run **passed all nine stages**, exited with status 0 and required no
manual intervention:

```bash
UV_CACHE_DIR=/tmp/boxmot-uv-cache uv run --no-sync python -m tests.e2e.compose_attributes \
  --profile cpu --image boxmot/boxmot:boxmot-e2e-08f69c407b
```

Evidence is retained locally in `runs/boxmot-e2e-73f64e8988/result.json`, numbered
command logs, and the `finite/` and `streams/` output directories. The record has
`error: null`. All of this project's containers were removed successfully;
its database volume, image and output artifacts remain available for inspection.

| Check | Observed result |
| --- | --- |
| Fixture/configuration and service startup | Compose configuration valid; PostgreSQL and real vLLM healthy |
| Finite video pipeline | 24 frame records with real person tracks; one completed attribute result persisted and exported |
| Network camera pipeline | Real OpenCV HTTP capture, YOLO, ByteTrack, vLLM, database persistence and acknowledged export |
| Competing owner | Rejected with `OwnershipLost`; lease identity and session records unchanged |
| Camera interruption | Readiness cleared while liveness stayed healthy; reconnect created a fresh session |
| SIGTERM during inference | Observed running batch explicitly cancelled, no outstanding camera jobs, exit 0 without OOM; within the 22-second test bound around the 20-second application deadline |
| PostgreSQL outage/recovery | Worker exited nonzero; restart after lease expiry created a fresh session, retained completed event IDs/payloads and exported a new completed result |
| Final exports | 492 streaming frame records across five sessions; two completed and six cancelled attribute events; every acknowledged streaming event matched its JSONL payload |

The finite pipeline took 233 seconds including cold inference; model service
startup took 67 seconds with cached weights. These are observations from this
fixture and host, not throughput or capacity guarantees. The later cleanup-only
hardening was tested separately with failure injection; it does not change any
pipeline or recovery assertion from this successful run.

### Findings and corrections

The original CPU settings caused lengthy Triton compilation for Mamba prefix
cache copies on the first inference request. The CPU Compose service and CPU
Kubernetes base now use `--disable-prefix-caching`. The validated profile retains
BF16; an experimental FP32 run failed because this CPU attention backend rejects
FP32, and that configuration was discarded. Cold inference still takes several
minutes on this older CPU.

Early test attempts also exposed harness problems: profiled services were
omitted from log collection/teardown, a cross-file service extension lost its
input mounts, and Compose attempted to start an intentionally paused model
dependency during a worker restart. These were corrected in the harness.
Interrupted or failed attempts are retained as failures in their own
`runs/boxmot-e2e-*/result.json` files.

The installed-image release contract now includes `stream` and `stream-db`.
It passed against the built image from `/tmp`, outside the checkout:

```bash
docker run --rm -i --workdir /tmp --entrypoint python \
  boxmot/boxmot:boxmot-e2e-08f69c407b -I - --check-cli-help \
  < tests/ci/release_contract.py
```

### Regression and manifest checks

The following selection passed **196 tests** against PostgreSQL 17.12, using
a separate test database selected through `BOXMOT_TEST_POSTGRES_URL`:

```bash
uv run --no-sync python -m pytest \
  tests/unit/attributes tests/unit/engine/streaming \
  --ignore=tests/unit/engine/streaming/test_kubernetes.py \
  --ignore=tests/unit/engine/streaming/test_soak.py -q
```

The Docker build/configuration selection passed **76 tests**:

```bash
uv run --no-sync python -m pytest \
  tests/unit/test_docker_workflow_v24.py tests/unit/test_docker_cache_layers.py \
  tests/unit/test_docker_dependency_manifest.py tests/unit/test_docker_native_runtime.py -q
```

After the CPU argument change, the affected `test_docker_workflow_v24.py`
selection passed again (**20 tests**, included in the preceding 76).
The Kubernetes contract selection passed **3 tests**. Both overlays and the
upgrade Job rendered successfully with kubectl 1.35.0; kubeconform 0.8.0 reported
**21 valid resources, zero invalid, zero errors and zero skipped** against
Kubernetes 1.35.0 schemas. Placeholder digest-shaped image references were used
for structural checks; no images were published and no cluster was modified.
Exact rendering and validation commands are recorded in
`runs/boxmot-e2e-9ef41a9d6e/kubernetes-commands.json`.

The final GPU Compose configuration also passed:

```bash
uv run --no-sync python -m tests.e2e.compose_attributes --profile gpu --prepare-only
```

Its merged stream service preserves the NVIDIA device request, all three
mounts, the base environment and the nonroot user. Evidence is under
`runs/boxmot-e2e-dfcfc2abed/`. This command starts no containers.

Harness cleanup failure injection passed **5 tests**: a log collection timeout
must not prevent other cleanup steps, and cleanup/report failures must not mask
the original test failure or produce a false success. Final Ruff, byte
compilation, whitespace checks and the strict documentation build also passed:

```bash
uv run --no-sync python -m pytest tests/unit/engine/streaming/test_compose_cleanup.py -q
uv run --no-sync ruff check tests/e2e tests/ci/release_contract.py \
  tests/unit/engine/streaming/test_compose_cleanup.py
uv run --no-sync python -m compileall -q tests/e2e
uv run --no-sync mkdocs build --strict
git diff --check
```

### Remaining infrastructure checks

- An actual `docker run --gpus device=0 ... nvidia-smi -L` allocation attempt
  failed with `could not select device driver "" with capabilities: [[gpu]]`.
  The host exposes one GTX 1650 with 4 GiB VRAM and driver 580.178.04, but Docker
  has no NVIDIA runtime configured. GPU image/model startup and separate GPU
  allocation remain untested; the latter also requires a second GPU.
- No Kubernetes cluster was available. Actual scheduling, PVC behavior, probes
  in a cluster, deployment/rollback and a CPU pod soak remain untested.
- A physical camera, external Ollama inference, a 24-hour memory/storage soak,
  and seven days of wall-clock retention were not exercised. Dedicated tests
  cover simulated retention, queue limits, rotation, export failures/replay,
  blocked capture, stale results and bounded collections; these are distinct
  from the real-model Compose test.
- The Python 3.10–3.13 execution matrix remains a CI check.

## Earlier implementation checks — 2026-11-17

The record below describes the earlier implementation pass. Its Docker-access
and host-driver limitations were superseded by the checks above; its missing
cluster and GPU execution coverage still applies.

Validation used Python 3.11.15, uv 0.12.4, CPU PyTorch 2.12.1,
OpenCV 4.11.0, and an isolated PostgreSQL 16.15 instance under `/tmp`.
No existing application database or live cluster was modified.

### Environment

uv 0.12.4 was already installed. The initial `pip install uv==0.12.4` attempt
was rejected by the system interpreter's externally managed environment policy.
The repository environment was then prepared successfully with:

```bash
UV_CACHE_DIR=/tmp/boxmot-uv-cache UV_PYTHON_INSTALL_DIR=/tmp/boxmot-python \
  uv sync --python 3.11 --extra cpu --extra yolo --extra evolve \
  --group platform --group dev --group test --group docs
```

Tests used `BOXMOT_TEST_POSTGRES_URL` pointing to that isolated database. The
sandbox initially blocked local sockets; database and process/HTTP integration
tests were rerun with local connectivity enabled. These are resolved setup
failures, not skipped database coverage.

### Checks and results

The following focused regression selection passed **382 tests**:

```bash
uv run --no-sync python -m pytest \
  tests/unit/attributes tests/unit/engine/streaming \
  tests/unit/engine/test_workflow_pipeline.py \
  tests/unit/engine/test_tracking_profiling_v24.py \
  tests/unit/engine/test_sources_v24.py \
  tests/unit/engine/test_latest_camera_source.py \
  tests/unit/engine/test_cli_startup.py \
  tests/unit/engine/test_runner_sinks_v24.py \
  tests/unit/engine/test_variable_dt_cli.py -q
```

After additional recovery tests and final fixes, this selection passed **140
tests** (it overlaps the preceding selection):

```bash
uv run --no-sync python -m pytest \
  tests/unit/attributes/test_streams.py tests/unit/attributes/test_session.py \
  tests/unit/engine/streaming \
  --ignore=tests/unit/engine/streaming/test_soak.py \
  tests/unit/engine/test_attributes.py \
  tests/unit/engine/test_track_timing_report.py \
  tests/unit/engine/test_batch_profiling.py -q
```

Targeted final checks also passed:

| Command suffix after `uv run --no-sync python -m pytest` | Result |
| --- | --- |
| `tests/unit/attributes/test_streams.py -q` | 13 passed; includes lock-wait expiry, renewal loss, takeover, additive migration and offline-camera export/retention |
| `tests/unit/engine/streaming/test_soak.py tests/unit/trackers/box/test_bytetrack_memory.py -q` | 5 passed; 10,000 real CPU tracker updates each for ByteTrack and BoT-SORT, bounded archives and collectible retired tracks |
| `tests/unit/engine/streaming/test_outputs.py -q` | 5 passed; sync failure, partial-write poisoning, duplicate replay, rotation and cleanup |
| `tests/unit/engine/streaming/test_kubernetes.py -q` | 3 passed with kubectl on PATH; immutable images, both profiles, GPU allocation and upgrade Job |
| `tests/unit/engine/streaming/test_runtime.py tests/unit/engine/test_attributes.py tests/unit/engine/test_runner_sinks_v24.py -q` | 58 passed; reconnects/SIGTERM and separate streaming output preserve finite-track behavior |

The final retention review added ownership locking around bounded cleanup pages
and scoped longer timeouts to explicit schema upgrades. The following affected
selection produced 19 passes and one test assertion error (the new test used
dictionary access on an `AttributeResult`). Correcting that assertion and
rerunning the affected test passed:

```bash
uv run --no-sync python -m pytest \
  tests/unit/attributes/test_streams.py \
  tests/unit/engine/streaming/test_runtime.py \
  tests/unit/engine/streaming/test_kubernetes.py -q
uv run --no-sync python -m pytest \
  tests/unit/attributes/test_streams.py::test_retention_skips_camera_with_inflight_admission -q
```

This covers concurrent admission during retention, cleanup beyond a 1,000-row
page, upgrade-only timeout settings, and the final 900-second upgrade Job.

The standalone profiler test also processes 30,000 synthetic samples while
retaining only aggregate counters and a 300-frame window. The runtime integration
test uses real PostgreSQL and sends SIGTERM during blocked asynchronous inference.
These tests inject perception/model backends; they do not load production models.

Both final overlays and the schema-upgrade Job were rendered with kubectl 1.35.0
and placeholder *digest-shaped* image references for structural validation.
kubeconform 0.8.0 reported **21 valid resources, zero invalid, zero errors, zero
skipped**:

```bash
kubeconform -strict -summary -kubernetes-version 1.35.0 \
  /tmp/boxmot-cpu.yaml /tmp/boxmot-gpu.yaml /tmp/boxmot-upgrade.yaml
```

The deployment renderer itself was exercised by the Kubernetes contract tests.
These checks do not establish that any placeholder image exists in a registry.

Also passed:

```bash
uv run --no-sync python -m boxmot_platform.engine.cli stream --help
uv run --no-sync python -m boxmot_platform.engine.cli stream-db --help
uv run --no-sync python -m boxmot.engine.cli track --help
uv run --no-sync mkdocs build --strict
git diff --check
```

Ruff checks passed on all changed runtime modules and new tests. New streaming
modules passed Python 3.10 syntax parsing and Python 3.11 byte compilation.

### Checks requiring deployment infrastructure

- No kubeconfig was available: cluster server dry-run, real CPU pod soak,
  scheduling, PVC behavior, failure injection and live camera connectivity were
  not exercised.
- Docker daemon access was denied to the current user, including an elevated
  read-only check; passwordless sudo was unavailable. Affected images were not
  built or started locally.
- `nvidia-smi` could not communicate with the NVIDIA driver. GPU model startup,
  CUDA compatibility and separate physical GPU allocation were not exercised.
- The full Python 3.10–3.13 execution matrix remains a CI check; local execution
  used Python 3.11.

Follow the [deployment guide](../../../docs/integrations/kubernetes.md) to prepare
real image digests, Secrets, storage and models, then run the documented cluster
and hardware acceptance checks before production.
