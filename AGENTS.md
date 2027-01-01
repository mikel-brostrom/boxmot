# AGENTS.md – Working Guidelines for **BoxMOT**

> These instructions apply to all directories in this repository.  \
> Nested `AGENTS.md` files (if added later) override rules for their subtrees.

---

## 1. Environment & Tooling

### Python & `uv`

- Support **Python 3.10, 3.11, 3.12, and 3.13**, matching
  `requires-python = ">=3.10,<3.14"` in `pyproject.toml`.
- Use **Python 3.11** as the default local development interpreter.
- Keep syntax, standard-library APIs, dependency constraints, and build tooling
  compatible across the supported range. Use existing backports such as
  `typing_extensions` when needed for Python 3.10.
- Install the `uv` version required by the root `pyproject.toml` (safe to rerun
  even if present):

  ```bash
  pip install "uv==0.13.7"
  ```

- Install dependencies using the existing workflow:

  ```bash
  # CPU PyTorch profile (use --extra cu130 instead on CUDA 13.0 hosts)
  uv sync --extra cpu --extra yolo --extra evolve --group platform \
    --group dev --group test --group docs
  ```

- The `cpu` and `cu130` extras are mutually exclusive and uv does not remember
  the selected extra. Repeat it on later `uv sync` commands. After syncing,
  use `uv run --no-sync` or the executables under `.venv/bin` so a plain
  `uv run` does not replace the selected PyTorch build.

- `uv` will create a `.venv` in the project root. Prefer running everything through `uv` so you don’t have to manage activation manually:

  ```bash
  # Generic command wrapper
  uv run --no-sync <command> [args...]
  ```

#### Running with the package context

Always run Python entry points as modules from the repo root, not as loose scripts, so that `from boxmot...` imports work correctly:

```bash
# ✅ Good – uses package context
uv run --no-sync python -m boxmot.engine.cli --help

# ❌ Avoid – can break imports (e.g., ModuleNotFoundError: boxmot)
python boxmot/engine/cli.py --help
PYTHONPATH=. python boxmot/engine/cli.py --help
```

If you really need to use the virtualenv directly:

```bash
source .venv/bin/activate
python -m boxmot.engine.cli --help
```

## 2. Workflow

- Create short, lowercase branches with hyphens between words.

  ```bash
  git checkout -b <type>/<short-description>
  ```

- Branch name examples:
  - `feature/add-login-page`
  - `fix/handle-null-user`
  - `refactor/simplify-auth-flow`
  - `docs/update-readme`
- Recommended branch types:
  - `feature/` – New features or user-facing additions
  - `fix/` – Bug fixes
  - `hotfix/` – Urgent production fixes
  - `refactor/` – Code restructuring without changing behavior
  - `perf/` – Performance improvements
  - `docs/` – Documentation-only changes
  - `test/` – Adding or updating tests
  - `chore/` – Maintenance tasks that do not affect runtime behavior
  - `ci/` – CI/CD pipeline changes
  - `build/` – Build system, dependency, packaging, or tooling changes
  - `deps/` – Dependency updates
  - `style/` – Formatting, linting, or non-functional style changes
  - `release/` – Release preparation
  - `revert/` – Reverting a previous change
  - `security/` – Security-related fixes or hardening
  - `experiment/` – Experimental work that may not be merged
  - `spike/` – Research or investigation branches
  - `migration/` – Database, schema, or data migration work
  - `infra/` – Infrastructure, deployment, or cloud configuration changes
- Avoid vague branch names such as `update`, `changes`, `stuff`, `fixes`, or `wip`.
- Prefer descriptive branch names such as:
  - `fix/user-session-timeout`
  - `feature/export-results-csv`
  - `refactor/split-training-pipeline`
  - `docs/add-agent-instructions`
- Keep changes focused: one logical change per PR / task.
- Follow the existing structure and conventions of the modules you touch.
- Do not add backwards compatibility layers, legacy aliases, migration shims, compatibility wrappers, or deprecated paths unless explicitly requested. Prefer updating callers, tests, docs, and examples to the new canonical structure.
- Architecture rule: `boxmot.engine` owns command entrypoints and orchestration. Domain packages such as `boxmot.reid` should keep reusable model, backend, dataset, training, exporter, and algorithm code; CLI/API workflow adapters for those domains belong under `boxmot.engine`.
- Platform application code lives in `platform/boxmot_platform/`, with its own
  `engine` adapters and `boxmot-platform` entrypoint. The platform depends on
  core `boxmot`; core modules must not import `boxmot_platform`. Platform-only
  dependencies belong in `platform/pyproject.toml`; select the `platform`
  dependency group for development. Frontend and deployment assets belong
  under `platform/frontend/`, `platform/docker/`, and `platform/deploy/`.
  Reusable attribute extraction and profiles belong in `boxmot.attributes` and
  `boxmot/configs/attributes/`; the `attributes` extra enables standalone CLI/API
  use with a local queue. PostgreSQL storage and durable camera integration stay
  in the platform.
- Keep the engine root limited to `__init__.py` and `cli.py`. Shared workflow
  configuration belongs in `engine/config/`: `runtime.py` owns mode defaults
  and argument normalization, `experiments.py` resolves authored experiments,
  and `trackers.py` applies workflow-specific tracker overrides. Import from
  those modules directly and keep `config/__init__.py` lightweight.
- Keep dataset acquisition in `engine/materialization/resources.py`, capture
  timestamps in `engine/tracking/timestamps.py`, execution timing in
  `engine/tracking/timing.py`, and console logging in `engine/ui/logging.py`.
  Package installation belongs in `engine/commands/install.py`.

## 3. Coding Conventions

- Prefer Python type hints and docstrings for any new or modified functions/classes.
- Keep imports:
  - Sorted.
  - Minimal (remove unused).
- Do not wrap imports in `try/except` unless there is a very specific reason and it’s clearly documented.

**Logging**
- Use the existing logger (e.g., `LOGGER`) rather than `print` in library code.
- It’s fine to `print` in CLI entry points when it improves UX, but prefer consistent logging style.

**Match the surrounding style**
- Naming, spacing, line wrapping, click option style, etc.
- Reuse helper patterns (e.g., decorators like `core_options`, shared parsing helpers).

## 4. CLI-Specific Guidelines

When editing `boxmot/engine/cli.py` or other CLIs:

- Group options logically (e.g., input, inference, output, display). Use the new canonical option names and defaults; do not preserve legacy options solely for backwards compatibility unless explicitly requested.
- Prefer reusable decorators for option groups (`core_options`, `plural_model_options`, etc.).
- Use parsing helpers (e.g., `parse_tuple`, `parse_hw_tuple`) rather than ad-hoc parsing in every command.
- Keep help text accurate and concise; if you change behavior, update:
  - The option help strings.
  - Any CLI examples in `README.md`, `docs/`, or `examples/`.

When adding a new command:

- Reuse `build_mode_namespace` to build argparse-like namespaces.
- Align with existing subcommands’ style (`track`, `materialize`, `eval`, `tune`, `export`).

## 5. Commit & PR Expectations

Commit messages should start with one of:

- `feat:` – new feature
- `fix:` – bug fix
- `refactor:` – internal-only changes / cleanup
- `docs:` – documentation only
- `ci:` – CI / tooling changes
- `perf:` – performance improvements

Each commit should represent a coherent change; avoid mixing unrelated edits.

PR / task descriptions should include:

- A short summary of user-facing changes.
- A Testing section (see below).
- Any follow-up work or known limitations.

## 6. Testing & Verification

**What to run**

- Default to the smallest existing test selection that covers changed behavior.
  Run tests as modules from the repo root:

  ```bash
  uv run --no-sync python -m pytest tests/path/to/affected_module_tests.py
  ```

- For shared infrastructure, include directly affected callers and contract tests.
- For Python-version-sensitive changes, run focused checks on the affected
  versions, especially the 3.10 and 3.13 boundaries. Leave the full supported
  version matrix to CI.
- For documentation-only changes, check the affected documentation and skip
  unrelated Python tests. Instruction-only prose edits normally need only a
  diff review and whitespace check; build the docs when rendering or navigation
  is affected.
- For PR consolidation, focus on conflicts and interactions between combined
  changes. Reuse relevant validation results when the tested code is unchanged.
- Do not repeat passing tests unless subsequent changes invalidate their results.
- Leave full regression coverage to CI unless explicitly requested or justified
  by evidence of a broader regression. Before expanding validation, explain what
  additional risk it will check and the expected runtime when known.
- When touching CLI / engine entry points, smoke-test the affected command's
  help or a small fixture-based invocation. For example, for `track`:

  ```bash
  uv run --no-sync python -m boxmot.engine.cli track --help
  ```

**If tests or commands cannot be run**

- Diagnose the specific blocker with a small reproduction. If dependencies need
  installing, use the environment workflow in section 1 and preserve the selected
  CPU/CUDA profile. Retry only the affected checks after resolving the blocker.
- Missing GPUs, datasets, network access, or sandbox capabilities are reasons to
  report a validation limitation, not to launch unrelated suites or repeatedly
  rebuild a working environment.
- Report exactly what passed, failed, was skipped, or was not tested. Include the
  exact commands run, brief reasons for incomplete checks, and any necessary CI
  or hardware follow-up. Do not claim an interrupted suite passed in full.

## 7. Documentation & Examples

- Update docs or examples when behavior or interfaces change, especially:
  - CLI options or defaults.
  - New or removed commands.
- Keep README snippets and CLI help text in sync with code updates.
- When changing data formats or output directories, update any references in:
  - `docs/`
  - `examples/`
  - `tests/`

## 8. Performance & Safety

- Be mindful of model weights and large assets:
  - Do not commit generated artifacts or large binaries.
  - Prefer referencing weights via URLs or documented download steps.
- Where practical:
  - Use deterministic or seeded behavior for tests/examples.
  - Avoid unnecessary heavy computation in unit tests.

## 9. Integrating a New Tracker (Checklist)

1) Implement the tracker
  - Add the implementation under `boxmot/trackers/<name>/tracker.py`
    with a non-re-exporting `__init__.py`. Box-state trackers subclass
    `BoxTracker`; all trackers inherit the validated public `update()` wrapper
    and implement their private tracking kernel.
  - Put shared tracker infrastructure and reusable helpers under
    `boxmot/trackers/common/`; shared box support belongs in `common/box/`.
  - Keep shared motion models, Kalman filters, and camera-motion compensation
    under `common/motion/`. Use `models.py` for motion adapters, `tracker.py`
    for tracker integration, and `cmc/registry.py` for CMC construction.
    Numerical noise fitting belongs beside the filters; dataset calibration
    workflows belong under `boxmot/engine/calibration/`. Hyperparameter search
    and search-backend integration belong under `boxmot/engine/tuning/`.
    Tuning can consume calibrated settings; calibration must not depend on
    tuning or its search backends.
  - Declare the primary track representation through `TrackerFamily`: `BOX`
    for AABB/OBB state, `MASK` for mask state, or `MULTIMODAL` when multiple
    primary representations or model memory are fundamental. Family is
    capability metadata, not a directory layer.
  - Declare supported geometry plus accepted/required masks, embeddings, and
    frames as immutable capabilities. Do not infer those contracts from the
    directory name alone.

2) Register the tracker
  - Add one entry to `_TRACKER_MANIFEST` in `boxmot/trackers/common/manifest.py`.
  - Use the canonical public class name and fully qualified implementation path.
  - Add static capability metadata to the registry and a `native_class_path`
    only when that backend exists.
  - Do not re-export tracker classes from implementation packages; public imports are
    generated lazily from the manifest and exposed only from `boxmot`.

3) Add default configuration
  - Create `boxmot/trackers/<name>/config.py` with a frozen `<TrackerClass>Config`
    that owns algorithm fields, runtime defaults, and validation. Register its
    `config_class_path` in the tracker manifest and expose it lazily from `boxmot`.
  - Accept the matching config through `config=`; keep component settings and
    geometry/class selection separate. Constructors and factories share these defaults.
  - Create `boxmot/configs/trackers/<name>.yaml` with tuning ranges and component
    profiles. Every searchable parameter must declare a default; algorithm defaults
    must match the typed config. Use named filters for `kalman.type` defaults and
    search options. Put tuned overrides in presets.

4) Update docs
  - Add a tracker doc page in `docs/trackers/<name>.md`.
  - Add the tracker to `mkdocs.yml` nav.
  - Mention it in `docs/index.md` and `README.md` where trackers are listed.

5) Update tests
  - Register the tracker in `tests/test_config.py` lists so it’s covered by unit tests.

6) Update CI/benchmarks
  - Add the tracker name to workflow matrices/lists in `.github/workflows/`.

7) Commit new files
  - Ensure new tracker code, config, and docs are staged and pushed.

## 10. Integrating OBB Support for New Trackers

When adding oriented bounding box (OBB) support, follow this generic implementation guide.

### Core requirements

- Include `GeometryKind.OBB` in the box tracker's
  `supported_geometry_kinds`; `BoxTracker` derives `supports_obb` and static
  capabilities from that single declaration.
- Inherit `BaseTracker.update()` so its validated input preparation checks
  canonical structures or packed NumPy rows against the configured AABB/OBB
  mode.
- Reuse shared detection plumbing from:
  - `boxmot/trackers/common/base.py`
  - `boxmot/trackers/common/box/base.py`
  - `boxmot/trackers/common/box/geometry.py`
  - `boxmot/trackers/common/detections/layout.py`
- Do not hardcode column indices if layout helpers already provide them:
  - `self.detection_layout.boxes(...)`
  - `self.detection_layout.confidences(...)`
  - `self.detection_layout.classes(...)`
  - `self.detection_layout.with_detection_indices(...)`

### Data contract

- Input detections:
  - AABB: `(x1, y1, x2, y2, conf, cls)` (6 columns)
  - OBB: `(cx, cy, w, h, angle, conf, cls)` (7 columns)
- Output tracks:
  - Canonical `Detections` input returns `Tracks`.
  - Packed NumPy input returns C-contiguous `float64` rows.
  - AABB: 8 columns `(x1, y1, x2, y2, id, conf, cls, det_ind)`
  - OBB: 9 columns `(cx, cy, w, h, angle, id, conf, cls, det_ind)`

### Implementation checklist

1) Split AABB and OBB parsing paths
  - Add explicit detection parsing/init branches for each mode.
  - Preserve `conf`, `cls`, and `det_ind` in both paths.

2) Use a motion model that supports OBB state
  - Keep AABB and OBB state/measurement handling explicit.
  - If OBB adds dimensions (for example angle), ensure `initiate`, `predict`, and `update` all use matching state sizes.
  - For KF-based trackers, keep angle dynamics explicit (`theta`, `v_theta`/`omega`) and prefer damping over hard resets.
  - For non-KF trackers, maintain per-track angular velocity state and apply damping during OBB updates.

3) Keep mode-dependent predict/update logic
  - If velocity/state reset behavior differs between AABB and OBB, implement separate branches.
  - Avoid combining incompatible state assumptions in one path.
  - Do not hard-zero OBB angular velocity after every update unless there is a tracker-specific reason.
  - Preferred default: damp angular velocity each update (for example `omega *= 0.8` or equivalent blend).

4) Wire OBB-aware association
  - Ensure association uses OBB geometry in OBB mode.
  - For IoU distance matching, pass `is_obb=self.is_obb` where applicable.
  - If using `self.asso_func`, verify the OBB association mode is selected in OBB mode.

5) Preserve geometry accessors for downstream consumers
  - Expose `xywha` in OBB mode.
  - Keep `xyxy` available as enclosing AABB for compatibility where needed.
  - Maintain `history_observations` and `id` for plotting and lifecycle logic.

6) Keep OBB plotting/history stable
  - Append post-update OBB geometry to `history_observations`.
  - If angles are used for plotting, add angle continuity handling to avoid wrap/flip artifacts.
  - Before OBB update, resolve equivalent rectangle forms relative to current state:
    - `(w, h, theta)`
    - `(w, h, theta + pi)`
    - `(h, w, theta + pi/2)`
    - `(h, w, theta - pi/2)`
  - Choose the candidate closest to the reference state, then apply damped angular update.

7) Emit schema-correct outputs
  - Canonical input must return `Tracks`; packed NumPy input must return a
    C-contiguous `float64` matrix.
  - Packed AABB outputs must remain 8 columns.
  - Packed OBB outputs must remain 9 columns in the exact order:
    `(cx, cy, w, h, angle, id, conf, cls, det_ind)`.

### Testing expectations

At minimum, add or update tests to cover:

- tracker accepts OBB detections
- packed input returns 9-column OBB output and canonical input returns `Tracks`
- OBB association path uses oriented geometry
- OBB plotting/history path remains stable across frames
- OBB angle update is smooth:
  - track angle moves toward the new detection
  - track angle does not jump the full detection delta when damping is enabled

If shared OBB plumbing changes, also consider extending:

- `tests/unit/engine/tracking/test_inference.py`
- `tests/unit/reid/backends/test_base_backend.py`

### Design rule

Use shared OBB plumbing for detection mode/layout and keep tracker-specific OBB internals limited to algorithm-specific motion and association details.
