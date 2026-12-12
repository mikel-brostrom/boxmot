# Installation

BoxMOT supports Python **3.10–3.13**. Install it in a virtual environment, then
add the dependencies needed for your detector or workflow.

## Quick install

Install BoxMOT and the Ultralytics backend used in the tracking examples:

```bash
pip install boxmot "ultralytics>=8.4.58"
boxmot --help
boxmot track --source video.mp4 --detector yolov8n --tracker bytetrack --save
```

Replace `video.mp4` with your video. The first run downloads the detector
weights. See [Track](../modes/track.md) for webcams, streams, and output options.

If you supply your own detections, `pip install boxmot` provides the local CLI,
Python API, trackers, and core ReID stack without a detector package. The
Apache-2.0 package includes `track`, `materialize`, `eval`, `tune`, ReID
training/evaluation/export, native `build`, `install` and the interactive `ui`.
The AGPL online platform is excluded from both the PyPI wheel and source
distribution; use the [platform installation](#online-platform) below.

The commands above use the standard PyPI PyTorch build. For CPU-only or CUDA
13.0 wheels, follow [PyTorch and source setup](pytorch.md).

## Mode-specific extras

Add optional dependencies to an installed BoxMOT environment with `install`:

```bash
boxmot install --extra onnx
boxmot install --extra evolve --extra research
```

| Workflow | Extra | Guide |
| --- | --- | --- |
| Ultralytics and YOLOX detectors (source checkout) | `yolo` | [Source installation](pytorch.md#source-checkout) |
| RT-DETR v2 detectors | `rtdetr` | [Detector models](../config/detectors.md) |
| Track attributes with Ollama/vLLM | `attributes` | [Track Attributes](../config/attributes.md) |
| Hyperparameter tuning | `evolve` | [Tune](../modes/tune.md) |
| Code-evolution research | `research` | [Research](../modes/research.md) |
| MOTS mask evaluation | `mots` | [EagerMOT](../trackers/eagermot.md) |
| Reference TrackEval comparison | `trackeval` | [Evaluation](../guides/evaluation.md) |
| ONNX export and inference | `onnx` | [Export](../modes/export.md) |
| Core ML export and inference | `coreml` | [Export](../modes/export.md) |
| OpenVINO export and inference | `onnx` and `openvino` | [Export](../modes/export.md) |
| TFLite export and inference | `tflite` | [Export](../modes/export.md) |

The `yolo` extra includes YOLOX, which uses the repository's dependency and
build overrides; use the source workflow when you need that backend. The quick
install above is sufficient for Ultralytics detectors such as `yolov8n`.
Attribute extraction works through the local CLI and Python API with
`pip install "boxmot[attributes]"`. Install camera services and durable
multi-camera storage with the separate [platform project](#online-platform).

Core ML requires macOS. TensorRT needs a compatible CUDA/NVIDIA stack and
[separate installation steps](../modes/install.md#tensorrt). KITTI 2D evaluation
uses built-in metrics and does not require `trackeval`.

Dependency checks report an installation command when a workflow needs more
packages. To target a specific Python interpreter, run:

```bash
python -m boxmot.engine.cli install --extra onnx
```

See [Install dependencies](../modes/install.md) for custom requirements. For
source checkouts, continue using `uv sync` with the selected
[PyTorch profile](pytorch.md); `boxmot install` does not accept `cpu` or `cu130`.

## Online platform

The AGPL-3.0-or-later platform provides `cameras`, `associate`, `monitor`,
`stream`, `stream-db`, `stream-outputs`, and the HTTP tracker service
through the separate `boxmot-platform` package and CLI. Its source lives in `platform/`. Use the
[platform images](../integrations/docker.md) and
[Helm deployment](../integrations/kubernetes.md), or install an editable source
checkout:

```bash
git clone https://github.com/mikel-brostrom/boxmot.git
cd boxmot
pip install "uv==0.13.7"
uv sync --extra cpu --extra yolo --group platform
uv run --no-sync python -m boxmot_platform.engine.cli stream --help
```

Use `cu130` instead of `cpu` for CUDA 13.0. Keep the checkout available and
repeat the selected extras and `--group platform` on later syncs. Run the HTTP service from this
checkout with `uv run --no-sync python -m boxmot_platform.engine.service`; see
[Service deployment](../guides/deployment.md) for configuration. There is no
`boxmot-service` console command in the PyPI package.

### GStreamer capture

FFmpeg capture works with the normal platform installation. For GStreamer,
the platform uses PyGObject directly; OpenCV does not need GStreamer support.
Install the native libraries first. On Debian Bookworm or Ubuntu 24.04:

```bash
sudo apt-get install build-essential pkg-config python3-dev libcairo2-dev \
  libgirepository1.0-dev gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 \
  gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-libav
uv sync --extra cpu --extra yolo --group platform --group gstreamer
```

Use the development headers matching your Python interpreter when it differs
from the system Python. Repeat `--group gstreamer` on later syncs. The separate
platform package also exposes a `gstreamer` extra for wheel installations.
The platform's `cli-cpu` and `cli-gpu` Docker images include these dependencies.
Choose **GStreamer** in Cameras, or set `capture_backend: gstreamer` in a stream
YAML file passed to `boxmot-platform stream --config PATH`.

Third-party components and model weights retain their own licenses. The root
[LICENSE](https://github.com/mikel-brostrom/boxmot/blob/master/LICENSE) defines
the exact library/platform scope.

## Other installation options

| Setup | Guide |
| --- | --- |
| Source checkout, CPU-only Torch, or CUDA 13.0 Torch | [PyTorch and source setup](pytorch.md) |
| Containerized CLI | [Docker](../integrations/docker.md) |
| Detection-to-track HTTP service | [Service deployment](../guides/deployment.md) |
| Native C++ tracker backends | [Native dependencies and builds](../native/index.md#building) |
| Development and documentation tools | [Contributing](../contributing/index.md) |

## Verify the Python API

```python
import boxmot
from boxmot.trackers import TrackerSpec

tracker = boxmot.create_tracker(TrackerSpec(name="bytetrack"))
print(boxmot.__version__, tracker.requirements)
```

Continue with the [overview](../index.md), [CLI workflows](../modes/index.md),
or [Python API](../python/index.md).
