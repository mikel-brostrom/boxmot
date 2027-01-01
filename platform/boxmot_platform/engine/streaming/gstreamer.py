"""Optional GStreamer decoding inside the existing killable capture process.

Camera URIs are assigned as typed element properties, never parsed as pipeline
syntax. Native diagnostics stay inside the child because they can contain source
credentials. The parent owns reconnection and forcibly bounds native shutdown.
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from boxmot.engine.tracking.timestamps import LiveTimestamps
from boxmot.utils.config import ConfigurationError
from boxmot_platform.engine.streaming.capture import CapturedFrame, FrameSlot

_INSTALL = (
    "Install boxmot-platform[gstreamer] and the GStreamer 1.20+ introspection, "
    "base, good, bad and libav system packages."
)
_REQUIRED = (
    "uridecodebin",
    "decodebin",
    "videoconvert",
    "capsfilter",
    "appsink",
    "rtspsrc",
    "souphttpsrc",
    "multipartdemux",
    "jpegdec",
    "rtph264depay",
    "h264parse",
    "rtph265depay",
    "h265parse",
)
_DECODERS = {
    "H.264 decoder": (
        "avdec_h264",
        "openh264dec",
        "nvh264dec",
        "vah264dec",
        "vaapih264dec",
        "v4l2h264dec",
        "nvv4l2decoder",
    ),
    "H.265 decoder": (
        "avdec_h265",
        "libde265dec",
        "nvh265dec",
        "vah265dec",
        "vaapih265dec",
        "v4l2h265dec",
        "nvv4l2decoder",
    ),
}


def _bindings() -> tuple[Any, Any]:
    """Load optional GI namespaces only when this backend is explicitly selected."""
    # Optional native bindings fail independently of the default FFmpeg install;
    # translate import/typelib failures into an actionable, credential-free error.
    try:
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstApp, GstVideo
    except (ImportError, ValueError, OSError):
        raise ConfigurationError(f"GStreamer Python bindings or typelibs are unavailable. {_INSTALL}") from None
    # Importing GstApp installs the appsink's typed methods in the GI repository.
    _ = GstApp
    if tuple(Gst.version()[:2]) < (1, 20):
        raise ConfigurationError(f"GStreamer 1.20 or newer is required. {_INSTALL}")
    Gst.init(None)
    return Gst, GstVideo


def validate_backend() -> None:
    """Check the advertised HTTP MJPEG and RTSP H.264/H.265 plugin contract."""
    Gst, _ = _bindings()
    missing = [name for name in _REQUIRED if Gst.ElementFactory.find(name) is None]
    missing.extend(
        label for label, names in _DECODERS.items() if not any(Gst.ElementFactory.find(name) for name in names)
    )
    if missing:
        raise ConfigurationError(f"GStreamer plugins unavailable: {', '.join(missing)}. {_INSTALL}")


def validate_source(
    url: str, timeout_s: float, timestamp_source: str, rtsp_transport: str, decoder_buffering: str
) -> None:
    """Reject unsupported source policies without including their private values."""
    try:
        parts = urlsplit(url)
        valid = (
            isinstance(url, str) and parts.scheme.lower() in ("http", "https", "rtsp", "rtsps") and bool(parts.hostname)
        )
        _ = parts.port
    except (AttributeError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ConfigurationError("GStreamer capture requires an HTTP(S) or RTSP(S) camera URL.")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ConfigurationError("GStreamer capture timeout must be finite and positive.")
    if timestamp_source not in ("capture", "media"):
        raise ConfigurationError("GStreamer timestamp_source must be 'capture' or 'media'.")
    if rtsp_transport not in ("auto", "tcp", "udp") or decoder_buffering not in ("default", "low_latency"):
        raise ConfigurationError("Invalid GStreamer transport or buffering policy.")


@dataclass
class CapturePipeline:
    """Keep asynchronous setup failures alongside the pipeline and its appsink."""

    pipeline: Any
    sink: Any
    failed: threading.Event


def _configure_source(source: Any, timeout_s: float, rtsp_transport: str, decoder_buffering: str) -> None:
    """Apply protocol options to the source created by uridecodebin."""
    factory = source.get_factory()
    name = factory.get_name() if factory is not None else ""
    if name == "rtspsrc":
        source.set_property("tcp-timeout", int(timeout_s * 1_000_000))
        if rtsp_transport != "auto":
            # GstRTSPLowerTrans flags: UDP=1, TCP=4; avoid a separate typelib.
            source.set_property("protocols", 4 if rtsp_transport == "tcp" else 1)
        if decoder_buffering == "low_latency":
            source.set_property("latency", 0)
            source.set_property("drop-on-latency", True)
    elif name == "souphttpsrc":
        source.set_property("timeout", max(1, math.ceil(timeout_s)))


def build_pipeline(
    Gst: Any, url: str, timeout_s: float, rtsp_transport: str, decoder_buffering: str
) -> CapturePipeline:
    """Decode the selected video stream and retain only the latest BGR sample."""
    pipeline = Gst.Pipeline.new(None)
    failed = threading.Event()
    try:
        source = Gst.ElementFactory.make("uridecodebin", "camera-source")
        converter = Gst.ElementFactory.make("videoconvert", "bgr-converter")
        capsfilter = Gst.ElementFactory.make("capsfilter", "bgr-caps")
        sink = Gst.ElementFactory.make("appsink", "frames")
        if any(element is None for element in (source, converter, capsfilter, sink)):
            raise RuntimeError("GStreamer capture elements could not be created.")
        source.set_property("uri", url)
        # Decoder output can carry additional caps features (for example video
        # metadata). Stop at any raw-video memory feature and let videoconvert
        # negotiate the CPU BGR appsink contract below.
        source.set_property("caps", Gst.Caps.from_string("video/x-raw(ANY)"))
        source.set_property("expose-all-streams", False)
        capsfilter.set_property("caps", Gst.Caps.from_string("video/x-raw,format=BGR"))
        for name, value in (
            ("sync", False),
            ("max-buffers", 1),
            ("drop", True),
            ("enable-last-sample", False),
            ("wait-on-eos", False),
        ):
            sink.set_property(name, value)
        for element in (source, converter, capsfilter, sink):
            pipeline.add(element)
        if not converter.link(capsfilter) or not capsfilter.link(sink):
            raise RuntimeError("GStreamer capture elements could not be linked.")

        def source_setup(_decode: Any, native_source: Any) -> None:
            try:
                _configure_source(native_source, timeout_s, rtsp_transport, decoder_buffering)
            except Exception:
                failed.set()

        def element_added(_decode: Any, _sub_bin: Any, element: Any) -> None:
            try:
                factory = element.get_factory()
                if factory is not None and factory.get_name() == "multipartdemux":
                    # Camera MJPEG is one indefinitely open stream. Without
                    # this, decodebin waits for more streams before exposing
                    # its decoded video pad and never completes preroll.
                    element.set_property("single-stream", True)
            except Exception:
                failed.set()

        def pad_added(_decode: Any, pad: Any) -> None:
            try:
                caps = pad.get_current_caps() or pad.query_caps(None)
                if caps is None or caps.get_size() == 0 or caps.get_structure(0).get_name() != "video/x-raw":
                    return
                target = converter.get_static_pad("sink")
                if not target.is_linked() and pad.link(target) != Gst.PadLinkReturn.OK:
                    failed.set()
            except Exception:
                failed.set()

        source.connect("source-setup", source_setup)
        source.connect("deep-element-added", element_added)
        source.connect("pad-added", pad_added)
        return CapturePipeline(pipeline, sink, failed)
    except BaseException:
        pipeline.set_state(Gst.State.NULL)
        raise


def _media_position_ms(Gst: Any, sample: Any, buffer: Any) -> float:
    """Convert valid PTS through its segment into the source stream timeline."""
    segment = sample.get_segment()
    if buffer.pts == Gst.CLOCK_TIME_NONE or segment is None or segment.format != Gst.Format.TIME:
        raise ValueError("GStreamer media timestamps require valid PTS and a time segment.")
    stream_time = segment.to_stream_time(Gst.Format.TIME, buffer.pts)
    if stream_time == Gst.CLOCK_TIME_NONE:
        raise ValueError("GStreamer media timestamp lies outside its time segment.")
    return stream_time / Gst.MSECOND


def publish_sample(
    Gst: Any, GstVideo: Any, sample: Any, slot: FrameSlot, index: int, timestamps: LiveTimestamps
) -> None:
    """Copy mapped BGR pixels into the shared slot before releasing native memory."""
    captured_at, wall_time = time.monotonic(), time.time()
    caps, buffer = sample.get_caps(), sample.get_buffer()
    if caps is None or buffer is None:
        raise ValueError("GStreamer sample has no video caps or buffer.")
    info = GstVideo.VideoInfo.new_from_caps(caps)
    if info is None or info.finfo.name != "BGR" or info.width <= 0 or info.height <= 0:
        raise ValueError("GStreamer sample is not a valid BGR frame.")
    if info.width * info.height * 3 > len(slot.pixels):
        raise ValueError("Camera frame exceeds the configured BGR frame capacity.")
    metadata = GstVideo.buffer_get_video_meta(buffer)
    stride, offset = (
        (metadata.stride[0], metadata.offset[0]) if metadata is not None else (info.stride[0], info.offset[0])
    )
    if stride < info.width * 3 or offset < 0:
        raise ValueError("GStreamer BGR frame has an unsupported row layout.")
    position = _media_position_ms(Gst, sample, buffer) if timestamps.source == "media" else None
    timestamp = timestamps.resolve(captured_at=captured_at, position_ms=position)
    success, mapped = buffer.map(Gst.MapFlags.READ)
    if not success:
        raise RuntimeError("GStreamer video buffer could not be mapped.")
    try:
        required = offset + (info.height - 1) * stride + info.width * 3
        if required > mapped.size or required > len(mapped.data):
            raise ValueError("GStreamer BGR buffer is shorter than its video layout.")
        image = np.ndarray(
            (info.height, info.width, 3),
            dtype=np.uint8,
            buffer=mapped.data,
            offset=offset,
            strides=(stride, 3, 1),
        )
        image.flags.writeable = False
        slot.put(CapturedFrame(image, index, timestamp, captured_at, wall_time))
    finally:
        buffer.unmap(mapped)


def consume(
    Gst: Any, GstVideo: Any, state: CapturePipeline, timeout_s: float, slot: FrameSlot, stop: Any, timestamp_source: str
) -> None:
    """Poll a bounded sink until stop, EOS/error, invalid timing or inactivity."""
    pipeline, sink = state.pipeline, state.sink
    try:
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            return
        bus = pipeline.get_bus()
        timestamps = LiveTimestamps(timestamp_source)
        index = 0
        last_received = time.monotonic()
        while not stop.is_set() and not state.failed.is_set():
            sample = sink.try_pull_sample(100 * Gst.MSECOND)
            if sample is not None:
                publish_sample(Gst, GstVideo, sample, slot, index, timestamps)
                index += 1
                last_received = time.monotonic()
            else:
                # Never parse/log native errors: their debug text can contain
                # credentialed URIs. The supervisor reports a generic disconnect.
                if bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS) is not None:
                    return
                if time.monotonic() - last_received > timeout_s:
                    return
    finally:
        # A faulty plugin can block here; NetworkCapture.close still terminates
        # or kills this isolated process within its existing shutdown budget.
        pipeline.set_state(Gst.State.NULL)


def capture(
    url: str,
    timeout_s: float,
    slot: FrameSlot,
    stop: Any,
    timestamp_source: str,
    rtsp_transport: str,
    decoder_buffering: str,
) -> None:
    """Run optional native decoding under the same process supervisor as FFmpeg."""
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 2)
    # Debug files bypass stderr and can include credentials. Disable inherited
    # native diagnostics before initialization, then disable the debug subsystem.
    os.environ["GST_DEBUG"] = "0"
    os.environ.pop("GST_DEBUG_FILE", None)
    os.environ.pop("GST_DEBUG_DUMP_DOT_DIR", None)
    validate_source(url, timeout_s, timestamp_source, rtsp_transport, decoder_buffering)
    Gst, GstVideo = _bindings()
    Gst.debug_set_active(False)
    state = build_pipeline(Gst, url, timeout_s, rtsp_transport, decoder_buffering)
    consume(Gst, GstVideo, state, timeout_s, slot, stop, timestamp_source)
