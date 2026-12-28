"""Publication stays bounded and independent of detector/preview progress."""

import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from boxmot_platform.association.engine import _embedding
from boxmot_platform.association.limits import MAX_EMBEDDING_DIMENSIONS, MAX_OBSERVATION_BYTES
from boxmot_platform.engine.association.store import _validate
from boxmot_platform.engine.config.association import AssociationConfig, AssociationPublisherConfig
from boxmot_platform.engine.config.streams import StreamConfig
from boxmot_platform.engine.streaming.association import AssociationPublisher

from boxmot.utils.config import ConfigurationError


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fps": float("nan")},
        {"queue_size": True},
        {"time_offset_s": float("inf")},
        {"include_embeddings": True},
        {"max_queue_rows": 100001},
    ],
)
def test_invalid_publisher_config(kwargs):
    with pytest.raises(ConfigurationError):
        AssociationPublisherConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": False},
        {"reorder_delay_s": 5},
        {"algorithm": {"unexpected": 1}},
        {"algorithm": {"confirmation_observations": 1}},
        {"database_url_env": "bad-url"},
    ],
)
def test_invalid_worker_config(kwargs):
    with pytest.raises(ConfigurationError):
        AssociationConfig(**kwargs)


def test_stream_config_uses_typed_publisher():
    config = StreamConfig(camera_id="north", association={"enabled": True, "time_offset_s": -0.2})
    assert config.association.time_offset_s == -0.2
    with pytest.raises(ConfigurationError):
        StreamConfig(camera_id="north", association={"surprise": 1})
    with pytest.raises(ConfigurationError, match="tracking.reid"):
        StreamConfig(
            camera_id="north",
            tracking={"experiment": None},
            association={"enabled": True, "include_embeddings": True, "embedding_model": "encoder-v1"},
        )
    assert StreamConfig(
        camera_id="north",
        tracking={"reid": "osnet_x0_25_msmt17"},
        association={"enabled": True, "include_embeddings": True, "embedding_model": "encoder-v1"},
    )


def test_publication_maps_detection_embeddings_and_ignores_predictions(monkeypatch):
    delivered = []
    done = threading.Event()

    class Store:
        def __init__(self, env):
            pass

        def publish(self, payload, **kwargs):
            delivered.append(payload)
            done.set()
            return {"queued": 1, "dropped": 0, "reason": "published"}

        def close(self):
            pass

    monkeypatch.setattr("boxmot_platform.engine.association.store.AssociationStore", Store)
    rows = [
        dict(track_id=42, class_id=0, score=0.9, geometry=[1, 2, 3, 4], geometry_mode="aabb", detection_index=1),
        dict(track_id=43, class_id=0, score=0.9, geometry=[1, 2, 3, 4], geometry_mode="aabb", detection_index=-1),
    ]
    monkeypatch.setattr("boxmot_platform.engine.streaming.association._json_tracks", lambda *args, **kwargs: rows)
    config = AssociationPublisherConfig(
        enabled=True, time_offset_s=-0.2, include_embeddings=True, embedding_model="encoder-sha256:123"
    )
    publisher = AssociationPublisher("TEST_DB", config, SimpleNamespace(camera_id="north"))
    try:
        publisher.submit(
            SimpleNamespace(detections=SimpleNamespace(embeddings=torch.tensor([[1.0, 0.0], [0.0, 1.0]]))),
            session_id="session",
            generation=1,
            sequence=7,
            timestamp_s=12,
            captured_at=100,
            width=100,
            height=80,
        )
        assert done.wait(2)
        payload = delivered[0]
        assert payload["observed_at"] == 99.8
        assert payload["timestamp_s"] == 12 and payload["clock_source"] == "decoder_receipt"
        assert len(payload["tracks"]) == 1 and payload["tracks"][0]["embedding"] == [0.0, 1.0]
        assert "image" not in payload
    finally:
        publisher.close()


def test_slow_database_never_blocks_submit_and_memory_stays_bounded(monkeypatch):
    entered, release = threading.Event(), threading.Event()

    class Store:
        def __init__(self, env):
            pass

        def publish(self, payload, **kwargs):
            entered.set()
            release.wait(3)
            return {"queued": 1, "dropped": 0, "reason": "published"}

        def close(self):
            pass

    monkeypatch.setattr("boxmot_platform.engine.association.store.AssociationStore", Store)
    monkeypatch.setattr("boxmot_platform.engine.streaming.association._json_tracks", lambda *args, **kwargs: [])
    publisher = AssociationPublisher(
        "TEST_DB", AssociationPublisherConfig(enabled=True, fps=60, queue_size=1), SimpleNamespace(camera_id="north")
    )
    try:

        def submit(sequence):
            publisher._next = 0
            publisher.submit(
                SimpleNamespace(detections=SimpleNamespace(embeddings=None)),
                session_id="s",
                generation=1,
                sequence=sequence,
                timestamp_s=sequence,
                captured_at=time.time(),
                width=100,
                height=80,
            )

        submit(1)
        assert entered.wait(2)
        start = time.monotonic()
        for sequence in range(2, 50):
            submit(sequence)
        assert time.monotonic() - start < 0.5
        assert publisher._queue.qsize() <= 1
        assert publisher.dropped > 0
        assert publisher.snapshot()["pending_bytes"] < 3000
    finally:
        release.set()
        publisher.close()


def test_ended_session_does_not_delay_reconnected_session(monkeypatch):
    from boxmot_platform.attributes.streams import OwnershipLost

    delivered = threading.Event()

    class Store:
        def __init__(self, env):
            pass

        def publish(self, payload, **kwargs):
            if payload["session_id"] == "ended":
                raise OwnershipLost("Stream session is no longer active.")
            delivered.set()
            return {"queued": 1, "dropped": 0, "reason": "queued"}

        def close(self):
            pass

    monkeypatch.setattr("boxmot_platform.engine.association.store.AssociationStore", Store)
    monkeypatch.setattr("boxmot_platform.engine.streaming.association._json_tracks", lambda *args, **kwargs: [])
    publisher = AssociationPublisher(
        "TEST_DB", AssociationPublisherConfig(enabled=True), SimpleNamespace(camera_id="north")
    )
    try:
        for session in ("ended", "reconnected"):
            publisher._next = 0
            publisher.submit(
                SimpleNamespace(detections=SimpleNamespace()),
                session_id=session,
                generation=1,
                sequence=0,
                timestamp_s=0,
                captured_at=time.time(),
                width=100,
                height=80,
            )
        assert delivered.wait(2)
        assert publisher.dropped == 1 and publisher.failures == 0
    finally:
        publisher.close()


@pytest.fixture
def buffered_publisher(monkeypatch):
    """Keep publication in memory to inspect descriptor bytes and exact bounds."""
    monkeypatch.setattr(AssociationPublisher, "_run", lambda self: self._stop.wait())
    monkeypatch.setattr(
        "boxmot_platform.engine.streaming.association._json_tracks",
        lambda result, **_: [
            dict(
                track_id=index, class_id=0, score=0.9, geometry=[1, 2, 3, 4],
                geometry_mode="aabb", detection_index=index,
            )
            for index in range(len(result.detections.embeddings))
        ],
    )
    publisher = AssociationPublisher(
        "TEST_DB",
        AssociationPublisherConfig(enabled=True, include_embeddings=True, embedding_model="lmbn-n-cuhk03-d/default"),
        SimpleNamespace(camera_id="north"),
    )
    try:
        yield publisher
    finally:
        publisher.close()


def _submit_embeddings(publisher, embeddings):
    """Send actual detector tensors through the normal publisher conversion."""
    publisher._next = 0
    publisher.submit(
        SimpleNamespace(detections=SimpleNamespace(embeddings=embeddings)),
        session_id="session",
        generation=1,
        sequence=publisher.queued,
        timestamp_s=12,
        captured_at=time.time(),
        width=100,
        height=80,
    )


def test_full_lmbn_descriptors_pass_publisher_store_and_engine_without_truncation(buffered_publisher):
    embeddings = torch.linspace(-1, 1, 3584).repeat(6, 1)
    _submit_embeddings(buffered_publisher, embeddings)
    payload, size, _ = buffered_publisher._queue.get_nowait()
    assert 256 * 1024 < size <= MAX_OBSERVATION_BYTES
    assert _validate(payload) == size
    assert [track["embedding"] for track in payload["tracks"]] == embeddings.tolist()
    assert buffered_publisher.missing_embeddings == buffered_publisher.dropped == 0
    vector, model = _embedding(payload["tracks"][0])
    assert len(vector) == 3584 and model == "lmbn-n-cuhk03-d/default"
    assert buffered_publisher.config.max_queue_bytes == 16 * 1024 * 1024


def test_oversized_descriptors_are_omitted_and_rejected_by_store(buffered_publisher):
    _submit_embeddings(buffered_publisher, torch.ones((1, MAX_EMBEDDING_DIMENSIONS + 1)))
    payload, _, _ = buffered_publisher._queue.get_nowait()
    assert "embedding" not in payload["tracks"][0]
    assert buffered_publisher.missing_embeddings == 1
    payload["tracks"][0].update(embedding=[1.0] * (MAX_EMBEDDING_DIMENSIONS + 1), embedding_model="test")
    with pytest.raises(ValueError, match="1 to 4096"):
        _validate(payload)


def test_large_appearance_payload_remains_bounded_in_publisher_and_store(buffered_publisher):
    embeddings = torch.linspace(-1, 1, 3584).repeat(24, 1)
    _submit_embeddings(buffered_publisher, embeddings)
    assert buffered_publisher.queued == 0
    assert buffered_publisher.dropped == 1 and buffered_publisher.reason == "payload_limit"
    _submit_embeddings(buffered_publisher, embeddings[:1])
    payload, _, _ = buffered_publisher._queue.get_nowait()
    track = payload["tracks"][0]
    payload["tracks"] = [{**track, "track_id": index} for index in range(24)]
    with pytest.raises(ValueError, match="1 MiB"):
        _validate(payload)


def test_appearance_payload_respects_existing_total_queue_byte_cap(buffered_publisher):
    embeddings = torch.linspace(-1, 1, 3584).repeat(6, 1)
    buffered_publisher.config = replace(buffered_publisher.config, max_queue_bytes=MAX_OBSERVATION_BYTES)
    for _ in range(3):
        _submit_embeddings(buffered_publisher, embeddings)
    assert buffered_publisher.queued == 2 and buffered_publisher.dropped == 1
    assert buffered_publisher.reason == "memory_limit"
    assert buffered_publisher.snapshot()["pending_bytes"] <= buffered_publisher.config.max_queue_bytes
