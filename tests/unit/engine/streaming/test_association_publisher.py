"""Publication stays bounded and independent of detector/preview progress."""

import threading
import time
from types import SimpleNamespace

import pytest
import torch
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
