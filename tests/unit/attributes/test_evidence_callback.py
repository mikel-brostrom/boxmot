"""Atomic PostgreSQL result/evidence commits and offline archive retention."""

from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from uuid import uuid4

import pytest
import torch
from boxmot_platform.attributes.database import connect
from boxmot_platform.attributes.evidence import lock_evidence, prune_evidence
from boxmot_platform.attributes.session import create_stream_attribute_enricher
from boxmot_platform.attributes.spool import AttributeSpool
from boxmot_platform.attributes.streams import CameraLease, maintain_database
from boxmot_platform.engine.config.monitor import PreviewConfig

from boxmot.attributes import AttributeConfig, AttributeEnricher
from boxmot.attributes.models import AttributeSample
from boxmot.structures import Boxes, Frame, Tracks

ENV = "BOXMOT_ATTRIBUTES_DATABASE_URL"
JPEG = b"\xff\xd8\xfffixture-jpeg"


@pytest.fixture
def archive(attribute_database):
    """Allocate a camera policy and remove only this test's independent evidence."""
    lease = CameraLease("evidence-" + uuid4().hex, ENV, renew_s=1)
    policy = asdict(PreviewConfig(enabled=True))
    attribute_database.execute(
        "INSERT INTO boxmot_attributes.archive_policies(camera_id,config) VALUES (%s,%s::jsonb)",
        (lease.camera_id, json.dumps(policy)),
    )
    try:
        yield lease, policy
    finally:
        lease.close()
        for table in ("retained_crops", "frames", "archive_policies", "camera_leases"):
            attribute_database.execute(f"DELETE FROM boxmot_attributes.{table} WHERE camera_id=%s", (lease.camera_id,))


class Backend:
    """Capture actual inputs and support deterministic failure or cancellation."""

    def __init__(self, outcome: str = "completed") -> None:
        self.outcome = outcome
        self.entered = threading.Event()
        self.images: tuple[bytes, ...] = ()

    async def extract(self, _track, _samples, images):
        self.images = tuple(images)
        self.entered.set()
        if self.outcome == "cancelled":
            await asyncio.sleep(30)
        if self.outcome == "failed":
            raise ValueError("fixture inference failure")
        return {"color": "blue"}

    async def aclose(self):
        pass


def submit(session: AttributeEnricher, index: int) -> None:
    """Submit distinct image pixels with stable source identity."""
    frame = Frame(torch.full((3, 16, 16), index * 100, dtype=torch.uint8), f"camera/{index}", "camera", index)
    tracks = Tracks(
        Boxes(torch.tensor([[1, 1, 14, 14]], dtype=torch.float32)),
        torch.tensor([7], dtype=torch.int64),
        torch.ones(1),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
        frame.sample_id,
    )
    session.update(frame, tracks)


def config(batch_size: int = 1) -> AttributeConfig:
    return AttributeConfig(
        model="fixture", prompt="Describe.", schema={"type": "object"}, sample_every=1, batch_size=batch_size
    )


def enqueue(work: AttributeSpool, sample_id: str = "camera/0", image: bytes = JPEG, track_id: int = 7) -> None:
    sample = AttributeSample(sample_id, 0, 0.0)
    with work.transaction():
        work.observe(1, "camera", track_id, 0, 1, sample)
        work.append(1, track_id, 1, sample, image)


def test_success_commits_original_crops_and_result_together(archive, attribute_database):
    lease, _ = archive
    backend = Backend()
    session = create_stream_attribute_enricher(config(2), backend=backend, ownership=lease)
    try:
        submit(session, 0)
        submit(session, 1)
        outcomes = list(session.finish())
        assert len(outcomes) == 1 and outcomes[0].status == "completed"
        rows = attribute_database.execute(
            """SELECT image,metadata FROM boxmot_attributes.retained_crops
            WHERE camera_id=%s ORDER BY sample""",
            (lease.camera_id,),
        ).fetchall()
        assert tuple(row["image"] for row in rows) == backend.images
        assert backend.images[0] != backend.images[1]
        assert [row["metadata"]["sample_id"] for row in rows] == ["camera/0", "camera/1"]
        assert all(row["metadata"]["session_id"] == session.run_id for row in rows)
        assert (
            attribute_database.execute(
                "SELECT count(*) AS n FROM boxmot_attributes.crops WHERE run_id=%s", (session.run_id,)
            ).fetchone()["n"]
            == 0
        )
    finally:
        session.close()


def test_archive_failure_rolls_back_result_and_preserves_queued_input(archive, attribute_database, monkeypatch):
    from boxmot_platform.attributes import spool

    lease, _ = archive
    work = AttributeSpool(config(), uuid4().hex, ownership=lease)
    retain = spool.retain_crops

    def fail_after_insert(*args):
        retain(*args)
        raise RuntimeError("fixture evidence write failed")

    try:
        enqueue(work)
        job = work.claim()
        monkeypatch.setattr(spool, "retain_crops", fail_after_insert)
        with pytest.raises(RuntimeError, match="fixture evidence write failed"):
            work.complete(job, values={"color": "blue"})
        assert work.latest(1, [7]) == {}
        assert (
            attribute_database.execute(
                "SELECT count(*) AS n FROM boxmot_attributes.events WHERE run_id=%s", (work.run_id,)
            ).fetchone()["n"]
            == 0
        )
        assert (
            attribute_database.execute(
                "SELECT count(*) AS n FROM boxmot_attributes.retained_crops WHERE camera_id=%s", (lease.camera_id,)
            ).fetchone()["n"]
            == 0
        )
        assert (
            attribute_database.execute(
                "SELECT image FROM boxmot_attributes.crops WHERE run_id=%s", (work.run_id,)
            ).fetchone()["image"]
            == JPEG
        )
        assert work.pending_count == 1
        monkeypatch.setattr(spool, "retain_crops", retain)
        work.complete(job, values={"color": "blue"})
        assert work.pending_count == 0
        assert (
            attribute_database.execute(
                "SELECT image FROM boxmot_attributes.retained_crops WHERE camera_id=%s", (lease.camera_id,)
            ).fetchone()["image"]
            == JPEG
        )
    finally:
        work.close()


@pytest.mark.parametrize("mode", ["disabled", "finite"])
def test_disabled_policies_and_finite_runs_do_not_retain_crops(archive, attribute_database, mode):
    lease, policy = archive
    if mode == "disabled":
        policy["enabled"] = False
        attribute_database.execute(
            "UPDATE boxmot_attributes.archive_policies SET config=%s::jsonb WHERE camera_id=%s",
            (json.dumps(policy), lease.camera_id),
        )
    work = AttributeSpool(config(), uuid4().hex, ownership=None if mode == "finite" else lease)
    try:
        enqueue(work)
        assert work.complete(work.claim(), values={"color": "blue"}).status == "completed"
        assert (
            attribute_database.execute(
                "SELECT count(*) AS n FROM boxmot_attributes.retained_crops WHERE camera_id=%s", (lease.camera_id,)
            ).fetchone()["n"]
            == 0
        )
    finally:
        work.close()


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
def test_unsuccessful_analysis_does_not_retain_crops(archive, attribute_database, outcome):
    lease, _ = archive
    backend = Backend(outcome)
    session = create_stream_attribute_enricher(config(), backend=backend, ownership=lease)
    try:
        submit(session, 0)
        assert backend.entered.wait(2)
        if outcome == "cancelled":
            session.cancel()
            outcomes = session.poll()
        else:
            outcomes = list(session.finish())
        assert len(outcomes) == 1 and outcomes[0].status == outcome
        assert (
            attribute_database.execute(
                "SELECT count(*) AS n FROM boxmot_attributes.retained_crops WHERE camera_id=%s", (lease.camera_id,)
            ).fetchone()["n"]
            == 0
        )
    finally:
        session.close()


def test_crop_size_retention_keeps_newest_inputs_and_preserves_event_history(archive, attribute_database):
    lease, policy = archive
    work = AttributeSpool(config(), uuid4().hex, ownership=lease)
    try:
        enqueue(work, "first")
        work.complete(work.claim(), values={"value": "first"})
        size = attribute_database.execute(
            "SELECT size FROM boxmot_attributes.retained_crops WHERE camera_id=%s", (lease.camera_id,)
        ).fetchone()["size"]
        policy["crop_max_bytes"] = size + 16
        attribute_database.execute(
            "UPDATE boxmot_attributes.archive_policies SET config=%s::jsonb WHERE camera_id=%s",
            (json.dumps(policy), lease.camera_id),
        )
        enqueue(work, "second", track_id=8)
        work.complete(work.claim(), values={"value": "second"})
        rows = attribute_database.execute(
            "SELECT sample FROM boxmot_attributes.retained_crops WHERE camera_id=%s", (lease.camera_id,)
        ).fetchall()
        assert [row["sample"] for row in rows] == ["second"]
        assert (
            attribute_database.execute(
                "SELECT count(*) AS n FROM boxmot_attributes.events WHERE run_id=%s", (work.run_id,)
            ).fetchone()["n"]
            == 2
        )
        work.poll(10)
        maintain_database(ENV, max_history_bytes=1)
        assert (
            attribute_database.execute(
                "SELECT count(*) AS n FROM boxmot_attributes.events WHERE run_id=%s", (work.run_id,)
            ).fetchone()["n"]
            == 0
        )
        assert (
            attribute_database.execute(
                "SELECT sample FROM boxmot_attributes.retained_crops WHERE camera_id=%s", (lease.camera_id,)
            ).fetchone()["sample"]
            == "second"
        )
    finally:
        work.close()


@pytest.mark.parametrize("image_size,byte_cap", [(len(JPEG), 1), (4 * 1024 * 1024 + 1, 128 * 1024 * 1024)])
def test_oversized_evidence_expires_without_losing_completed_result(archive, attribute_database, image_size, byte_cap):
    lease, policy = archive
    policy["crop_max_bytes"] = byte_cap
    attribute_database.execute(
        "UPDATE boxmot_attributes.archive_policies SET config=%s::jsonb WHERE camera_id=%s",
        (json.dumps(policy), lease.camera_id),
    )
    work = AttributeSpool(config(), uuid4().hex, ownership=lease)
    try:
        enqueue(work, image=JPEG + b"x" * (image_size - len(JPEG)))
        result = work.complete(work.claim(), values={"color": "blue"})
        assert result.status == "completed" and work.pending_count == 0
        assert (
            attribute_database.execute(
                "SELECT count(*) AS n FROM boxmot_attributes.retained_crops WHERE camera_id=%s", (lease.camera_id,)
            ).fetchone()["n"]
            == 0
        )
        assert (
            attribute_database.execute(
                "SELECT payload->>'status' AS status FROM boxmot_attributes.events WHERE run_id=%s", (work.run_id,)
            ).fetchone()["status"]
            == "completed"
        )
    finally:
        work.close()


def test_offline_maintenance_prunes_expired_evidence_without_camera_lease(archive, attribute_database):
    lease, _ = archive
    work = AttributeSpool(config(), uuid4().hex, ownership=lease)
    try:
        enqueue(work)
        work.complete(work.claim(), values={"color": "blue"})
    finally:
        work.close()
    lease.close()
    attribute_database.execute("DELETE FROM boxmot_attributes.camera_leases WHERE camera_id=%s", (lease.camera_id,))
    attribute_database.execute(
        "UPDATE boxmot_attributes.retained_crops SET retained=0 WHERE camera_id=%s", (lease.camera_id,)
    )
    attribute_database.execute(
        """INSERT INTO boxmot_attributes.frames(id,camera_id,seen,session,generation,observed,metadata,image,size)
        SELECT %s||n,%s,0,'stopped',0,0,'{}',%s,1 FROM generate_series(1,1100) n""",
        (uuid4().hex, lease.camera_id, JPEG),
    )
    maintain_database(ENV)
    for table in ("frames", "retained_crops"):
        assert (
            attribute_database.execute(
                f"SELECT count(*) AS n FROM boxmot_attributes.{table} WHERE camera_id=%s", (lease.camera_id,)
            ).fetchone()["n"]
            == 0
        )


def test_archive_maintenance_skips_busy_writer_then_enforces_frame_count(archive, attribute_database):
    lease, policy = archive
    policy["max_frames"] = 1
    attribute_database.execute(
        "UPDATE boxmot_attributes.archive_policies SET config=%s::jsonb WHERE camera_id=%s",
        (json.dumps(policy), lease.camera_id),
    )
    attribute_database.execute(
        """INSERT INTO boxmot_attributes.frames(id,camera_id,seen,session,generation,observed,metadata,image,size)
        SELECT %s||n,%s,EXTRACT(EPOCH FROM clock_timestamp())+n,'live',0,n,'{}',%s,1
        FROM generate_series(1,3) n""",
        (uuid4().hex, lease.camera_id, JPEG),
    )

    def prune() -> int:
        with connect(ENV) as db:
            return prune_evidence(db, lease.camera_id)

    with ThreadPoolExecutor(1) as executor:
        with attribute_database.transaction():
            lock_evidence(attribute_database, lease.camera_id)
            assert executor.submit(prune).result(timeout=2) == 0
    assert prune() == 2
    assert (
        attribute_database.execute(
            "SELECT observed FROM boxmot_attributes.frames WHERE camera_id=%s", (lease.camera_id,)
        ).fetchone()["observed"]
        == 3
    )
