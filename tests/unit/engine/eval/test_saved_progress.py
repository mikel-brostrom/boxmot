"""Saved replay guarantees terminal progress while worker updates are best effort."""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from queue import Empty, Queue
from types import SimpleNamespace

import pytest

from boxmot.datasets.inputs import DatasetInputs, SequenceInputs
from boxmot.engine.eval import saved_detections
from boxmot.engine.eval.replay import ReplayProgressEvent
from boxmot.trackers import TrackerSpec


@pytest.fixture
def saved_task(tmp_path: Path) -> saved_detections._SavedSequenceTask:
    """Provide valid task metadata without decoding inputs or starting workers."""
    source = SequenceInputs(sequence_id="sequence", modalities={})
    dataset = DatasetInputs(
        config_path=None,
        id="progress-fixture",
        root=tmp_path,
        split="val",
        sequence_names=(source.sequence_id,),
        sequences=(source,),
        classes={},
        fps=10.0,
    )
    return saved_detections._SavedSequenceTask(
        source=source,
        dataset=dataset,
        output=tmp_path,
        cache_path=None,
        load_images=False,
        save=False,
        class_names={},
        ordinal=2,
        frame_count=3,
    )


@pytest.mark.parametrize("delivery", ("available", "delayed", "lost"))
def test_saved_progress_handles_result_arriving_before_worker_updates(
    monkeypatch: pytest.MonkeyPatch, saved_task: saved_detections._SavedSequenceTask, delivery: str
) -> None:
    """A result may overtake or outlive the child's observational queue messages."""
    events: list[ReplayProgressEvent] = []
    cleanup: list[str] = []
    name = saved_task.source.sequence_id
    total = saved_task.frame_count
    ordinal = saved_task.ordinal
    running = tuple(ReplayProgressEvent(name, "running", count, total, 0, None, ordinal) for count in (0, 1, total))
    completed = ReplayProgressEvent(name, "completed", total, total, 0, None, ordinal)
    result = saved_detections._SavedSequenceResult(name, ordinal, total, (), 1234)

    class ProgressQueue(Queue[ReplayProgressEvent]):
        """Expose buffered events at a deterministic point in pool shutdown."""

        ready = delivery == "available"

        def get_nowait(self) -> ReplayProgressEvent:
            if not self.ready:
                raise Empty
            return super().get_nowait()

        def close(self) -> None:
            cleanup.append("close")

        def join_thread(self) -> None:
            cleanup.append("join_thread")

    progress_queue = ProgressQueue()
    if delivery != "lost":
        for event in (*running, completed):
            progress_queue.put(event)

    class Executor:
        """Complete the result independently of queue feeder delivery."""

        def __init__(self, **_kwargs: object) -> None:
            pass

        def submit(
            self, _function: object, task: saved_detections._SavedSequenceTask
        ) -> Future[saved_detections._SavedSequenceResult]:
            assert task is saved_task
            future: Future[saved_detections._SavedSequenceResult] = Future()
            future.set_result(result)
            return future

        def shutdown(self, *, wait: bool, cancel_futures: bool) -> None:
            assert wait is True
            assert cancel_futures is False
            cleanup.append("shutdown")
            progress_queue.ready = delivery != "lost"

    monkeypatch.setattr(saved_detections, "get_context", lambda _method: SimpleNamespace(Queue=lambda: progress_queue))
    monkeypatch.setattr(saved_detections.concurrent.futures, "ProcessPoolExecutor", Executor)

    results = saved_detections._run_saved_sequence_tasks(
        (saved_task,),
        workers=1,
        spec=TrackerSpec(name="ocsort"),
        encoder_spec=None,
        cache_root=None,
        progress_callback=events.append,
    )

    assert results == (result,)
    # Available updates are forwarded; late running updates cannot regress a
    # terminal state, and a lost queue cannot prevent result-based completion.
    expected_events = [*running, completed] if delivery == "available" else [completed]
    assert events == expected_events
    assert progress_queue.empty()
    assert cleanup == ["shutdown", "close", "join_thread"]
