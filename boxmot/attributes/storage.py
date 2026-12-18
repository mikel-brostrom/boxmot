"""Storage contract shared by local extraction and durable application adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ContextManager, Protocol

from boxmot.attributes.models import AttributeResult, AttributeSample


@dataclass(frozen=True, slots=True)
class AttributeJob:
    """One immutable request detached from storage for the extraction worker."""

    id: int
    generation: int
    track_id: int
    sequence_id: str | None
    class_id: int
    attempts: int
    samples: tuple[AttributeSample, ...]
    images: tuple[bytes, ...]


class AttributeStorage(Protocol):
    """Serialize submissions, scheduling, and outcomes across caller and worker.

    A pending batch coalesces its most recent samples without losing FIFO rank.
    Claiming freezes its images until completion or cancellation; retries must
    block newer batches for the same generation and track. Transactions also
    serialize concurrent calls from the producer and extraction worker.
    """

    def transaction(self) -> ContextManager[None]: ...

    def observe(
        self, generation: int, sequence_id: str | None, track_id: int,
        class_id: int, step: int, sample: AttributeSample,
    ) -> int | None: ...

    def append(self, generation: int, track_id: int, step: int, sample: AttributeSample, image: bytes) -> None: ...

    def flush(self, generation: int | None = None, *, departed_at: int | None = None) -> None: ...

    def claim(self) -> AttributeJob | None: ...

    def retry(self, job: AttributeJob, delay: float) -> None: ...

    def complete(
        self, job: AttributeJob, *, values: dict[str, Any] | None = None, error: str | None = None,
    ) -> AttributeResult | None: ...

    def cancel(self) -> None: ...

    def poll(self, limit: int) -> list[AttributeResult]: ...

    def latest(self, generation: int, track_ids: list[int]) -> dict[int, AttributeResult]: ...

    @property
    def pending_count(self) -> int: ...

    @property
    def queue_metrics(self) -> dict[str, int | float]: ...

    @property
    def stats(self) -> dict[str, int]: ...

    def close(self) -> None: ...
