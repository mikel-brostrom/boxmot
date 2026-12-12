"""Application-supplied enrichment contracts for tracking pipelines."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Protocol

from boxmot.structures import Frame, Tracks


class AttributeResult(Protocol):
    """A serializable outcome associated with one track."""

    @property
    def status(self) -> str: ...

    @property
    def error(self) -> str | None: ...

    @property
    def track_id(self) -> int: ...

    def to_dict(self) -> dict[str, Any]: ...


class AttributeEnricher(Protocol):
    """Enrich tracks while the workflow owns completion and cleanup."""

    @property
    def pending_count(self) -> int: ...

    def update(self, frame: Frame, tracks: Tracks) -> Mapping[int, AttributeResult]: ...

    def reset(self) -> None: ...

    def poll(self, *, limit: int = 100) -> Iterable[AttributeResult]: ...

    def finish(self) -> Iterable[AttributeResult]: ...

    def cancel(self) -> None: ...

    def close(self) -> None: ...
