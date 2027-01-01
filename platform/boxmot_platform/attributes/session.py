"""Connect reusable extraction to a camera's durable PostgreSQL journal."""

from __future__ import annotations

from functools import partial

from boxmot.attributes.config import AttributeConfig
from boxmot.attributes.session import AttributeBackend, AttributeEnricher
from boxmot_platform.attributes.spool import AttributeSpool
from boxmot_platform.attributes.streams import CameraLease


def create_stream_attribute_enricher(
    config: AttributeConfig,
    *,
    ownership: CameraLease,
    backend: AttributeBackend | None = None,
    max_pending_jobs: int = 1000,
    max_crop_bytes: int = 256 * 1024 * 1024,
) -> AttributeEnricher:
    """Create a fenced session whose camera journal owns cancellation and replay."""
    storage_factory = partial(
        AttributeSpool,
        ownership=ownership,
        database_url_env=ownership.database_url_env,
        max_pending_jobs=max_pending_jobs,
        max_crop_bytes=max_crop_bytes,
    )
    return AttributeEnricher(
        config, backend=backend, storage_factory=storage_factory, preserve_on_close=True,
    )
