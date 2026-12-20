"""Scoped HTTP adapter for optional datasets, experiments and saved profiles."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit


def research_request(
    store: Any | None, registry: Any | None, method: str, path: str, payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch only public resource IDs and recordings owned by this registry."""
    parsed = urlsplit(path)
    if parsed.query or parsed.fragment or len(path) > 256:
        raise ValueError("Research routes do not accept query parameters.")
    if method == "GET" and parsed.path == "/api/research/status":
        return {"enabled": False} if store is None else store.status()
    if store is None:
        raise KeyError("Research is not enabled.")
    body = payload or {}
    if parsed.path == "/api/research/datasets":
        if method == "GET":
            return {"datasets": store.list_datasets()}
        if method == "POST":
            sequences = body.get("sequences")
            if not isinstance(sequences, list) or not sequences:
                raise ValueError("Select at least one recording.")
            for sequence in sequences:
                if not isinstance(sequence, dict) or not isinstance(sequence.get("recording_id"), str):
                    raise ValueError("Each sequence requires a recording ID.")
                if registry is None or not registry.has_recording(sequence["recording_id"]):
                    raise KeyError("Recording is not registered in this workspace.")
            return {"dataset": store.create_dataset(body)}
    if parsed.path == "/api/research/jobs":
        if method == "GET":
            return {"jobs": store.list_jobs()}
        if method == "POST":
            return {"job": store.create_job(body)}
    if parsed.path == "/api/research/profiles":
        if method == "GET":
            return {"profiles": store.list_profiles()}
        if method == "POST":
            return {"profile": store.create_profile(body)}
    match = re.fullmatch(r"/api/research/jobs/([a-f0-9]{32})(/cancel)?", parsed.path)
    if match:
        if method == "POST" and match[2]:
            if body:
                raise ValueError("Cancelling a job accepts an empty JSON object.")
            return {"job": store.cancel_job(match[1])}
        if method == "GET" and not match[2]:
            return {"job": store.get_job(match[1])}
    match = re.fullmatch(r"/api/research/datasets/([a-f0-9]{64})", parsed.path)
    if match and method == "GET":
        return {"dataset": store.get_dataset(match[1])}
    raise KeyError("Unknown research route.")
