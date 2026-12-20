"""Pretrained checkpoint loading must never execute checkpoint-defined objects."""

from __future__ import annotations

import hashlib
import pickle
from collections import OrderedDict
from pathlib import Path
from typing import Any

import gdown
import pytest
import torch

from boxmot.reid.backbones.common import pretrained

_LOADERS = (
    pretrained.load_torch_url,
    pretrained.load_hub_checkpoint,
    pretrained.load_gdrive_url,
    pretrained.load_gdrive_checkpoint,
)
_URL = "https://example.invalid/pretrained.pt"


def _write_marker(path: str) -> None:
    """Record execution of a harmless test payload if unpickling is unrestricted."""
    Path(path).write_text("checkpoint payload executed", encoding="utf-8")


class _CheckpointPayload:
    def __init__(self, marker: Path) -> None:
        self.marker = str(marker)

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return _write_marker, (self.marker,)


@pytest.mark.parametrize("loader", _LOADERS, ids=lambda loader: loader.__name__)
@pytest.mark.parametrize("zip_format", [True, False], ids=["zip", "legacy"])
def test_pretrained_load_rejects_pickle_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loader, zip_format: bool
) -> None:
    """Even a cached file with a valid digest cannot execute checkpoint metadata."""
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    checkpoint_path = pretrained.resolve_torch_cache_path(_URL)
    checkpoint_path.parent.mkdir(parents=True)
    marker = tmp_path / "executed.txt"
    torch.save(
        {"state_dict": {"weight": torch.ones(2)}, "meta": _CheckpointPayload(marker)},
        checkpoint_path,
        _use_new_zipfile_serialization=zip_format,
    )
    kwargs = {"filename": checkpoint_path.name}
    if loader in (pretrained.load_torch_url, pretrained.load_hub_checkpoint):
        kwargs["sha256"] = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()

    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        loader(_URL, **kwargs)

    assert not marker.exists()


@pytest.mark.parametrize("loader", _LOADERS, ids=lambda loader: loader.__name__)
@pytest.mark.parametrize("cached", [True, False], ids=["cached", "downloaded"])
def test_pretrained_load_accepts_tensor_weights_and_plain_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loader, cached: bool
) -> None:
    """Cached and freshly downloaded training dictionaries remain usable."""
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    checkpoint_path = pretrained.resolve_torch_cache_path(_URL)
    checkpoint = {
        "state_dict": OrderedDict(weight=torch.arange(4).reshape(2, 2), bias=torch.ones(2)),
        "epoch": 7,
        "metrics": {"rank1": 0.9},
        "model_kwargs": {"feature_dim": 2, "normalize": True, "optional": None},
    }
    downloads: list[str] = []

    def download(url: str, destination: str, **_kwargs) -> None:
        downloads.append(url)
        torch.save(checkpoint, destination)

    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    monkeypatch.setattr(gdown, "download", download)
    if cached:
        checkpoint_path.parent.mkdir(parents=True)
        torch.save(checkpoint, checkpoint_path)

    loaded = loader(_URL, filename=checkpoint_path.name)
    if loader in (pretrained.load_torch_url, pretrained.load_gdrive_url):
        assert loaded["epoch"] == 7
        assert loaded["metrics"] == checkpoint["metrics"]
        assert loaded["model_kwargs"] == checkpoint["model_kwargs"]
        loaded = loaded["state_dict"]
    assert set(loaded) == {"weight", "bias"}
    for key, tensor in checkpoint["state_dict"].items():
        assert torch.equal(loaded[key], tensor)
    assert downloads == ([] if cached else [_URL])


def test_pretrained_digest_is_checked_before_deserialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corrupted cached download must still fail before reaching torch.load."""
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    checkpoint_path = pretrained.resolve_torch_cache_path(_URL)
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_bytes(b"corrupt checkpoint")

    def unexpected_load(*_args, **_kwargs) -> None:
        pytest.fail("digest mismatch reached torch.load")

    monkeypatch.setattr(torch, "load", unexpected_load)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        pretrained.load_hub_checkpoint(_URL, sha256="0" * 64)
