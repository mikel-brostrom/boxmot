"""Exercise checkpoint restrictions through ReID metadata and deployment APIs."""

import pickle
from pathlib import Path

import pytest
import torch

from boxmot.reid.backends.pytorch_backend import PyTorchBackend
from boxmot.reid.core.registry import ReIDModelRegistry


def _write_marker(path: str) -> None:
    """Leave evidence if a loader executes the harmless test pickle payload."""
    Path(path).write_text("pickle payload executed", encoding="utf-8")


class _MarkerPayload:
    def __init__(self, path: Path) -> None:
        self.path = str(path)

    def __reduce__(self) -> tuple:
        return _write_marker, (self.path,)


@pytest.mark.parametrize("zip_format", [True, False], ids=["zip", "legacy-pickle"])
def test_registry_inspection_and_weight_loading_never_execute_pickle(
    tmp_path: Path, zip_format: bool,
) -> None:
    marker = tmp_path / "executed.txt"
    weights = tmp_path / "osnet_x0_25_msmt17.pt"
    model = torch.nn.Linear(2, 2)
    torch.save(
        {"state_dict": model.state_dict(), "meta": _MarkerPayload(marker)},
        weights,
        _use_new_zipfile_serialization=zip_format,
    )

    # Optional metadata probes may fall back to filename defaults, but must
    # never deserialize the payload, including inside the construction cache.
    with ReIDModelRegistry.checkpoint_load_scope():
        assert ReIDModelRegistry.get_model_name(weights) == "osnet_x0_25"
        assert ReIDModelRegistry.get_checkpoint_model_kwargs(weights) == {}
        assert ReIDModelRegistry.get_checkpoint_preprocess(weights) is None
        assert ReIDModelRegistry.get_nr_classes(weights) > 0
        assert not marker.exists()
        for load_weights in (
            ReIDModelRegistry.load_deployment_weights,
            ReIDModelRegistry.load_partial_weights,
        ):
            with pytest.raises(pickle.UnpicklingError):
                load_weights(model, weights)
            assert not marker.exists()


def test_pytorch_backend_rejects_pickle_payload_in_stock_named_weights(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    weights = tmp_path / "osnet_x0_25_msmt17.pt"
    torch.save({"state_dict": {}, "meta": _MarkerPayload(marker)}, weights)

    with pytest.raises(pickle.UnpicklingError):
        PyTorchBackend(weights=weights, device=torch.device("cpu"), half=False)

    assert not marker.exists()


@pytest.mark.parametrize("wrapped", [True, False], ids=["metadata", "bare-state-dict"])
@pytest.mark.parametrize("zip_format", [True, False], ids=["zip", "legacy-pickle"])
def test_pytorch_backend_loads_tensor_weights_and_plain_metadata(
    tmp_path: Path, wrapped: bool, zip_format: bool,
) -> None:
    from boxmot.reid.backbones.families.osnet import osnet_x0_25

    source = osnet_x0_25(num_classes=1, pretrained=False)
    weights = tmp_path / "osnet_x0_25.pt"
    state_dict = source.state_dict()
    checkpoint = (
        {
            "state_dict": state_dict,
            "model_name": "osnet_x0_25",
            "num_classes": 1,
            "preprocess": "resize",
            "model_kwargs": {},
            "epoch": 5,
            "metrics": {"mAP": 0.8, "ranks": [1, 5, 10]},
        }
        if wrapped else state_dict
    )
    torch.save(checkpoint, weights, _use_new_zipfile_serialization=zip_format)

    backend = PyTorchBackend(weights=weights, device=torch.device("cpu"), half=False)

    assert backend.model_name == "osnet_x0_25"
    assert backend.model.checkpoint_load_report.numel_coverage == 1.0
    for key, value in backend.model.state_dict().items():
        torch.testing.assert_close(value, state_dict[key])
