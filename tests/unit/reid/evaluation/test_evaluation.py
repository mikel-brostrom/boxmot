import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from boxmot.reid.evaluation import comparison as comparison_module
from boxmot.reid.evaluation import runner as evaluator_module
from boxmot.reid.training.evaluator import compute_distance_matrix


def _write_checkpoint_marker(path: str) -> None:
    """Record execution if an unrestricted unpickler invokes the test payload."""
    Path(path).write_text("checkpoint payload executed", encoding="utf-8")


class _CheckpointMarker:
    """A harmless pickle gadget that must never execute while loading weights."""

    def __init__(self, path: Path) -> None:
        self.path = str(path)

    def __reduce__(self) -> tuple:
        return _write_checkpoint_marker, (self.path,)


def test_eval_reid_rejects_pickle_payload_before_dataset_setup(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    weights = tmp_path / "best.pt"
    torch.save({"state_dict": {}, "meta": _CheckpointMarker(marker)}, weights)
    validator = evaluator_module.ReIDValidator(
        evaluator_module.ReIDEvaluationConfig(
            weights=weights,
            dataset="market1501",
            data_dir=tmp_path,
        )
    )

    with pytest.raises(pickle.UnpicklingError):
        validator.setup()

    assert not marker.exists()


def test_compare_reid_does_not_execute_pickle_payload_when_inspecting_metadata(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    weights = tmp_path / "best.pt"
    torch.save(
        {"state_dict": {}, "dataset": "market1501", "meta": _CheckpointMarker(marker)},
        weights,
    )

    assert comparison_module._trained_dataset_keys(weights) == set()
    assert not marker.exists()


def test_reid_evaluator_exposes_domain_owned_lifecycle_methods():
    assert callable(evaluator_module.ReIDValidator.validate)
    assert callable(evaluator_module.ReIDEmbeddingPredictor.predict)


def test_eval_reid_deploys_compact_training_only_anatomy_checkpoint(
    monkeypatch,
    tmp_path,
):
    source = evaluator_module.ReIDModelRegistry.build_model(
        "csl_tinyvit_7m_v20",
        None,
        num_classes=4,
        loss="softmax",
        pretrained=False,
        use_gpu=False,
        anatomical_auxiliary=True,
        anatomical_token_dim=128,
        anatomical_multiscale=True,
    )
    state_dict = {
        key: (value.detach().half() if value.is_floating_point() else value.detach().clone())
        for key, value in source.state_dict().items()
        if ".classifier." not in f".{key}."
    }
    stale_projection = "head.anatomical_auxiliary_pool.feature_projection.weight"
    current_projection = state_dict[stale_projection]
    state_dict[stale_projection] = torch.zeros(
        128,
        *current_projection.shape[1:],
        dtype=current_projection.dtype,
    )
    assert state_dict[stale_projection].shape != current_projection.shape

    weights = tmp_path / "best.pt"
    torch.save(
        {
            "checkpoint_type": "best",
            "checkpoint_precision": "float16",
            "state_dict": state_dict,
            "model_name": "csl_tinyvit_7m_v20",
            "num_classes": 4,
            "preprocess": "resize",
            "anatomical_auxiliary": True,
            "anatomical_token_dim": 128,
            "anatomical_multiscale": True,
        },
        weights,
    )
    (tmp_path / "hparams.json").write_text('{"data": {"img_size": [384, 128], "preprocess": "resize"}}')

    class _Split:
        samples = []

    class _Dataset:
        query = _Split()
        gallery = _Split()
        num_train_pids = 4

    monkeypatch.setattr(
        evaluator_module,
        "build_dataset",
        lambda dataset, data_dir: _Dataset(),
    )
    validator = evaluator_module.ReIDValidator(
        evaluator_module.ReIDEvaluationConfig(
            weights=str(weights),
            model=None,
            dataset="market1501",
            data_dir=str(tmp_path),
            preprocess=None,
            imgsz=None,
            inference_feature=None,
            flip_tta=None,
            device="cpu",
            batch_size=2,
            num_workers=0,
            latency_warmup=0,
            latency_iters=0,
        )
    )

    validator.setup()

    assert validator.model_kwargs["anatomical_auxiliary"] is False
    assert validator.model_kwargs["anatomical_multiscale"] is False
    assert validator.model.head.anatomical_auxiliary_pool is None
    report = validator.model.checkpoint_load_report
    assert report.tensor_coverage == 1.0
    assert report.numel_coverage == 1.0
    assert stale_projection in report.allowed_unexpected_keys
    assert report.allowed_mismatched_keys == ()


def _evidence_packet(global_feature, parts, visibility, rarity, roles, nullness):
    return np.asarray(
        [
            *global_feature,
            *np.asarray(parts, dtype=np.float32).reshape(-1),
            *visibility,
            *rarity,
            *np.asarray(roles, dtype=np.float32).reshape(-1),
            *nullness,
        ],
        dtype=np.float32,
    )


def test_evidence_sinkhorn_distance_reranks_only_topk_gallery():
    query = np.stack(
        [
            _evidence_packet(
                [1.0, 0.0],
                [[1.0, 0.0], [0.0, 1.0]],
                [1.0, 1.0],
                [1.0, 1.0],
                [[1.0, 0.0], [0.0, 1.0]],
                [0.0, 0.0],
            )
        ]
    )
    gallery = np.stack(
        [
            _evidence_packet(
                [1.0, 0.0],
                [[1.0, 0.0], [0.0, 1.0]],
                [1.0, 1.0],
                [1.0, 1.0],
                [[1.0, 0.0], [0.0, 1.0]],
                [0.0, 0.0],
            ),
            _evidence_packet(
                [0.0, 1.0],
                [[1.0, 0.0], [0.0, 1.0]],
                [1.0, 1.0],
                [1.0, 1.0],
                [[1.0, 0.0], [0.0, 1.0]],
                [0.0, 0.0],
            ),
        ]
    )

    distmat = compute_distance_matrix(
        query,
        gallery,
        metric="evidence_sinkhorn",
        part_dim=2,
        part_count=2,
        role_count=2,
        beta=0.2,
        topk=1,
        sinkhorn_iters=5,
        sinkhorn_temperature=0.1,
    )

    assert distmat.shape == (1, 2)
    assert distmat[0, 0] < distmat[0, 1]
    assert distmat[0, 1] == pytest.approx(1.0)


def test_hierarchical_late_interaction_reranks_only_base_topk():
    class _Matcher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def score_pairs(self, query_hierarchy, gallery_hierarchy, query_base, gallery_base):
            del query_hierarchy, gallery_hierarchy, gallery_base
            return (
                torch.full(
                    (query_base.shape[0],),
                    0.5,
                    device=query_base.device,
                )
                + self.anchor * 0.0
            )

    branch_dims = (2, 1, 1, 1, 1, 1, 1)

    def packet(base):
        branches = [[1.0, 0.0], [1.0], [1.0], [1.0], [1.0], [1.0], [1.0]]
        return np.asarray([*base, *(value for branch in branches for value in branch)], dtype=np.float32)

    query = np.stack([packet([1.0, 0.0])])
    gallery = np.stack([packet([1.0, 0.0]), packet([0.0, 1.0])])

    distmat = compute_distance_matrix(
        query,
        gallery,
        metric="hierarchical_late_interaction",
        late_interaction_matcher=_Matcher(),
        base_dim=2,
        branch_dims=branch_dims,
        topk=1,
    )

    assert distmat[0, 0] == pytest.approx(0.5)
    assert distmat[0, 1] == pytest.approx(1.0)


def test_eval_reid_overrides_inference_feature_without_persisting(monkeypatch, tmp_path):
    weights = tmp_path / "best.pt"
    torch.save(
        {
            "state_dict": {},
            "model_name": "csl_tinyvit_23m",
            "num_classes": 10,
            "preprocess": "resize_pad",
            "inference_feature": "concat_bn",
            "feat_dim": 512,
        },
        weights,
    )
    (tmp_path / "hparams.json").write_text(
        '{"data": {"img_size": [384, 128], "preprocess": "resize"}, "evaluation": {"flip_tta": true}}'
    )
    output_dir = tmp_path / "evals"

    class _Split:
        samples = [object()]

    class _Dataset:
        query = _Split()
        gallery = _Split()
        num_train_pids = 10

    class _TorchDataset:
        def __init__(self, samples, transform):
            self.samples = samples
            self.transform = transform

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return torch.zeros(3, 384, 128), 1, index

    class _Head:
        inference_feature = "concat_bn"

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = _Head()

        def load_state_dict(self, state_dict, strict=False):
            return SimpleNamespace(missing_keys=[], unexpected_keys=[])

    built = {}
    transforms = {}
    extracted = []

    def fake_build_model(name, weights_path, **kwargs):
        model = _Model()
        model.head.inference_feature = kwargs["inference_feature"]
        built.update(name=name, weights_path=weights_path, kwargs=kwargs, model=model)
        return model

    def fake_build_test_transforms(img_size, preprocess):
        transforms.update(img_size=img_size, preprocess=preprocess)
        return object()

    def fake_extract_features(model, dataloader, device, desc="Extracting", flip_tta=False, normalize=True):
        extracted.append((model.head.inference_feature, flip_tta, normalize))
        return (
            np.ones((1, 512), dtype=np.float32),
            np.asarray([1]),
            np.asarray([0 if len(extracted) == 1 else 1]),
        )

    monkeypatch.setattr(evaluator_module, "build_dataset", lambda dataset, data_dir: _Dataset())
    monkeypatch.setattr(evaluator_module, "ReIDImageDataset", _TorchDataset)
    monkeypatch.setattr(evaluator_module, "build_test_transforms", fake_build_test_transforms)
    monkeypatch.setattr(evaluator_module.ReIDModelRegistry, "build_model", fake_build_model)
    monkeypatch.setattr(evaluator_module, "extract_features", fake_extract_features)
    monkeypatch.setattr(
        evaluator_module,
        "_benchmark_inference_latency",
        lambda *args, **kwargs: {
            "latency_device": "cpu",
            "latency_warmup": 2,
            "latency_iters": 7,
            "latency_batch_size": 1,
            "latency_ms_per_batch": 1.25,
            "latency_ms_per_image": 1.25,
            "latency_includes_flip_tta": True,
        },
    )

    result = evaluator_module.evaluate_reid(
        evaluator_module.ReIDEvaluationConfig(
            weights=str(weights),
            model=None,
            dataset="market1501",
            data_dir=str(tmp_path),
            preprocess=None,
            imgsz=None,
            inference_feature="raw_mean",
            flip_tta=None,
            device="cpu",
            batch_size=1,
            num_workers=0,
            latency_warmup=2,
            latency_iters=7,
        )
    )

    assert built["kwargs"]["inference_feature"] == "raw_mean"
    assert built["model"].head.inference_feature == "raw_mean"
    assert transforms == {"img_size": (384, 128), "preprocess": "resize_pad"}
    assert extracted == [("raw_mean", True, True), ("raw_mean", True, True)]
    assert result["inference_feature"] == "raw_mean"
    assert result["feature_dim"] == 512
    assert result["latency_device"] == "cpu"
    assert result["latency_ms_per_image"] == 1.25
    assert not output_dir.exists()


def test_compare_reid_runs_cross_domain_pairs_without_persisting(monkeypatch, tmp_path):
    market_run = tmp_path / "market_run"
    duke_run = tmp_path / "duke_run"
    market_run.mkdir()
    duke_run.mkdir()
    market_weights = market_run / "best.pt"
    duke_weights = duke_run / "best.pt"
    torch.save({"state_dict": {}, "model_name": "fake_reid", "dataset": "market1501"}, market_weights)
    torch.save({"state_dict": {}, "model_name": "fake_reid", "dataset": "duke"}, duke_weights)

    market_data = tmp_path / "Market-1501-v15.09.15"
    duke_data = tmp_path / "DukeMTMC-reID"
    market_data.mkdir()
    duke_data.mkdir()
    calls = []

    def fake_eval_main(args):
        calls.append(args)
        return {
            "model": args.model or "fake_reid",
            "weights": args.weights,
            "dataset": args.dataset,
            "inference_feature": args.inference_feature,
            "mAP": 0.75 if args.dataset == "duke" else 0.65,
            "rank1": 0.85 if args.dataset == "duke" else 0.80,
            "rank5": 0.90,
            "rank10": 0.95,
            "latency_device": args.device,
            "latency_ms_per_image": 2.5 if args.dataset == "duke" else 3.5,
            "latency_ms_per_batch": 10.0,
            "latency_batch_size": 4,
        }

    monkeypatch.setattr(comparison_module.runner, "evaluate_reid", fake_eval_main)

    output_dir = tmp_path / "comparison"

    result = comparison_module.compare_reid(
        comparison_module.ReIDComparisonConfig(
            weights=(str(market_weights), str(duke_weights)),
            targets=(
                comparison_module.EvalTarget("market1501", market_data),
                comparison_module.EvalTarget("duke", duke_data),
            ),
            labels=(),
            models=(),
            include_same_dataset=False,
            preprocess=None,
            imgsz=None,
            inference_feature="evidence_sinkhorn",
            flip_tta=None,
            device="cpu",
            batch_size=4,
            num_workers=0,
            latency_warmup=2,
            latency_iters=7,
            continue_on_error=False,
        )
    )

    assert [(Path(call.weights).parent.name, call.dataset) for call in calls] == [
        ("market_run", "duke"),
        ("duke_run", "market1501"),
    ]
    assert all(call.inference_feature == "evidence_sinkhorn" for call in calls)
    assert result["summary"] == {
        "models": 2,
        "targets": 2,
        "rows": 4,
        "evaluated": 2,
        "skipped": 2,
        "failed": 0,
        "cross_domain_only": True,
    }
    assert [row["status"] for row in result["results"]].count("skipped_same_dataset") == 2
    assert [row["status"] for row in result["results"]].count("ok") == 2
    assert not output_dir.exists()
