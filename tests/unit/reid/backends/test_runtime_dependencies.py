import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.requirements import Requirement

import boxmot.reid.backends.dependencies as deps


def test_reid_backend_requirements_selects_onnx_gpu_runtime():
    requirements = deps.reid_backend_requirements("onnx", device=SimpleNamespace(type="cuda"))

    assert requirements == ("onnxruntime-gpu>=1.18.1",)


def test_reid_backend_requirements_accepts_macos_onnx_runtime_alternatives():
    requirements = deps.reid_backend_requirements(
        "onnx",
        device=SimpleNamespace(type="cpu"),
        system_name="Darwin",
    )

    expected_version = "1.23.2" if sys.version_info < (3, 11) else "1.24.3"
    assert requirements == (f"onnxruntime=={expected_version}", "onnxruntime-silicon>=1.18.1")


def test_cpu_runtime_requirement_matches_selected_project_dependency() -> None:
    """Runtime validation must accept the CPU version installed by the ONNX extra."""
    toml = pytest.importorskip("tomllib" if sys.version_info >= (3, 11) else "tomli")
    project = toml.loads((Path(__file__).resolve().parents[4] / "pyproject.toml").read_text(encoding="utf-8"))
    declared = [Requirement(value) for value in project["project"]["optional-dependencies"]["onnx"]]
    selected = [
        requirement
        for requirement in declared
        if requirement.name == "onnxruntime" and (requirement.marker is None or requirement.marker.evaluate())
    ]

    assert len(selected) == 1
    assert deps.reid_backend_requirements("onnx", device="cpu", system_name="Linux") == (
        f"{selected[0].name}{selected[0].specifier}",
    )


def test_require_reid_backend_requirements_accepts_any_matching_runtime(monkeypatch):
    calls = []
    monkeypatch.setattr(
        deps,
        "requirement_satisfied",
        lambda requirement: requirement == "onnxruntime-silicon>=1.18.1",
    )

    monkeypatch.setattr(deps, "require_packages", lambda *args, **kwargs: calls.append((args, kwargs)))

    deps.require_reid_backend_requirements(
        "onnx",
        requirements=deps.reid_backend_requirements("onnx", device="cpu", system_name="Darwin"),
    )

    assert calls == []


def test_require_reid_backend_requirements_explains_tensorrt_nvidia_index(monkeypatch):
    calls = []
    monkeypatch.setattr(deps, "requirement_satisfied", lambda _requirement: False)
    monkeypatch.setattr(
        deps,
        "require_packages",
        lambda requirements, *, purpose, extra_args: calls.append((requirements, purpose, extra_args)),
    )

    deps.require_reid_backend_requirements("tensorrt")

    assert calls == [
        (("nvidia-tensorrt",), "tensorrt ReID runtime", ("--extra-index-url", "https://pypi.ngc.nvidia.com")),
    ]
