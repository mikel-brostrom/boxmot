"""Keep restricted ReID loading on PyTorch versions with the security fix."""

from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

tomllib = pytest.importorskip("tomllib", reason="Dependency configuration checks use Python 3.11 or newer.")

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("profile", ["base", "cpu", "cu130", "service-runtime"])
@pytest.mark.parametrize(
    ("package", "minimum", "outdated"),
    [("torch", "2.6.0", "2.5.1"), ("torchvision", "0.21.0", "0.20.1")],
)
def test_torch_profiles_require_restricted_checkpoint_security_fix(
    profile: str, package: str, minimum: str, outdated: str
) -> None:
    """All install profiles exclude the vulnerable runtime and its torchvision pair."""
    metadata = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    if profile == "base":
        dependencies = metadata["project"]["dependencies"]
    elif profile == "service-runtime":
        dependencies = metadata["dependency-groups"][profile]
    else:
        dependencies = metadata["project"]["optional-dependencies"][profile]
    requirements = {requirement.name: requirement for requirement in map(Requirement, dependencies)}

    assert minimum in requirements[package].specifier
    assert outdated not in requirements[package].specifier


def test_locked_torch_versions_include_restricted_checkpoint_security_fix() -> None:
    """CPU and CUDA deployment resolutions must retain the patched runtime."""
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = [Version(package["version"]) for package in lock["package"] if package["name"] == "torch"]

    assert versions
    assert all(version >= Version("2.6.0") for version in versions)
