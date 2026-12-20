"""Validate the Apache package boundary without installing BoxMOT dependencies."""

from __future__ import annotations

import argparse
import ast
import configparser
import email
import os
import re
import tarfile
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path

PACKAGE_LICENSE = "Apache-2.0 AND MIT AND BSD-2-Clause AND BSD-3-Clause"
PLATFORM_DIRECTORIES = ("platform/", "boxmot_platform/")
PLATFORM_FILES = frozenset()
REQUIRED_LICENSE_FILES = frozenset(
    (
        "LICENSE",
        "LICENSES/Apache-2.0.txt",
        "boxmot/trackers/eagermot/LICENSE",
        "boxmot/trackers/maf_hda/LICENSE",
        "boxmot/trackers/maf_hda/APPEARANCE_LICENSE.txt",
        "boxmot/segmentors/propagation/EDGETAM_LICENSE",
        "boxmot/engine/eval/licenses/TrackEval.txt",
    )
)


def check_package_contents(names: Iterable[str], read: Callable[[str], bytes], label: str) -> None:
    """Reject platform code and AGPL source notices in either archive format."""
    files = set(names)
    forbidden = sorted(
        name
        for name in files
        if name.startswith((*PLATFORM_DIRECTORIES, "datasets/", "boxmot/datasets/mot/", "boxmot/datasets/reid/"))
        or name in PLATFORM_FILES
        or "/.staging/" in name
        or "/builds/" in name
        or name.endswith((".npy", ".npz", ".parquet"))
        or name.endswith("LICENSES/AGPL-3.0-or-later.txt")
    )
    assert not forbidden, f"{label} contains platform or dataset/build artifacts: {forbidden[:20]}"
    agpl_sources = [
        name
        for name in sorted(files)
        if name.endswith((".py", ".cpp", ".c", ".hpp", ".h", ".pyi"))
        and re.search(rb"SPDX-License-Identifier:\s*AGPL-|BoxMOT[^\n]*AGPL-3\.0", read(name))
    ]
    assert not agpl_sources, f"{label} contains AGPL source notices: {agpl_sources[:20]}"


def _check_archive_metadata(
    names: Iterable[str], read: Callable[[str], bytes], metadata_name: str, expected_version: str, label: str
) -> None:
    """Check version, exact license expression, and each metadata license file."""
    metadata = email.message_from_bytes(read(metadata_name))
    assert metadata["Version"] == expected_version, f"{label} has an unexpected metadata version"
    assert metadata["License-Expression"] == PACKAGE_LICENSE, f"{label} has an unexpected license expression"
    license_files = set(metadata.get_all("License-File", []))
    assert license_files == REQUIRED_LICENSE_FILES, f"{label} has unexpected license files: {license_files}"
    prefix = metadata_name.rsplit("/", 1)[0] + "/licenses/" if metadata_name.endswith("/METADATA") else ""
    missing = {prefix + name for name in license_files} - set(names)
    assert not missing, f"{label} is missing declared license files: {sorted(missing)}"
    module = ast.parse(read("boxmot/__init__.py"))
    module_version = next(
        ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets)
    )
    assert module_version == expected_version, f"{label} has an unexpected runtime version"


def check_release_archives(dist_dir: Path, expected_version: str) -> None:
    """Require both release formats to contain only the permissively licensed package."""
    wheels = list(dist_dir.glob("*.whl"))
    sdists = list(dist_dir.glob("*.tar.gz"))
    assert len(wheels) == 1, f"Expected one wheel, found {wheels}"
    assert len(sdists) == 1, f"Expected one source distribution, found {sdists}"
    with zipfile.ZipFile(wheels[0]) as archive:
        names = archive.namelist()
        metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
        check_package_contents(names, archive.read, "wheel")
        _check_archive_metadata(names, archive.read, metadata_name, expected_version, "wheel")
        entry_points = configparser.ConfigParser()
        entry_points.read_string(archive.read(metadata_name.replace("METADATA", "entry_points.txt")).decode())
        assert dict(entry_points["console_scripts"]) == {"boxmot": "boxmot.engine.cli:main"}, (
            "wheel must advertise only the library/local CLI entrypoint"
        )
    with tarfile.open(sdists[0]) as archive:
        members = {member.name.split("/", 1)[1]: member for member in archive.getmembers() if member.isfile()}

        def read(name: str) -> bytes:
            """Read an archive member without extracting it to disk."""
            stream = archive.extractfile(members[name])
            assert stream is not None, f"Source archive member is not a file: {name}"
            with stream:
                return stream.read()

        check_package_contents(members, read, "sdist")
        _check_archive_metadata(members, read, "PKG-INFO", expected_version, "sdist")


def check_platform_archives(dist_dir: Path) -> None:
    """Require a standalone platform package with its config and built monitor."""
    wheels = list(dist_dir.glob("*.whl"))
    sdists = list(dist_dir.glob("*.tar.gz"))
    assert len(wheels) == len(sdists) == 1, "Expected one platform wheel and source archive"
    required = {
        "boxmot_platform/engine/cli.py",
        "boxmot_platform/engine/service/__main__.py",
        "boxmot_platform/engine/monitoring/static/index.html",
    }
    with zipfile.ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())
        assert required <= names, f"Platform wheel is missing runtime assets: {required - names}"
        assert not any(name.startswith("boxmot/") for name in names), "Platform wheel vendors the core package"
        metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
        metadata = email.message_from_bytes(archive.read(metadata_name))
        assert metadata["Name"] == "boxmot-platform"
        assert metadata["License-Expression"] == "AGPL-3.0-or-later"
        assert "boxmot[attributes]" in metadata.get_all("Requires-Dist", []), "Platform must depend on core attributes"
        license_path = metadata_name.rsplit("/", 1)[0] + "/licenses/LICENSE"
        assert b"GNU AFFERO GENERAL PUBLIC LICENSE" in archive.read(license_path)
        entrypoints = configparser.ConfigParser()
        entrypoints.read_string(archive.read(metadata_name.replace("METADATA", "entry_points.txt")).decode())
        assert dict(entrypoints["console_scripts"]) == {"boxmot-platform": "boxmot_platform.engine.cli:main"}
    with tarfile.open(sdists[0]) as archive:
        names = {member.name.split("/", 1)[1] for member in archive.getmembers() if member.isfile()}
        assert required <= names, f"Platform source archive is missing runtime assets: {required - names}"
        assert {"LICENSE", "pyproject.toml", "frontend/monitor/package.json", "docker/Dockerfile"} <= names
        assert not any(name.startswith("boxmot/") or "/node_modules/" in name for name in names)


def main() -> None:
    """Audit release archives and optionally publish their version to GitHub Actions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"))
    parser.add_argument("--expected-version", required=True)
    args = parser.parse_args()
    check_release_archives(args.dist_dir, args.expected_version)
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as stream:
            stream.write(f"version={args.expected_version}\n")
    print("Wheel and source distribution package boundaries passed.")


if __name__ == "__main__":
    main()
