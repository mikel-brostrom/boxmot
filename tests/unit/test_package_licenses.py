"""Exercise published archive licensing boundaries and source CLI availability."""

from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import pytest
import yaml

from tests.ci import package_contract, release_contract

VERSION = "1.2.3"


def _archives(
    root: Path,
    *,
    extra: tuple[str, bytes] | None = None,
    extra_format: str = "wheel",
    license_expression: str = package_contract.PACKAGE_LICENSE,
    missing_license: str | None = None,
    platform_entrypoint: bool = False,
) -> None:
    """Construct small actual archives so the check covers both path conventions."""
    metadata = (
        f"Metadata-Version: 2.4\nName: boxmot\nVersion: {VERSION}\n"
        f"License-Expression: {license_expression}\n"
        + "".join(f"License-File: {name}\n" for name in sorted(package_contract.REQUIRED_LICENSE_FILES))
    ).encode()
    common = {"boxmot/__init__.py": f'__version__ = "{VERSION}"\n'.encode()}
    entry_points = "[console_scripts]\nboxmot = boxmot.engine.cli:main\n"
    if platform_entrypoint:
        entry_points += "boxmot-service = boxmot_platform.engine.service:main\n"
    wheel = {
        **common,
        "boxmot-1.2.3.dist-info/METADATA": metadata,
        "boxmot-1.2.3.dist-info/entry_points.txt": entry_points.encode(),
    }
    sdist = {**common, "PKG-INFO": metadata}
    for name in package_contract.REQUIRED_LICENSE_FILES - {missing_license}:
        wheel[f"boxmot-1.2.3.dist-info/licenses/{name}"] = b"License text\n"
        sdist[name] = b"License text\n"
    if extra is not None:
        (wheel if extra_format == "wheel" else sdist)[extra[0]] = extra[1]
    with zipfile.ZipFile(root / "boxmot-1.2.3-py3-none-any.whl", "w") as archive:
        for name, content in wheel.items():
            archive.writestr(name, content)
    with tarfile.open(root / "boxmot-1.2.3.tar.gz", "w:gz") as archive:
        for name, content in sdist.items():
            member = tarfile.TarInfo(f"boxmot-1.2.3/{name}")
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))


def test_apache_archives_with_required_upstream_notices_pass(tmp_path: Path) -> None:
    _archives(tmp_path)
    package_contract.check_release_archives(tmp_path, VERSION)


@pytest.mark.parametrize("archive_format", ("wheel", "sdist"))
@pytest.mark.parametrize(
    "path",
    (
        "platform/boxmot_platform/engine/service/app.py",
        "boxmot_platform/engine/service/app.py",
        "platform/boxmot_platform/engine/monitoring/static/index.html",
        "platform/boxmot_platform/engine/commands/stream.py",
        "platform/boxmot_platform/engine/config/live.py",
        "platform/boxmot_platform/engine/calibration/site_store.py",
        "platform/boxmot_platform/attributes/database.py",
        "platform/boxmot_platform/association/matcher.py",
        "platform/boxmot_platform/calibration/site.py",
        "platform/boxmot_platform/attributes/session.py",
        "platform/frontend/monitor/package.json",
        "platform/deploy/helm/boxmot/values.yaml",
        "platform/docker/Dockerfile",
    ),
)
def test_platform_content_is_rejected_from_both_release_formats(
    tmp_path: Path, archive_format: str, path: str
) -> None:
    _archives(tmp_path, extra=(path, b"platform content"), extra_format=archive_format)
    with pytest.raises(AssertionError, match=f"{archive_format} contains platform"):
        package_contract.check_release_archives(tmp_path, VERSION)


@pytest.mark.parametrize("archive_format", ("wheel", "sdist"))
def test_agpl_notice_is_rejected_even_under_a_library_path(tmp_path: Path, archive_format: str) -> None:
    _archives(
        tmp_path,
        extra=("boxmot/shared.py", b"# SPDX-License-Identifier: AGPL-3.0-or-later\n"),
        extra_format=archive_format,
    )
    with pytest.raises(AssertionError, match="AGPL source notices"):
        package_contract.check_release_archives(tmp_path, VERSION)


def test_combined_platform_license_metadata_is_rejected(tmp_path: Path) -> None:
    _archives(tmp_path, license_expression=package_contract.PACKAGE_LICENSE + " AND AGPL-3.0-or-later")
    with pytest.raises(AssertionError, match="license expression"):
        package_contract.check_release_archives(tmp_path, VERSION)


def test_missing_upstream_license_text_is_rejected(tmp_path: Path) -> None:
    _archives(tmp_path, missing_license="boxmot/engine/eval/licenses/TrackEval.txt")
    with pytest.raises(AssertionError, match="missing declared license files"):
        package_contract.check_release_archives(tmp_path, VERSION)


def test_platform_console_entrypoint_is_rejected(tmp_path: Path) -> None:
    _archives(tmp_path, platform_entrypoint=True)
    with pytest.raises(AssertionError, match="only the library/local CLI entrypoint"):
        package_contract.check_release_archives(tmp_path, VERSION)


@pytest.mark.parametrize("platform_present", (False, True))
def test_core_commands_are_independent_of_platform_installation(
    monkeypatch: pytest.MonkeyPatch, platform_present: bool
) -> None:
    monkeypatch.setattr(
        release_contract.importlib.util, "find_spec", lambda _name: object() if platform_present else None
    )
    assert release_contract.expected_cli_commands() == release_contract.EXPECTED_CLI_COMMANDS
    assert "track" in release_contract.EXPECTED_CLI_COMMANDS
    assert "stream" not in release_contract.EXPECTED_CLI_COMMANDS


def test_platform_image_must_not_silently_fall_back_to_library_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    # Initialize the real CLI registry before masking installed adapters below.
    import boxmot.engine.cli  # noqa: F401

    monkeypatch.setattr(release_contract, "check_typing_metadata", lambda: None)
    monkeypatch.setattr(release_contract.importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(AssertionError, match="Platform image is missing command adapters"):
        release_contract.check_release_contract(require_platform=True)


def test_release_build_audits_both_archives_without_building_platform_assets() -> None:
    workflow = Path(__file__).resolve().parents[2] / ".github/workflows/wheels.yml"
    steps = yaml.safe_load(workflow.read_text())["jobs"]["build"]["steps"]
    assert not any(step.get("uses") == "./.github/actions/build-monitor" for step in steps)
    audit = next(step for step in steps if step.get("id") == "release-version")
    assert "check_release_archives(Path(\"dist\"), version)" in audit["run"]
