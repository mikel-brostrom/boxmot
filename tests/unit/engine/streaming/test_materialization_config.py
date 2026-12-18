"""Administrator-only materialization directories have an explicit opt-in boundary."""

from pathlib import Path

import pytest
from boxmot_platform.engine.config.recordings import RecordingsConfig
from boxmot_platform.engine.config.streams import StreamConfig

from boxmot.utils.config import ConfigurationError


def test_materializations_are_disabled_until_recordings_and_both_directories_are_configured():
    assert RecordingsConfig().materializations_root is None
    assert StreamConfig(camera_id="camera-1").materializations_root is None
    config = RecordingsConfig(
        enabled=True, materializations_root="/materializations/builds",
        materialization_data_root="/materializations/datasets",
    )
    assert config.materialization_data_root == "/materializations/datasets"
    stream = StreamConfig(camera_id="camera-1", materializations_root="/materializations/builds")
    assert stream.materializations_root == Path("/materializations/builds")


@pytest.mark.parametrize("value", ["relative", "", 1, True, "/builds\x00", "/builds/../secret"])
def test_materialization_paths_are_absolute_without_traversal(value):
    for field in ("materializations_root", "materialization_data_root"):
        values = {"materializations_root": "/builds", "materialization_data_root": "/datasets", field: value}
        with pytest.raises(ConfigurationError):
            RecordingsConfig(enabled=True, **values)
    with pytest.raises(ConfigurationError):
        StreamConfig(camera_id="camera-1", materializations_root=value)


@pytest.mark.parametrize("values", [
    {"materializations_root": "/builds"},
    {"materialization_data_root": "/datasets"},
    {"enabled": False, "materializations_root": "/builds", "materialization_data_root": "/datasets"},
])
def test_materializations_require_recording_storage_and_original_source_access(values):
    with pytest.raises(ConfigurationError):
        RecordingsConfig(**{"enabled": True, **values})
