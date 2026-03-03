"""Tests for roiutils.config: dataclasses, YAML loading, defaults, edge cases."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from roiutils.config import AppConfig, ROISpec, ZarrMetadataSpec, load_config


class TestLoadConfig:
    """Tests for the load_config function."""

    def test_load_config_none_returns_defaults(self) -> None:
        config = load_config(None)
        assert isinstance(config, AppConfig)
        assert len(config.roi_specs) == 2
        assert config.roi_specs[0].label == "left"
        assert config.roi_specs[1].label == "right"

    def test_load_config_from_yaml(self, yaml_config_file: Path) -> None:
        config = load_config(yaml_config_file)
        assert len(config.roi_specs) == 2
        assert config.roi_specs[0].label == "alpha"
        assert config.roi_specs[0].color == "yellow"
        assert config.roi_specs[1].label == "beta"
        assert config.roi_specs[1].color == "orange"
        assert config.zarr_metadata.group == "/data"
        assert config.zarr_metadata.attrs_key == "annotations"
        assert config.zarr_metadata.array_name == "scan"

    def test_load_config_partial_yaml_roi_specs_only(self, tmp_path: Path) -> None:
        content = """\
roi_specs:
  - label: top
    color: white
"""
        f = tmp_path / "partial.yaml"
        f.write_text(content, encoding="utf-8")
        config = load_config(f)
        assert len(config.roi_specs) == 1
        assert config.roi_specs[0].label == "top"
        # zarr_metadata should use defaults
        assert config.zarr_metadata == ZarrMetadataSpec()

    def test_load_config_partial_yaml_metadata_only(self, tmp_path: Path) -> None:
        content = """\
zarr_metadata:
  group: /custom
"""
        f = tmp_path / "meta.yaml"
        f.write_text(content, encoding="utf-8")
        config = load_config(f)
        # roi_specs should use defaults
        assert len(config.roi_specs) == 2
        assert config.roi_specs[0].label == "left"
        assert config.zarr_metadata.group == "/custom"

    def test_load_config_empty_yaml(self, tmp_path: Path) -> None:
        f = tmp_path / "empty.yaml"
        f.write_text("", encoding="utf-8")
        config = load_config(f)
        assert config == AppConfig()


class TestFrozenDataclasses:
    """Verify frozen dataclass immutability."""

    def test_roi_spec_frozen(self) -> None:
        spec = ROISpec("test", "red")
        with pytest.raises(FrozenInstanceError):
            spec.label = "changed"  # type: ignore[misc]

    def test_zarr_metadata_spec_defaults(self) -> None:
        meta = ZarrMetadataSpec()
        assert meta.group == "/"
        assert meta.attrs_key == "rois"
        assert meta.array_name is None

    def test_app_config_frozen(self) -> None:
        config = AppConfig()
        with pytest.raises(FrozenInstanceError):
            config.roi_specs = ()  # type: ignore[misc]
