"""Tests for roiutils.config: dataclasses, YAML loading, defaults, edge cases."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from roiutils.config import AppConfig, ROISpec, ZarrSpec, load_config, parse_zarr_source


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
        assert config.zarr.source == "data/scan"
        assert config.zarr.roi_group == "data"
        assert config.zarr.attrs_key == "annotations"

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
        # zarr should use defaults
        assert config.zarr == ZarrSpec()

    def test_load_config_partial_yaml_zarr_only(self, tmp_path: Path) -> None:
        content = """\
zarr:
  source: custom/arr
  roi_group: custom
"""
        f = tmp_path / "zarr.yaml"
        f.write_text(content, encoding="utf-8")
        config = load_config(f)
        # roi_specs should use defaults
        assert len(config.roi_specs) == 2
        assert config.roi_specs[0].label == "left"
        assert config.zarr.source == "custom/arr"
        assert config.zarr.roi_group == "custom"

    def test_load_config_empty_yaml(self, tmp_path: Path) -> None:
        f = tmp_path / "empty.yaml"
        f.write_text("", encoding="utf-8")
        config = load_config(f)
        assert config == AppConfig()

    def test_load_config_backward_compat_zarr_metadata(self, tmp_path: Path) -> None:
        """Old 'zarr_metadata' YAML key still loads correctly."""
        content = """\
zarr_metadata:
  group: /data
  attrs_key: annotations
  array_name: scan
"""
        f = tmp_path / "legacy.yaml"
        f.write_text(content, encoding="utf-8")
        config = load_config(f)
        assert config.zarr.source == "data/scan"
        assert config.zarr.attrs_key == "annotations"

    def test_load_config_backward_compat_root_group(self, tmp_path: Path) -> None:
        """Legacy config with group='/' and array_name produces correct source."""
        content = """\
zarr_metadata:
  group: /
  attrs_key: rois
  array_name: volume
"""
        f = tmp_path / "legacy_root.yaml"
        f.write_text(content, encoding="utf-8")
        config = load_config(f)
        assert config.zarr.source == "volume"

    def test_load_config_backward_compat_group_only(self, tmp_path: Path) -> None:
        """Legacy config with only group set (no array_name)."""
        content = """\
zarr_metadata:
  group: /custom
"""
        f = tmp_path / "legacy_group.yaml"
        f.write_text(content, encoding="utf-8")
        config = load_config(f)
        assert config.zarr.source == "/custom"

    def test_load_config_new_zarr_key_takes_precedence(self, tmp_path: Path) -> None:
        """When both 'zarr' and 'zarr_metadata' are present, 'zarr' wins."""
        content = """\
zarr:
  source: new/path
zarr_metadata:
  group: old
"""
        f = tmp_path / "both.yaml"
        f.write_text(content, encoding="utf-8")
        config = load_config(f)
        assert config.zarr.source == "new/path"


class TestParseZarrSource:
    """Tests for parse_zarr_source()."""

    def test_root_autodiscover(self) -> None:
        group, array_name = parse_zarr_source("/")
        assert group == "/"
        assert array_name is None

    def test_single_segment(self) -> None:
        group, array_name = parse_zarr_source("volume")
        assert group == "/"
        assert array_name == "volume"

    def test_two_segments(self) -> None:
        group, array_name = parse_zarr_source("raw/full")
        assert group == "raw"
        assert array_name == "full"

    def test_deep_path(self) -> None:
        group, array_name = parse_zarr_source("a/b/c/data")
        assert group == "a/b/c"
        assert array_name == "data"


class TestFrozenDataclasses:
    """Verify frozen dataclass immutability."""

    def test_roi_spec_frozen(self) -> None:
        spec = ROISpec("test", "red")
        with pytest.raises(FrozenInstanceError):
            spec.label = "changed"  # type: ignore[misc]

    def test_zarr_spec_defaults(self) -> None:
        zs = ZarrSpec()
        assert zs.source == "/"
        assert zs.roi_group == "roi"
        assert zs.attrs_key == "rois"

    def test_app_config_frozen(self) -> None:
        config = AppConfig()
        with pytest.raises(FrozenInstanceError):
            config.roi_specs = ()  # type: ignore[misc]
