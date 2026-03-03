"""Shared fixtures for roiutils tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from roiutils.config import AppConfig, ROISpec, ZarrMetadataSpec
from roiutils.roi import BoundingBox, ROISet


@pytest.fixture()
def sample_bbox() -> BoundingBox:
    """A simple bounding box for unit tests."""
    return BoundingBox(
        corner_min=np.array([2, 3, 4], dtype=np.intp),
        corner_max=np.array([8, 12, 16], dtype=np.intp),
    )


@pytest.fixture()
def sample_roi_set(sample_bbox: BoundingBox) -> ROISet:
    """ROISet with 'left' and 'right' boxes."""
    right_bbox = BoundingBox(
        corner_min=np.array([1, 5, 10], dtype=np.intp),
        corner_max=np.array([6, 20, 30], dtype=np.intp),
    )
    return ROISet(boxes={"left": sample_bbox, "right": right_bbox})


@pytest.fixture()
def default_config() -> AppConfig:
    """Default two-ROI application configuration."""
    return AppConfig()


@pytest.fixture()
def custom_config() -> AppConfig:
    """Custom 3-ROI config with explicit zarr metadata."""
    return AppConfig(
        roi_specs=(
            ROISpec("anterior", "red"),
            ROISpec("posterior", "green"),
            ROISpec("lateral", "blue"),
        ),
        zarr_metadata=ZarrMetadataSpec(
            group="/scans",
            attrs_key="my_rois",
            array_name="data",
        ),
    )


@pytest.fixture()
def tmp_zarr_with_volume(tmp_path: Path) -> Path:
    """Create a zarr v3 store with a (32, 64, 64) uint16 volume."""
    store_path = tmp_path / "test.zarr"
    store = zarr.storage.LocalStore(str(store_path))
    root = zarr.open_group(store, mode="w")
    volume = np.random.default_rng(42).integers(
        0, 65535, size=(32, 64, 64), dtype=np.uint16
    )
    root.create_array("volume", data=volume)
    return store_path


@pytest.fixture()
def tmp_zarr_with_rois(
    tmp_zarr_with_volume: Path, sample_roi_set: ROISet
) -> Path:
    """Zarr store with volume and pre-written ROI metadata."""
    store = zarr.storage.LocalStore(str(tmp_zarr_with_volume))
    grp = zarr.open_group(store, mode="r+")
    grp.attrs["rois"] = sample_roi_set.to_dict()
    return tmp_zarr_with_volume


@pytest.fixture()
def yaml_config_file(tmp_path: Path) -> Path:
    """Write a sample YAML config file and return its path."""
    content = """\
roi_specs:
  - label: alpha
    color: yellow
  - label: beta
    color: orange

zarr_metadata:
  group: /data
  attrs_key: annotations
  array_name: scan
"""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(content, encoding="utf-8")
    return config_file
