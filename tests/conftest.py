"""Shared fixtures for roiutils tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from roiutils.config import AppConfig, ROISpec, ZarrSpec
from roiutils.roi import BoundingBox, ROIRevision, ROISet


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
    """Custom 3-ROI config with explicit zarr spec."""
    return AppConfig(
        roi_specs=(
            ROISpec("anterior", "red"),
            ROISpec("posterior", "green"),
            ROISpec("lateral", "blue"),
        ),
        zarr=ZarrSpec(
            source="scans/data",
            roi_group="scans",
            attrs_key="my_rois",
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
def tmp_zarr_with_versioned_rois(
    tmp_zarr_with_volume: Path, sample_roi_set: ROISet
) -> Path:
    """Zarr store with volume and versioned ROI metadata."""
    from datetime import datetime, timezone

    rev = ROIRevision(
        boxes=sample_roi_set.boxes,
        timestamp=datetime(2026, 3, 3, 14, 30, tzinfo=timezone.utc),
    )
    store = zarr.storage.LocalStore(str(tmp_zarr_with_volume))
    grp = zarr.open_group(store, mode="r+")
    grp.attrs["rois"] = [rev.to_dict()]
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

zarr:
  source: data/scan
  roi_group: data
  attrs_key: annotations
"""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(content, encoding="utf-8")
    return config_file


@pytest.fixture()
def tmp_zarr_with_nested_volume(tmp_path: Path) -> Path:
    """Create a zarr v3 store with a volume at raw/full."""
    store_path = tmp_path / "nested.zarr"
    store = zarr.storage.LocalStore(str(store_path))
    root = zarr.open_group(store, mode="w")
    raw = root.create_group("raw")
    volume = np.random.default_rng(42).integers(
        0, 65535, size=(32, 64, 64), dtype=np.uint16
    )
    raw.create_array("full", data=volume)
    return store_path
