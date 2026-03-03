"""Integration tests for roi.py zarr I/O: read/write round-trip, load_volume."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import zarr

from roiutils.roi import (
    BoundingBox,
    ROISet,
    load_volume,
    read_rois,
    write_rois,
)


class TestReadWriteRois:
    """Round-trip tests for read_rois / write_rois."""

    def test_write_then_read_rois_roundtrip(
        self, tmp_zarr_with_volume: Path, sample_roi_set: ROISet
    ) -> None:
        write_rois(tmp_zarr_with_volume, sample_roi_set, "/", "rois")
        result = read_rois(tmp_zarr_with_volume, "/", "rois")
        assert result is not None
        assert set(result.boxes.keys()) == set(sample_roi_set.boxes.keys())
        for label in sample_roi_set.boxes:
            np.testing.assert_array_equal(
                result.boxes[label].corner_min,
                sample_roi_set.boxes[label].corner_min,
            )
            np.testing.assert_array_equal(
                result.boxes[label].corner_max,
                sample_roi_set.boxes[label].corner_max,
            )

    def test_read_rois_missing_key_returns_none(
        self, tmp_zarr_with_volume: Path
    ) -> None:
        result = read_rois(tmp_zarr_with_volume, "/", "rois")
        assert result is None

    def test_read_rois_overwrites_existing(
        self, tmp_zarr_with_volume: Path
    ) -> None:
        first = ROISet(
            boxes={
                "a": BoundingBox(
                    corner_min=np.array([0, 0, 0], dtype=np.intp),
                    corner_max=np.array([1, 1, 1], dtype=np.intp),
                )
            }
        )
        second = ROISet(
            boxes={
                "b": BoundingBox(
                    corner_min=np.array([5, 5, 5], dtype=np.intp),
                    corner_max=np.array([10, 10, 10], dtype=np.intp),
                )
            }
        )
        write_rois(tmp_zarr_with_volume, first, "/", "rois")
        write_rois(tmp_zarr_with_volume, second, "/", "rois")
        result = read_rois(tmp_zarr_with_volume, "/", "rois")
        assert result is not None
        assert "b" in result.boxes
        assert "a" not in result.boxes


class TestLoadVolume:
    """Tests for the load_volume function."""

    def test_load_volume_auto_discover_single(
        self, tmp_zarr_with_volume: Path
    ) -> None:
        volume = load_volume(tmp_zarr_with_volume, "/")
        assert volume.shape == (32, 64, 64)

    def test_load_volume_explicit_name(
        self, tmp_zarr_with_volume: Path
    ) -> None:
        volume = load_volume(tmp_zarr_with_volume, "/", array_name="volume")
        assert volume.shape == (32, 64, 64)

    def test_load_volume_no_arrays_raises(self, tmp_path: Path) -> None:
        store_path = tmp_path / "empty.zarr"
        store = zarr.storage.LocalStore(str(store_path))
        zarr.open_group(store, mode="w")
        with pytest.raises(ValueError, match="no arrays found"):
            load_volume(store_path, "/")

    def test_load_volume_multiple_arrays_raises(self, tmp_path: Path) -> None:
        store_path = tmp_path / "multi.zarr"
        store = zarr.storage.LocalStore(str(store_path))
        root = zarr.open_group(store, mode="w")
        root.create_array("arr1", data=np.zeros((4, 4, 4), dtype=np.uint8))
        root.create_array("arr2", data=np.ones((4, 4, 4), dtype=np.uint8))
        with pytest.raises(ValueError, match="multiple arrays"):
            load_volume(store_path, "/")

    def test_load_volume_shape_and_dtype(
        self, tmp_zarr_with_volume: Path
    ) -> None:
        volume = load_volume(tmp_zarr_with_volume, "/")
        assert volume.shape == (32, 64, 64)
        assert volume.dtype == np.uint16
