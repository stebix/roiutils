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
    read_roi_history,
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

    def test_read_rois_returns_latest_after_multiple_writes(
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

    def test_load_volume_from_nested_group(
        self, tmp_zarr_with_nested_volume: Path
    ) -> None:
        """Load a volume from a nested group path (raw/full)."""
        volume = load_volume(tmp_zarr_with_nested_volume, "raw", array_name="full")
        assert volume.shape == (32, 64, 64)
        assert volume.dtype == np.uint16


class TestVersionedReadWrite:
    """Tests for versioned ROI storage via read_roi_history / write_rois."""

    def test_history_accumulates(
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

        history = read_roi_history(tmp_zarr_with_volume, "/", "rois")
        assert len(history) == 2
        assert "a" in history[0].boxes
        assert "b" in history[1].boxes
        assert history[0].timestamp is not None
        assert history[1].timestamp is not None
        assert history[1].timestamp >= history[0].timestamp

    def test_read_rois_returns_latest(
        self, tmp_zarr_with_versioned_rois: Path
    ) -> None:
        result = read_rois(tmp_zarr_with_versioned_rois, "/", "rois")
        assert result is not None
        assert "left" in result.boxes

    def test_empty_history(self, tmp_zarr_with_volume: Path) -> None:
        history = read_roi_history(tmp_zarr_with_volume, "/", "rois")
        assert history == []


class TestLegacyMigration:
    """Tests for reading old flat-dict format and migrating on write."""

    def test_read_legacy_format(
        self, tmp_zarr_with_rois: Path
    ) -> None:
        """Legacy flat-dict attrs should be transparently migrated on read."""
        history = read_roi_history(tmp_zarr_with_rois, "/", "rois")
        assert len(history) == 1
        assert history[0].timestamp is None
        assert "left" in history[0].boxes
        assert "right" in history[0].boxes

    def test_write_after_legacy_produces_versioned(
        self, tmp_zarr_with_rois: Path
    ) -> None:
        """Writing after reading legacy data should produce versioned format."""
        new_set = ROISet(
            boxes={
                "left": BoundingBox(
                    corner_min=np.array([0, 0, 0], dtype=np.intp),
                    corner_max=np.array([5, 5, 5], dtype=np.intp),
                )
            }
        )
        write_rois(tmp_zarr_with_rois, new_set, "/", "rois")

        history = read_roi_history(tmp_zarr_with_rois, "/", "rois")
        assert len(history) == 2
        assert history[0].timestamp is None  # migrated legacy entry
        assert history[1].timestamp is not None  # new entry
        assert "left" in history[1].boxes


class TestSplitPaths:
    """Tests for source data and ROI metadata in different groups."""

    def test_write_rois_auto_creates_group(
        self, tmp_zarr_with_volume: Path, sample_roi_set: ROISet
    ) -> None:
        """Writing ROIs to a non-existent group should auto-create it."""
        write_rois(tmp_zarr_with_volume, sample_roi_set, "roi/spec", "rois")
        result = read_rois(tmp_zarr_with_volume, "roi/spec", "rois")
        assert result is not None
        assert set(result.boxes.keys()) == set(sample_roi_set.boxes.keys())

    def test_read_rois_nonexistent_group_returns_none(
        self, tmp_zarr_with_volume: Path
    ) -> None:
        """Reading from a non-existent ROI group returns None."""
        result = read_rois(tmp_zarr_with_volume, "does/not/exist", "rois")
        assert result is None

    def test_read_roi_history_nonexistent_group_returns_empty(
        self, tmp_zarr_with_volume: Path
    ) -> None:
        """Reading history from a non-existent group returns empty list."""
        history = read_roi_history(tmp_zarr_with_volume, "nope", "rois")
        assert history == []

    def test_source_and_roi_in_different_groups(
        self, tmp_zarr_with_nested_volume: Path, sample_roi_set: ROISet
    ) -> None:
        """Source data in raw/full, ROI metadata in roi group."""
        # Load volume from nested group
        volume = load_volume(tmp_zarr_with_nested_volume, "raw", array_name="full")
        assert volume.shape == (32, 64, 64)

        # Write ROIs to a separate group
        write_rois(tmp_zarr_with_nested_volume, sample_roi_set, "roi", "rois")

        # Read back ROIs from the separate group
        result = read_rois(tmp_zarr_with_nested_volume, "roi", "rois")
        assert result is not None
        assert set(result.boxes.keys()) == set(sample_roi_set.boxes.keys())

        # Verify the raw group does NOT have roi attrs
        store = zarr.storage.LocalStore(str(tmp_zarr_with_nested_volume), read_only=True)
        raw_grp = zarr.open_group(store, mode="r", path="raw")
        assert "rois" not in dict(raw_grp.attrs)
