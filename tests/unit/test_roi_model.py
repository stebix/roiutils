"""Tests for BoundingBox, ROISet, ROIRevision (pure numpy logic, no zarr)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from roiutils.roi import BoundingBox, ROIRevision, ROISet, _migrate_legacy_format


class TestBoundingBoxFromCorners:
    """Tests for BoundingBox.from_corners sorting behavior."""

    def test_from_corners_already_sorted(self) -> None:
        p1 = np.array([1, 2, 3], dtype=np.intp)
        p2 = np.array([4, 5, 6], dtype=np.intp)
        bbox = BoundingBox.from_corners(p1, p2)
        np.testing.assert_array_equal(bbox.corner_min, [1, 2, 3])
        np.testing.assert_array_equal(bbox.corner_max, [4, 5, 6])

    def test_from_corners_reversed(self) -> None:
        p1 = np.array([10, 20, 30], dtype=np.intp)
        p2 = np.array([1, 2, 3], dtype=np.intp)
        bbox = BoundingBox.from_corners(p1, p2)
        np.testing.assert_array_equal(bbox.corner_min, [1, 2, 3])
        np.testing.assert_array_equal(bbox.corner_max, [10, 20, 30])

    def test_from_corners_mixed(self) -> None:
        p1 = np.array([5, 2, 10], dtype=np.intp)
        p2 = np.array([1, 8, 3], dtype=np.intp)
        bbox = BoundingBox.from_corners(p1, p2)
        np.testing.assert_array_equal(bbox.corner_min, [1, 2, 3])
        np.testing.assert_array_equal(bbox.corner_max, [5, 8, 10])


class TestBoundingBoxClamp:
    """Tests for BoundingBox.clamp behavior."""

    def test_clamp_within_bounds(self) -> None:
        bbox = BoundingBox(
            corner_min=np.array([2, 3, 4], dtype=np.intp),
            corner_max=np.array([8, 12, 16], dtype=np.intp),
        )
        clamped = bbox.clamp((32, 64, 64))
        np.testing.assert_array_equal(clamped.corner_min, bbox.corner_min)
        np.testing.assert_array_equal(clamped.corner_max, bbox.corner_max)

    def test_clamp_exceeds_bounds(self) -> None:
        bbox = BoundingBox(
            corner_min=np.array([0, 0, 0], dtype=np.intp),
            corner_max=np.array([100, 200, 300], dtype=np.intp),
        )
        clamped = bbox.clamp((32, 64, 64))
        np.testing.assert_array_equal(clamped.corner_min, [0, 0, 0])
        np.testing.assert_array_equal(clamped.corner_max, [31, 63, 63])

    def test_clamp_negative_corners(self) -> None:
        bbox = BoundingBox(
            corner_min=np.array([-5, -10, -3], dtype=np.intp),
            corner_max=np.array([10, 20, 30], dtype=np.intp),
        )
        clamped = bbox.clamp((32, 64, 64))
        np.testing.assert_array_equal(clamped.corner_min, [0, 0, 0])
        np.testing.assert_array_equal(clamped.corner_max, [10, 20, 30])


class TestBoundingBoxSerialization:
    """Tests for BoundingBox dict round-trip."""

    def test_bbox_to_dict_roundtrip(self, sample_bbox: BoundingBox) -> None:
        d = sample_bbox.to_dict()
        restored = BoundingBox.from_dict(d)
        np.testing.assert_array_equal(restored.corner_min, sample_bbox.corner_min)
        np.testing.assert_array_equal(restored.corner_max, sample_bbox.corner_max)


class TestROISet:
    """Tests for ROISet serialization."""

    def test_roi_set_to_dict_roundtrip(self, sample_roi_set: ROISet) -> None:
        d = sample_roi_set.to_dict()
        restored = ROISet.from_dict(d)
        assert set(restored.boxes.keys()) == set(sample_roi_set.boxes.keys())
        for label in sample_roi_set.boxes:
            np.testing.assert_array_equal(
                restored.boxes[label].corner_min,
                sample_roi_set.boxes[label].corner_min,
            )
            np.testing.assert_array_equal(
                restored.boxes[label].corner_max,
                sample_roi_set.boxes[label].corner_max,
            )

    def test_roi_set_empty(self) -> None:
        roi_set = ROISet(boxes={})
        d = roi_set.to_dict()
        assert d == {}
        restored = ROISet.from_dict(d)
        assert restored.boxes == {}


class TestROIRevision:
    """Tests for ROIRevision serialization and conversion."""

    def test_roundtrip_with_timestamp(self, sample_bbox: BoundingBox) -> None:
        ts = datetime(2026, 3, 3, 14, 30, tzinfo=timezone.utc)
        rev = ROIRevision(boxes={"left": sample_bbox}, timestamp=ts)
        d = rev.to_dict()
        restored = ROIRevision.from_dict(d)
        assert restored.timestamp == ts
        np.testing.assert_array_equal(
            restored.boxes["left"].corner_min, sample_bbox.corner_min
        )
        np.testing.assert_array_equal(
            restored.boxes["left"].corner_max, sample_bbox.corner_max
        )

    def test_roundtrip_without_timestamp(self, sample_bbox: BoundingBox) -> None:
        rev = ROIRevision(boxes={"left": sample_bbox}, timestamp=None)
        d = rev.to_dict()
        assert d["timestamp"] is None
        restored = ROIRevision.from_dict(d)
        assert restored.timestamp is None
        assert "left" in restored.boxes

    def test_to_roi_set(self, sample_bbox: BoundingBox) -> None:
        rev = ROIRevision(boxes={"left": sample_bbox}, timestamp=None)
        roi_set = rev.to_roi_set()
        assert isinstance(roi_set, ROISet)
        assert set(roi_set.boxes.keys()) == {"left"}
        np.testing.assert_array_equal(
            roi_set.boxes["left"].corner_min, sample_bbox.corner_min
        )


class TestMigrateLegacyFormat:
    """Tests for _migrate_legacy_format helper."""

    def test_list_passthrough(self) -> None:
        data = [{"timestamp": None, "boxes": {"a": {"corner_min": [0, 0, 0], "corner_max": [1, 1, 1]}}}]
        assert _migrate_legacy_format(data) is data

    def test_dict_wrapping(self) -> None:
        data = {"a": {"corner_min": [0, 0, 0], "corner_max": [1, 1, 1]}}
        result = _migrate_legacy_format(data)
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["timestamp"] is None
        assert result[0]["boxes"] == data

    def test_unexpected_type_raises(self) -> None:
        with pytest.raises(ValueError, match="unexpected roi attrs type"):
            _migrate_legacy_format("invalid")
