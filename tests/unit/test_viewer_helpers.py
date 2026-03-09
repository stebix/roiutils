"""Tests for viewer._bbox_to_rectangles (pure geometry)."""

from __future__ import annotations

import numpy as np

from roiutils.roi import BoundingBox
from roiutils.viewer import _bbox_to_rectangles


class TestBboxToRectangles:
    """Tests for the _bbox_to_rectangles helper."""

    def test_bbox_to_rectangles_one_per_z_slice(self, sample_bbox: BoundingBox) -> None:
        rects = _bbox_to_rectangles(sample_bbox)
        z_min = int(sample_bbox.corner_min[0])
        z_max = int(sample_bbox.corner_max[0])
        expected_count = z_max - z_min + 1
        assert len(rects) == expected_count
        for rect in rects:
            assert rect.shape == (4, 3)

    def test_bbox_to_rectangles_z_planes(self, sample_bbox: BoundingBox) -> None:
        rects = _bbox_to_rectangles(sample_bbox)
        z_min = int(sample_bbox.corner_min[0])
        z_max = int(sample_bbox.corner_max[0])
        # First rect at z_min, last at z_max
        np.testing.assert_array_equal(rects[0][:, 0], z_min)
        np.testing.assert_array_equal(rects[-1][:, 0], z_max)
        # Each rect has a unique z value matching its index
        for i, rect in enumerate(rects):
            np.testing.assert_array_equal(rect[:, 0], z_min + i)

    def test_bbox_to_rectangles_covers_yx_extent(self, sample_bbox: BoundingBox) -> None:
        rects = _bbox_to_rectangles(sample_bbox)
        y_min = sample_bbox.corner_min[1]
        y_max = sample_bbox.corner_max[1]
        x_min = sample_bbox.corner_min[2]
        x_max = sample_bbox.corner_max[2]

        for rect in rects:
            # y values should span [y_min, y_max]
            assert rect[:, 1].min() == y_min
            assert rect[:, 1].max() == y_max
            # x values should span [x_min, x_max]
            assert rect[:, 2].min() == x_min
            assert rect[:, 2].max() == x_max

    def test_bbox_to_rectangles_single_slice(self) -> None:
        bbox = BoundingBox(
            corner_min=np.array([5, 0, 0], dtype=np.intp),
            corner_max=np.array([5, 10, 10], dtype=np.intp),
        )
        rects = _bbox_to_rectangles(bbox)
        assert len(rects) == 1
        np.testing.assert_array_equal(rects[0][:, 0], 5)
