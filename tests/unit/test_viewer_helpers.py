"""Tests for viewer._bbox_to_rectangles (pure geometry)."""

from __future__ import annotations

import numpy as np

from roiutils.roi import BoundingBox
from roiutils.viewer import _bbox_to_rectangles


class TestBboxToRectangles:
    """Tests for the _bbox_to_rectangles helper."""

    def test_bbox_to_rectangles_shape(self, sample_bbox: BoundingBox) -> None:
        rects = _bbox_to_rectangles(sample_bbox)
        assert len(rects) == 2
        assert rects[0].shape == (4, 3)
        assert rects[1].shape == (4, 3)

    def test_bbox_to_rectangles_z_planes(self, sample_bbox: BoundingBox) -> None:
        rects = _bbox_to_rectangles(sample_bbox)
        z_min = sample_bbox.corner_min[0]
        z_max = sample_bbox.corner_max[0]
        # All vertices in rect[0] should be at z_min
        np.testing.assert_array_equal(rects[0][:, 0], z_min)
        # All vertices in rect[1] should be at z_max
        np.testing.assert_array_equal(rects[1][:, 0], z_max)

    def test_bbox_to_rectangles_covers_yx_extent(
        self, sample_bbox: BoundingBox
    ) -> None:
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
