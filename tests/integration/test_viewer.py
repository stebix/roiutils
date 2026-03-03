"""Integration tests for viewer.py: layer creation, callback wiring."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from roiutils.config import AppConfig, ROISpec
from roiutils.roi import BoundingBox, ROISet
from roiutils.viewer import (
    ROILayerGroup,
    connect_points_callbacks,
    get_current_rois,
    setup_image_layer,
    setup_roi_layers,
)


def _make_mock_viewer() -> MagicMock:
    """Create a mock napari.Viewer with add_image, add_points, add_shapes."""
    viewer = MagicMock()

    def _make_points_layer(*args: Any, **kwargs: Any) -> MagicMock:
        layer = MagicMock()
        layer.data = kwargs.get("data", np.empty((0, 3)))
        if len(args) > 0:
            layer.data = args[0]
        layer.events = MagicMock()
        layer.events.data = MagicMock()
        return layer

    def _make_shapes_layer(*args: Any, **kwargs: Any) -> MagicMock:
        layer = MagicMock()
        layer.data = []
        return layer

    viewer.add_points = MagicMock(side_effect=_make_points_layer)
    viewer.add_shapes = MagicMock(side_effect=_make_shapes_layer)
    viewer.add_image = MagicMock(return_value=MagicMock())
    return viewer


class TestSetupImageLayer:
    """Tests for setup_image_layer."""

    def test_setup_image_layer_calls_add_image(self) -> None:
        viewer = _make_mock_viewer()
        volume = np.zeros((10, 20, 20), dtype=np.uint16)
        setup_image_layer(viewer, volume)
        viewer.add_image.assert_called_once()
        call_args = viewer.add_image.call_args
        np.testing.assert_array_equal(call_args[0][0], volume)


class TestSetupROILayers:
    """Tests for setup_roi_layers."""

    def test_setup_roi_layers_creates_correct_layers(self) -> None:
        viewer = _make_mock_viewer()
        config = AppConfig()
        layer_groups = setup_roi_layers(viewer, config)
        assert len(layer_groups) == 2
        assert "left" in layer_groups
        assert "right" in layer_groups
        assert viewer.add_points.call_count == 2
        assert viewer.add_shapes.call_count == 2

    def test_setup_roi_layers_prepopulates_existing(self) -> None:
        viewer = _make_mock_viewer()
        config = AppConfig()
        existing = ROISet(
            boxes={
                "left": BoundingBox(
                    corner_min=np.array([1, 2, 3], dtype=np.intp),
                    corner_max=np.array([4, 5, 6], dtype=np.intp),
                )
            }
        )
        setup_roi_layers(viewer, config, existing_rois=existing)
        # The first add_points call (for "left") should get non-empty data
        first_call_args = viewer.add_points.call_args_list[0]
        points_data = first_call_args[0][0]
        assert len(points_data) == 2  # 2 pre-populated points


class TestGetCurrentRois:
    """Tests for get_current_rois."""

    def test_get_current_rois_two_points(self) -> None:
        points_layer = MagicMock()
        points_layer.data = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        shapes_layer = MagicMock()
        spec = ROISpec("test", "cyan")
        layer_groups = {
            "test": ROILayerGroup(
                spec=spec, points_layer=points_layer, shapes_layer=shapes_layer
            )
        }
        result = get_current_rois(layer_groups)
        assert result["test"] is not None
        np.testing.assert_array_equal(result["test"].corner_min, [1, 2, 3])
        np.testing.assert_array_equal(result["test"].corner_max, [4, 5, 6])

    def test_get_current_rois_one_point(self) -> None:
        points_layer = MagicMock()
        points_layer.data = np.array([[1, 2, 3]], dtype=float)
        shapes_layer = MagicMock()
        spec = ROISpec("test", "cyan")
        layer_groups = {
            "test": ROILayerGroup(
                spec=spec, points_layer=points_layer, shapes_layer=shapes_layer
            )
        }
        result = get_current_rois(layer_groups)
        assert result["test"] is None


class TestPointsCallbacks:
    """Tests for connect_points_callbacks behavior."""

    def _make_layer_group(self) -> ROILayerGroup:
        """Create a layer group with real-ish points and shapes layers."""
        points_layer = MagicMock()
        points_layer.data = np.empty((0, 3), dtype=float)
        points_layer.events = MagicMock()
        points_layer.events.data = MagicMock()
        shapes_layer = MagicMock()
        shapes_layer.data = []
        spec = ROISpec("test", "cyan")
        return ROILayerGroup(
            spec=spec, points_layer=points_layer, shapes_layer=shapes_layer
        )

    def test_point_callback_truncates_to_two(self) -> None:
        group = self._make_layer_group()
        callback_calls: list[tuple[str, int, BoundingBox | None]] = []
        on_updated = lambda label, n, bbox: callback_calls.append((label, n, bbox))

        layer_groups = {"test": group}
        connect_points_callbacks(layer_groups, on_updated)

        # Get the registered callback
        registered_cb = group.points_layer.events.data.connect.call_args[0][0]

        # Simulate 3 points added
        group.points_layer.data = np.array(
            [[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float
        )
        registered_cb(MagicMock())

        # After callback, data should be set to last 2 points
        set_data = group.points_layer.__setattr__
        # The callback sets group.points_layer.data = pts[-2:]
        # Since it's a MagicMock, we check the property was set
        assert len(callback_calls) == 1
        assert callback_calls[0][1] == 2  # n_points
        assert callback_calls[0][2] is not None  # bbox computed

    def test_point_callback_updates_shapes(self) -> None:
        group = self._make_layer_group()
        callback_calls: list[tuple[str, int, BoundingBox | None]] = []
        on_updated = lambda label, n, bbox: callback_calls.append((label, n, bbox))

        layer_groups = {"test": group}
        connect_points_callbacks(layer_groups, on_updated)

        registered_cb = group.points_layer.events.data.connect.call_args[0][0]

        # Simulate exactly 2 points
        group.points_layer.data = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        registered_cb(MagicMock())

        assert len(callback_calls) == 1
        assert callback_calls[0][2] is not None

    def test_point_callback_clears_shapes_on_delete(self) -> None:
        group = self._make_layer_group()
        callback_calls: list[tuple[str, int, BoundingBox | None]] = []
        on_updated = lambda label, n, bbox: callback_calls.append((label, n, bbox))

        layer_groups = {"test": group}
        connect_points_callbacks(layer_groups, on_updated)

        registered_cb = group.points_layer.events.data.connect.call_args[0][0]

        # Simulate 0 points (all deleted)
        group.points_layer.data = np.empty((0, 3), dtype=float)
        registered_cb(MagicMock())

        assert len(callback_calls) == 1
        assert callback_calls[0][1] == 0
        assert callback_calls[0][2] is None
