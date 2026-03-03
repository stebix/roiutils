"""Integration tests for app.py: orchestration flow with mocked napari."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from roiutils.config import AppConfig
from roiutils.roi import BoundingBox, ROISet
from roiutils.viewer import ROILayerGroup
from roiutils.config import ROISpec


class TestHandleSave:
    """Tests for the _handle_save internal function."""

    def test_handle_save_writes_complete_rois(self) -> None:
        from roiutils.app import _handle_save

        config = AppConfig()
        volume_shape = (32, 64, 64)
        widget = MagicMock()

        complete_bbox = BoundingBox(
            corner_min=np.array([1, 2, 3], dtype=np.intp),
            corner_max=np.array([4, 5, 6], dtype=np.intp),
        )

        # Mock layer groups with one complete and one incomplete ROI
        left_points = MagicMock()
        left_points.data = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        right_points = MagicMock()
        right_points.data = np.array([[1, 2, 3]], dtype=float)

        layer_groups = {
            "left": ROILayerGroup(
                spec=ROISpec("left", "cyan"),
                points_layer=left_points,
                shapes_layer=MagicMock(),
            ),
            "right": ROILayerGroup(
                spec=ROISpec("right", "magenta"),
                points_layer=right_points,
                shapes_layer=MagicMock(),
            ),
        }

        with patch("roiutils.app.write_rois") as mock_write:
            _handle_save(
                Path("/fake.zarr"), config, layer_groups, volume_shape, widget
            )
            mock_write.assert_called_once()
            written_roi_set = mock_write.call_args[0][1]
            assert "left" in written_roi_set.boxes
            assert "right" not in written_roi_set.boxes

    def test_handle_save_clamps_to_volume(self) -> None:
        from roiutils.app import _handle_save

        config = AppConfig()
        volume_shape = (10, 10, 10)
        widget = MagicMock()

        points_layer = MagicMock()
        points_layer.data = np.array([[0, 0, 0], [100, 100, 100]], dtype=float)

        layer_groups = {
            "left": ROILayerGroup(
                spec=ROISpec("left", "cyan"),
                points_layer=points_layer,
                shapes_layer=MagicMock(),
            ),
        }

        with patch("roiutils.app.write_rois") as mock_write:
            _handle_save(
                Path("/fake.zarr"), config, layer_groups, volume_shape, widget
            )
            mock_write.assert_called_once()
            written_roi_set = mock_write.call_args[0][1]
            bbox = written_roi_set.boxes["left"]
            # corner_max should be clamped to (9, 9, 9)
            np.testing.assert_array_equal(bbox.corner_max, [9, 9, 9])

    def test_handle_save_no_complete_rois(self) -> None:
        from roiutils.app import _handle_save

        config = AppConfig()
        volume_shape = (32, 64, 64)
        widget = MagicMock()

        points_layer = MagicMock()
        points_layer.data = np.array([[1, 2, 3]], dtype=float)

        layer_groups = {
            "left": ROILayerGroup(
                spec=ROISpec("left", "cyan"),
                points_layer=points_layer,
                shapes_layer=MagicMock(),
            ),
        }

        with patch("roiutils.app.write_rois") as mock_write:
            _handle_save(
                Path("/fake.zarr"), config, layer_groups, volume_shape, widget
            )
            mock_write.assert_not_called()
            widget.show_save_feedback.assert_called_once()
            assert "Nothing" in widget.show_save_feedback.call_args[0][0]

    def test_handle_save_write_failure(self) -> None:
        from roiutils.app import _handle_save

        config = AppConfig()
        volume_shape = (32, 64, 64)
        widget = MagicMock()

        points_layer = MagicMock()
        points_layer.data = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)

        layer_groups = {
            "left": ROILayerGroup(
                spec=ROISpec("left", "cyan"),
                points_layer=points_layer,
                shapes_layer=MagicMock(),
            ),
        }

        with patch(
            "roiutils.app.write_rois", side_effect=OSError("disk full")
        ):
            _handle_save(
                Path("/fake.zarr"), config, layer_groups, volume_shape, widget
            )
            widget.show_save_feedback.assert_called_once()
            assert "failed" in widget.show_save_feedback.call_args[0][0].lower()


class TestRun:
    """Tests for the run function orchestration."""

    def test_run_wires_everything(self, tmp_zarr_with_volume: Path) -> None:
        from roiutils.app import run

        config = AppConfig()

        with (
            patch("roiutils.app.napari") as mock_napari,
            patch("roiutils.app.ROIControlWidget") as mock_widget_cls,
            patch("roiutils.app.connect_points_callbacks") as mock_connect,
        ):
            mock_viewer = MagicMock()
            mock_napari.Viewer.return_value = mock_viewer

            # add_points and add_shapes need to return mock layers
            def _make_points(*a, **kw):
                layer = MagicMock()
                layer.data = kw.get("data", np.empty((0, 3)))
                if len(a) > 0:
                    layer.data = a[0]
                layer.events = MagicMock()
                return layer

            mock_viewer.add_points = MagicMock(side_effect=_make_points)
            mock_viewer.add_shapes = MagicMock(return_value=MagicMock())
            mock_viewer.add_image = MagicMock(return_value=MagicMock())

            mock_widget = MagicMock()
            mock_widget_cls.return_value = mock_widget

            run(tmp_zarr_with_volume, config)

            mock_napari.Viewer.assert_called_once()
            mock_viewer.add_image.assert_called_once()
            assert mock_viewer.add_points.call_count == 2
            assert mock_viewer.add_shapes.call_count == 2
            mock_widget_cls.assert_called_once()
            mock_viewer.window.add_dock_widget.assert_called_once()
            mock_connect.assert_called_once()
            mock_napari.run.assert_called_once()
