"""Integration tests for app.py: orchestration flow with mocked napari."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from qtpy.QtWidgets import QDialog

from roiutils.config import AppConfig, ROISpec
from roiutils.roi import BoundingBox, ROISet
from roiutils.viewer import ROILayerGroup


def _make_layer_groups(
    points_data: dict[str, np.ndarray],
) -> dict[str, ROILayerGroup]:
    """Helper to build mock layer groups from points data arrays."""
    groups: dict[str, ROILayerGroup] = {}
    colors = {"left": "cyan", "right": "magenta"}
    for label, data in points_data.items():
        pts = MagicMock()
        pts.data = data
        groups[label] = ROILayerGroup(
            spec=ROISpec(label, colors.get(label, "white")),
            points_layer=pts,
            shapes_layer=MagicMock(),
        )
    return groups


class TestHandleSave:
    """Tests for the _handle_save internal function."""

    def test_handle_save_writes_complete_rois(self) -> None:
        from roiutils.app import _handle_save

        config = AppConfig()
        volume_shape = (32, 64, 64)
        widget = MagicMock()
        last_saved: dict[str, ROISet | None] = {"rois": None}

        layer_groups = _make_layer_groups(
            {
                "left": np.array([[1, 2, 3], [4, 5, 6]], dtype=float),
                "right": np.array([[1, 2, 3]], dtype=float),
            }
        )

        with patch("roiutils.app.write_rois") as mock_write:
            _handle_save(
                Path("/fake.zarr"),
                config,
                layer_groups,
                volume_shape,
                widget,
                last_saved,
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
        last_saved: dict[str, ROISet | None] = {"rois": None}

        layer_groups = _make_layer_groups(
            {
                "left": np.array([[0, 0, 0], [100, 100, 100]], dtype=float),
            }
        )

        with patch("roiutils.app.write_rois") as mock_write:
            _handle_save(
                Path("/fake.zarr"),
                config,
                layer_groups,
                volume_shape,
                widget,
                last_saved,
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
        last_saved: dict[str, ROISet | None] = {"rois": None}

        layer_groups = _make_layer_groups(
            {
                "left": np.array([[1, 2, 3]], dtype=float),
            }
        )

        with patch("roiutils.app.write_rois") as mock_write:
            _handle_save(
                Path("/fake.zarr"),
                config,
                layer_groups,
                volume_shape,
                widget,
                last_saved,
            )
            mock_write.assert_not_called()
            widget.show_save_feedback.assert_called_once()
            assert "Nothing" in widget.show_save_feedback.call_args[0][0]

    def test_handle_save_write_failure(self) -> None:
        from roiutils.app import _handle_save

        config = AppConfig()
        volume_shape = (32, 64, 64)
        widget = MagicMock()
        last_saved: dict[str, ROISet | None] = {"rois": None}

        layer_groups = _make_layer_groups(
            {
                "left": np.array([[1, 2, 3], [4, 5, 6]], dtype=float),
            }
        )

        with patch("roiutils.app.write_rois", side_effect=OSError("disk full")):
            _handle_save(
                Path("/fake.zarr"),
                config,
                layer_groups,
                volume_shape,
                widget,
                last_saved,
            )
            widget.show_save_feedback.assert_called_once()
            assert "failed" in widget.show_save_feedback.call_args[0][0].lower()

    def test_handle_save_no_dialog_on_first_save(self) -> None:
        """No confirmation dialog when last_saved is None (first save)."""
        from roiutils.app import _handle_save

        config = AppConfig()
        volume_shape = (32, 64, 64)
        widget = MagicMock()
        last_saved: dict[str, ROISet | None] = {"rois": None}

        layer_groups = _make_layer_groups(
            {
                "left": np.array([[1, 2, 3], [4, 5, 6]], dtype=float),
            }
        )

        with (
            patch("roiutils.app.write_rois") as mock_write,
            patch("roiutils.app.ROIDiffDialog") as mock_dialog_cls,
        ):
            _handle_save(
                Path("/fake.zarr"),
                config,
                layer_groups,
                volume_shape,
                widget,
                last_saved,
            )
            mock_dialog_cls.assert_not_called()
            mock_write.assert_called_once()

    def test_handle_save_dialog_shown_when_previous_exists(self) -> None:
        """Confirmation dialog is shown when last_saved contains ROIs."""
        from roiutils.app import _handle_save

        config = AppConfig()
        volume_shape = (32, 64, 64)
        widget = MagicMock()
        previous = ROISet(
            boxes={
                "left": BoundingBox(
                    corner_min=np.array([0, 0, 0], dtype=np.intp),
                    corner_max=np.array([1, 1, 1], dtype=np.intp),
                )
            }
        )
        last_saved: dict[str, ROISet | None] = {"rois": previous}

        layer_groups = _make_layer_groups(
            {
                "left": np.array([[1, 2, 3], [4, 5, 6]], dtype=float),
            }
        )

        with (
            patch("roiutils.app.write_rois") as mock_write,
            patch("roiutils.app.ROIDiffDialog") as mock_dialog_cls,
        ):
            mock_dialog = MagicMock()
            mock_dialog.exec.return_value = QDialog.DialogCode.Accepted
            mock_dialog_cls.return_value = mock_dialog

            _handle_save(
                Path("/fake.zarr"),
                config,
                layer_groups,
                volume_shape,
                widget,
                last_saved,
            )
            mock_dialog_cls.assert_called_once()
            mock_write.assert_called_once()

    def test_handle_save_cancel_aborts_write(self) -> None:
        """Cancelling the dialog prevents the write."""
        from roiutils.app import _handle_save

        config = AppConfig()
        volume_shape = (32, 64, 64)
        widget = MagicMock()
        previous = ROISet(
            boxes={
                "left": BoundingBox(
                    corner_min=np.array([0, 0, 0], dtype=np.intp),
                    corner_max=np.array([1, 1, 1], dtype=np.intp),
                )
            }
        )
        last_saved: dict[str, ROISet | None] = {"rois": previous}

        layer_groups = _make_layer_groups(
            {
                "left": np.array([[1, 2, 3], [4, 5, 6]], dtype=float),
            }
        )

        with (
            patch("roiutils.app.write_rois") as mock_write,
            patch("roiutils.app.ROIDiffDialog") as mock_dialog_cls,
        ):
            mock_dialog = MagicMock()
            mock_dialog.exec.return_value = QDialog.DialogCode.Rejected
            mock_dialog_cls.return_value = mock_dialog

            _handle_save(
                Path("/fake.zarr"),
                config,
                layer_groups,
                volume_shape,
                widget,
                last_saved,
            )
            mock_write.assert_not_called()
            widget.show_save_feedback.assert_called_once()
            assert "cancelled" in widget.show_save_feedback.call_args[0][0].lower()

    def test_handle_save_updates_last_saved(self) -> None:
        """After successful write, last_saved is updated."""
        from roiutils.app import _handle_save

        config = AppConfig()
        volume_shape = (32, 64, 64)
        widget = MagicMock()
        last_saved: dict[str, ROISet | None] = {"rois": None}

        layer_groups = _make_layer_groups(
            {
                "left": np.array([[1, 2, 3], [4, 5, 6]], dtype=float),
            }
        )

        with patch("roiutils.app.write_rois"):
            _handle_save(
                Path("/fake.zarr"),
                config,
                layer_groups,
                volume_shape,
                widget,
                last_saved,
            )
            assert last_saved["rois"] is not None
            assert "left" in last_saved["rois"].boxes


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
