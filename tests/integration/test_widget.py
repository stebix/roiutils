"""pytest-qt widget tests for ROIStatusPanel and ROIControlWidget."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
from qtpy.QtCore import Qt

from roiutils.config import AppConfig
from roiutils.roi import BoundingBox
from roiutils.widget import ROIControlWidget, ROIStatusPanel

_VOLUME_SHAPE = (32, 64, 64)


class TestROIStatusPanel:
    """Tests for the ROIStatusPanel widget."""

    def _make_panel(self, qtbot) -> ROIStatusPanel:
        cb = MagicMock()
        panel = ROIStatusPanel("test", "cyan", _VOLUME_SHAPE, on_bbox_edited=cb)
        qtbot.addWidget(panel)
        return panel

    def test_status_panel_initial_state(self, qtbot) -> None:
        panel = self._make_panel(qtbot)
        assert panel._status_label.text() == "0/2 corners"
        assert not panel._spin_min_z.isEnabled()

    def test_status_panel_update_with_bbox(self, qtbot) -> None:
        panel = self._make_panel(qtbot)
        bbox = BoundingBox(
            corner_min=np.array([1, 2, 3], dtype=np.intp),
            corner_max=np.array([4, 5, 6], dtype=np.intp),
        )
        panel.update_status(2, bbox)
        assert panel._status_label.text() == "2/2 corners"
        assert panel._spin_min_z.value() == 1
        assert panel._spin_min_y.value() == 2
        assert panel._spin_min_x.value() == 3
        assert panel._spin_max_z.value() == 4
        assert panel._spin_max_y.value() == 5
        assert panel._spin_max_x.value() == 6
        assert panel._spin_min_z.isEnabled()

    def test_status_panel_update_without_bbox(self, qtbot) -> None:
        panel = self._make_panel(qtbot)
        panel.update_status(1, None)
        assert panel._status_label.text() == "1/2 corners"
        assert not panel._spin_min_z.isEnabled()

    def test_spinbox_fires_callback(self, qtbot) -> None:
        cb = MagicMock()
        panel = ROIStatusPanel("test", "cyan", _VOLUME_SHAPE, on_bbox_edited=cb)
        qtbot.addWidget(panel)
        bbox = BoundingBox(
            corner_min=np.array([1, 2, 3], dtype=np.intp),
            corner_max=np.array([4, 5, 6], dtype=np.intp),
        )
        panel.update_status(2, bbox)
        cb.reset_mock()

        panel._spin_max_x.setValue(10)
        cb.assert_called_once()
        edited_bbox = cb.call_args[0][0]
        assert int(edited_bbox.corner_max[2]) == 10

    def test_spinbox_ranges_match_volume(self, qtbot) -> None:
        cb = MagicMock()
        panel = ROIStatusPanel("test", "cyan", (10, 20, 30), on_bbox_edited=cb)
        qtbot.addWidget(panel)
        assert panel._spin_min_z.maximum() == 9
        assert panel._spin_min_y.maximum() == 19
        assert panel._spin_min_x.maximum() == 29


class TestROIControlWidget:
    """Tests for the ROIControlWidget."""

    def _make_widget(self, qtbot, config=None):
        config = config or AppConfig()
        on_save = MagicMock()
        on_bbox_edited = MagicMock()
        widget = ROIControlWidget(
            config,
            on_save,
            _VOLUME_SHAPE,
            on_bbox_edited=on_bbox_edited,
        )
        qtbot.addWidget(widget)
        return widget, on_save, on_bbox_edited

    def test_control_widget_save_disabled_initially(self, qtbot) -> None:
        widget, *_ = self._make_widget(qtbot)
        assert not widget._save_button.isEnabled()

    def test_control_widget_save_enabled_after_complete_roi(self, qtbot) -> None:
        widget, *_ = self._make_widget(qtbot)
        bbox = BoundingBox(
            corner_min=np.array([1, 2, 3], dtype=np.intp),
            corner_max=np.array([4, 5, 6], dtype=np.intp),
        )
        widget.update_roi_status("left", 2, bbox)
        assert widget._save_button.isEnabled()

    def test_control_widget_save_disabled_after_roi_removed(self, qtbot) -> None:
        widget, *_ = self._make_widget(qtbot)
        bbox = BoundingBox(
            corner_min=np.array([1, 2, 3], dtype=np.intp),
            corner_max=np.array([4, 5, 6], dtype=np.intp),
        )
        widget.update_roi_status("left", 2, bbox)
        assert widget._save_button.isEnabled()
        widget.update_roi_status("left", 0, None)
        assert not widget._save_button.isEnabled()

    def test_save_button_invokes_callback(self, qtbot) -> None:
        widget, on_save, _ = self._make_widget(qtbot)
        widget.set_save_enabled(True)
        qtbot.mouseClick(widget._save_button, Qt.LeftButton)
        on_save.assert_called_once()

    def test_show_save_feedback(self, qtbot) -> None:
        widget, *_ = self._make_widget(qtbot)
        widget.show_save_feedback("Saved!")
        assert widget._feedback_label.text() == "Saved!"

    def test_bbox_edited_callback_receives_label(self, qtbot) -> None:
        widget, _, on_bbox_edited = self._make_widget(qtbot)
        bbox = BoundingBox(
            corner_min=np.array([1, 2, 3], dtype=np.intp),
            corner_max=np.array([4, 5, 6], dtype=np.intp),
        )
        widget.update_roi_status("left", 2, bbox)
        on_bbox_edited.reset_mock()

        widget._panels["left"]._spin_max_z.setValue(10)
        on_bbox_edited.assert_called_once()
        assert on_bbox_edited.call_args[0][0] == "left"
