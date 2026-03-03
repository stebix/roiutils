"""pytest-qt widget tests for ROIStatusPanel and ROIControlWidget."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from qtpy.QtCore import Qt

from roiutils.config import AppConfig
from roiutils.roi import BoundingBox
from roiutils.widget import ROIControlWidget, ROIStatusPanel


class TestROIStatusPanel:
    """Tests for the ROIStatusPanel widget."""

    def test_status_panel_initial_state(self, qtbot) -> None:
        panel = ROIStatusPanel("test", "cyan")
        qtbot.addWidget(panel)
        assert panel._status_label.text() == "0/2 corners"
        assert panel._min_label.text() == "min: -"
        assert panel._max_label.text() == "max: -"

    def test_status_panel_update_with_bbox(self, qtbot) -> None:
        panel = ROIStatusPanel("test", "cyan")
        qtbot.addWidget(panel)
        bbox = BoundingBox(
            corner_min=np.array([1, 2, 3], dtype=np.intp),
            corner_max=np.array([4, 5, 6], dtype=np.intp),
        )
        panel.update_status(2, bbox)
        assert panel._status_label.text() == "2/2 corners"
        assert panel._min_label.text() == "min: [1, 2, 3]"
        assert panel._max_label.text() == "max: [4, 5, 6]"

    def test_status_panel_update_without_bbox(self, qtbot) -> None:
        panel = ROIStatusPanel("test", "cyan")
        qtbot.addWidget(panel)
        panel.update_status(1, None)
        assert panel._status_label.text() == "1/2 corners"
        assert panel._min_label.text() == "min: -"
        assert panel._max_label.text() == "max: -"


class TestROIControlWidget:
    """Tests for the ROIControlWidget."""

    def test_control_widget_save_disabled_initially(self, qtbot) -> None:
        config = AppConfig()
        on_save = MagicMock()
        widget = ROIControlWidget(config, on_save)
        qtbot.addWidget(widget)
        assert not widget._save_button.isEnabled()

    def test_control_widget_save_enabled_after_complete_roi(self, qtbot) -> None:
        config = AppConfig()
        on_save = MagicMock()
        widget = ROIControlWidget(config, on_save)
        qtbot.addWidget(widget)
        bbox = BoundingBox(
            corner_min=np.array([1, 2, 3], dtype=np.intp),
            corner_max=np.array([4, 5, 6], dtype=np.intp),
        )
        widget.update_roi_status("left", 2, bbox)
        assert widget._save_button.isEnabled()

    def test_control_widget_save_disabled_after_roi_removed(self, qtbot) -> None:
        config = AppConfig()
        on_save = MagicMock()
        widget = ROIControlWidget(config, on_save)
        qtbot.addWidget(widget)
        bbox = BoundingBox(
            corner_min=np.array([1, 2, 3], dtype=np.intp),
            corner_max=np.array([4, 5, 6], dtype=np.intp),
        )
        widget.update_roi_status("left", 2, bbox)
        assert widget._save_button.isEnabled()
        widget.update_roi_status("left", 0, None)
        assert not widget._save_button.isEnabled()

    def test_save_button_invokes_callback(self, qtbot) -> None:
        config = AppConfig()
        on_save = MagicMock()
        widget = ROIControlWidget(config, on_save)
        qtbot.addWidget(widget)
        widget.set_save_enabled(True)
        qtbot.mouseClick(widget._save_button, Qt.LeftButton)
        on_save.assert_called_once()

    def test_show_save_feedback(self, qtbot) -> None:
        config = AppConfig()
        on_save = MagicMock()
        widget = ROIControlWidget(config, on_save)
        qtbot.addWidget(widget)
        widget.show_save_feedback("Saved!")
        assert widget._feedback_label.text() == "Saved!"
