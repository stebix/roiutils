"""Unit tests for the ROIDiffDialog confirmation dialog."""

from __future__ import annotations

import numpy as np
import pytest
from qtpy.QtWidgets import QDialog

from roiutils.dialogs import ROIDiffDialog
from roiutils.roi import BoundingBox, ROISet


def _make_bbox(cmin: list[int], cmax: list[int]) -> BoundingBox:
    return BoundingBox(
        corner_min=np.array(cmin, dtype=np.intp),
        corner_max=np.array(cmax, dtype=np.intp),
    )


class TestROIDiffDialog:
    """Tests for dialog creation and accept/reject behavior."""

    def test_dialog_creates_with_changed_rois(self, qtbot) -> None:
        old = ROISet(boxes={"left": _make_bbox([0, 0, 0], [1, 1, 1])})
        new = ROISet(boxes={"left": _make_bbox([0, 0, 0], [5, 5, 5])})
        dialog = ROIDiffDialog(old_rois=old, new_rois=new)
        qtbot.addWidget(dialog)
        assert dialog.windowTitle() == "Confirm ROI overwrite"

    def test_dialog_creates_with_added_rois(self, qtbot) -> None:
        old = ROISet(boxes={})
        new = ROISet(boxes={"left": _make_bbox([0, 0, 0], [1, 1, 1])})
        dialog = ROIDiffDialog(old_rois=old, new_rois=new)
        qtbot.addWidget(dialog)

    def test_dialog_creates_with_removed_rois(self, qtbot) -> None:
        old = ROISet(boxes={"left": _make_bbox([0, 0, 0], [1, 1, 1])})
        new = ROISet(boxes={})
        dialog = ROIDiffDialog(old_rois=old, new_rois=new)
        qtbot.addWidget(dialog)

    def test_dialog_creates_with_unchanged_rois(self, qtbot) -> None:
        roi = ROISet(boxes={"left": _make_bbox([0, 0, 0], [1, 1, 1])})
        dialog = ROIDiffDialog(old_rois=roi, new_rois=roi)
        qtbot.addWidget(dialog)

    def test_dialog_accept(self, qtbot) -> None:
        old = ROISet(boxes={"left": _make_bbox([0, 0, 0], [1, 1, 1])})
        new = ROISet(boxes={"left": _make_bbox([0, 0, 0], [5, 5, 5])})
        dialog = ROIDiffDialog(old_rois=old, new_rois=new)
        qtbot.addWidget(dialog)
        dialog.accept()
        assert dialog.result() == QDialog.DialogCode.Accepted

    def test_dialog_reject(self, qtbot) -> None:
        old = ROISet(boxes={"left": _make_bbox([0, 0, 0], [1, 1, 1])})
        new = ROISet(boxes={"left": _make_bbox([0, 0, 0], [5, 5, 5])})
        dialog = ROIDiffDialog(old_rois=old, new_rois=new)
        qtbot.addWidget(dialog)
        dialog.reject()
        assert dialog.result() == QDialog.DialogCode.Rejected

    def test_dialog_mixed_changes(self, qtbot) -> None:
        """Dialog with added, removed, changed, and unchanged ROIs."""
        old = ROISet(
            boxes={
                "kept": _make_bbox([0, 0, 0], [1, 1, 1]),
                "changed": _make_bbox([0, 0, 0], [1, 1, 1]),
                "removed": _make_bbox([0, 0, 0], [1, 1, 1]),
            }
        )
        new = ROISet(
            boxes={
                "kept": _make_bbox([0, 0, 0], [1, 1, 1]),
                "changed": _make_bbox([0, 0, 0], [9, 9, 9]),
                "added": _make_bbox([2, 2, 2], [3, 3, 3]),
            }
        )
        dialog = ROIDiffDialog(old_rois=old, new_rois=new)
        qtbot.addWidget(dialog)
