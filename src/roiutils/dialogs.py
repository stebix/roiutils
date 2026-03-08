"""Confirmation dialogs for ROI save operations."""

from __future__ import annotations

from qtpy.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from roiutils.roi import ROISet


class ROIDiffDialog(QDialog):
    """Modal dialog showing a diff between old and new ROI coordinates.

    Parameters
    ----------
    old_rois : ROISet
        The previously saved ROI set.
    new_rois : ROISet
        The ROI set about to be saved.
    parent : QWidget | None
        Optional parent widget.
    """

    def __init__(
        self,
        old_rois: ROISet,
        new_rois: ROISet,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Confirm ROI overwrite")
        self.setMinimumWidth(500)

        layout = QVBoxLayout()

        header = QLabel("Saving will overwrite existing ROIs. Review changes:")
        header.setWordWrap(True)
        layout.addWidget(header)

        # Scrollable diff area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        diff_widget = QWidget()
        diff_layout = QVBoxLayout()

        all_labels = sorted(set(old_rois.boxes) | set(new_rois.boxes))

        for label in all_labels:
            old_box = old_rois.boxes.get(label)
            new_box = new_rois.boxes.get(label)

            if old_box is None:
                change_type = "ADDED"
                color = "#4caf50"
            elif new_box is None:
                change_type = "REMOVED"
                color = "#f44336"
            elif (
                old_box.corner_min.tolist() != new_box.corner_min.tolist()
                or old_box.corner_max.tolist() != new_box.corner_max.tolist()
            ):
                change_type = "CHANGED"
                color = "#ff9800"
            else:
                change_type = "UNCHANGED"
                color = "#9e9e9e"

            row = QHBoxLayout()

            label_widget = QLabel(f"<b>{label}</b>")
            label_widget.setFixedWidth(100)
            row.addWidget(label_widget)

            tag = QLabel(f"<span style='color:{color};'>{change_type}</span>")
            tag.setFixedWidth(100)
            row.addWidget(tag)

            old_text = (
                f"min {old_box.corner_min.tolist()} "
                f"max {old_box.corner_max.tolist()}"
                if old_box
                else "-"
            )
            new_text = (
                f"min {new_box.corner_min.tolist()} "
                f"max {new_box.corner_max.tolist()}"
                if new_box
                else "-"
            )
            coords = QLabel(f"{old_text}  →  {new_text}")
            coords.setWordWrap(True)
            row.addWidget(coords)

            row_widget = QWidget()
            row_widget.setLayout(row)
            diff_layout.addWidget(row_widget)

        diff_layout.addStretch()
        diff_widget.setLayout(diff_layout)
        scroll.setWidget(diff_widget)
        layout.addWidget(scroll)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setLayout(layout)
