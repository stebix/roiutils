"""Qt dock widget: per-ROI status panels with coordinate spinboxes and Save button."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from roiutils._logging import get_logger
from roiutils.config import AppConfig
from roiutils.roi import BoundingBox

log = get_logger(__name__)

_FEEDBACK_TIMEOUT_MS = 3000


class ROIStatusPanel(QGroupBox):
    """Status display for a single ROI with coordinate spinboxes.

    Shows the number of placed corners and provides spinboxes for
    fine-tuning the bounding box coordinates once two corners are placed.

    Parameters
    ----------
    label : str
        ROI label.
    color : str
        Display color string for the title.
    volume_shape : tuple[int, ...]
        Shape of the volume ``(D, H, W)`` for spinbox range limits.
    on_bbox_edited : Callable[[BoundingBox], None]
        Callback fired when the user edits a spinbox value.
    """

    def __init__(
        self,
        label: str,
        color: str,
        volume_shape: tuple[int, ...],
        on_bbox_edited: Callable[[BoundingBox], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(label, parent)
        self.setStyleSheet(f"QGroupBox::title {{ color: {color}; }}")
        self._on_bbox_edited = on_bbox_edited

        layout = QVBoxLayout()
        self._status_label = QLabel("0/2 corners")
        layout.addWidget(self._status_label)

        grid = QGridLayout()
        grid.addWidget(QLabel(""), 0, 0)
        grid.addWidget(QLabel("z"), 0, 1)
        grid.addWidget(QLabel("y"), 0, 2)
        grid.addWidget(QLabel("x"), 0, 3)

        self._spin_min_z = self._make_spin(0, volume_shape[0] - 1)
        self._spin_min_y = self._make_spin(0, volume_shape[1] - 1)
        self._spin_min_x = self._make_spin(0, volume_shape[2] - 1)
        self._spin_max_z = self._make_spin(0, volume_shape[0] - 1)
        self._spin_max_y = self._make_spin(0, volume_shape[1] - 1)
        self._spin_max_x = self._make_spin(0, volume_shape[2] - 1)

        grid.addWidget(QLabel("min:"), 1, 0)
        grid.addWidget(self._spin_min_z, 1, 1)
        grid.addWidget(self._spin_min_y, 1, 2)
        grid.addWidget(self._spin_min_x, 1, 3)

        grid.addWidget(QLabel("max:"), 2, 0)
        grid.addWidget(self._spin_max_z, 2, 1)
        grid.addWidget(self._spin_max_y, 2, 2)
        grid.addWidget(self._spin_max_x, 2, 3)

        layout.addLayout(grid)
        self.setLayout(layout)

        self._set_spinboxes_enabled(False)

    def _make_spin(self, min_val: int, max_val: int) -> QSpinBox:
        """Create a spinbox with the given range, connected to the edit handler."""
        spin = QSpinBox()
        spin.setRange(min_val, max_val)
        spin.valueChanged.connect(self._on_spin_changed)
        return spin

    def _all_spins(self) -> list[QSpinBox]:
        """Return all six spinboxes in order."""
        return [
            self._spin_min_z,
            self._spin_min_y,
            self._spin_min_x,
            self._spin_max_z,
            self._spin_max_y,
            self._spin_max_x,
        ]

    def _set_spinboxes_enabled(self, enabled: bool) -> None:
        """Enable or disable all spinboxes."""
        for spin in self._all_spins():
            spin.setEnabled(enabled)

    def _on_spin_changed(self) -> None:
        """Collect spinbox values and fire the bbox-edited callback."""
        bbox = BoundingBox.from_corners(
            np.array(
                [
                    self._spin_min_z.value(),
                    self._spin_min_y.value(),
                    self._spin_min_x.value(),
                ],
                dtype=np.intp,
            ),
            np.array(
                [
                    self._spin_max_z.value(),
                    self._spin_max_y.value(),
                    self._spin_max_x.value(),
                ],
                dtype=np.intp,
            ),
        )
        self._on_bbox_edited(bbox)

    def update_status(self, n_points: int, bbox: BoundingBox | None) -> None:
        """Update the displayed status and spinbox values.

        Parameters
        ----------
        n_points : int
            Number of corner points currently placed.
        bbox : BoundingBox | None
            The computed bounding box, or ``None`` when incomplete.
        """
        self._status_label.setText(f"{n_points}/2 corners")
        if bbox is not None:
            self._set_spinboxes_enabled(True)
            for spin in self._all_spins():
                spin.blockSignals(True)
            self._spin_min_z.setValue(int(bbox.corner_min[0]))
            self._spin_min_y.setValue(int(bbox.corner_min[1]))
            self._spin_min_x.setValue(int(bbox.corner_min[2]))
            self._spin_max_z.setValue(int(bbox.corner_max[0]))
            self._spin_max_y.setValue(int(bbox.corner_max[1]))
            self._spin_max_x.setValue(int(bbox.corner_max[2]))
            for spin in self._all_spins():
                spin.blockSignals(False)
        else:
            self._set_spinboxes_enabled(False)


class ROIControlWidget(QWidget):
    """Dock widget containing all ROI status panels and the Save button.

    Parameters
    ----------
    config : AppConfig
        Application configuration with ROI specs.
    on_save : Callable[[], None]
        Callback invoked when the user clicks Save.
    volume_shape : tuple[int, ...]
        Shape of the volume ``(D, H, W)`` for spinbox range limits.
    on_bbox_edited : Callable[[str, BoundingBox], None]
        Callback invoked as ``(label, bbox)`` when a spinbox value changes.
    """

    def __init__(
        self,
        config: AppConfig,
        on_save: Callable[[], None],
        volume_shape: tuple[int, ...],
        on_bbox_edited: Callable[[str, BoundingBox], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout()

        self._panels: dict[str, ROIStatusPanel] = {}
        for spec in config.roi_specs:
            panel = ROIStatusPanel(
                spec.label,
                spec.color,
                volume_shape,
                on_bbox_edited=lambda bbox, _label=spec.label: on_bbox_edited(
                    _label, bbox
                ),
            )
            self._panels[spec.label] = panel
            layout.addWidget(panel)

        button_row = QHBoxLayout()
        self._save_button = QPushButton("Save ROIs")
        self._save_button.setEnabled(False)
        self._save_button.clicked.connect(on_save)
        button_row.addWidget(self._save_button)
        layout.addLayout(button_row)

        self._feedback_label = QLabel("")
        layout.addWidget(self._feedback_label)

        layout.addStretch()
        self.setLayout(layout)
        log.info("roi control widget created", panels=list(self._panels.keys()))

    def update_roi_status(self, label: str, n_points: int, bbox: BoundingBox | None) -> None:
        """Update the status panel for a given ROI label.

        Parameters
        ----------
        label : str
            ROI label to update.
        n_points : int
            Number of placed corners.
        bbox : BoundingBox | None
            Computed bounding box (if 2 corners placed).
        """
        panel = self._panels.get(label)
        if panel is not None:
            panel.update_status(n_points, bbox)
        self._refresh_save_enabled()

    def _refresh_save_enabled(self) -> None:
        """Enable Save when at least one ROI has 2 corners."""
        any_complete = any(
            panel._status_label.text().startswith("2/") for panel in self._panels.values()
        )
        self._save_button.setEnabled(any_complete)

    def set_save_enabled(self, enabled: bool) -> None:
        """Manually enable or disable the Save button.

        Parameters
        ----------
        enabled : bool
            Whether the button should be clickable.
        """
        self._save_button.setEnabled(enabled)

    def show_save_feedback(self, message: str) -> None:
        """Show a transient feedback message below the Save button.

        The message auto-clears after 3 seconds.

        Parameters
        ----------
        message : str
            Text to display.
        """
        self._feedback_label.setText(message)
        QTimer.singleShot(_FEEDBACK_TIMEOUT_MS, lambda: self._feedback_label.setText(""))
