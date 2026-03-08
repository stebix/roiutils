"""Qt dock widget: per-ROI status panels and Save button."""

from __future__ import annotations

from typing import Callable

from qtpy.QtCore import QTimer
from qtpy.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from roiutils._logging import get_logger
from roiutils.config import AppConfig
from roiutils.roi import BoundingBox

log = get_logger(__name__)

_FEEDBACK_TIMEOUT_MS = 3000


class ROIStatusPanel(QGroupBox):
    """Status display for a single ROI.

    Shows the number of placed corners and, when complete, the min/max
    coordinates of the bounding box.

    Parameters
    ----------
    label : str
        ROI label.
    color : str
        Display color string for the title.
    """

    def __init__(self, label: str, color: str, parent: QWidget | None = None) -> None:
        super().__init__(label, parent)
        self.setStyleSheet(f"QGroupBox::title {{ color: {color}; }}")

        layout = QVBoxLayout()
        self._status_label = QLabel("0/2 corners")
        self._min_label = QLabel("min: -")
        self._max_label = QLabel("max: -")

        layout.addWidget(self._status_label)
        layout.addWidget(self._min_label)
        layout.addWidget(self._max_label)
        self.setLayout(layout)

    def update_status(self, n_points: int, bbox: BoundingBox | None) -> None:
        """Update the displayed status.

        Parameters
        ----------
        n_points : int
            Number of corner points currently placed.
        bbox : BoundingBox | None
            The computed bounding box, or ``None`` when incomplete.
        """
        self._status_label.setText(f"{n_points}/2 corners")
        if bbox is not None:
            self._min_label.setText(f"min: {bbox.corner_min.tolist()}")
            self._max_label.setText(f"max: {bbox.corner_max.tolist()}")
        else:
            self._min_label.setText("min: -")
            self._max_label.setText("max: -")


class ROIControlWidget(QWidget):
    """Dock widget containing all ROI status panels and the Save button.

    Parameters
    ----------
    config : AppConfig
        Application configuration with ROI specs.
    on_save : Callable[[], None]
        Callback invoked when the user clicks Save.
    """

    def __init__(
        self,
        config: AppConfig,
        on_save: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout()

        self._panels: dict[str, ROIStatusPanel] = {}
        for spec in config.roi_specs:
            panel = ROIStatusPanel(spec.label, spec.color)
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

    def update_roi_status(
        self, label: str, n_points: int, bbox: BoundingBox | None
    ) -> None:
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
            panel._status_label.text().startswith("2/")
            for panel in self._panels.values()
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
        QTimer.singleShot(
            _FEEDBACK_TIMEOUT_MS, lambda: self._feedback_label.setText("")
        )
