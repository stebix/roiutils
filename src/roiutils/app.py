"""Orchestration: load zarr, launch napari, wire callbacks, handle save."""

from __future__ import annotations

from pathlib import Path

import napari
import numpy as np
from qtpy.QtWidgets import QDialog

from roiutils._logging import get_logger
from roiutils.config import AppConfig, parse_zarr_source
from roiutils.dialogs import ROIDiffDialog
from roiutils.roi import BoundingBox, ROISet, load_volume, read_rois, write_rois
from roiutils.viewer import (
    ROILayerGroup,
    connect_points_callbacks,
    get_current_rois,
    setup_image_layer,
    setup_roi_layers,
)
from roiutils.widget import ROIControlWidget

log = get_logger(__name__)


def run(zarr_path: Path, config: AppConfig) -> None:
    """Main application entry: open zarr volume in napari with ROI tooling.

    Parameters
    ----------
    zarr_path : Path
        Path to the zarr store on disk.
    config : AppConfig
        Loaded application configuration.
    """
    log.info("starting roiutils", zarr_path=str(zarr_path))

    zs = config.zarr
    source_group, source_array = parse_zarr_source(zs.source)
    volume = load_volume(zarr_path, source_group, source_array)
    existing_rois = read_rois(zarr_path, zs.roi_group, zs.attrs_key)

    last_saved: dict[str, ROISet | None] = {"rois": existing_rois}

    viewer = napari.Viewer(title=f"roiutils - {zarr_path.name}")
    setup_image_layer(viewer, volume)
    layer_groups = setup_roi_layers(viewer, config, existing_rois)

    def _on_bbox_edited(label: str, bbox: BoundingBox) -> None:
        group = layer_groups.get(label)
        if group is None:
            return
        group.points_layer.data = np.stack(
            [bbox.corner_min.astype(float), bbox.corner_max.astype(float)]
        )

    widget = ROIControlWidget(
        config,
        on_save=lambda: _handle_save(
            zarr_path, config, layer_groups, volume.shape, widget, last_saved
        ),
        volume_shape=volume.shape,
        on_bbox_edited=_on_bbox_edited,
    )
    viewer.window.add_dock_widget(widget, name="ROI Control", area="right")

    # Pre-populate widget status from existing ROIs
    if existing_rois:
        for label, bbox in existing_rois.boxes.items():
            pts = layer_groups[label].points_layer.data
            widget.update_roi_status(label, len(pts), bbox)

    def _on_roi_updated(label: str, n_points: int, bbox: BoundingBox | None) -> None:
        widget.update_roi_status(label, n_points, bbox)

    connect_points_callbacks(layer_groups, on_roi_updated=_on_roi_updated)

    log.info("napari viewer launched")
    napari.run()


def _handle_save(
    zarr_path: Path,
    config: AppConfig,
    layer_groups: dict[str, ROILayerGroup],
    volume_shape: tuple[int, ...],
    widget: ROIControlWidget,
    last_saved: dict[str, ROISet | None],
) -> None:
    """Save complete ROIs to zarr attributes.

    When previous ROIs exist, a confirmation dialog is shown before writing.

    Parameters
    ----------
    zarr_path : Path
        Path to the zarr store.
    config : AppConfig
        Application configuration.
    layer_groups : dict[str, ROILayerGroup]
        Active layer groups.
    volume_shape : tuple[int, ...]
        Volume shape for clamping.
    widget : ROIControlWidget
        The dock widget (for feedback display).
    last_saved : dict[str, ROISet | None]
        Mutable container tracking the last saved ROI set.
    """
    log.info("save requested")
    current = get_current_rois(layer_groups)

    complete: dict[str, BoundingBox] = {}
    for label, bbox in current.items():
        if bbox is not None:
            complete[label] = bbox.clamp(volume_shape)

    if not complete:
        widget.show_save_feedback("Nothing to save (no complete ROIs).")
        log.warning("save aborted, no complete rois")
        return

    roi_set = ROISet(boxes=complete)

    if last_saved["rois"] is not None:
        dialog = ROIDiffDialog(old_rois=last_saved["rois"], new_rois=roi_set, parent=widget)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            widget.show_save_feedback("Save cancelled.")
            log.info("save cancelled by user")
            return

    zs = config.zarr

    try:
        write_rois(zarr_path, roi_set, zs.roi_group, zs.attrs_key)
    except Exception:
        log.exception("failed to write rois")
        widget.show_save_feedback("Save failed! Check logs for details.")
        return

    last_saved["rois"] = roi_set
    saved_labels = list(complete.keys())
    widget.show_save_feedback(f"Saved: {', '.join(saved_labels)}")
    log.info("rois saved", labels=saved_labels)
