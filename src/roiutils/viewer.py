"""napari layer management: image, points-per-ROI, shapes overlays, callbacks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import napari
import numpy as np
from numpy.typing import NDArray

from roiutils._logging import get_logger
from roiutils.config import AppConfig, ROISpec
from roiutils.roi import BoundingBox, ROISet

if TYPE_CHECKING:
    from napari.layers import Image, Points, Shapes

log = get_logger(__name__)


@dataclass
class ROILayerGroup:
    """Holds the napari layers associated with one ROI label.

    Parameters
    ----------
    spec : ROISpec
        The ROI specification (label + color).
    points_layer : Points
        napari Points layer for corner placement.
    shapes_layer : Shapes
        napari Shapes layer for the bounding box overlay.
    """

    spec: ROISpec
    points_layer: Points
    shapes_layer: Shapes


def setup_image_layer(viewer: napari.Viewer, volume: NDArray[Any]) -> Image:
    """Add the volume as an Image layer.

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer instance.
    volume : NDArray
        3-D volume data.

    Returns
    -------
    Image
        The created napari Image layer.
    """
    layer = viewer.add_image(volume, name="volume")
    log.info("image layer added", shape=volume.shape)
    return layer


def _bbox_to_rectangles(bbox: BoundingBox) -> list[NDArray[Any]]:
    """Convert a 3-D bounding box to per-slice rectangles for napari Shapes.

    One (4, 3) rectangle of ``(z, y, x)`` vertices is generated for every
    integer z-slice from ``z_min`` to ``z_max`` (inclusive), so the box
    outline is visible on every slice within the defined range.

    Parameters
    ----------
    bbox : BoundingBox
        The bounding box to visualize.

    Returns
    -------
    list[NDArray]
        One rectangle vertex array per z-slice.
    """
    z_min, y_min, x_min = bbox.corner_min
    z_max, y_max, x_max = bbox.corner_max

    rectangles: list[NDArray[Any]] = []
    for z in range(int(z_min), int(z_max) + 1):
        rect = np.array(
            [
                [z, y_min, x_min],
                [z, y_min, x_max],
                [z, y_max, x_max],
                [z, y_max, x_min],
            ],
            dtype=float,
        )
        rectangles.append(rect)
    return rectangles


def setup_roi_layers(
    viewer: napari.Viewer,
    config: AppConfig,
    existing_rois: ROISet | None = None,
) -> dict[str, ROILayerGroup]:
    """Create Points + Shapes layers for each ROI spec.

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer.
    config : AppConfig
        Application configuration with ROI specs.
    existing_rois : ROISet | None
        Pre-existing ROIs to pre-populate.

    Returns
    -------
    dict[str, ROILayerGroup]
        Mapping from ROI label to its layer group.
    """
    layer_groups: dict[str, ROILayerGroup] = {}
    existing_boxes = existing_rois.boxes if existing_rois else {}

    for spec in config.roi_specs:
        initial_points: NDArray[Any] = np.empty((0, 3), dtype=float)
        initial_shapes: list[NDArray[Any]] = []

        bbox = existing_boxes.get(spec.label)
        if bbox is not None:
            initial_points = np.stack(
                [bbox.corner_min.astype(float), bbox.corner_max.astype(float)]
            )
            initial_shapes = _bbox_to_rectangles(bbox)

        points_layer = viewer.add_points(
            initial_points,
            name=f"{spec.label} ROI corners",
            face_color=spec.color,
            border_color=spec.color,
            size=6,
            ndim=3,
        )

        shapes_layer = viewer.add_shapes(
            initial_shapes if initial_shapes else None,
            shape_type="polygon" if initial_shapes else "polygon",
            name=f"{spec.label} ROI box",
            face_color="transparent",
            edge_color=spec.color,
            edge_width=2,
            ndim=3,
        )

        layer_groups[spec.label] = ROILayerGroup(
            spec=spec,
            points_layer=points_layer,
            shapes_layer=shapes_layer,
        )
        log.info(
            "roi layers created",
            label=spec.label,
            pre_populated=bbox is not None,
        )

    return layer_groups


OnROIUpdated = Callable[[str, int, BoundingBox | None], None]


def connect_points_callbacks(
    layer_groups: dict[str, ROILayerGroup],
    on_roi_updated: OnROIUpdated,
) -> None:
    """Wire ``data`` event callbacks on each Points layer.

    Enforces a maximum of 2 points per layer (keeps the last two when
    exceeded). When exactly 2 points are present, computes the bounding
    box and updates the paired Shapes layer.

    Parameters
    ----------
    layer_groups : dict[str, ROILayerGroup]
        The layer groups to connect.
    on_roi_updated : OnROIUpdated
        Callback invoked as ``(label, n_points, bbox_or_none)``.
    """
    for label, group in layer_groups.items():
        _connect_single(label, group, on_roi_updated)


def _connect_single(
    label: str,
    group: ROILayerGroup,
    on_roi_updated: OnROIUpdated,
) -> None:
    """Connect the data-change callback for a single ROI layer group."""
    updating = {"flag": False}

    def _on_data_change(event: Any) -> None:
        if updating["flag"]:
            return

        pts = group.points_layer.data
        n = len(pts)

        if n > 2:
            updating["flag"] = True
            group.points_layer.data = pts[-2:]
            updating["flag"] = False
            pts = group.points_layer.data
            n = 2

        if n == 2:
            p1 = np.asarray(pts[0], dtype=np.intp)
            p2 = np.asarray(pts[1], dtype=np.intp)
            bbox = BoundingBox.from_corners(p1, p2)
            rects = _bbox_to_rectangles(bbox)
            group.shapes_layer.data = rects
            log.debug(
                "roi updated",
                label=label,
                corner_min=bbox.corner_min.tolist(),
                corner_max=bbox.corner_max.tolist(),
            )
            on_roi_updated(label, n, bbox)
        else:
            group.shapes_layer.data = []
            on_roi_updated(label, n, None)

    group.points_layer.events.data.connect(_on_data_change)
    log.debug("points callback connected", label=label)


def get_current_rois(
    layer_groups: dict[str, ROILayerGroup],
) -> dict[str, BoundingBox | None]:
    """Read the current bounding boxes from all layer groups.

    Parameters
    ----------
    layer_groups : dict[str, ROILayerGroup]
        The active layer groups.

    Returns
    -------
    dict[str, BoundingBox | None]
        Mapping from label to bounding box (``None`` if < 2 points placed).
    """
    result: dict[str, BoundingBox | None] = {}
    for label, group in layer_groups.items():
        pts = group.points_layer.data
        if len(pts) == 2:
            p1 = np.asarray(pts[0], dtype=np.intp)
            p2 = np.asarray(pts[1], dtype=np.intp)
            result[label] = BoundingBox.from_corners(p1, p2)
        else:
            result[label] = None
    return result
