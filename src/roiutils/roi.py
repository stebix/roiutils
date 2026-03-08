"""Bounding box data model and zarr v3 I/O for ROI metadata."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from numpy.typing import NDArray

from roiutils._logging import get_logger

log = get_logger(__name__)


@dataclass
class BoundingBox:
    """Axis-aligned 3-D bounding box defined by two corner points.

    Parameters
    ----------
    corner_min : NDArray[np.intp]
        Minimum corner ``(z, y, x)``.
    corner_max : NDArray[np.intp]
        Maximum corner ``(z, y, x)``.
    """

    corner_min: NDArray[np.intp]
    corner_max: NDArray[np.intp]

    @classmethod
    def from_corners(
        cls, p1: NDArray[np.intp], p2: NDArray[np.intp]
    ) -> BoundingBox:
        """Create a bounding box from two arbitrary corner points.

        The points are sorted so that ``corner_min <= corner_max``
        element-wise.

        Parameters
        ----------
        p1, p2 : NDArray[np.intp]
            Two 3-D points.
        """
        pts = np.stack([p1, p2])
        return cls(
            corner_min=np.min(pts, axis=0).astype(np.intp),
            corner_max=np.max(pts, axis=0).astype(np.intp),
        )

    def clamp(self, volume_shape: tuple[int, ...]) -> BoundingBox:
        """Return a new bounding box clamped to the given volume shape.

        Parameters
        ----------
        volume_shape : tuple[int, ...]
            Shape of the volume array ``(D, H, W)``.
        """
        shape = np.asarray(volume_shape, dtype=np.intp)
        return BoundingBox(
            corner_min=np.clip(self.corner_min, 0, shape - 1).astype(np.intp),
            corner_max=np.clip(self.corner_max, 0, shape - 1).astype(np.intp),
        )

    def to_dict(self) -> dict[str, list[int]]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "corner_min": self.corner_min.tolist(),
            "corner_max": self.corner_max.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, list[int]]) -> BoundingBox:
        """Deserialize from a dictionary.

        Parameters
        ----------
        data : dict
            Must contain ``corner_min`` and ``corner_max`` keys.
        """
        return cls(
            corner_min=np.asarray(data["corner_min"], dtype=np.intp),
            corner_max=np.asarray(data["corner_max"], dtype=np.intp),
        )


@dataclass
class ROISet:
    """Named collection of bounding boxes.

    Parameters
    ----------
    boxes : dict[str, BoundingBox]
        Mapping from ROI label to bounding box.
    """

    boxes: dict[str, BoundingBox]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the entire set."""
        return {label: bbox.to_dict() for label, bbox in self.boxes.items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ROISet:
        """Deserialize from a dictionary."""
        return cls(
            boxes={
                label: BoundingBox.from_dict(bbox_data)
                for label, bbox_data in data.items()
            }
        )


@dataclass
class ROIRevision:
    """A single timestamped snapshot of ROI bounding boxes.

    Parameters
    ----------
    boxes : dict[str, BoundingBox]
        Mapping from ROI label to bounding box.
    timestamp : datetime | None
        UTC timestamp of the save, or ``None`` for migrated legacy entries.
    """

    boxes: dict[str, BoundingBox]
    timestamp: datetime | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "boxes": {
                label: bbox.to_dict() for label, bbox in self.boxes.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ROIRevision:
        """Deserialize from a dictionary.

        Parameters
        ----------
        data : dict
            Must contain ``boxes`` key. ``timestamp`` may be ``None``.
        """
        ts_raw = data.get("timestamp")
        timestamp = datetime.fromisoformat(ts_raw) if ts_raw else None
        boxes = {
            label: BoundingBox.from_dict(bbox_data)
            for label, bbox_data in data["boxes"].items()
        }
        return cls(boxes=boxes, timestamp=timestamp)

    def to_roi_set(self) -> ROISet:
        """Convert this revision to an ROISet."""
        return ROISet(boxes=self.boxes)


def _migrate_legacy_format(raw_value: Any) -> list[dict[str, Any]]:
    """Normalize raw attrs value to the versioned list format.

    Parameters
    ----------
    raw_value : Any
        The raw value read from zarr attrs.

    Returns
    -------
    list[dict]
        A list of revision dicts in the new format.

    Raises
    ------
    ValueError
        If ``raw_value`` is neither a list nor a dict.
    """
    if isinstance(raw_value, list):
        return raw_value
    if isinstance(raw_value, dict):
        return [{"timestamp": None, "boxes": raw_value}]
    msg = f"unexpected roi attrs type: {type(raw_value).__name__}"
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# Zarr v3 I/O
# ---------------------------------------------------------------------------


def read_roi_history(
    zarr_path: str | Path, group: str, attrs_key: str
) -> list[ROIRevision]:
    """Read the full ROI revision history from zarr group attributes.

    Transparently migrates legacy flat-dict format to the versioned list
    format on read.

    Parameters
    ----------
    zarr_path : str | Path
        Path to the zarr store on disk.
    group : str
        Group path within the store.
    attrs_key : str
        Attribute key that holds the serialized ROI data.

    Returns
    -------
    list[ROIRevision]
        List of revisions (oldest first), or empty list if key is absent.
    """
    log.info(
        "reading roi history",
        zarr_path=str(zarr_path),
        group=group,
        key=attrs_key,
    )
    store = zarr.storage.LocalStore(str(zarr_path), read_only=True)
    try:
        grp = zarr.open_group(store, mode="r", path=group)
    except (KeyError, zarr.errors.GroupNotFoundError):
        log.info("roi group does not exist yet", group=group)
        return []
    raw = dict(grp.attrs)
    if attrs_key not in raw:
        log.info("no existing rois found")
        return []
    entries = _migrate_legacy_format(raw[attrs_key])
    revisions = [ROIRevision.from_dict(entry) for entry in entries]
    log.info("loaded roi history", n_revisions=len(revisions))
    return revisions


def read_rois(
    zarr_path: str | Path, group: str, attrs_key: str
) -> ROISet | None:
    """Read the latest ROI metadata from zarr group attributes.

    Parameters
    ----------
    zarr_path : str | Path
        Path to the zarr store on disk.
    group : str
        Group path within the store.
    attrs_key : str
        Attribute key that holds the serialized ROI data.

    Returns
    -------
    ROISet | None
        Parsed ROI set from the most recent revision, or ``None`` if absent.
    """
    revisions = read_roi_history(zarr_path, group, attrs_key)
    if not revisions:
        return None
    roi_set = revisions[-1].to_roi_set()
    log.info("loaded rois", labels=list(roi_set.boxes.keys()))
    return roi_set


def write_rois(
    zarr_path: str | Path,
    roi_set: ROISet,
    group: str,
    attrs_key: str,
) -> None:
    """Write ROI metadata into zarr group attributes as a new revision.

    Appends a timestamped entry to the existing revision history.

    Parameters
    ----------
    zarr_path : str | Path
        Path to the zarr store on disk.
    roi_set : ROISet
        The ROI set to persist.
    group : str
        Group path within the store.
    attrs_key : str
        Attribute key under which to store the data.
    """
    log.info(
        "writing rois",
        zarr_path=str(zarr_path),
        group=group,
        key=attrs_key,
        labels=list(roi_set.boxes.keys()),
    )
    history = read_roi_history(zarr_path, group, attrs_key)
    new_revision = ROIRevision(
        boxes=roi_set.boxes,
        timestamp=datetime.now(timezone.utc),
    )
    history.append(new_revision)

    store = zarr.storage.LocalStore(str(zarr_path))
    grp = zarr.open_group(store, mode="a", path=group)
    grp.attrs[attrs_key] = [rev.to_dict() for rev in history]
    log.info("rois written successfully", n_revisions=len(history))


def load_volume(
    zarr_path: str | Path,
    group: str,
    array_name: str | None = None,
) -> NDArray[Any]:
    """Load a 3-D volume array from a zarr store.

    Parameters
    ----------
    zarr_path : str | Path
        Path to the zarr store.
    group : str
        Group path within the store.
    array_name : str | None
        Explicit array name. When ``None``, auto-discovers the single
        array inside the group.

    Returns
    -------
    NDArray
        The volume data loaded into memory.

    Raises
    ------
    ValueError
        If auto-discovery finds zero or more than one array.
    """
    log.info(
        "loading volume",
        zarr_path=str(zarr_path),
        group=group,
        array_name=array_name,
    )
    store = zarr.storage.LocalStore(str(zarr_path), read_only=True)
    grp = zarr.open_group(store, mode="r", path=group)

    if array_name is not None:
        arr = grp[array_name]
    else:
        arrays = [
            name
            for name, item in grp.members()
            if isinstance(item, zarr.Array)
        ]
        if len(arrays) == 0:
            raise ValueError(f"no arrays found in group '{group}'")
        if len(arrays) > 1:
            raise ValueError(
                f"multiple arrays in group '{group}': {arrays}. "
                "Set array_name in config to disambiguate."
            )
        arr = grp[arrays[0]]
        log.info("auto-discovered array", name=arrays[0])

    volume: NDArray[Any] = np.asarray(arr)
    log.info("volume loaded", shape=volume.shape, dtype=str(volume.dtype))
    return volume
