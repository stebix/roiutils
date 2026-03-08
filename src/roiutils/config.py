"""Configuration system with frozen dataclasses and YAML loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from roiutils._logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class ROISpec:
    """Specification for a single ROI label.

    Parameters
    ----------
    label : str
        Human-readable name, e.g. ``"left"``.
    color : str
        napari-compatible color string, e.g. ``"cyan"``.
    """

    label: str
    color: str


@dataclass(frozen=True)
class ZarrSpec:
    """Where source data and ROI metadata live inside the zarr store.

    Parameters
    ----------
    source : str
        Path to the volume array. ``"/"`` triggers auto-discovery in the root
        group.  ``"raw/full"`` means group ``"raw"``, array ``"full"``.
    roi_group : str
        Group path for ROI metadata (auto-created on write).
    attrs_key : str
        Key within the roi_group's ``.attrs`` dict.
    """

    source: str = "/"
    roi_group: str = "roi"
    attrs_key: str = "rois"


_DEFAULT_ROI_SPECS = (ROISpec("left", "cyan"), ROISpec("right", "magenta"))


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration.

    Parameters
    ----------
    roi_specs : tuple[ROISpec, ...]
        Ordered ROI definitions.
    zarr : ZarrSpec
        Zarr source and metadata location.
    """

    roi_specs: tuple[ROISpec, ...] = _DEFAULT_ROI_SPECS
    zarr: ZarrSpec = field(default_factory=ZarrSpec)


def parse_zarr_source(source: str) -> tuple[str, str | None]:
    """Parse a source path into (group, array_name).

    Parameters
    ----------
    source : str
        The source path string from configuration.

    Returns
    -------
    tuple[str, str | None]
        A ``(group, array_name)`` pair. ``array_name`` is ``None`` when
        auto-discovery should be used.

    Examples
    --------
    >>> parse_zarr_source("/")
    ('/', None)
    >>> parse_zarr_source("volume")
    ('/', 'volume')
    >>> parse_zarr_source("raw/full")
    ('raw', 'full')
    >>> parse_zarr_source("a/b/c/data")
    ('a/b/c', 'data')
    """
    if source == "/":
        return "/", None
    parts = source.strip("/").split("/")
    if len(parts) == 1:
        return "/", parts[0]
    return "/".join(parts[:-1]), parts[-1]


def _parse_roi_specs(raw: list[dict[str, Any]]) -> tuple[ROISpec, ...]:
    return tuple(ROISpec(**item) for item in raw)


def _parse_zarr(raw: dict[str, Any]) -> ZarrSpec:
    return ZarrSpec(**raw)


def load_config(path: Path | None = None) -> AppConfig:
    """Load application configuration from a YAML file.

    Parameters
    ----------
    path : Path | None
        Path to the YAML config file. Returns defaults when ``None``.

    Returns
    -------
    AppConfig
        Parsed (and frozen) application configuration.
    """
    if path is None:
        log.info("no config file provided, using defaults")
        return AppConfig()

    log.info("loading config", path=str(path))
    text = path.read_text(encoding="utf-8")
    data: dict[str, Any] = yaml.safe_load(text) or {}

    kwargs: dict[str, Any] = {}
    if "roi_specs" in data:
        kwargs["roi_specs"] = _parse_roi_specs(data["roi_specs"])
    if "zarr" in data:
        kwargs["zarr"] = _parse_zarr(data["zarr"])
    elif "zarr_metadata" in data:
        log.info("migrating legacy 'zarr_metadata' config key to 'zarr'")
        raw = data["zarr_metadata"]
        # Map old field names to new ones
        migrated: dict[str, Any] = {}
        if "group" in raw:
            migrated["source"] = raw["group"]
        if "attrs_key" in raw:
            migrated["attrs_key"] = raw["attrs_key"]
        if "array_name" in raw:
            # Combine group + array_name into a single source path
            group = raw.get("group", "/")
            array_name = raw["array_name"]
            group_prefix = "" if group == "/" else group.strip("/")
            if group_prefix:
                migrated["source"] = f"{group_prefix}/{array_name}"
            else:
                migrated["source"] = array_name
        kwargs["zarr"] = ZarrSpec(**migrated)

    config = AppConfig(**kwargs)
    log.info("config loaded", roi_labels=[s.label for s in config.roi_specs])
    return config
