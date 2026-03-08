"""Click-based CLI: zarr_path argument, --config, --log-dir, --verbose."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import click

from roiutils._logging import setup_logging


@click.command()
@click.argument(
    "zarr_path",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to a YAML configuration file.",
)
@click.option(
    "--source",
    "-s",
    default=None,
    help="Source array path within the zarr store (e.g. 'raw/full').",
)
@click.option(
    "--roi-group",
    default=None,
    help="Group path for ROI metadata (e.g. 'roi/spec').",
)
@click.option(
    "--log-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory for log files. Default: ~/.roiutils/logs",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    default=False,
    help="Enable verbose (DEBUG) console output.",
)
def cli(
    zarr_path: Path,
    config_path: Path | None,
    source: str | None,
    roi_group: str | None,
    log_dir: Path | None,
    verbose: bool,
) -> None:
    """Annotate a zarr volume with 3-D bounding box ROIs via napari."""
    console_level = logging.DEBUG if verbose else logging.INFO
    setup_logging(log_dir=log_dir, console_level=console_level)

    from roiutils.config import load_config

    config = load_config(config_path)

    # Apply CLI overrides
    if source is not None or roi_group is not None:
        zarr_overrides: dict[str, str] = {}
        if source is not None:
            zarr_overrides["source"] = source
        if roi_group is not None:
            zarr_overrides["roi_group"] = roi_group
        config = replace(config, zarr=replace(config.zarr, **zarr_overrides))

    from roiutils.app import run

    run(zarr_path, config)
