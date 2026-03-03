"""Create a zarr v3 store with a geometric phantom volume for manual E2E testing.

Usage::

    uv run python scripts/create_test_volume.py [output_path] [--with-rois]

Volume spec:
    - Shape: (128, 256, 256), dtype uint16
    - Background: 0
    - Left sphere: center (40, 128, 80), radius 25, intensity 40000
    - Right cube: corner (60, 100, 150), size (40, 56, 60), intensity 55000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import zarr


def _create_sphere_mask(
    shape: tuple[int, int, int],
    center: tuple[int, int, int],
    radius: int,
) -> np.ndarray:
    """Create a boolean mask for a sphere inside a volume."""
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    dist_sq = (
        (zz - center[0]) ** 2
        + (yy - center[1]) ** 2
        + (xx - center[2]) ** 2
    )
    return dist_sq <= radius**2


def create_phantom(
    output_path: Path,
    *,
    with_rois: bool = False,
) -> None:
    """Create the geometric phantom zarr store.

    Parameters
    ----------
    output_path : Path
        Where to write the zarr store.
    with_rois : bool
        If True, pre-populate ROI metadata in group attrs.
    """
    shape = (128, 256, 256)
    volume = np.zeros(shape, dtype=np.uint16)

    # Left sphere: center (40, 128, 80), radius 25, intensity 40000
    sphere_center = (40, 128, 80)
    sphere_radius = 25
    sphere_mask = _create_sphere_mask(shape, sphere_center, sphere_radius)
    volume[sphere_mask] = 40000

    # Right cube: corner (60, 100, 150), size (40, 56, 60), intensity 55000
    cube_corner = (60, 100, 150)
    cube_size = (40, 56, 60)
    volume[
        cube_corner[0] : cube_corner[0] + cube_size[0],
        cube_corner[1] : cube_corner[1] + cube_size[1],
        cube_corner[2] : cube_corner[2] + cube_size[2],
    ] = 55000

    # Write to zarr v3
    store = zarr.storage.LocalStore(str(output_path))
    root = zarr.open_group(store, mode="w")
    root.create_array("volume", data=volume)

    print(f"Created phantom volume at: {output_path}")
    print(f"  Shape: {shape}, dtype: uint16")
    print()
    print("Expected ROI bounding boxes:")
    print()

    # Sphere bounding box
    sphere_z = (sphere_center[0] - sphere_radius, sphere_center[0] + sphere_radius)
    sphere_y = (sphere_center[1] - sphere_radius, sphere_center[1] + sphere_radius)
    sphere_x = (sphere_center[2] - sphere_radius, sphere_center[2] + sphere_radius)
    print(f"  left (sphere):")
    print(f"    corner_min: [{sphere_z[0]}, {sphere_y[0]}, {sphere_x[0]}]")
    print(f"    corner_max: [{sphere_z[1]}, {sphere_y[1]}, {sphere_x[1]}]")
    print()

    # Cube bounding box
    cube_max = (
        cube_corner[0] + cube_size[0] - 1,
        cube_corner[1] + cube_size[1] - 1,
        cube_corner[2] + cube_size[2] - 1,
    )
    print(f"  right (cube):")
    print(f"    corner_min: [{cube_corner[0]}, {cube_corner[1]}, {cube_corner[2]}]")
    print(f"    corner_max: [{cube_max[0]}, {cube_max[1]}, {cube_max[2]}]")

    if with_rois:
        rois = {
            "left": {
                "corner_min": [sphere_z[0], sphere_y[0], sphere_x[0]],
                "corner_max": [sphere_z[1], sphere_y[1], sphere_x[1]],
            },
            "right": {
                "corner_min": list(cube_corner),
                "corner_max": list(cube_max),
            },
        }
        root.attrs["rois"] = rois
        print()
        print("  ROI metadata pre-populated in group attrs.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a geometric phantom zarr volume for E2E testing."
    )
    parser.add_argument(
        "output_path",
        nargs="?",
        default="artifacts/test_phantom.zarr",
        help="Output path for the zarr store (default: artifacts/test_phantom.zarr)",
    )
    parser.add_argument(
        "--with-rois",
        action="store_true",
        help="Pre-populate ROI metadata in group attrs.",
    )
    args = parser.parse_args()
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    create_phantom(output_path, with_rois=args.with_rois)


if __name__ == "__main__":
    main()
