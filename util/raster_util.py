"""Shared reflectance cube operations."""
import gc
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio

from .progress_util import track_scans


class NoAcquisitionsError(ValueError):
    """No qualifying scenes for a tile."""


def average_scenes(items, load_cube, *, scan_progress=None):
    """Average finite pixels from aligned cubes, keeping one scene in memory."""
    if not items:
        raise NoAcquisitionsError("No valid acquisitions found.")

    mean = None
    count = None

    count_dtype = (
        np.uint8 if len(items) <= 255
        else np.uint16 if len(items) <= 65535
        else np.uint32
    )

    block_rows = 256

    for item in track_scans(items, scan_progress):
        cube = load_cube(item)

        if mean is None:
            mean = np.zeros(cube.shape, dtype=np.float32)
            count = np.zeros(cube.shape, dtype=count_dtype)

        for y in range(0, cube.shape[1], block_rows):

            sl = np.s_[:, y:y + block_rows, :]
            valid = np.isfinite(cube[sl])

            np.add(
                mean[sl],
                cube[sl],
                out=mean[sl],
                where=valid
            )

            np.add(
                count[sl],
                valid,
                out=count[sl]
            )

        del cube, valid
        gc.collect()

    # Convert accumulated reflectance sums to annual means
    for y in range(0, mean.shape[1], block_rows):

        sl = np.s_[:, y:y + block_rows, :]
        valid = count[sl] > 0

        np.divide(
            mean[sl],
            count[sl],
            out=mean[sl],
            where=valid
        )

        mean[sl][~valid] = np.nan

    del count, valid
    gc.collect()

    return mean


def write_tile_geotiff(path, cube, grid, bands):
    """Publish a complete georeferenced reflectance tile for resumable runs."""
    shape, transform, crs = grid
    if cube.shape != (len(bands), *shape) or crs is None or transform is None:
        raise ValueError("Tile dimensions, band names and georeferencing must match")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / "tile.tif"
        with rasterio.open(
            temporary, "w", driver="GTiff", height=shape[0], width=shape[1],
            count=len(bands), dtype="float32", crs=crs, transform=transform,
            nodata=np.nan, tiled=True, compress="deflate", predictor=3,
            interleave="band", BIGTIFF="IF_SAFER",
        ) as dst:
            for index, name in enumerate(bands, 1):
                dst.set_band_description(index, name)
                dst.write(cube[index - 1], index)
        temporary.replace(path)
