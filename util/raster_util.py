"""Shared reflectance cube operations."""
import gc

import numpy as np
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
