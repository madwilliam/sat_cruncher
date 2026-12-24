"""Sensor-specific tile loops and resumable annual mean output."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .aws_util import (
    get_l8_tile_annual_average,
    get_tile_annual_average_by_year_nvdi_and_cloud_masked,
)
from .progress_util import tile_progress
from .raster_util import NoAcquisitionsError


def _process_tile(path, compute, *args, scan_progress):
    if path.exists():
        print(f"Skipping existing {path}")
        return
    try:
        mean = compute(*args, scan_progress=scan_progress)
    except NoAcquisitionsError as exc:
        print(f"Skipping {path.name}: {exc}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    # Only a complete file should be skipped when resuming a batch.
    tmp = NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False)
    temp_path = Path(tmp.name)
    try:
        with tmp:
            np.save(tmp, mean)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved {path}")


def process_s2_tiles(grid, output_dir, year, max_cloud_cover, ndvi_threshold, mask_bigger):
    sign = "<" if mask_bigger else ">"
    jobs = [("S2", tile) for tile in dict.fromkeys(grid.tile)]
    with tile_progress(jobs) as batch:
        for _, tile, scans in batch:
            path = Path(output_dir) / (
                f"s2{tile}_mean_cloudmax_{year}_{max_cloud_cover}"
                f"_ndvi_{sign}{ndvi_threshold}.npy"
            )
            _process_tile(
                path, get_tile_annual_average_by_year_nvdi_and_cloud_masked,
                tile, year, ndvi_threshold, max_cloud_cover, mask_bigger,
                scan_progress=scans,
            )


def process_l8_tiles(grid, output_dir, year, max_cloud_cover):
    tiles = (f"{int(path):03d}{int(row):03d}"
             for path, row in zip(grid["PATH"], grid["ROW"]))
    jobs = [("L8", tile) for tile in dict.fromkeys(tiles)]
    print("Landsat 8 uses AWS Requester Pays.")
    with tile_progress(jobs) as batch:
        for _, tile, scans in batch:
            path = Path(output_dir) / f"l8{tile}_mean_cloudmax_{year}_{max_cloud_cover}.npy"
            _process_tile(
                path, get_l8_tile_annual_average, tile, year, max_cloud_cover,
                scan_progress=scans,
            )


def process_s1_tiles(grid, output_dir, year):
    """Placeholder only. No Sentinel-1 downloads or files are created."""
    if grid is None or len(grid) == 0:
        return
    print(f"Skipping {len(grid)} Sentinel-1 frames for {year}: processing pending.")
    for frame in grid.itertuples():
        # TODO: Process this frame and save the result under output_dir.
        pass
