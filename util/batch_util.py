"""Sensor-specific tile loops and resumable annual mean output."""
from pathlib import Path

from .aws_util import (
    get_l8_tile_annual_average,
    get_tile_annual_average_by_year_nvdi_and_cloud_masked,
)
from .output_util import save_outputs
from .progress_util import tile_progress
from .s1_util import process_s1_tiles
from .raster_util import NoAcquisitionsError
import os

def _process_tile(path, compute, *args, scan_progress, save_geotiff, save_npy):
    def write(output):
        compute(*args, scan_progress=scan_progress, output_path=output)
    if not os.path.exists(path):
        try:
            save_outputs(path, write, save_geotiff=save_geotiff, save_npy=save_npy)
        except NoAcquisitionsError as exc:
            print(f"Skipping {path.name}: {exc}")


def process_s2_tiles(grid, output_dir, year, max_cloud_cover, ndvi_threshold, mask_bigger,
                     *, save_geotiff=True, save_npy=False):
    sign = "less_than" if mask_bigger else "more_than"
    jobs = [("S2", tile) for tile in dict.fromkeys(grid.tile)]
    with tile_progress(jobs) as batch:
        for _, tile, scans in batch:
            path = Path(output_dir) / (
                f"s2{tile}_mean_cloudmax_{year}_{max_cloud_cover}"
                f"_ndvi_{sign}_{ndvi_threshold}.tif"
            )
            _process_tile(
                path, get_tile_annual_average_by_year_nvdi_and_cloud_masked,
                tile, year, ndvi_threshold, max_cloud_cover, mask_bigger,
                scan_progress=scans, save_geotiff=save_geotiff, save_npy=save_npy,
            )


def process_l8_tiles(grid, output_dir, year, max_cloud_cover, *, save_geotiff=True, save_npy=False):
    tiles = (f"{int(path):03d}{int(row):03d}"
             for path, row in zip(grid["PATH"], grid["ROW"]))
    jobs = [("L8", tile) for tile in dict.fromkeys(tiles)]
    print("Landsat 8 uses AWS Requester Pays.")
    with tile_progress(jobs) as batch:
        for _, tile, scans in batch:
            path = Path(output_dir) / f"l8{tile}_mean_cloudmax_{year}_{max_cloud_cover}.tif"
            _process_tile(
                path, get_l8_tile_annual_average, tile, year, max_cloud_cover,
                scan_progress=scans, save_geotiff=save_geotiff, save_npy=save_npy,
            )
