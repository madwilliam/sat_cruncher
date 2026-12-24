"""Test one Landsat 8 acquisition over the example GeoPackage."""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np

from util.aws_util import (
    L8_BAND_ORDER,
    get_l8_cube_cloud_masked_30m,
    get_l8_scan_list_by_tile_year_and_cloud_cover,
)
from util.grid_utils import best_l8_tile, load_l8_grid


def main():
    example = Path("/scratch/几内亚-s.gpkg")
    if not example.is_file():
        example = Path.home() / "data" / example.name
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpkg", type=Path, default=example)
    parser.add_argument("--year", type=int, default=2017)
    parser.add_argument("--max-cloud-cover", type=float, default=40)
    parser.add_argument("--tile-only", action="store_true", help="Check overlap without S3 requests")
    args = parser.parse_args()

    local_grid = Path.home() / "code/WRS2_descending.zip"
    grid = gpd.read_file(f"zip://{local_grid}") if local_grid.is_file() else load_l8_grid()
    tile = best_l8_tile(args.gpkg, grid)
    print(f"{args.gpkg} • Landsat 8 path {tile[0]:03d}, row {tile[1]:03d}")
    if args.tile_only:
        return

    print("Searching USGS S3 (AWS Requester Pays)")
    items = get_l8_scan_list_by_tile_year_and_cloud_cover(
        tile, args.year, args.max_cloud_cover
    )
    if not items:
        raise SystemExit(f"No qualifying Landsat 8 scenes for {tile} in {args.year}")
    scene = min(items, key=lambda item: item.cloud_cover)
    print(f"{len(items)} qualifying scenes. Loading {scene.id} ({scene.cloud_cover}% cloud)")
    cube = get_l8_cube_cloud_masked_30m(scene)
    print(f"Cube {cube.shape} {cube.dtype}")
    for band, data in zip(L8_BAND_ORDER, cube):
        print(f"{band} valid pixels {np.isfinite(data).mean():.2%}")


if __name__ == "__main__":
    main()
