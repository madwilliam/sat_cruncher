import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from util.aws_util import *


tile = "28PDS"
year = 2017
max_cloud_cover = 40
items = get_s2_scan_list_by_tile_year_and_cloud_cover(
    tile=tile, year=year, max_cloud_cover=max_cloud_cover
)
first_item = items[0]
# download_item(item,Path("/scratch") / tile)

ndvi_threshold = 0.3
cube = get_cube(items[0])
cube = mask_nvdi(cube,ndvi_threshold)