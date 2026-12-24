import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from util.aws_util import *
import numpy as np
from tqdm import tqdm

tile = "28PDS"
year = 2017
max_cloud_cover = 40
items = get_s2_scan_list_by_tile_year_and_cloud_cover(
    tile=tile, year=year, max_cloud_cover=max_cloud_cover
)
print(f'working on tile {tile} for {len(items)} scans ')
