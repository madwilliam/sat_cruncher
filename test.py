from aws_util import *
import numpy as np
from tqdm import tqdm

tile = "28PDS"
year = 2017
max_cloud_cover = 40
items = get_s2_scan_list_by_tile_year_and_cloud_cover(
    tile=tile, year=year, max_cloud_cover=max_cloud_cover
)
first_item = items[0]
# download_item(item,Path("/scratch") / tile)

ndvi_threshold = 0.3
mean = None
count = None
for item in tqdm(items):
    if mean is not None:
        mean = np.zeros(shape, dtype=np.float32)
        count = np.zeros(shape, dtype=np.uint32)
    cube = get_cube(item)
    cube = mask_nvdi(cube,ndvi_threshold)
    valid = ~np.isnan(cube)
    count[valid] += 1
    mean[valid] += (cube[valid] - mean[valid]) / count[valid]
mean[count == 0] = np.nan
np.save(f'/scratch/{tile}_mean.npy',mean)
