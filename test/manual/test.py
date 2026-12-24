import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from util.aws_util import *
import numpy as np
from tqdm import tqdm
from util.grid_utils import *


year = 2019
max_cloud_cover = 40
ndvi_threshold = 0.3
mask_bigger=True
gpkg_path = "/scratch/几内亚-s.gpkg"
s1_aoi,s2_aoi,ls_aoi = load_intersection_s1_S2_l8(gpkg_path)

for tile in tqdm(s2_aoi.tile):
    if mask_bigger:
        sign = "<"
    else:
        sign = ">"
    save_path = f'/data/s2{tile}_mean_cloudmax_{year}_{max_cloud_cover}_ndvi_{sign}{ndvi_threshold}.npy'
    if not os.path.exists(save_path):
        mean = get_tile_annual_average_by_year_nvdi_and_cloud_masked(tile,year,ndvi_threshold,max_cloud_cover,mask_bigger)
        np.save(save_path,mean)
        del mean
        gc.collect()
