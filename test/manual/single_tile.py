import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from util.aws_util import *
import numpy as np

tile = "28PDS"
year = 2017
max_cloud_cover = 40
ndvi_threshold = 0.3
mask_bigger=True
mean = get_tile_annual_average_by_year_nvdi_and_cloud_masked(year,tile,ndvi_threshold,max_cloud_cover,mask_bigger)
if mask_bigger:
    sign = "<"
else:
    sign = ">"
save_path = f'/data/s2{tile}_mean_cloudmax_{max_cloud_cover}_ndvi_{sign}{ndvi_threshold}.npy'
np.save(save_path,mean)

