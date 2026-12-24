from aws_util import *
import numpy as np
from tqdm import tqdm
from grid_utils import *


year = 2017
s1, s2, ls = load_grids()
aoi = gpd.read_file("/scratch/几内亚-s.gpkg").to_crs("EPSG:4326")
geom = aoi.geometry.union_all()

s2_aoi = s2[s2.intersects(geom)].copy()
ls_aoi = ls[ls.intersects(geom)].copy()
s1_aoi = s1[s1.intersects(geom)].copy()



print("Sentinel-1:", len(s1_aoi))
print("Sentinel-2:", len(s2_aoi))
print("Landsat:", len(ls_aoi))
s2_tile_id = s2_aoi.tile.iloc[0]
print(s2_tile_id)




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

