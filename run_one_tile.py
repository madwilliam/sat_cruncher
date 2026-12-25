from .aws_util import get_tile_annual_average_by_year_nvdi_and_cloud_masked
import os


os.environ["AWS_REGION"] = "eu-central-1"

year=2019
max_cloud_cover=40
ndvi_threshold=0.3
tile = ''
mask_bigger = True
sign = "less_than" if mask_bigger else "more_than"
output_path = f's3://magick-eu-central-1/s2{tile}_mean_cloudmax_{year}_{max_cloud_cover}_ndvi_{sign}_{ndvi_threshold}.tif'
get_tile_annual_average_by_year_nvdi_and_cloud_masked(tile, year, ndvi_threshold, max_cloud_cover, mask_bigger,save_geotiff=True,output_path=output_path)
