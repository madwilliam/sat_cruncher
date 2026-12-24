from util.output_util import output_flags, save_outputs
from util.aws_util import get_tile_annual_average_by_year_nvdi_and_cloud_masked

tile = "28PDS"
year = 2017
max_cloud_cover = 40
ndvi_threshold = 0.3
mask_bigger = True
sign = "<" if mask_bigger else ">"
save_path = f"/data/s2{tile}_mean_cloudmax_{max_cloud_cover}_ndvi_{sign}{ndvi_threshold}.tif"


def write_tile(output):
    get_tile_annual_average_by_year_nvdi_and_cloud_masked(
        tile, year, ndvi_threshold, max_cloud_cover, mask_bigger, output_path=output
    )


if __name__ == "__main__":
    save_outputs(save_path, write_tile, **output_flags())
