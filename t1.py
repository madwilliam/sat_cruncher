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
cube = get_cube_cloud_masked_30m(first_item, ndvi_threshold=ndvi_threshold)
