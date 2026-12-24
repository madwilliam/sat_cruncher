"""Run optical annual means and per-scene radar processing. Landsat 8 uses AWS Requester Pays."""
from pathlib import Path

from util.batch_util import process_l8_tiles, process_s1_tiles, process_s2_tiles
from util.output_util import output_flags
from util.grid_utils import load_intersection_s1_S2_l8


def main(gpkg_path="/scratch/几内亚-s.gpkg", output_dir="/data",
         year=2019, max_cloud_cover=40, ndvi_threshold=0.3, mask_bigger=True,
         *, save_geotiff=True, save_npy=False):
    formats = dict(save_geotiff=save_geotiff, save_npy=save_npy)
    s1, s2, l8 = load_intersection_s1_S2_l8(gpkg_path)
    process_s2_tiles(s2, output_dir, year, max_cloud_cover, ndvi_threshold, mask_bigger, **formats)
    process_l8_tiles(l8, output_dir, year, max_cloud_cover, **formats)
    process_s1_tiles(s1, output_dir, year, **formats)


def load_tests(loader, tests, pattern):
    """Let unittest discover the test directory alongside this script."""
    directory = str(Path(__file__).parent / "test")
    return type(loader)().discover(directory, pattern or "test*.py", top_level_dir=directory)


if __name__ == "__main__":
    main(**output_flags())
