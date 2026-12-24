from contextlib import redirect_stdout
import gc
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from tqdm import tqdm
from tqdm.contrib import DummyTqdmFile

from util.aws_util import get_tile_annual_average_by_year_nvdi_and_cloud_masked
from util.grid_utils import load_intersection_s1_S2_l8


def main():
    year = 2019
    max_cloud_cover = 40
    ndvi_threshold = 0.3
    mask_bigger = True
    sign = "<" if mask_bigger else ">"
    _, s2_aoi, _ = load_intersection_s1_S2_l8("/scratch/几内亚-s.gpkg")

    # Keep both bars on the original stream while prints go through tqdm.write.
    stream = sys.stdout
    with (
        tqdm(total=len(s2_aoi.tile), desc="Tiles", position=0,
             dynamic_ncols=True, file=stream) as tiles,
        tqdm(total=0, desc="Scans", position=1, leave=False,
             dynamic_ncols=True, file=stream) as scans,
        redirect_stdout(DummyTqdmFile(stream)),
    ):
        for tile in s2_aoi.tile:
            scans.reset(total=0)
            tiles.set_postfix_str(str(tile))
            save_path = Path(
                f"/data/s2{tile}_mean_cloudmax_{year}_{max_cloud_cover}"
                f"_ndvi_{sign}{ndvi_threshold}.npy"
            )
            if not save_path.exists():
                mean = get_tile_annual_average_by_year_nvdi_and_cloud_masked(
                    tile, year, ndvi_threshold, max_cloud_cover, mask_bigger,
                    scan_progress=scans,
                )
                np.save(save_path, mean)
                del mean
                gc.collect()
            tiles.update()


if __name__ == "__main__":
    main()
