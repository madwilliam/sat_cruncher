"""Save annual Sentinel-2 and Landsat 8 means. Landsat uses Requester Pays."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from util.aws_util import (
    get_l8_tile_annual_average,
    get_tile_annual_average_by_year_nvdi_and_cloud_masked,
)
from util.grid_utils import load_intersection_s1_S2_l8
from util.progress_util import tile_progress
from util.raster_util import NoAcquisitionsError


def save_mean(path, mean):
    # Only a complete file should be skipped when resuming a batch.
    tmp = NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False)
    temp_path = Path(tmp.name)
    try:
        with tmp:
            np.save(tmp, mean)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def main(gpkg_path="/scratch/几内亚-s.gpkg", output_dir="/data",
         year=2019, max_cloud_cover=40, ndvi_threshold=0.3, mask_bigger=True):
    _, s2, l8 = load_intersection_s1_S2_l8(gpkg_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sign = "<" if mask_bigger else ">"
    jobs = [("S2", tile) for tile in s2.tile]
    jobs.extend(
        ("L8", f"{int(path):03d}{int(row):03d}")
        for path, row in zip(l8["PATH"], l8["ROW"])
    )

    print("Landsat 8 uses AWS Requester Pays.")
    with tile_progress(list(dict.fromkeys(jobs))) as batch:
        for sensor, tile, scans in batch:
            name = f"{sensor.lower()}{tile}_mean_cloudmax_{year}_{max_cloud_cover}"
            if sensor == "S2":
                name += f"_ndvi_{sign}{ndvi_threshold}"
            path = output_dir / f"{name}.npy"
            if path.exists():
                print(f"Skipping existing {path}")
                continue

            try:
                if sensor == "S2":
                    mean = get_tile_annual_average_by_year_nvdi_and_cloud_masked(
                        tile, year, ndvi_threshold, max_cloud_cover, mask_bigger,
                        scan_progress=scans,
                    )
                else:
                    mean = get_l8_tile_annual_average(
                        tile, year, max_cloud_cover, scan_progress=scans,
                    )
            except NoAcquisitionsError as exc:
                print(f"Skipping {sensor} {tile}: {exc}")
                continue

            save_mean(path, mean)
            del mean
            print(f"Saved {path}")


def load_tests(loader, tests, pattern):
    """Let unittest discover the test directory alongside this script."""
    directory = str(Path(__file__).parent / "test")
    return type(loader)().discover(directory, pattern or "test*.py", top_level_dir=directory)


if __name__ == "__main__":
    main()
