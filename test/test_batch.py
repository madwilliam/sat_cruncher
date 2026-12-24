from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from affine import Affine
import geopandas as gpd
from shapely.geometry import box

from util import l8_util, s2_util


class BatchTests(unittest.TestCase):
    def test_both_sensors_and_resume(self):
        grid = (gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs=4326), SimpleNamespace(tile=["28PDS", "28PDT"]),
                {"PATH": [1, 1], "ROW": [62, 62]})
        s2_grid = ((1, 1), Affine(30, 0, 500000, 0, -30, 600000), "EPSG:32628")
        l8_grid = ((1, 1), Affine(30, 0, 400000, 0, -30, 700000), "EPSG:32629")
        output = StringIO()
        with (
            TemporaryDirectory() as directory,
            redirect_stdout(output),
            patch("util.s1_util.Client.open"),
            patch("util.s1_util.get_s1_scenes", return_value=[]) as s1_search,
            patch("util.grid_utils.load_intersection_s1_S2_l8", return_value=grid),
            patch.object(s2_util, "get_s2_scan_list_by_tile_year_and_cloud_cover",
                         side_effect=[[], [1, 2], []]) as s2_search,
            patch.object(s2_util, "get_cube_cloud_masked_30m",
                         side_effect=[(np.full((6, 1, 1), i), s2_grid) for i in (1, 3)]),
            patch.object(l8_util, "_client"),
            patch.object(l8_util, "get_l8_scan_list_by_tile_year_and_cloud_cover",
                         return_value=[1]) as l8_search,
            patch.object(l8_util, "_load_cube", return_value=(np.ones((5, 1, 1)), l8_grid)),
        ):
            main = runpy.run_path(str(Path(__file__).parents[1] / "test.py"))["main"]
            main(output_dir=directory)
            main(output_dir=directory)
            root = Path(directory)
            self.assertEqual(len(list(root.iterdir())), 2)
            cases = [
                ("s228PDT_mean_cloudmax_2019_40_ndvi_<0.3.tif", s2_grid,
                 ("B11", "B12", "B02", "B03", "B04", "B08"), 2),
                ("l8001062_mean_cloudmax_2019_40.tif", l8_grid,
                 ("SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6"), 1),
            ]
            for filename, (_, transform, crs), bands, value in cases:
                with rasterio.open(root / filename) as src:
                    self.assertEqual(src.driver, "GTiff")
                    self.assertEqual(src.transform, transform)
                    self.assertEqual(src.crs.to_string(), crs)
                    self.assertEqual(src.descriptions, bands)
                    self.assertTrue(np.isnan(src.nodata))
                    self.assertEqual(src.dtypes, ("float32",) * len(bands))
                    np.testing.assert_array_equal(src.read(), np.full((len(bands), 1, 1), value))
            self.assertEqual(s2_search.call_count, 3)
            l8_search.assert_called_once()
            self.assertEqual(l8_search.call_args.args[0], "001062")
            self.assertEqual(s1_search.call_count, 2)
            for label in ("Tiles:", "Scans:", "S2 28PDT", "L8 001062", "2/2", "1/1"):
                self.assertIn(label, output.getvalue())
