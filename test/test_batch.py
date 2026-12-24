from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import geopandas as gpd
from shapely.geometry import box

from util import l8_util, s2_util


class BatchTests(unittest.TestCase):
    def test_both_sensors_and_resume(self):
        grid = (gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs=4326), SimpleNamespace(tile=["28PDS", "28PDT"]),
                {"PATH": [1, 1], "ROW": [62, 62]})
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
                         side_effect=[np.full((6, 1, 1), i) for i in (1, 3)]),
            patch.object(l8_util, "_client"),
            patch.object(l8_util, "get_l8_scan_list_by_tile_year_and_cloud_cover",
                         return_value=[1]) as l8_search,
            patch.object(l8_util, "_load_cube", return_value=(np.ones((5, 1, 1)), None)),
        ):
            main = runpy.run_path(str(Path(__file__).parents[1] / "test.py"))["main"]
            main(output_dir=directory)
            main(output_dir=directory)
            root = Path(directory)
            self.assertEqual(len(list(root.iterdir())), 2)
            s2 = np.load(root / "s228PDT_mean_cloudmax_2019_40_ndvi_<0.3.npy")
            l8 = np.load(root / "l8001062_mean_cloudmax_2019_40.npy")
            np.testing.assert_array_equal(s2, np.full((6, 1, 1), 2))
            np.testing.assert_array_equal(l8, np.ones((5, 1, 1)))
            self.assertEqual(s2_search.call_count, 3)
            l8_search.assert_called_once()
            self.assertEqual(l8_search.call_args.args[0], "001062")
            self.assertEqual(s1_search.call_count, 2)
            for label in ("Tiles:", "Scans:", "S2 28PDT", "L8 001062", "2/2", "1/1"):
                self.assertIn(label, output.getvalue())
