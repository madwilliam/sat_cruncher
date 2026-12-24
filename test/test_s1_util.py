from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from affine import Affine
import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import box

from util import s1_util as s1


class Sentinel1Tests(unittest.TestCase):
    def test_invalid_pixels_and_edges(self):
        with TemporaryDirectory() as folder:
            assets = {}
            for n, name in enumerate(s1.S1_BANDS):
                assets[name] = Path(folder) / f"{name}.tif"
                with rasterio.open(
                    assets[name], "w", driver="GTiff", width=4, height=4,
                    count=1, dtype="float32", crs="EPSG:32632", nodata=-9999,
                    transform=Affine(10, 0, 500000, 0, -10, 600000),
                ) as dst:
                    data = np.array([[0, 2, 4, -9999], [6, 8, 10, -32768],
                                     [np.inf, np.nan, -9999, np.nan],
                                     [1, 2, 3, 4 + n]], dtype=np.float32)
                    dst.write(data, 1)
            out = Path(folder) / "scene.tif"
            s1.write_s1_scene_30m(assets, out)
            with rasterio.open(out) as src:
                self.assertEqual(src.descriptions, ("VV", "VH"))
                self.assertEqual(src.res, (30, 30))
                self.assertEqual(src.crs.to_epsg(), 32632)
                self.assertTrue(np.isnan(src.nodata))
                np.testing.assert_allclose(src.read(), [
                    [[5, np.nan], [2, 4]], [[5, np.nan], [2, 5]]
                ])

    @patch("util.s1_util.Client.open")
    @patch("util.s1_util._signed_href", return_value="local")
    @patch("util.s1_util.write_s1_scene_30m")
    def test_overlaps_and_resume(self, write, sign, client):
        grid = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)] * 2, crs=4326)
        asset = SimpleNamespace(href="example")
        search = client.return_value.search
        search.return_value.items.return_value = [
            SimpleNamespace(id="dual", assets={"vv": asset, "vh": asset}),
            SimpleNamespace(id="single", assets={"vv": asset}),
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "s1/2019/dual.tif"
            s1.process_s1_tiles(grid, folder, 2019)
            write.assert_called_once_with({"vv": "local", "vh": "local"}, path)
            path.parent.mkdir(parents=True)
            path.touch()
            s1.process_s1_tiles(grid, folder, 2019)
            self.assertEqual(write.call_count, 1)
            self.assertEqual(sign.call_count, 2)
            self.assertEqual(search.call_args.kwargs["collections"], ["sentinel-1-rtc"])
