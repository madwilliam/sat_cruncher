import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest
from tempfile import TemporaryDirectory

import rasterio
from unittest.mock import patch

import numpy as np
from affine import Affine

from util import s2_util as aws


def scene(item, bands):
    values = {"red": [1, 3], "nir": [3, 1], "scl": [4, 4]}
    arrays = {}
    metadata = {}
    for name in bands:
        data = values.get(name, [aws.BAND_IDS.get(name)] * 2)
        arrays[name] = np.array([[data]], dtype=np.uint16)
        metadata[name] = dict(
            shape=(1, 2), transform=Affine(30, 0, 500000, 0, -30, 600000),
            crs="EPSG:32632", nodata=0, scales=(0.1,), offsets=(0,),
        )
    return arrays, metadata


class BandTests(unittest.TestCase):
    @patch.object(aws, "load_s2_scene", side_effect=scene)
    def test_default_order(self, load):
        cube = aws.get_cube_cloud_masked_30m(None)
        np.testing.assert_allclose(cube[:, 0, 0], [1.1, 1.2, .1, .2, .1, .3])
        self.assertEqual(load.call_args.kwargs["bands"], aws.BAND_ORDER + ["scl"])

    @patch.object(aws, "get_s2_scan_list_by_tile_year_and_cloud_cover", return_value=[1, 2])
    @patch.object(aws, "load_s2_scene", side_effect=scene)
    def test_annual_mask_dependencies(self, load, discover):
        result = aws.get_tile_annual_average_by_year_nvdi_and_cloud_masked(
            "32ABC", 2025, 0, 20, False, bands=["B8A", "B05"]
        )
        self.assertEqual(load.call_args.kwargs["bands"],
                         ["nir08", "rededge1", "red", "nir", "scl"])
        np.testing.assert_allclose(result, [[[.8, np.nan]], [[.4, np.nan]]])

    @patch.object(aws, "get_s2_scan_list_by_tile_year_and_cloud_cover", return_value=[1])
    @patch.object(aws, "load_s2_scene", side_effect=scene)
    def test_custom_geotiff(self, load, discover):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "custom.tif"
            mean = aws.get_tile_annual_average_by_year_nvdi_and_cloud_masked(
                "32ABC", 2025, 0, 20, False, bands=["B8A", "B05"], output_path=path
            )
            with rasterio.open(path) as src:
                self.assertEqual(src.descriptions, ("B8A", "B05"))
                self.assertEqual(src.transform, Affine(30, 0, 500000, 0, -30, 600000))
                self.assertEqual(src.crs.to_epsg(), 32632)
                np.testing.assert_allclose(src.read(), mean)
                self.assertTrue(src.read(masked=True).mask[:, 0, 1].all())

    def test_reordered_mask(self):
        cube = np.array([[[3., 1.]], [[1., 3.]]])
        aws.mask_ndvi(cube, 0, bands=["B08", "red"])
        np.testing.assert_allclose(cube, [[[np.nan, 1]], [[np.nan, 3]]])

    def test_invalid_selection(self):
        for bands in ([], ["B10"], ["red", "B04"]):
            with self.assertRaises(ValueError):
                aws.get_cube_cloud_masked_30m(None, bands=bands)

    @patch.object(aws, "get_scene_cloud_cover", return_value=5)
    @patch.object(aws, "read_s3_object", return_value=(
        '{"timestamp":"2025-01-01T00:00:00Z","productPath":"product"}'
    ))
    @patch.object(aws, "s3")
    def test_discovery_requires_only_selected_assets(self, client, read, cloud):
        prefix = "tiles/32/A/BC/2025/1/1/0/"
        paths = ["tileInfo.json", "R60m/B01.jp2", "R20m/SCL.jp2"]
        client.get_paginator.return_value.paginate.return_value = [
            {"Contents": [{"Key": prefix + path} for path in paths]}
        ]
        items = aws.get_s2_scan_list_by_tile_year_and_cloud_cover(
            "32ABC", 2025, 10, bands=["B01"]
        )
        self.assertEqual(list(items[0].assets), ["coastal", "scl"])


if __name__ == "__main__":
    unittest.main()
