import io
import json
import unittest
from unittest.mock import Mock

import numpy as np
import rasterio
from rasterio.transform import from_origin

from util import aws_util as aws


PREFIX = "collection02/level-2/standard/oli-tirs/2020/001/062/"
PRODUCT = "LC08_L2SP_001062_20201031_20201106_02_T2"


class LandsatTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.files = {}
        self.rasters = {}
        self.client.get_paginator.return_value.paginate.side_effect = self.pages
        self.client.get_object.side_effect = self.metadata
        self.client.download_file.side_effect = self.download

    def add_scene(self, product=PRODUCT, cover=20, shift=0, **bands):
        base = PREFIX + product + "/" + product + "_"
        self.files[base + "MTL.json"] = cover
        bands.setdefault("QA_PIXEL", [64, 64, 64])
        bands.setdefault("QA_RADSAT", [0, 0, 0])
        for name, values in bands.items():
            self.rasters[base + name + ".TIF"] = shift, values

    def pages(self, Bucket, Prefix, RequestPayer):
        self.assertEqual((Bucket, Prefix, RequestPayer), ("usgs-landsat", PREFIX, "requester"))
        return [{"Contents": [{"Key": k} for k in keys]} for keys in (self.files, self.rasters)]

    def metadata(self, Bucket, Key, RequestPayer):
        self.assertEqual(RequestPayer, "requester")
        data = {"LANDSAT_METADATA_FILE": {"IMAGE_ATTRIBUTES": {"CLOUD_COVER": self.files[Key]}}}
        return {"Body": io.BytesIO(json.dumps(data).encode())}

    def download(self, bucket, key, path, ExtraArgs):
        self.assertEqual(ExtraArgs, {"RequestPayer": "requester"})
        shift, values = self.rasters[key]
        with rasterio.open(
            path, "w", driver="GTiff", width=len(values), height=1, count=1,
            dtype="uint16", crs="EPSG:32632", transform=from_origin(500000 + shift, 600000, 30, 30)
        ) as dst:
            dst.write(np.array([values], dtype=np.uint16), 1)

    def test_default_order_and_no_vegetation_mask(self):
        # High NIR and low red reflectance should survive QA masking.
        self.add_scene(SR_B2=[10000] * 3, SR_B3=[12500] * 3, SR_B4=[8000] * 3,
                       SR_B5=[30000] * 3, SR_B6=[20000] * 3, SR_B7=[0] * 3)
        result = aws.get_l8_tile_annual_average((1, 62), 2020, 20, client=self.client)
        expected = np.array([10000, 12500, 8000, 30000, 20000]) * .0000275 - .2
        np.testing.assert_allclose(result[:, 0, 0], expected, atol=1e-7)
        self.assertEqual(self.client.download_file.call_count, 7)

    def test_quality_and_custom_order(self):
        self.add_scene(SR_B7=[10000] * 3, SR_B1=[20000] * 3,
                       QA_PIXEL=[128, 8, 64], QA_RADSAT=[1, 0, 2048])
        items = aws.get_l8_scan_list_by_tile_year_and_cloud_cover(
            "001062", 2020, 20, ["SR_B7", "SR_B1"], client=self.client
        )
        cube = aws.get_l8_cube_cloud_masked_30m(items[0], client=self.client)
        np.testing.assert_allclose(cube, [[[.075, np.nan, np.nan]],
                                          [[np.nan, np.nan, np.nan]]], atol=1e-7)

    def test_shifted_scenes_and_filters(self):
        self.add_scene(PRODUCT.replace("20201031", "20201116").replace("L2SP", "L2SR"),
                       shift=30, SR_B2=[20000, 0, 20000])
        self.add_scene(SR_B2=[10000, 10000, 0])
        self.add_scene(PRODUCT.replace("LC08", "LC09"), SR_B2=[30000] * 3)
        self.add_scene(PRODUCT.replace("20201031", "20201015"), cover=21, SR_B2=[30000] * 3)
        self.add_scene(PRODUCT.replace("20201031", "20200929"))
        result = aws.get_l8_tile_annual_average("001062", 2020, 20, ["SR_B2"], client=self.client)
        np.testing.assert_allclose(result, [[[.075, .2125, np.nan]]], atol=1e-7)
        self.assertEqual(self.client.get_object.call_count, 3)

    def test_no_scenes(self):
        with self.assertRaisesRegex(ValueError, "No valid acquisitions"):
            aws.get_l8_tile_annual_average("001062", 2020, 20, client=self.client)
