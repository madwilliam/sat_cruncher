from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from affine import Affine
import numpy as np

from util.output_util import output_flags, save_outputs
from util.raster_util import write_tile_geotiff


class OutputTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "tile_0.3.tif"
        self.npy = self.path.with_suffix(".npy")
        self.cube = np.array([[[1, np.nan]], [[3, 4]]], dtype=np.float32)
        grid = ((1, 2), Affine(30, 0, 400000, 0, -30, 700000), "EPSG:32628")
        self.write = Mock(side_effect=lambda p: write_tile_geotiff(p, self.cube, grid, ["a", "b"]))

    def test_default_then_add_npy_without_recomputing(self):
        self.assertEqual(output_flags([]), output_flags(["--geotiff"]))
        save_outputs(self.path, self.write, **output_flags([]))
        self.assertTrue(self.path.exists())
        self.assertFalse(self.npy.exists())
        save_outputs(self.path, self.write, **output_flags(["--geotiff", "--npy"]))
        self.write.assert_called_once()
        np.testing.assert_array_equal(np.load(self.npy), self.cube)

    def test_numpy_only_and_resume(self):
        for _ in range(2):
            save_outputs(self.path, self.write, **output_flags(["--npy"]))
        self.write.assert_called_once()
        self.assertFalse(self.path.exists())
        np.testing.assert_array_equal(np.load(self.npy), self.cube)

    def test_both_from_scratch(self):
        save_outputs(self.path, self.write, **output_flags(["--geotiff", "--npy"]))
        self.write.assert_called_once()
        self.assertTrue(self.path.exists())
        np.testing.assert_array_equal(np.load(self.npy), self.cube)
