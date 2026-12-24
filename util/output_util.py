"""Shared format selection and resumable raster exports."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio


def output_flags(argv=None):
    parser = argparse.ArgumentParser(description="Choose one or both output formats.")
    parser.add_argument("--geotiff", action="store_true", help="Save GeoTIFF (default)")
    parser.add_argument("--npy", action="store_true", help="Save NumPy arrays")
    args = parser.parse_args(argv)
    return dict(save_geotiff=args.geotiff or not args.npy, save_npy=args.npy)


def _export_npy(source, path):
    """Copy one block at a time to avoid loading a full radar scene into RAM."""
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "cube.npy"
        with rasterio.open(source) as src:
            data = np.lib.format.open_memmap(
                tmp, mode="w+", dtype="float32", shape=(src.count, src.height, src.width)
            )
            for _, window in src.block_windows(1):
                rows, cols = window.toslices()
                data[:, rows, cols] = src.read(window=window)
            del data
        tmp.replace(path)


def save_outputs(path, write_geotiff, *, save_geotiff=True, save_npy=False):
    """Call the writer at most once, reusing an existing GeoTIFF when possible."""
    if not save_geotiff and not save_npy:
        raise ValueError("Select at least one output format")
    path = Path(path)
    npy = path.with_suffix(".npy")
    need_tif = save_geotiff and not path.exists()
    need_npy = save_npy and not npy.exists()
    if not need_tif and not need_npy:
        print(f"Skipping existing {path if save_geotiff else npy}")
        return
    if need_tif:
        write_geotiff(path)
        print(f"Saved {path}")
    if need_npy:
        if path.exists():
            _export_npy(path, npy)
        else:
            # A temporary raster keeps scene processing windowed in NPY-only mode.
            with TemporaryDirectory() as folder:
                tmp = Path(folder) / "scene.tif"
                write_geotiff(tmp)
                _export_npy(tmp, npy)
        print(f"Saved {npy}")
