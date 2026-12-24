"""Landsat 8 Collection 2 Level-2 surface reflectance from USGS S3."""
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import boto3
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

from .raster_util import average_scenes, write_tile_geotiff


L8_BUCKET = "usgs-landsat"
L8_BAND_ORDER = ("SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6")
_SR = {f"SR_B{i}" for i in range(1, 8)}
_QA = ("QA_PIXEL", "QA_RADSAT")
_PAYER = {"RequestPayer": "requester"}


def _client(client):
    if client is None:
        return boto3.client("s3", region_name="us-west-2")
    return client


def _bands(bands):
    if bands is None:
        return L8_BAND_ORDER
    names = (bands,) if isinstance(bands, str) else tuple(bands)
    if not names or len(set(names)) != len(names) or not set(names) <= _SR:
        raise ValueError("Select unique Landsat bands from SR_B1 through SR_B7")
    return names


def _wrs(tile):
    if isinstance(tile, str) and re.fullmatch(r"[0-9]{6}", tile):
        tile = tile[:3], tile[3:]
    if not isinstance(tile, (tuple, list)) or len(tile) != 2:
        raise ValueError("Expected WRS-2 (path, row) or 'PPPRRR'")
    path, row = (int(str(v)) for v in tile)
    if not (1 <= path <= 233 and 1 <= row <= 248):
        raise ValueError("Invalid WRS-2 path or row")
    return f"{path:03}", f"{row:03}"


def get_l8_scan_list_by_tile_year_and_cloud_cover(
    tile, year, max_cloud_cover, bands=None, *, client=None
):
    """List complete LC08 L2SP/L2SR scenes for a WRS-2 path/row, oldest first."""
    path, row = _wrs(tile)
    names = _bands(bands)
    prefix = f"collection02/level-2/standard/oli-tirs/{year}/{path}/{row}/"
    pattern = re.compile(
        rf"LC08_L2S[PR]_{path}{row}_({int(year)}[0-9]{{4}})_[0-9]{{8}}_02_T[12]"
    )
    client = _client(client)
    scenes = defaultdict(dict)
    pages = client.get_paginator("list_objects_v2").paginate(
        Bucket=L8_BUCKET, Prefix=prefix, **_PAYER
    )
    for page in pages:
        for obj in page.get("Contents", []):
            key = obj["Key"]
            product, _, file = key.removeprefix(prefix).partition("/")
            if pattern.fullmatch(product) and file.startswith(product + "_"):
                scenes[product][file[len(product) + 1:]] = key

    items = []
    for product, files in scenes.items():
        if "MTL.json" not in files or any(f"{b}.TIF" not in files for b in names + _QA):
            continue
        response = client.get_object(Bucket=L8_BUCKET, Key=files["MTL.json"], **_PAYER)
        metadata = json.loads(response["Body"].read())["LANDSAT_METADATA_FILE"]
        cover = float(metadata["IMAGE_ATTRIBUTES"]["CLOUD_COVER"])
        if not 0 <= cover <= max_cloud_cover:
            continue
        items.append(SimpleNamespace(
            id=product, datetime=datetime.strptime(product.split("_")[3], "%Y%m%d"),
            cloud_cover=cover,
            assets={b: files[f"{b}.TIF"] for b in names + _QA},
        ))
    return sorted(items, key=lambda item: item.datetime)


def _read(client, key, directory):
    local = Path(directory) / Path(key).name
    client.download_file(L8_BUCKET, key, str(local), ExtraArgs=_PAYER)
    with rasterio.open(local) as src:
        if src.crs is None or src.res != (30, 30):
            raise ValueError(f"Expected a georeferenced 30 m Landsat raster: {key}")
        grid = (src.shape, src.transform, src.crs)
        data = src.read(1)
    local.unlink()
    return data, grid


def _load_cube(item, names, client, target=None):
    with TemporaryDirectory() as directory:
        def read(name):
            return _read(client, item.assets[name], directory)

        qa, grid = read("QA_PIXEL")
        # Bits 0-5: fill, dilated cloud, cirrus, cloud, cloud shadow, snow.
        invalid = (qa & 0x3F) != 0
        del qa
        saturation, sat_grid = read("QA_RADSAT")
        if sat_grid != grid:
            raise ValueError(f"Misaligned Landsat QA layers: {item.id}")
        invalid |= (saturation & (1 << 11)) != 0  # Terrain occlusion
        target = target or grid
        cube = np.empty((len(names), *target[0]), dtype=np.float32)
        for output, name in zip(cube, names):
            dn, band_grid = read(name)
            if band_grid != grid:
                raise ValueError(f"Misaligned Landsat band: {item.id} {name}")
            sat_bit = 1 << (int(name[-1]) - 1)
            dn[invalid | (dn == 0) | ((saturation & sat_bit) != 0)] = 0
            if grid == target:
                output[:] = dn
                output[output == 0] = np.nan
            else:
                reproject(
                    dn, output, src_transform=grid[1], src_crs=grid[2], src_nodata=0,
                    dst_transform=target[1], dst_crs=target[2], dst_nodata=np.nan,
                    resampling=Resampling.nearest,
                )
            output *= 0.0000275
            output -= 0.2
            del dn
    return cube, target


def get_l8_cube_cloud_masked_30m(item, bands=None, *, client=None):
    """Return float32 reflectance in discovery order unless bands are specified."""
    if bands is None:
        bands = [b for b in item.assets if b in _SR]
    return _load_cube(item, _bands(bands), _client(client))[0]


def get_l8_tile_annual_average(
    tile, year, max_cloud_cover, bands=None, *, client=None, scan_progress=None, output_path=None
):
    """Average QA-masked reflectance on the earliest qualifying scene's 30 m grid."""
    names = _bands(bands)
    client = _client(client)
    items = get_l8_scan_list_by_tile_year_and_cloud_cover(
        tile, year, max_cloud_cover, names, client=client
    )
    target = None

    def load_cube(item):
        nonlocal target
        cube, target = _load_cube(item, names, client, target)
        return cube

    mean = average_scenes(items, load_cube, scan_progress=scan_progress)
    if output_path is not None:
        write_tile_geotiff(output_path, mean, target, names)
    return mean
