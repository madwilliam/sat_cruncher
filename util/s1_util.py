"""Scene-by-scene Sentinel-1 RTC processing on the native projected grid."""
from contextlib import ExitStack
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import numpy as np
from pystac_client import Client
import rasterio
from rasterio.windows import Window
import requests
from shapely.geometry import mapping

from .output_util import save_outputs
from .progress_util import tile_progress, track_scans


PC_API = "https://planetarycomputer.microsoft.com/api"
S1_BANDS = ("vv", "vh")


def get_s1_scenes(catalog, geometry, year):
    """Discover dual-polarization RTC scenes overlapping a WGS84 geometry."""
    search = catalog.search(
        collections=["sentinel-1-rtc"],
        intersects=mapping(geometry),
        datetime=f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59.999Z",
    )
    return sorted(
        (item for item in search.items() if all(b in item.assets for b in S1_BANDS)),
        key=lambda item: item.id,
    )


def _signed_href(href, tokens):
    """Request one short-lived Azure read token per container per scene."""
    url = urlsplit(href)
    if url.scheme != "https" or not url.hostname.endswith(".blob.core.windows.net"):
        raise ValueError("Expected a Planetary Computer Azure Blob asset")
    key = os.environ.get("PC_SDK_SUBSCRIPTION_KEY")
    if not key:
        raise RuntimeError("Set PC_SDK_SUBSCRIPTION_KEY to access Sentinel-1 RTC imagery")
    account = url.hostname.split(".")[0]
    container = url.path.split("/")[1]
    endpoint = f"{PC_API}/sas/v1/token/{account}/{container}"
    if endpoint not in tokens:
        response = requests.get(
            endpoint, headers={"Ocp-Apim-Subscription-Key": key}, timeout=60
        )
        response.raise_for_status()
        tokens[endpoint] = response.json()["token"].lstrip("?")
    return f"{href}?{tokens[endpoint]}"


def _average_block(src, window):
    # Read exactly three native pixels per axis, padding incomplete edge cells.
    h, w = int(window.height), int(window.width)
    native = Window(window.col_off * 3, window.row_off * 3, w * 3, h * 3)
    data = src.read(1, window=native, masked=True, out_dtype="float32").filled(np.nan)
    data[data == -32768] = np.nan
    cells = np.full((h * 3, w * 3), np.nan, dtype=np.float32)
    cells[:data.shape[0], :data.shape[1]] = data
    cells = cells.reshape(h, 3, w, 3)
    valid = np.isfinite(cells)
    counts = valid.sum(axis=(1, 3))
    sums = cells.sum(axis=(1, 3), where=valid, dtype=np.float64)
    result = np.full((h, w), np.nan, dtype=np.float32)
    np.divide(sums, counts, out=result, where=counts > 0)
    return result


def write_s1_scene_30m(assets, output):
    """Average aligned 10 m RTC rasters into a two-band 30 m GeoTIFF."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        temporary = Path(folder) / "scene.tif"
        with ExitStack() as stack:
            sources = [stack.enter_context(rasterio.open(assets[b])) for b in S1_BANDS]
            ref = sources[0]
            if (not ref.crs or not ref.crs.is_projected or ref.crs.linear_units_factor[1] != 1
                    or not np.allclose(ref.res, (10, 10))):
                raise ValueError("Expected a projected 10 m Sentinel-1 RTC raster")
            for src in sources[1:]:
                if (src.crs, src.transform, src.shape) != (ref.crs, ref.transform, ref.shape):
                    raise ValueError("Sentinel-1 polarization grids differ")
            with rasterio.open(
                temporary, "w", driver="GTiff", crs=ref.crs,
                transform=ref.transform * ref.transform.scale(3, 3),
                width=(ref.width + 2) // 3, height=(ref.height + 2) // 3,
                count=len(sources), dtype="float32", nodata=np.nan,
                tiled=True, blockxsize=256, blockysize=256, compress="deflate",
            ) as dst:
                for i, name in enumerate(S1_BANDS, 1):
                    dst.set_band_description(i, name.upper())
                for _, window in dst.block_windows(1):
                    for i, src in enumerate(sources, 1):
                        dst.write(_average_block(src, window), i, window=window)
        temporary.replace(output)


def process_s1_tiles(grid, output_dir, year, *, save_geotiff=True, save_npy=False):
    """Save each unique scene once even when adjacent frames overlap."""
    if grid is None or grid.empty:
        return
    frames = grid.to_crs(4326).geometry
    catalog = Client.open(f"{PC_API}/stac/v1", timeout=60)
    seen = set()
    with tile_progress([("S1", i) for i in range(len(frames))]) as batch:
        for _, i, scans in batch:
            scenes = get_s1_scenes(catalog, frames.iloc[i], year)
            for scene in track_scans(scenes, scans):
                if scene.id in seen:
                    continue
                seen.add(scene.id)
                path = Path(output_dir) / "s1" / str(year) / f"{scene.id}.tif"

                def write(output):
                    tokens = {}
                    assets = {b: _signed_href(scene.assets[b].href, tokens) for b in S1_BANDS}
                    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=3):
                        write_s1_scene_30m(assets, output)

                save_outputs(path, write, save_geotiff=save_geotiff, save_npy=save_npy)
