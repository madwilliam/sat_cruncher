from pathlib import Path
from urllib.parse import unquote, urlparse
import boto3
from botocore import UNSIGNED
from botocore.config import Config
from pystac_client import Client
import requests
import rasterio
import numpy as np
from affine import Affine
from rasterio.transform import array_bounds
from rasterio.warp import reproject, Resampling
import gc


def get_s2_scan_list_by_tile_year_and_cloud_cover(tile, year, max_cloud_cover):
    catalog = Client.open("https://earth-search.aws.element84.com/v1")
    col = "sentinel-2-c1-l2a"
    search = catalog.search(
        collections=[col],
        datetime=f"{year}-01-01/{year}-12-31",
        query={
            "grid:code": {"eq": f"MGRS-{tile}"},
            "eo:cloud_cover": {"lt": max_cloud_cover},
        },
    )
    return sorted(search.items(), key=lambda x: x.datetime)

def download_item(item,out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    s3 = boto3.client(
        "s3", region_name="us-west-2", config=Config(signature_version=UNSIGNED)
    )

    for name, asset in item.assets.items():
        u = urlparse(asset.href)
        if not u.path.lower().endswith((".tif", ".tiff")):
            continue

        dst = out_dir / Path(unquote(u.path)).name
        if u.scheme == "s3":
            s3.download_file(u.netloc, unquote(u.path.lstrip("/")), str(dst))
        else:
            r = requests.get(asset.href, timeout=60)
            r.raise_for_status()
            dst.write_bytes(r.content)

    print(f"Downloaded {item.id} to {out_dir}")



def load_s2_scene(item, bands=None, verbose=True):
    """
    Load Sentinel-2 GeoTIFF assets directly into memory.

    Parameters
    ----------
    item : pystac.Item
        Sentinel-2 STAC item.
    bands : list[str] or None
        Selected asset names. None loads all GeoTIFF assets.
    verbose : bool
        Print array dimensions and memory usage.

    Returns
    -------
    arrays : dict
        NumPy arrays indexed by asset name.
    metadata : dict
        Raster metadata indexed by asset name.
    """

    arrays = {}
    metadata = {}

    with rasterio.Env(
        AWS_NO_SIGN_REQUEST="YES",
        AWS_REGION="us-west-2",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"
    ):
        for name, asset in item.assets.items():

            if bands is not None and name not in bands:
                continue

            if not urlparse(asset.href).path.lower().endswith(
                (".tif", ".tiff")
            ):
                continue

            with rasterio.open(asset.href) as src:

                arrays[name] = src.read()

                metadata[name] = {
                    "crs": src.crs,
                    "transform": src.transform,
                    "resolution": src.res,
                    "nodata": src.nodata,
                    "shape": src.shape,
                    "dtype": src.dtypes,
                    "scales": src.scales,
                    "offsets": src.offsets
                }

            if verbose:
                print(
                    f"{name:15s} "
                    f"{str(arrays[name].shape):22s} "
                    f"{arrays[name].nbytes / 1e6:.2f} MB"
                )

    if verbose:
        total_mb = sum(arr.nbytes for arr in arrays.values()) / 1e6

        print(f"\nScene: {item.id}")
        print(f"Total memory: {total_mb:.2f} MB")

    return arrays, metadata



def resample_s2_scene(
    arrays,
    metadata,
    target_res=30,
    shift_x=0,
    shift_y=0
):
    """
    Resample all Sentinel-2 bands to a common grid
    and convert digital numbers to surface reflectance.

    Parameters
    ----------
    target_res : float
        Target pixel resolution in meters.
    shift_x : float
        Horizontal grid shift in meters.
        Positive = east/right, negative = west/left.
    shift_y : float
        Vertical grid shift in meters.
        Positive = north/up, negative = south/down.
    """

    output = {}
    output_metadata = {}

    ref = next(iter(metadata.values()))

    xmin, ymin, xmax, ymax = array_bounds(
        *ref["shape"],
        ref["transform"]
    )

    width = int(np.ceil((xmax - xmin) / target_res))
    height = int(np.ceil((ymax - ymin) / target_res))

    dst_crs = ref["crs"]

    dst_transform = Affine(
        target_res, 0, xmin + shift_x,
        0, -target_res, ymax + shift_y
    )

    print(f"Target resolution: {target_res} m")
    print(f"Grid shift: X={shift_x} m, Y={shift_y} m")
    print(f"Grid shape: {height} x {width}")

    for name, arr in arrays.items():

        m = metadata[name]

        dst = np.full(
            (height, width),
            np.nan,
            dtype=np.float32
        )

        reproject(
            source=arr[0],
            destination=dst,

            src_transform=m["transform"],
            src_crs=m["crs"],
            src_nodata=m["nodata"],

            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,

            resampling=Resampling.average,
            num_threads=4
        )

        # Convert DN to surface reflectance in place
        dst *= m["scales"][0]
        dst += m["offsets"][0]

        output[name] = dst

        output_metadata[name] = {
            **m,
            "transform": dst_transform,
            "crs": dst_crs,
            "resolution": (target_res, target_res),
            "shape": (height, width),
            "dtype": ("float32",),
            "nodata": np.nan,
            "scales": (1.0,),
            "offsets": (0.0,)
        }

        print(
            f"{name:10s} "
            f"{str(arr.shape):22s} -> "
            f"{str(dst.shape):18s} "
            f"{dst.nbytes / 1024**2:.2f} MiB"
        )

    return output, output_metadata

def apply_s2_cloud_mask(
    arrays,
    metadata,
    scl,
    scl_meta,
    invalid_classes=(0, 1, 3, 8, 9, 10, 11)
):
    """
    Apply SCL cloud mask to native-resolution bands in place.
    """

    cloud_mask = np.isin(
        scl,
        invalid_classes
    ).astype(np.uint8)

    mask_cache = {}

    for name, arr in arrays.items():

        m = metadata[name]

        # Reuse masks for bands sharing the same grid
        grid_key = (
            m["shape"],
            m["transform"],
            m["crs"]
        )

        if grid_key not in mask_cache:

            dst_mask = np.ones(
                m["shape"],
                dtype=np.uint8
            )

            reproject(
                source=cloud_mask,
                destination=dst_mask,

                src_transform=scl_meta["transform"],
                src_crs=scl_meta["crs"],

                dst_transform=m["transform"],
                dst_crs=m["crs"],
                dst_nodata=1,

                resampling=Resampling.nearest,
                num_threads=4
            )

            mask_cache[grid_key] = dst_mask.astype(bool)

        mask = mask_cache[grid_key]

        # Set invalid pixels to native NoData
        nodata = m["nodata"]

        if nodata is None:
            raise ValueError(f"{name} has no NoData value.")

        arr[:, mask] = nodata

        print(
            f"{name:10s} "
            f"Masked: {mask.mean() * 100:.2f}%"
        )

    return arrays, metadata

def calculate_ndvi(nir, red):
    denominator = nir + red

    ndvi = np.full(
        nir.shape,
        np.nan,
        dtype=np.float32
    )

    np.divide(
        nir - red,
        denominator,
        out=ndvi,
        where=(
            np.isfinite(nir) &
            np.isfinite(red) &
            (denominator != 0)
        )
    )

    return ndvi

def get_cube(item):
    band_map = {
        "B11": "swir16",
        "B12": "swir22",
        "B2": "blue",
        "B3": "green",
        "B4": "red",
        "B8": "nir"
    }

    band_order = [
        "swir16",  # B11
        "swir22",  # B12
        "blue",    # B2
        "green",   # B3
        "red",     # B4
        "nir"      # B8
    ]

    arrays, metadata = load_s2_scene(item,bands=list(band_map.values()))
    scl = arrays["scl"][0]
    arrays, metadata = load_s2_scene(
        item,
        bands=band_order
    )
    scl_arrays, scl_metadata = load_s2_scene(
        item,
        bands=["scl"]
    )

    arrays, metadata = apply_s2_cloud_mask(
        arrays,
        metadata,
        scl_arrays["scl"][0],
        scl_metadata["scl"],
        invalid_classes=[0, 1, 3, 8, 9, 10, 11]
    )
    del scl_arrays, scl_metadata
    gc.collect()
    arrays_30m, metadata_30m = resample_s2_scene(
        arrays,
        metadata,
        target_res=30,
        shift_x=0,
        shift_y=0
    )
    del arrays, metadata
    gc.collect()
    cube = np.stack(
        [arrays_30m[b] for b in band_order],
        axis=0
    )
    del arrays_30m
    gc.collect()
    return cube

def mask_nvdi(cube,ndvi_threshold):
    ndvi = calculate_ndvi(cube[5], cube[4])
    ndvi_mask = (ndvi > ndvi_threshold) | ~np.isfinite(ndvi)
    cube[:, ndvi_mask] = np.nan 
    return cube