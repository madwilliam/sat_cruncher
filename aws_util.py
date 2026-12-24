from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from functools import lru_cache
import xml.etree.ElementTree as ET
from tqdm import tqdm
import json
import re
import gc

import boto3
from botocore import UNSIGNED
from botocore.config import Config

import rasterio
import numpy as np
from affine import Affine
from rasterio.transform import array_bounds
from rasterio.warp import reproject, Resampling


BUCKET = "sentinel-s2-l2a"
REGION = "eu-central-1"
WORKERS = 4

s3 = boto3.client(
    "s3",
    region_name=REGION,
    config=Config(
        signature_version=UNSIGNED,
        max_pool_connections=WORKERS
    )
)

# Native resolution asset paths
BAND_PATHS = {
    "swir16": "R20m/B11.jp2",
    "swir22": "R20m/B12.jp2",
    "blue": "R10m/B02.jp2",
    "green": "R10m/B03.jp2",
    "red": "R10m/B04.jp2",
    "nir": "R10m/B08.jp2",
    "coastal": "R60m/B01.jp2",
    "rededge1": "R20m/B05.jp2",
    "rededge2": "R20m/B06.jp2",
    "rededge3": "R20m/B07.jp2",
    "nir08": "R20m/B8A.jp2",
    "water_vapor": "R60m/B09.jp2",
    "scl": "R20m/SCL.jp2"
}


BAND_ORDER = [
    "swir16",
    "swir22",
    "blue",
    "green",
    "red",
    "nir"
]


# Sentinel-2 metadata band IDs
BAND_IDS = {
    "coastal": 0,
    "rededge1": 4,
    "rededge2": 5,
    "rededge3": 6,
    "nir08": 8,
    "water_vapor": 9,
    "blue": 1,
    "green": 2,
    "red": 3,
    "nir": 7,
    "swir16": 11,
    "swir22": 12
}


_BAND_CODES = {
    Path(BAND_PATHS[name]).stem: name for name in BAND_IDS
}


def _band_order(bands):
    if bands is None:
        return BAND_ORDER.copy()
    if isinstance(bands, str):
        bands = [bands]
    names = [_BAND_CODES.get(b.upper(), b) for b in bands]
    if not names or len(set(names)) != len(names):
        raise ValueError("Select at least one band and avoid duplicates")
    for name in names:
        if name not in BAND_IDS:
            raise ValueError(f"Unknown Sentinel-2 L2A spectral band: {name}")
    return names


def _required_bands(names, ndvi_threshold):
    if ndvi_threshold is None:
        return names
    return list(dict.fromkeys([*names, "red", "nir"]))


def read_s3_object(key):
    """Read a small S3 object into memory."""

    response = s3.get_object(
        Bucket=BUCKET,
        Key=key
    )

    with response["Body"] as body:
        return body.read()


def get_scene_cloud_cover(scene_prefix):
    """Read tile-level cloud percentage from the original XML metadata."""
    key = scene_prefix.rstrip("/") + "/metadata.xml"
    root = ET.fromstring(read_s3_object(key))

    for elem in root.iter():
        if elem.tag.rsplit("}", 1)[-1] == "CLOUDY_PIXEL_PERCENTAGE":
            value = float(elem.text)
            if not 0 <= value <= 100:
                raise ValueError(f"Invalid cloud percentage: {value}")
            return value

    raise ValueError(f"Missing CLOUDY_PIXEL_PERCENTAGE: {key}")


def get_s2_scan_list_by_tile_year_and_cloud_cover(
    tile,
    year,
    max_cloud_cover,
    bands=None,
    ndvi_threshold=None
):
    """
    Discover Sentinel-2 L2A acquisitions directly on S3.
    Require selected bands plus SCL and, for NDVI masking, red and NIR.
    """
    required = _required_bands(_band_order(bands), ndvi_threshold)

    prefix = (
        f"tiles/{int(tile[:2])}/"
        f"{tile[2]}/{tile[3:]}/{year}/"
    )

    paginator = s3.get_paginator("list_objects_v2")

    scenes = defaultdict(set)

    for page in paginator.paginate(
        Bucket=BUCKET,
        Prefix=prefix
    ):
        for obj in page.get("Contents", []):

            key = obj["Key"]
            parts = key.split("/")

            if len(parts) < 9:
                continue

            scene_prefix = "/".join(parts[:8]) + "/"

            scenes[scene_prefix].add(key)

    print(f"Total acquisitions found: {len(scenes)}")

    def process_scene(scene):

        scene_prefix, keys = scene

        metadata_key = scene_prefix + "tileInfo.json"

        if metadata_key not in keys:
            print(f"Missing metadata: {scene_prefix}")
            return None

        info = json.loads(read_s3_object(metadata_key))

        try:
            cloud_cover = get_scene_cloud_cover(scene_prefix)
        except Exception as e:
            print(f"Skipping {scene_prefix}: cloud metadata unavailable: {e}")
            return None

        # Match query_s2_tile.py: include scenes at the threshold.
        if cloud_cover > max_cloud_cover:
            return None

        assets = {
            name: scene_prefix + BAND_PATHS[name]
            for name in [*required, "scl"]
        }

        missing = [
            name
            for name, key in assets.items()
            if key not in keys
        ]

        if missing:
            print(f"Skipping {scene_prefix}: missing {missing}")
            return None

        timestamp = datetime.fromisoformat(
            info["timestamp"].replace("Z", "+00:00")
        )

        return SimpleNamespace(
            id=info.get("productName", scene_prefix),
            datetime=timestamp,
            prefix=scene_prefix,
            product_path=info["productPath"],
            cloud_cover=float(cloud_cover),
            properties={
                "eo:cloud_cover": float(cloud_cover)
            },
            assets=assets,
            jp2_keys=sorted(
                key for key in keys
                if key.lower().endswith(".jp2")
            )
        )

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        items = list(
            executor.map(process_scene, scenes.items())
        )

    items = [
        item for item in items
        if item is not None
    ]

    items.sort(key=lambda x: x.datetime)

    print(f"Valid acquisitions: {len(items)}")

    return items


def download_item(item, out_dir):
    """
    Download all JP2 imagery in one acquisition.

    Preserve native resolution subdirectories.
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for key in item.jp2_keys:

        relative_path = key.removeprefix(item.prefix)

        dst = out_dir / relative_path

        dst.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        s3.download_file(
            BUCKET,
            key,
            str(dst)
        )

    print(f"Downloaded {item.id} to {out_dir}")


@lru_cache(maxsize=128)
def get_s2_radiometry(product_path):
    """
    Read reflectance quantification and additive offsets
    from Sentinel-2 L2A product metadata.
    """

    key = product_path.rstrip("/") + "/metadata.xml"

    root = ET.fromstring(read_s3_object(key))

    elements = {}

    for elem in root.iter():

        name = elem.tag.split("}")[-1]

        elements.setdefault(name, []).append(elem)

    quantification = None

    for name in (
        "BOA_QUANTIFICATION_VALUE",
        "L2A_BOA_QUANTIFICATION_VALUE",
        "QUANTIFICATION_VALUE"
    ):
        if name in elements:
            quantification = float(elements[name][0].text)
            break

    if quantification is None or quantification <= 0:
        raise ValueError(
            f"Invalid quantification value: {product_path}"
        )

    offsets = {}

    for elem in elements.get("BOA_ADD_OFFSET", []):

        band_id = int(elem.attrib["band_id"])

        offsets[band_id] = float(elem.text)

    # Obtain processing baseline
    baseline = None

    if "PROCESSING_BASELINE" in elements:
        baseline = float(
            elements["PROCESSING_BASELINE"][0].text
        )

    else:
        match = re.search(r"_N(\d{4})_", product_path)

        if match:
            baseline = int(match.group(1)) / 100

    if not offsets:

        if baseline is None or baseline >= 4.0:
            raise ValueError(
                f"Missing BOA offsets: {product_path}"
            )

        # Older products have no additive offset
        offsets = {
            band_id: 0.0
            for band_id in BAND_IDS.values()
        }

    return quantification, offsets


def load_s2_scene(item, bands=None, verbose=True):
    """
    Load selected Sentinel-2 native JP2 bands into memory.

    Temporary JP2 files are deleted immediately after reading.
    """

    if bands is None:
        bands = list(item.assets)
    else:
        if isinstance(bands, str):
            bands = [bands]
        bands = [_BAND_CODES.get(b.upper(), b) for b in bands]

    arrays = {}
    metadata = {}

    spectral_bands = [
        name for name in bands
        if name in BAND_IDS
    ]

    if spectral_bands:
        quantification, offsets = get_s2_radiometry(
            item.product_path
        )

    with TemporaryDirectory() as tmp_dir:

        for name in bands:

            key = item.assets.get(name)
            if key is None:
                # Discovery also records JP2 files outside the original selection.
                if name not in BAND_PATHS or not hasattr(item, "prefix"):
                    raise KeyError(f"Unknown band: {name}")
                key = item.prefix + BAND_PATHS[name]
                if key not in getattr(item, "jp2_keys", ()):
                    raise KeyError(f"Missing band: {name}")

            local_path = Path(tmp_dir) / f"{name}.jp2"

            s3.download_file(
                BUCKET,
                key,
                str(local_path)
            )

            with rasterio.open(local_path) as src:

                arrays[name] = src.read(1)[None, ...]

                if src.crs is None:
                    raise ValueError(
                        f"Missing CRS: {key}"
                    )

                # Spectral bands: raw DN to reflectance
                if name in BAND_IDS:

                    band_id = BAND_IDS[name]

                    if band_id not in offsets:
                        raise ValueError(
                            f"Missing offset for {name}"
                        )

                    scale = 1.0 / quantification

                    offset = (
                        offsets[band_id] / quantification
                    )

                else:
                    # SCL is categorical
                    scale = 1.0
                    offset = 0.0

                metadata[name] = {
                    "crs": src.crs,
                    "transform": src.transform,
                    "resolution": src.res,
                    "nodata": 0,
                    "shape": src.shape,
                    "dtype": src.dtypes,
                    "scales": (scale,),
                    "offsets": (offset,)
                }

            local_path.unlink()

            if verbose:
                print(
                    f"{name:15s} "
                    f"{str(arrays[name].shape):22s} "
                    f"{arrays[name].nbytes / 1e6:.2f} MB"
                )

    if verbose:

        total_mb = sum(
            arr.nbytes for arr in arrays.values()
        ) / 1e6

        print(f"\nScene: {item.id}")
        print(f"Total memory: {total_mb:.2f} MB")

    return arrays, metadata


def resample_s2_scene(
    arrays,
    metadata,
    target_res=30,
    shift_x=0,
    shift_y=0,
    convert_to_reflectance=True
):
    """
    Average valid native-resolution DN into a float32 common grid.
    If convert_to_reflectance=False, retain the original scale/offset
    in the metadata for a later in-place reflectance conversion.
    """

    output = {}
    output_metadata = {}

    ref = next(iter(metadata.values()))

    xmin, ymin, xmax, ymax = array_bounds(
        *ref["shape"],
        ref["transform"]
    )

    width = int(
        np.ceil((xmax - xmin) / target_res)
    )

    height = int(
        np.ceil((ymax - ymin) / target_res)
    )

    dst_crs = ref["crs"]

    dst_transform = Affine(
        target_res,
        0,
        xmin + shift_x,
        0,
        -target_res,
        ymax + shift_y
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
            num_threads=WORKERS
        )

        # Preserve fractional DN averages and NaN NoData in float32.
        output[name] = dst

        output_metadata[name] = {
            **m,
            "transform": dst_transform,
            "crs": dst_crs,
            "resolution": (target_res, target_res),
            "shape": (height, width),
            "dtype": ("float32",),
            "nodata": np.nan,
            "scales": m["scales"],
            "offsets": m["offsets"]
        }

        print(
            f"{name:10s} "
            f"{str(arr.shape):22s} -> "
            f"{str(dst.shape):18s} "
            f"{dst.nbytes / 1024**2:.2f} MiB"
        )

    if convert_to_reflectance:
        convert_s2_dn_to_reflectance(output, output_metadata)

    return output, output_metadata


def convert_s2_dn_to_reflectance(arrays, metadata):
    """
    Convert averaged float32 DN to surface reflectance in place.

    The arrays must already have been downsampled with NoData excluded
    and encoded as NaN. Reset scales/offsets after conversion so they
    cannot accidentally be applied twice.
    """
    for name, arr in arrays.items():
        if name not in BAND_IDS:
            continue

        if arr.dtype != np.float32:
            raise TypeError(f"{name}: expected downsampled float32 DN.")

        m = metadata[name]
        arr *= m["scales"][0]
        arr += m["offsets"][0]

        m["scales"] = (1.0,)
        m["offsets"] = (0.0,)

    return arrays, metadata
def apply_s2_cloud_mask(
    arrays,
    metadata,
    scl,
    scl_meta,
    invalid_classes=(0, 1, 3, 8, 9, 10, 11)
):

    cloud_mask = np.isin(
        scl,
        invalid_classes
    ).astype(np.uint8)

    print(f"Original SCL masked: {cloud_mask.mean() * 100:.2f}%")

    mask_cache = {}

    for name, arr in arrays.items():

        m = metadata[name]

        grid_key = (
            m["shape"],
            m["transform"],
            m["crs"]
        )

        if grid_key not in mask_cache:

            dst_mask = np.full(
                m["shape"],
                255,
                dtype=np.uint8
            )

            reproject(
                source=cloud_mask,
                destination=dst_mask,

                src_transform=scl_meta["transform"],
                src_crs=scl_meta["crs"],
                src_nodata=None,

                dst_transform=m["transform"],
                dst_crs=m["crs"],
                dst_nodata=255,

                resampling=Resampling.nearest,
                num_threads=WORKERS
            )

            # Mask both cloudy pixels and uncovered pixels
            mask_cache[grid_key] = dst_mask != 0

        mask = mask_cache[grid_key]

        arr[:, mask] = 0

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
            np.isfinite(nir)
            & np.isfinite(red)
            & (denominator != 0)
        )
    )

    return ndvi


def get_cube_cloud_masked_30m(
    item,
    shift_x=0,
    shift_y=0,
    ndvi_threshold=None,
    bands=None,
    mask_bigger=True
):
    """
    Return a cloud-masked Sentinel-2 float32 reflectance cube.

    Processing order:
    native uint16 DN -> native SCL mask -> float32 DN at 30 m
    -> surface reflectance -> optional 30 m NDVI masking.

    ndvi_threshold=None disables vegetation masking.
    Shape: (len(bands), H, W). Accepts band names or codes in output order.
    Default order: B11, B12, B02, B03, B04, B08
    """

    names = _band_order(bands)
    required = _required_bands(names, ndvi_threshold)
    arrays, metadata = load_s2_scene(
        item,
        bands=required + ["scl"]
    )

    scl = arrays.pop("scl")[0]
    scl_meta = metadata.pop("scl")

    arrays, metadata = apply_s2_cloud_mask(
        arrays,
        metadata,
        scl,
        scl_meta
    )

    del scl, scl_meta
    gc.collect()

    arrays_30m, metadata_30m = resample_s2_scene(
        arrays,
        metadata,
        target_res=30,
        shift_x=shift_x,
        shift_y=shift_y,
        convert_to_reflectance=False
    )

    # Release native-resolution uint16 arrays before conversion.
    del arrays, metadata
    gc.collect()

    arrays_30m, metadata_30m = convert_s2_dn_to_reflectance(
        arrays_30m, metadata_30m
    )

    cube = np.stack(
        [arrays_30m[b] for b in names],
        axis=0
    )

    if ndvi_threshold is not None:
        _mask_ndvi(cube, arrays_30m["nir"], arrays_30m["red"],
                   ndvi_threshold, mask_bigger)

    del arrays_30m
    gc.collect()
    return cube


def mask_ndvi(cube, ndvi_threshold, mask_bigger=True, bands=None):
    """Mask in place using the supplied cube order, which must include B04 and B08."""
    names = _band_order(bands)
    return _mask_ndvi(cube, cube[names.index("nir")], cube[names.index("red")],
                      ndvi_threshold, mask_bigger)


def _mask_ndvi(cube, nir, red, ndvi_threshold, mask_bigger):
    block_rows = 256

    for y in range(0, cube.shape[1], block_rows):

        block = cube[:, y:y + block_rows, :]

        ndvi = calculate_ndvi(
            nir[y:y + block_rows],
            red[y:y + block_rows]
        )

        if mask_bigger:
            ndvi_mask = ndvi > ndvi_threshold
        else:
            ndvi_mask = ndvi < ndvi_threshold

        ndvi_mask |= ~np.isfinite(ndvi)

        np.copyto(
            block,
            np.nan,
            where=ndvi_mask[None, :, :]
        )

    return cube


def get_tile_annual_average_by_year_nvdi_and_cloud_masked(
    tile,
    year,
    ndvi_threshold,
    max_cloud_cover,
    mask_bigger=True,
    bands=None
):
    """Average selected bands in order, e.g. bands=["B05", "B8A"]."""
    bands = _band_order(bands)
    items = get_s2_scan_list_by_tile_year_and_cloud_cover(
        tile=tile,
        year=year,
        max_cloud_cover=max_cloud_cover,
        bands=bands,
        ndvi_threshold=ndvi_threshold
    )

    print(f"Working on tile {tile} for {len(items)} scans")

    if not items:
        raise ValueError("No valid acquisitions found.")

    mean = None
    count = None

    count_dtype = (
        np.uint8 if len(items) <= 255
        else np.uint16 if len(items) <= 65535
        else np.uint32
    )

    block_rows = 256

    for item in tqdm(items):

        cube = get_cube_cloud_masked_30m(
            item,
            bands=bands,
            ndvi_threshold=ndvi_threshold,
            mask_bigger=mask_bigger
        )

        if mean is None:
            mean = np.zeros(cube.shape, dtype=np.float32)
            count = np.zeros(cube.shape, dtype=count_dtype)

        for y in range(0, cube.shape[1], block_rows):

            sl = np.s_[:, y:y + block_rows, :]
            valid = np.isfinite(cube[sl])

            np.add(
                mean[sl],
                cube[sl],
                out=mean[sl],
                where=valid
            )

            np.add(
                count[sl],
                valid,
                out=count[sl]
            )

        del cube, valid
        gc.collect()

    # Convert accumulated reflectance sums to annual means
    for y in range(0, mean.shape[1], block_rows):

        sl = np.s_[:, y:y + block_rows, :]
        valid = count[sl] > 0

        np.divide(
            mean[sl],
            count[sl],
            out=mean[sl],
            where=valid
        )

        mean[sl][~valid] = np.nan

    del count, valid
    gc.collect()

    return mean
