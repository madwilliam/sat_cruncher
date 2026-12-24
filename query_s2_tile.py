import json
import xml.etree.ElementTree as ET
import pandas as pd
import boto3

from collections import defaultdict
from botocore import UNSIGNED
from botocore.config import Config
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm


TILE = "28PDS"
YEAR = 2017
WORKERS = 4
MAX_CLOUD_COVER = 100

BUCKET = "sentinel-s2-l2a"
REGION = "eu-central-1"

s3 = boto3.client(
    "s3",
    region_name=REGION,
    config=Config(
        signature_version=UNSIGNED,
        max_pool_connections=WORKERS
    )
)


def get_scene_cloud_cover(scene_prefix):
    """Read actual tile-level cloud cover from metadata.xml."""
    response = s3.get_object(
        Bucket=BUCKET,
        Key=scene_prefix + "metadata.xml"
    )
    with response["Body"] as body:
        root = ET.fromstring(body.read())

    for elem in root.iter():
        if elem.tag.rsplit("}", 1)[-1] == "CLOUDY_PIXEL_PERCENTAGE":
            value = float(elem.text)
            if not 0 <= value <= 100:
                raise ValueError(f"Invalid cloud percentage: {value}")
            return value

    raise ValueError("CLOUDY_PIXEL_PERCENTAGE missing from tile metadata.xml")


def get_scene_info(scene):
    scene_prefix, objects = scene

    # JSON remains useful for acquisition ID and timestamp.
    try:
        response = s3.get_object(
            Bucket=BUCKET,
            Key=scene_prefix + "tileInfo.json"
        )
        with response["Body"] as body:
            metadata = json.loads(body.read())
    except Exception as e:
        tqdm.write(f"{scene_prefix} tileInfo.json: {e}")
        metadata = {}

    # Do not use the unreliable cloudyPixelPercentage from tileInfo.json.
    # Do not substitute zero for an unknown cloud percentage.
    try:
        cloud_cover = get_scene_cloud_cover(scene_prefix)
    except Exception as e:
        tqdm.write(f"{scene_prefix} metadata.xml: {e}")
        cloud_cover = None

    # Retain the original inventory scope: all JP2 imagery.
    assets = [
        obj for obj in objects
        if obj["Key"].lower().endswith(".jp2")
    ]
    total_bytes = sum(obj["Size"] for obj in assets)

    return {
        "id": metadata.get("productName", scene_prefix),
        "datetime": metadata.get("timestamp"),
        "cloud_cover": cloud_cover,
        "files": len(assets),
        "size_bytes": total_bytes,
        "size_MB": total_bytes / 1e6,
        "size_GB": total_bytes / 1e9,
        "complete": bool(assets) and bool(metadata) and cloud_cover is not None,
        "s3_path": f"s3://{BUCKET}/{scene_prefix}"
    }


def main():
    prefix = f"tiles/{int(TILE[:2])}/{TILE[2]}/{TILE[3:]}/{YEAR}/"
    paginator = s3.get_paginator("list_objects_v2")
    scenes = defaultdict(list)

    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            parts = key.split("/")
            if len(parts) < 9:
                continue
            scene_prefix = "/".join(parts[:8]) + "/"
            scenes[scene_prefix].append(obj)

    print(f"Total scene folders: {len(scenes)}")

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        results = list(tqdm(
            executor.map(get_scene_info, scenes.items()),
            total=len(scenes),
            desc="Getting scene metadata"
        ))

    df = pd.DataFrame(results)
    if df.empty:
        print("No L2A acquisitions found.")
        return

    df["datetime"] = pd.to_datetime(
        df["datetime"], utc=True, errors="coerce"
    )
    df["cloud_cover"] = pd.to_numeric(
        df["cloud_cover"], errors="coerce"
    )

    unknown = df["cloud_cover"].isna().sum()
    if unknown:
        print(f"WARNING: {unknown} scene folders have unknown cloud cover; excluded.")

    # Preserve the original <= threshold semantics, including 100% if set to 100.
    df = df[df["cloud_cover"] <= MAX_CLOUD_COVER].sort_values(
        "datetime"
    ).reset_index(drop=True)

    if df.empty:
        print("No L2A acquisitions found matching the cloud threshold.")
        return

    print(df[[
        "datetime", "id", "cloud_cover", "files", "size_MB", "complete"
    ]].to_string(index=False))

    total_bytes = df["size_bytes"].sum()

    print("\n" + "=" * 60)
    print(f"Tile:                   {TILE}")
    print(f"Year:                   {YEAR}")
    print(f"Total scenes:           {len(df)}")
    print(f"Distinct timestamps:    {df['datetime'].nunique()}")
    print(f"Total files:            {df['files'].sum()}")
    print(f"Total size:             {total_bytes / 1e9:.3f} GB")
    print(f"Total size:             {total_bytes / 1024**3:.3f} GiB")
    print(f"Average scene:          {df['size_MB'].mean():.2f} MB")

    df.to_csv(f"S2_{TILE}_{YEAR}_inventory.csv", index=False)


if __name__ == "__main__":
    main()