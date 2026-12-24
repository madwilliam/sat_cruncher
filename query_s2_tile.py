import json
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


# Equivalent to --no-sign-request
s3 = boto3.client(
    "s3",
    region_name=REGION,
    config=Config(
        signature_version=UNSIGNED,
        max_pool_connections=WORKERS
    )
)


prefix = f"tiles/{int(TILE[:2])}/{TILE[2]}/{TILE[3:]}/{YEAR}/"

paginator = s3.get_paginator("list_objects_v2")

scenes = defaultdict(list)


# List every object under the tile/year prefix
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

        scenes[scene_prefix].append(obj)


print(f"Total acquisitions: {len(scenes)}")


def get_scene_info(scene):

    scene_prefix, objects = scene

    # Read tile metadata
    try:
        response = s3.get_object(
            Bucket=BUCKET,
            Key=scene_prefix + "tileInfo.json"
        )

        with response["Body"] as body:
            metadata = json.loads(body.read())

    except Exception as e:
        tqdm.write(f"{scene_prefix}: {e}")
        metadata = {}

    # Include JP2 imagery only
    assets = [
        obj for obj in objects
        if obj["Key"].lower().endswith(".jp2")
    ]

    # Object sizes already available from S3 listing
    total_bytes = sum(obj["Size"] for obj in assets)

    return {
        "id": metadata.get("productName", scene_prefix),
        "datetime": metadata.get("timestamp"),
        "cloud_cover": metadata.get("cloudyPixelPercentage"),
        "files": len(assets),
        "size_bytes": total_bytes,
        "size_MB": total_bytes / 1e6,
        "size_GB": total_bytes / 1e9,
        "complete": bool(assets) and bool(metadata),
        "s3_path": f"s3://{BUCKET}/{scene_prefix}"
    }


with ThreadPoolExecutor(max_workers=WORKERS) as executor:

    results = list(
        tqdm(
            executor.map(get_scene_info, scenes.items()),
            total=len(scenes),
            desc="Getting scene metadata"
        )
    )


df = pd.DataFrame(results)

if not df.empty:

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        utc=True,
        errors="coerce"
    )

    df["cloud_cover"] = pd.to_numeric(
        df["cloud_cover"],
        errors="coerce"
    )

    df = df[
        df["cloud_cover"] <= MAX_CLOUD_COVER
    ].sort_values("datetime").reset_index(drop=True)


if not df.empty:

    print(df[
        [
            "datetime",
            "id",
            "cloud_cover",
            "files",
            "size_MB",
            "complete"
        ]
    ].to_string(index=False))

    total_bytes = df["size_bytes"].sum()

    print("\n" + "=" * 60)
    print(f"Tile:           {TILE}")
    print(f"Year:           {YEAR}")
    print(f"Total scenes:   {len(df)}")
    print(f"Total files:    {df['files'].sum()}")
    print(f"Total size:     {total_bytes / 1e9:.3f} GB")
    print(f"Total size:     {total_bytes / 1024**3:.3f} GiB")
    print(f"Average scene:  {df['size_MB'].mean():.2f} MB")

    df.to_csv(
        f"S2_{TILE}_{YEAR}_inventory.csv",
        index=False
    )

else:
    print("No L2A acquisitions found.")