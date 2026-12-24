import pandas as pd
import boto3
import requests

from pystac_client import Client
from botocore import UNSIGNED
from botocore.config import Config
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse, unquote
from tqdm import tqdm

TILE = "28PDS"
YEAR = 2017
WORKERS = 4

catalog = Client.open(
    "https://earth-search.aws.element84.com/v1"
)

s3 = boto3.client(
    "s3",
    region_name="us-west-2",
    config=Config(
        signature_version=UNSIGNED,
        max_pool_connections=WORKERS
    )
)

# Search both L2A collections for historical coverage
scenes = {}

for collection in [
    "sentinel-2-c1-l2a",
    "sentinel-2-l2a"
]:
    search = catalog.search(
        collections=[collection],
        datetime=f"{YEAR}-01-01/{YEAR}-12-31",
        query={
            "grid:code": {"eq": f"MGRS-{TILE}"}
        },
        max_items=None
    )

    items = list(search.items())

    print(f"{collection}: {len(items)} items")

    for item in items:
        key = (
            item.properties.get("platform"),
            item.datetime
        )

        # Prefer Collection 1 for duplicate acquisitions
        scenes.setdefault(key, item)

items = sorted(
    scenes.values(),
    key=lambda x: x.datetime
)

print(f"\nTotal acquisitions: {len(items)}")


def get_file_size(asset):
    """Get object size without downloading imagery."""

    if asset.extra_fields.get("file:size") is not None:
        return int(asset.extra_fields["file:size"])

    url = urlparse(asset.href)

    if url.scheme == "s3":
        response = s3.head_object(
            Bucket=url.netloc,
            Key=unquote(url.path.lstrip("/"))
        )
        return response["ContentLength"]

    response = requests.head(
        asset.href,
        allow_redirects=True,
        timeout=30
    )
    response.raise_for_status()

    return int(response.headers["Content-Length"])


def get_scene_info(item):

    # Include GeoTIFFs only; exclude duplicate JP2 assets
    assets = {
        name: asset
        for name, asset in item.assets.items()
        if urlparse(asset.href).path.lower().endswith(
            (".tif", ".tiff")
        )
    }

    total_bytes = 0
    failed_assets = []

    for name, asset in assets.items():
        try:
            total_bytes += get_file_size(asset)
        except Exception as e:
            failed_assets.append(name)
            tqdm.write(f"{item.id} {name}: {e}")

    return {
        "id": item.id,
        "datetime": item.datetime,
        "platform": item.properties.get("platform"),
        "collection": item.collection_id,
        "cloud_cover": item.properties.get("eo:cloud_cover"),
        "files": len(assets),
        "size_bytes": total_bytes,
        "size_MB": total_bytes / 1e6,
        "size_GB": total_bytes / 1e9,
        "complete": bool(assets) and not failed_assets,
        "failed_assets": ",".join(failed_assets)
    }


with ThreadPoolExecutor(max_workers=WORKERS) as executor:
    results = list(
        tqdm(
            executor.map(get_scene_info, items),
            total=len(items),
            desc="Getting scene sizes"
        )
    )

df = pd.DataFrame(results)

if not df.empty:

    df = df.sort_values("datetime").reset_index(drop=True)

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

    if not df["complete"].all():
        print("WARNING: Total size is incomplete.")

    df.to_csv(
        f"/data/S2_{TILE}_{YEAR}_inventory.csv",
        index=False
    )

else:
    print("No L2A acquisitions found.")