# sat_cruncher

## Landsat 8 Collection 2 Level-2

Configure AWS credentials for the [USGS Requester Pays bucket](https://www.usgs.gov/landsat-missions/landsat-commercial-cloud-data-access).
Listing and downloading data can incur AWS charges.

```python
from util.aws_util import get_l8_tile_annual_average

mean = get_l8_tile_annual_average(
    tile=(1, 62),  # WRS-2 path and row, also accepted as "001062"
    year=2020,
    max_cloud_cover=20,
)
```

The output is a float32 array shaped (bands, height, width). The default order
is SR_B2, SR_B3, SR_B4, SR_B5, SR_B6. Pass an ordered subset of SR_B1 through
SR_B7 with e.g. `bands=["SR_B7", "SR_B4"]`.

Both Tier 1 and Tier 2 LC08 L2SP and L2SR scenes at or below the cloud
percentage limit are eligible. The earliest eligible scene defines the 30 m
grid and extent. Later scenes use nearest-neighbor alignment. Invalid pixels
are excluded per band and pixels without observations are NaN.

[USGS quality flags](https://www.usgs.gov/landsat-missions/landsat-collection-2-quality-assessment-bands)
exclude fill, dilated cloud, cirrus, cloud, cloud shadow, snow, terrain occlusion
and per-band saturation. There is no NDVI filter. The
[surface reflectance conversion](https://www.usgs.gov/faqs/how-do-i-use-a-scale-factor-landsat-level-2-science-products)
is DN × 0.0000275 − 0.2.

For individual scenes, pass an item from
`get_l8_scan_list_by_tile_year_and_cloud_cover` to `get_l8_cube_cloud_masked_30m`.

## Batch processing

Run `python test.py` from the repository root to process Sentinel-2 and
then Landsat 8 (AWS Requester Pays). Defaults in `main()` use the area in
`/scratch/几内亚-s.gpkg`, year 2019 and up to 40% cloud cover. The 0.3 NDVI
threshold applies only to Sentinel-2. The script saves one annual mean
per tile under `/data`, skips existing files and reports tiles with no scenes.
Run offline tests with `python -m unittest discover -s test`.

## Sentinel-1 scene processing

After the optical batches, `test.py` searches the
[Planetary Computer Sentinel-1 RTC collection](https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc)
for dual-polarization scenes intersecting the AOI within each frame.
Set `PC_SDK_SUBSCRIPTION_KEY` in the environment for imagery access.
The catalog contains Copernicus Sentinel data processed by Catalyst
and hosted by Microsoft under CC BY 4.0.

Each unique scene is saved to `<output_dir>/s1/<year>/<scene_id>.tif`.
These are full-scene, two-band float32 GeoTIFFs in VV, VH order. Each
output pixel averages valid 10 m samples from a 3 × 3 block on that
scene's projected grid. NoData, masked and non-finite samples are
excluded. Empty cells are NaN. Cloudy observations are retained and no
NDVI filter is applied. Existing scene files are skipped on restart.

## Tile output formats

Use the same flags with `test.py` for all three sensors or with `single_tile.py`.

| Command | Saved files |
| --- | --- |
| `python test.py` or `python test.py --geotiff` | GeoTIFF only (default) |
| `python test.py --npy` | NumPy only |
| `python test.py --geotiff --npy` | Both |

The Python entry points accept `save_geotiff=True` and `save_npy=False`.
Both formats store float32 data in band, row, column order with NaN for
NoData. Only GeoTIFF stores the CRS, transform and band descriptions.
Outputs are per scene for S1 and per annual tile for S2 and L8.

Reruns preserve existing files. A missing NumPy file can be generated from
an existing GeoTIFF. A missing GeoTIFF requires processing the source data
again to recover georeferencing. NumPy-only runs use a temporary raster
when no GeoTIFF is available.
