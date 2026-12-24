import io
import os
from pathlib import Path
import geopandas as gpd
import requests

s1_save_path = "/scratch/s1_grid.parquet"
s2_save_path = "/scratch/s2_grid.parquet"
l8_save_path = "/scratch/ls8_grid.parquet"


def load_grids():
    if not os.path.exists(s1_save_path):
        url = (
            "https://raw.githubusercontent.com/"
            "ACCESS-Cloud-Based-InSAR/DockerizedTopsApp/"
            "dev/isce2_topsapp/data/"
            "s1_frames_latitude_aligned.geojson.zip"
        )
        s1 = gpd.read_file(url).to_crs("EPSG:4326")
        s1.to_parquet(s1_save_path)
    else:
        s1 = gpd.read_parquet(s1_save_path)

    if not os.path.exists(s2_save_path):
        # Sentinel-2 MGRS grid
        s2_url = (
            "https://raw.githubusercontent.com/maawoo/"
            "sentinel-2-grid-geoparquet/main/sentinel-2-grid.parquet"
        )
        r = requests.get(s2_url, timeout=120)
        r.raise_for_status()
        s2 = gpd.read_parquet(io.BytesIO(r.content)).to_crs("EPSG:4326")
        s2.to_parquet(s2_save_path)
    else:
        s2 = gpd.read_parquet(s2_save_path)

    return s1, s2, load_l8_grid()


def load_l8_grid():
    if not os.path.exists(l8_save_path):
        # Landsat WRS-2 descending grid (daytime)
        ls_url = (
            "https://d9-wret.s3.us-west-2.amazonaws.com/"
            "assets/palladium/production/s3fs-public/"
            "atoms/files/WRS2_descending.zip"
        )
        zip_path = Path("/scratch/WRS2_descending.zip")
        if not zip_path.exists():
            r = requests.get(ls_url, timeout=120)
            r.raise_for_status()
            zip_path.write_bytes(r.content)

        ls = gpd.read_file(f"zip://{zip_path.resolve()}").to_crs("EPSG:4326")
        ls.to_parquet(l8_save_path)
    else:
        ls = gpd.read_parquet(l8_save_path)

    return ls


def best_l8_tile(gpkg_path, grid):
    """Return the WRS-2 path/row with the largest positive AOI overlap."""
    area = gpd.read_file(gpkg_path).to_crs(grid.crs).geometry.union_all()
    candidates = grid[grid.intersects(area)].copy()
    candidates.geometry = candidates.intersection(area)
    overlap = candidates.to_crs("EPSG:6933").area
    if not (overlap > 0).any():
        raise ValueError(f"No Landsat tile overlaps the area in {gpkg_path}")
    best = candidates.iloc[overlap.argmax()]
    return int(best["PATH"]), int(best["ROW"])


def load_intersection_s1_S2_l8(gpkg_path):
    s1, s2, ls = load_grids()
    aoi = gpd.read_file(gpkg_path).to_crs("EPSG:4326")
    geom = aoi.geometry.union_all()

    s2_aoi = s2[s2.intersects(geom)].copy()
    ls_aoi = ls[ls.intersects(geom)].copy()
    s1_aoi = s1[s1.intersects(geom)].copy()
    s1_aoi.geometry = s1_aoi.intersection(geom)
    print("Sentinel-1:", len(s1_aoi))
    print("Sentinel-2:", len(s2_aoi))
    print("Landsat:", len(ls_aoi))
    return s1_aoi,s2_aoi,ls_aoi
