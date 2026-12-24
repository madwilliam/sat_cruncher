from util.grid_utils import load_intersection_s1_S2_l8

if __name__ == "__main__":
    _, s2_aoi, _ = load_intersection_s1_S2_l8("/scratch/几内亚-s.gpkg")
    print(s2_aoi.tile.iloc[0])
