"""State of every labeled grid, and the boundaries used in the maps.

States       US Census cartographic boundary file 2023 (cb_2023_us_state_500k), downloaded once.
Neighbours   Natural Earth admin-1 units around the study area (Figure 1 only).
Inputs   config.DATASET, config.NATURAL_EARTH_ADMIN1 (ne_10m_admin_1_states_provinces.zip)
Outputs  config.STATE_BOUNDARIES, config.NEIGHBOUR_UNITS, config.GRID_STATES
"""
import io
import os
import urllib.request
import zipfile
import geopandas as gpd
import numpy as np
import pandas as pd
import config as C
import dataset as D

URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_500k.zip"
WANT = ["Idaho", "Oregon", "Washington"]
UNITS = ["British Columbia", "Alberta", "California", "Nevada", "Utah", "Montana", "Wyoming"]


def main():
    if not os.path.exists(C.STATE_BOUNDARIES):
        with urllib.request.urlopen(URL, timeout=120) as r:
            buf = r.read()
        zf = zipfile.ZipFile(io.BytesIO(buf))
        shp = [n for n in zf.namelist() if n.endswith(".shp")][0]
        tmp = os.path.join(C.WORK_DIR, "_census_states")
        os.makedirs(tmp, exist_ok=True)
        zf.extractall(tmp)
        g = gpd.read_file(os.path.join(tmp, shp))
        g = g[g.NAME.isin(WANT)][["NAME", "STUSPS", "geometry"]].to_crs(4326)
        g.to_file(C.STATE_BOUNDARIES, driver="GeoJSON")

    if os.path.exists(C.NATURAL_EARTH_ADMIN1) and not os.path.exists(C.NEIGHBOUR_UNITS):
        n = gpd.read_file(C.NATURAL_EARTH_ADMIN1)
        n = n[n["name"].isin(UNITS) & n["admin"].isin(["Canada", "United States of America"])]
        n = n.rename(columns={"name": "NAME", "admin": "ADMIN"})[["NAME", "ADMIN", "geometry"]].to_crs(4326)
        n.to_file(C.NEIGHBOUR_UNITS, driver="GeoJSON")

    g = gpd.read_file(C.STATE_BOUNDARIES)
    ns = D.load_all(need_spec=False)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(ns["cx"], ns["cy"]), crs=f"EPSG:{ns['crs_epsg']}")
    gg = g.to_crs(ns["crs_epsg"])
    j = gpd.sjoin(pts, gg[["NAME", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    state = j["NAME"].fillna("outside").to_numpy()
    np.savez_compressed(C.GRID_STATES, state=np.array(state, dtype=object), cell_id=ns["cid"], cx=ns["cx"], cy=ns["cy"])
    print(pd.Series(state).value_counts().to_string())
    print(f"-> {C.GRID_STATES}")


if __name__ == "__main__":
    main()
