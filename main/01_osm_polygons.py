"""OpenStreetMap land-use polygons for the study area, with their land-use class.

1. Extract closed ways tagged landuse, building or natural from the Geofabrik US West extract
   (relation multipolygons are not read).
2. Assign each tag value its class from the curated lookup table (case-insensitive match);
   values that are not in the table are dropped.
3. Clip to Oregon, Washington and Idaho.
4. Drop tag values that could not be interpreted ("Unknown / To Review").
5. Project to EPSG:5070 (through EPSG:32610).

Inputs   config.OSM_PBF, config.OSM_TAG_CLASSES (columns labels, refined_labels), config.STUDY_AREA
Output   config.OSM_POLYGONS (column label_refined)
"""
import time
import geopandas as gpd
import osmium as osm
import pandas as pd
from shapely.geometry import Polygon
import config as C

EXTRACT_KEYS = ["landuse", "building", "natural"]
DISCARDED = "Unknown / To Review"


class PolygonExtractor(osm.SimpleHandler):
    def __init__(self, keys):
        super().__init__()
        self.keys = keys
        self.features = {k: [] for k in keys}

    def way(self, w):
        for key in self.keys:
            if key in w.tags and w.nodes:
                coords = [(node.lon, node.lat) for node in w.nodes if node.location.valid()]
                if len(coords) > 2:
                    self.features[key].append({"label": w.tags[key], "geometry": Polygon(coords)})


def main():
    t0 = time.time()
    ex = PolygonExtractor(EXTRACT_KEYS)
    ex.apply_file(C.OSM_PBF, locations=True)
    gdfs = []
    for key in EXTRACT_KEYS:
        g = gpd.GeoDataFrame(ex.features[key], crs="EPSG:4326").rename(columns={"label": "labels"})
        g["tags"] = key
        gdfs.append(g[["labels", "tags", "geometry"]])
    gdf = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs="EPSG:4326")
    print(f"extracted {len(gdf):,} polygons ({time.time() - t0:.0f}s)")

    lookup = pd.read_csv(C.OSM_TAG_CLASSES)
    lookup["labels_lower"] = lookup["labels"].str.lower()
    lookup["refined_label_clean"] = (lookup["refined_labels"].str.strip("[]")
                                     .str.replace("'", "", regex=False).str.strip())
    gdf["labels_lower"] = gdf["labels"].str.lower()
    gdf = gdf.merge(lookup[["labels_lower", "refined_label_clean"]], how="inner", on="labels_lower")
    gdf = gdf.rename(columns={"refined_label_clean": "label_refined"}).drop(columns=["labels_lower"])
    gdf = gpd.GeoDataFrame(gdf, crs="EPSG:4326")

    area = gpd.read_file(C.STUDY_AREA)
    area["geometry"] = area.buffer(0)
    gdf["geometry"] = gdf.buffer(0)
    if gdf.crs != area.crs:
        gdf = gdf.to_crs(area.crs)
    gdf = gpd.clip(gdf, area)
    print(f"clipped to the study area: {len(gdf):,} polygons ({time.time() - t0:.0f}s)")

    gdf = gdf[gdf["label_refined"] != DISCARDED].copy()
    gdf = gdf.to_crs("EPSG:32610").to_crs("EPSG:5070")
    gdf[["label_refined", "geometry"]].to_file(C.OSM_POLYGONS, layer="osm", driver="GPKG")
    print(f"{len(gdf):,} polygons, {gdf['label_refined'].nunique()} classes -> {C.OSM_POLYGONS}")


if __name__ == "__main__":
    main()
