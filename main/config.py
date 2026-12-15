"""Paths and settings shared by every script.

Set these environment variables (or edit the defaults) before running:
  PAPER_DATA_DIR  input data (see README, "Input data")
  PAPER_WORK_DIR  large intermediate files (about 30 GB)
  PAPER_OUT_DIR   results: tables of scores, predictions and figures
  PAPER_N_JOBS    CPU workers for the logistic-regression fits (default 22)
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_DIR = os.environ.get("PAPER_DATA_DIR", os.path.join(ROOT, "data"))
WORK_DIR = os.environ.get("PAPER_WORK_DIR", os.path.join(ROOT, "work"))
OUT_DIR = os.environ.get("PAPER_OUT_DIR", os.path.join(ROOT, "results"))
FIG_DIR = os.path.join(OUT_DIR, "figures")
CACHE_DIR = os.path.join(WORK_DIR, "cache")
N_JOBS = int(os.environ.get("PAPER_N_JOBS", "22"))

# ---- input data
OSM_PBF = os.path.join(DATA_DIR, "us-west-latest.osm.pbf")
OSM_TAG_CLASSES = os.path.join(DATA_DIR, "osm_tag_classes.csv")
STUDY_AREA = os.path.join(DATA_DIR, "study_area_states.shp")
EMBEDDING_INPUT = os.path.join(DATA_DIR, "prithvi_eo2_embedding_junjulaug_2024.tif")
HLS_INPUT = os.path.join(DATA_DIR, "hls_junjulaug_2024_utm10.tif")
HLS_SEASONAL_DIR = os.path.join(DATA_DIR, "HLS_2024")  # seasonal composite tiles from 00_hls_composites.js
NATURAL_EARTH_ADMIN1 = os.path.join(DATA_DIR, "ne_10m_admin_1_states_provinces.zip")

# ---- intermediate files
OSM_POLYGONS = os.path.join(WORK_DIR, "osm_polygons_epsg5070.gpkg")
EMBEDDING_RASTER = os.path.join(WORK_DIR, "embedding_junjulaug_2024_epsg5070_480m.tif")
HLS_RASTER = os.path.join(WORK_DIR, "hls_junjulaug_2024_epsg5070_30m.tif")
CLASS_FRACTIONS = os.path.join(WORK_DIR, "osm_class_fractions_480m.npz")
DATASET = os.path.join(WORK_DIR, "labeled_grids.npz")
TILE = os.path.join(WORK_DIR, "tasseled_cap_tile.npz")
STATISTICS = os.path.join(WORK_DIR, "distributional_statistics.npz")
STATE_BOUNDARIES = os.path.join(WORK_DIR, "states_or_id_wa.geojson")
NEIGHBOUR_UNITS = os.path.join(WORK_DIR, "neighbouring_units.geojson")
GRID_STATES = os.path.join(WORK_DIR, "grid_states.npz")

for d in (WORK_DIR, OUT_DIR, FIG_DIR, CACHE_DIR):
    os.makedirs(d, exist_ok=True)
