# What do geospatial foundation-model embeddings add to land-use mapping?
 
Code for the paper *What do geospatial foundation-model embeddings add to land-use mapping? A comparative
assessment of Prithvi-EO-2.0 and conventional spectral representations*.
 
The scripts compare three representations of 480 m grids in Oregon, Washington and Idaho, with land-use
labels from OpenStreetMap (OSM):
 
- the frozen Prithvi-EO-2.0 embedding (1,024 values per grid);
- the brightness-sorted tasseled-cap tile (256 pixels x 4 components = 1,024 values);
- 24 distributional statistics of the same four components.
 
Each representation is classified with logistic regression and with gradient-boosted trees in three
experiments:
 
- **A**, label efficiency;
- **B**, transfer between Oregon and Idaho;
- **C**, spatial block cross-validation.
 
## Layout
 
```
main/            data preparation, experiments, bootstrap, maps, main-text tables and figures
supplementary/   supplementary tables and figures (reuse the modules in main/)
data/            small inputs: OSM tag-to-class lookup and the study-area outline
```
 
Every runnable script states its inputs and outputs at the top. The helper modules (`config.py`, `dataset.py`,
`models.py`, `bootstrap_utils.py`, `tasseled_cap.py`, `map_style.py`, `supplementary/common.py`,
`supplementary/fig_style.py`) are imported by the scripts and are not run on their own. Shared settings,
including all paths, are in `main/config.py`.
 
## Setup
 
Python 3.11 with the packages in `requirements.txt`. The GDAL Python bindings are easiest to install from
conda-forge. Pick the CuPy wheel that matches your CUDA version.
 
A CUDA GPU is needed for three things:
 
- the tasseled-cap features (`main/06_spectral_representations.py`, CuPy);
- gradient-boosted trees (XGBoost with `device="cuda"`, in Experiments A, B and C and the maps);
- the Prithvi-EO-2.0 embedding (`main/00_prithvi_embedding.py`, PyTorch).
 
The paths and the number of workers are set through four environment variables.
 
| Variable | Contents | Default |
|---|---|---|
| `PAPER_DATA_DIR` | input data (below) | `data/` |
| `PAPER_WORK_DIR` | intermediate files, about 30 GB | `work/` |
| `PAPER_OUT_DIR` | scores, predictions, tables and figures (`figures/` inside it) | `results/` |
| `PAPER_N_JOBS` | CPU workers for logistic regression | 22 |
 
The default folders sit at the top of the repository, next to `main/`. The repository has no `.gitignore`.
Set the three directory variables to folders outside the repository so that large files are not committed by
accident.
 
Steps 0 and 7 need internet access. Step 0 downloads the model weights from Hugging Face. Step 7 downloads the
US Census state boundaries.
 
## Input data
 
| File (in `PAPER_DATA_DIR`) | Description |
|---|---|
| `us-west-latest.osm.pbf` | Geofabrik US West extract of OpenStreetMap ([download.geofabrik.de/north-america/us-west.html](https://download.geofabrik.de/north-america/us-west.html)), downloaded June 2025. Later extracts give slightly different labels. |
| `osm_tag_classes.csv` | Included. The OSM tag values of the landuse, building and natural keys, each with its land-use class (see "OSM labels" below). "Unknown / To Review" marks the values that were discarded. One discarded value that resembles a telephone number is masked. |
| `study_area_states.shp` | Included. Outline of Oregon, Washington and Idaho, EPSG:4326. Used to clip the OSM polygons. |
| `HLS_2024/HLS_<season>_2024*.tif` | The three 2024 seasonal HLS L30 v2 median composites, as exported by `main/00_hls_composites.js` (see "HLS composites" below). Used only to make the embedding raster. |
| `prithvi_eo2_embedding_junjulaug_2024.tif` | Prithvi-EO-2.0 (300M) embedding, frozen, EPSG:4326, 1,024 bands, made with `main/00_prithvi_embedding.py`. The model receives the three 2024 seasonal HLS composites as three frames of each 224 x 224-pixel window, without temporal or location encoding. The raster holds the summer-frame (June to August) token of each 16 x 16-pixel patch. |
| `hls_junjulaug_2024_utm10.tif` | The summer (June to August) composite exported by `main/00_hls_composites.js`, mosaicked and projected to UTM zone 10N at 23.2 m. Bands are in the order B4, B3, B2, B5, B6, B7. The mosaicking and projection were done outside these scripts; no script in the repository makes this file. |
| `ne_10m_admin_1_states_provinces.zip` | Natural Earth admin-1 states and provinces, 1:10m ([naturalearthdata.com](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-1-states-provinces/)). Used only for the neighbouring units in Figure 1. |
 
The rasters are not included because of their size. `main/07_state_boundaries.py` downloads the US Census
2023 cartographic state boundaries (`cb_2023_us_state_500k`) on its first run.
 
Three boundary sources are used. The Google Earth Engine script clips the composites to the geoBoundaries
ADM1 units (`WM/geoLab/geoBoundaries/600/ADM1`). Step 1 clips the OSM polygons to `study_area_states.shp`.
Step 7 assigns grids to states, and the maps draw state lines, with the Census boundaries.
 
### HLS composites
 
`main/00_hls_composites.js` runs in the Google Earth Engine Code Editor. It makes one median composite per
season from `NASA/HLS/HLSL30/v002`, with clouds (Fmask bit 1) and cloud shadows (Fmask bit 3) masked. It keeps
bands B4, B3, B2, B5, B6 and B7, in that order, and exports GeoTIFF tiles to the Google Drive folder
`HLS_2024` in EPSG:4326 at a 30 m scale.
 
| Season | Name in file names | Dates filtered |
|---|---|---|
| March to May | `maraprmay` | 1 March to 30 May 2024 |
| June to August | `junjulaug` | 1 June to 30 August 2024 |
| September to November | `septoctnov` | 1 September to 29 November 2024 |
 
Earth Engine treats the end date of `filterDate` as exclusive. The script gives 31 May, 31 August and
30 November as end dates, so the last day of each season is not included.
 
### OSM labels
 
`osm_tag_classes.csv` has 790 rows with the columns `labels` (tag value), `tags` (the keys under which the
value was seen) and `refined_labels` (class). 67 rows are "Unknown / To Review". The other rows assign
24 land-use classes. Step 1 uses only `labels` and `refined_labels`.
 
The lookup is matched without regard to case. Five values appear twice with different capitalisation:
`Ranch`/`ranch`, `Pasture`/`pasture`, `Library`/`library`, `Public_Works`/`public_works` and `SH`/`sh`. Each pair
has the same class, so the table holds 785 distinct values when case is ignored. Because of the case-insensitive
join, every polygon with one of the first four values is written twice to the polygon file (`SH` is
discarded). The class fractions of step 4 use the union of polygons, so they are not affected. The polygon
count printed by step 1 and by `supplementary/tables_s8_s10_classes_and_tags.py` includes the duplicates. The
tag-value counts of Supplementary Table S8 count rows of the lookup, so they include the five duplicate
values.
 
Step 1 reads OSM ways only; relation multipolygons are not read. Every way that has a landuse, building or
natural tag and at least three nodes with valid locations is read as a polygon, whether or not the way is
closed. Ways mapped as lines, such as `natural=cliff`, `ridge`, `arete`, `coastline` or `tree_row`, are
therefore closed into polygons by joining their last node to their first. A way with more than one of the
three keys gives one polygon per key.
 
## Running
 
Run the scripts in this order. Steps 8 to 13 write the results that every table and figure reads.
 
Step 0 has two parts. First run `main/00_hls_composites.js` in the Google Earth Engine Code Editor and place
the exported tiles in `PAPER_DATA_DIR/HLS_2024/`. Then run `main/00_prithvi_embedding.py`, which makes the
embedding raster from the seasonal composites. Skip step 0 if you already have
`prithvi_eo2_embedding_junjulaug_2024.tif`. Step 3 also needs `hls_junjulaug_2024_utm10.tif`, which no script
makes (see "Input data").
 
| Step | Script | Output |
|---|---|---|
| 1 | `main/01_osm_polygons.py` | OSM polygons with their class, EPSG:5070 |
| 2 | `main/02_reproject_embedding.py` | embedding on the 480 m EPSG:5070 grid |
| 3 | `main/03_reproject_hls.py` | HLS composite at 30 m, nested in the grid |
| 4 | `main/04_class_fractions.py` | area fraction of every class in every grid |
| 5 | `main/05_build_dataset.py` | the 295,359 labeled grids (at least 80 % OSM coverage) |
| 6 | `main/06_spectral_representations.py` | tasseled-cap tile and the 24 statistics |
| 7 | `main/07_state_boundaries.py` | state of every grid; boundaries for the maps |
| 8 | `main/08_experiment_a.py` | Experiment A scores and predictions |
| 9 | `main/09_experiment_b.py` | Experiment B scores and predictions |
| 10 | `main/10_experiment_c.py` | Experiment C out-of-fold predictions |
| 11 | `main/11_bootstrap.py` | 95 % intervals, paired, class-stratified spatial block bootstrap (2,000 replicates) |
| 12 | `main/12_maps_transfer_label_scarcity.py` | transfer maps and map from 80 labels |
| 13 | `main/13_map_block_cv.py` | block cross-validated land-use maps |
 
`main/11_bootstrap.py` runs all three experiments by default. Pass `A`, `B` or `C` to run only some of them,
for example `python 11_bootstrap.py A C`.
 
The header of `main/10_experiment_c.py` refers to step 13 as `13_maps_block_cv.py`; the file is
`main/13_map_block_cv.py`.
 
In the code, the two Experiment C samples are named `pure` (the balanced sample, up to 1,000 pure grids per
class) and `random` (the proportional sample). These names appear in the intermediate files, for example
`exp_c_<feature>_pure.npy`.
 
### Tables and figures
 
| Paper item | Script |
|---|---|
| Tables 1, 3, 4 and 5 | `main/14_tables.py` |
| Figure 1 | `main/fig1_study_area.py` |
| Figure 2 | `main/fig2_representations.py` |
| Figure 3 | `main/fig3_label_efficiency.py` |
| Figure 4 | `main/fig4_map_80_labels.py` |
| Figure 5 | `main/fig5_transfer_retention.py` |
| Figure 6 | `main/fig6_map_transfer.py` |
| Figure 7 | `main/fig7_map_land_use.py` |
| Figure 8 | `main/fig8_map_classifier_disagreement.py` |
| Tables S1 to S5 | `supplementary/tables_s1_to_s5.py` |
| Table S6 | `supplementary/table_s6_maps.py` |
| Table S7 | `supplementary/table_s7_gbt_configurations.py` |
| Tables S8 and S10, and the label-coverage numbers | `supplementary/tables_s8_s10_classes_and_tags.py` |
| Table S11 | `supplementary/table_s11_by_training_state.py` |
| Table S12 | `supplementary/table_s12_tasseled_cap_variance.py` |
| Figure S1 | `supplementary/figS1_experiment_c_macro_f1.py` |
| Figure S2 | `supplementary/figS2_summary_share_cost.py` |
| Figure S3 | `supplementary/figS3_map_transfer_errors.py` |
 
Table 2 and Table S9 describe the design and the data and are not computed.
 
## Reproducibility
 
- All random draws use fixed seeds (base seed 42).
 
- Gradient-boosted trees run on the GPU. On other hardware or library versions, individual scores can
  differ in the last digits.
 
- The OSM labels depend on the extract date (June 2025). Geofabrik replaces its `latest` file regularly, so a
  new download will not match the paper exactly.
 
- Experiment B also evaluates a split east and west of the Cascade crest (121.5 W). It is not reported in the
  paper, but it shares random streams with the bootstrap, so it is kept to reproduce the intervals exactly.
 
## License
 
The code is released under the MIT License (see `LICENSE`). OpenStreetMap data are © OpenStreetMap
contributors and available under the Open Database License.
 
