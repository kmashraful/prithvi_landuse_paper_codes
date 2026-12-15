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

Every script states its inputs and outputs at the top. Shared settings, including all paths, are in
`main/config.py`.

## Setup

Python 3.11 with the packages in `requirements.txt`.

A CUDA GPU is needed for three things:

- the tasseled-cap features (CuPy);
- gradient-boosted trees (XGBoost with `device="cuda"`);
- the Prithvi-EO-2.0 embedding (`main/00_prithvi_embedding.py`, PyTorch).

Set three directories through environment variables. Without them, the scripts use `data/`, `work/` and
`results/` next to `main/`.

| Variable | Contents |
|---|---|
| `PAPER_DATA_DIR` | input data (below) |
| `PAPER_WORK_DIR` | intermediate files, about 30 GB |
| `PAPER_OUT_DIR` | scores, predictions, tables and figures (`figures/` inside it) |
| `PAPER_N_JOBS` | CPU workers for logistic regression (default 22) |

## Input data

| File (in `PAPER_DATA_DIR`) | Description |
|---|---|
| `us-west-latest.osm.pbf` | Geofabrik US West extract of OpenStreetMap, downloaded June 2025. Later extracts give slightly different labels. |
| `osm_tag_classes.csv` | Included. The 790 OSM tag values of the landuse, building and natural keys, each with its land-use class. "Unknown / To Review" marks the 67 values that were discarded. One discarded value that resembles a telephone number is masked. |
| `study_area_states.shp` | Included. Outline of Oregon, Washington and Idaho, EPSG:4326. |
| `HLS_2024/HLS_<season>_2024*.tif` | The three 2024 seasonal HLS L30 v2 median composites (March to May, June to August, September to November), as exported by `main/00_hls_composites.js` in the Google Earth Engine Code Editor: EPSG:4326 at a 30 m scale, bands B4, B3, B2, B5, B6, B7, clouds and shadows masked with Fmask. Used only to make the embedding raster. |
| `prithvi_eo2_embedding_junjulaug_2024.tif` | Prithvi-EO-2.0 (300M) embedding, frozen, EPSG:4326, 1,024 bands, made with `main/00_prithvi_embedding.py`. The model receives the three 2024 seasonal HLS composites as three frames of each 224 x 224-pixel window, without temporal or location encoding. The raster holds the summer-frame (June to August) token of each 16 x 16-pixel patch. |
| `hls_junjulaug_2024_utm10.tif` | HLS L30 v2 median composite, June to August 2024, made with `main/00_hls_composites.js` in the Google Earth Engine Code Editor. Clouds and shadows are masked with Fmask. The exported tiles were mosaicked and projected to UTM zone 10N at 23.2 m. Bands are in the order B4, B3, B2, B5, B6, B7. |
| `ne_10m_admin_1_states_provinces.zip` | Natural Earth admin-1 units, 1:10m (Figure 1 only). |

The rasters are not included because of their size. `main/07_state_boundaries.py` downloads the US Census
2023 cartographic state boundaries (`cb_2023_us_state_500k`).

## Running

Run the scripts in this order. Steps 8 to 13 write the results that every table and figure reads.

Step 0, `main/00_prithvi_embedding.py`, makes the embedding raster from the seasonal composites; skip it if you
already have `prithvi_eo2_embedding_junjulaug_2024.tif`.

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
| 11 | `main/11_bootstrap.py` | 95 % intervals, paired, class-stratified spatial block bootstrap |
| 12 | `main/12_maps_transfer_label_scarcity.py` | transfer maps and map from 80 labels |
| 13 | `main/13_map_block_cv.py` | block cross-validated land-use maps |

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
| Figures S1, S2 and S3 | `supplementary/figS1_experiment_c_macro_f1.py`, `figS2_summary_share_cost.py`, `figS3_map_transfer_errors.py` |

Table 2 and Table S9 describe the design and the data and are not computed.

## Reproducibility

- All random draws use fixed seeds (base seed 42).

- Gradient-boosted trees run on the GPU. On other hardware or library versions, individual scores can
  differ in the last digits.


## License

The code is released under the MIT License (see `LICENSE`). OpenStreetMap data are © OpenStreetMap
contributors and available under the Open Database License.
