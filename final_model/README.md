# final_model: peel → Iota re-peel → least-squares smoothing

Everything needed to build the final 26-district New York map, plus the grid search that chose its parameters
(w = 0.25 peel distance weight, m = 0.25 Iota re-peel mix). The method is described in `PEEL_METHOD.md` and in
the project report.

## Setup (after cloning)

```
pip install -r requirements.txt      # Python 3.10+
python setup_data.py                 # from the repo root: unpacks the .shp.xz and checks every input's SHA-256
python final_model/peel_v8_final.py  # rebuilds the final map (~2 h; the first run also builds the adjacency graph)
```

Run scripts as `python final_model/<script>.py` (from any folder). Python puts the script's own folder first on the
import path, so these modules are used. The grid-search scripts start 3 worker processes (fits in 8 GB of RAM).

## Inputs (in the repo root)

| File | Used for |
|---|---|
| `data/ny/shapefiles/tl_2026_36_tabblock20.*` | census block geometry (TIGER/Line; the .shp is stored as .shp.xz) |
| `data/ny/census_block_pop/DECENNIALPL2020.P1-Data.csv` | block population and race counts (2020 PL 94-171 P1, cut to the columns used) |
| `removable_water_blocks.csv` | water-only blocks dropped from the graph |
| `data/ny/ny_2024_results_by_2020_blocks.csv` | 2024 election results, House map only. **Not in the repo** (see the note below) |
| `outputs/shared/ny_block_adjacency.npz` | adjacency graph cache, built on the first run (not in git) |

**2024 election results: download them yourself.** The block-level 2024 results come from the Redistricting Data
Hub, whose data may not be republished, so they are not in this repo. Only `v8_house_2024.py` needs them; the
model itself does not. Download "New York 2024 General Election Results Disaggregated to the 2020 Block" from
https://redistrictingdatahub.org/dataset/new-york-2024-general-election-results-disaggregated-to-the-2020-block/
and save the CSV as `data/ny/ny_2024_results_by_2020_blocks.csv` (git ignores it).

## Scripts

| Script | What it does |
|---|---|
| `peel_v8_final.py` | **The model.** Peel (w 0.25) → Iota sum-of-squares re-peel (m 0.25) → smoother (patch sizes 32/16/8/4 + single-block phase) repeated until a round makes no change, at ±max(500, Iota's largest deviation) = ±555. Writes `outputs/26_districts_v8_FINAL/`. Set `V8_OUT=/some/folder` to write elsewhere. |
| `peel_v8_render.py` | Progress maps from the recorded run: `creation`, `iota`, `smooth` (also writes the border-change list). |
| `v8_house_2024.py` | 2024 U.S. House results by final district: `data` (GeoPackage + CSV), `png` (needs QGIS's Python and the poster QGIS project `gerrymandering_map.qgz`, which is not in this repo). |
| `peel_v7_gs.py` | First grid search: greedy Iota re-peel, w × m, smoother at ±15,000. |
| `peel_v7_variants.py` | Iota growth/seed variants (sum of squares, Chebyshev, population-center seed). |
| `peel_v7_ss_gs.py` | Sum-of-squares grid search (w × m, smoother at ±500), which picked w = m = 0.25. |

## Modules

| Module | Role |
|---|---|
| `peel_generator.py` | Peel creation: districts built one at a time from the edge inward (score PP − w·d/r). |
| `iota_optimizer.py` | Iota re-peel of adjacent district pairs. |
| `district_optimizer.py` | Smoother: patch moves/swaps, then single-block steepest descent, exact PP. |
| `compactness_generator.py` | `measure_boundaries` (block areas, perimeters, shared edges). |
| `concurrent_generator.py` | `_rebalance`, imported by the peel and Iota modules. |
| `district_generator.py` | Graph loading, water-block removal, `validate_plan`. |
| `plan_statistics.py` | Per-district geometry, PP and census statistics. |
| `progress_maps.py`, `seed_selection.py` | Imported by the modules above. |
| `pipeline_io.py` | Data loading and map saving (`load_inputs`, `save_map`, ...), copied verbatim from the root runner. |
| `search_space.json` | Smoother settings used by the grid searches (`pp_large`). |

## Outputs

Runs write to `final_model/outputs/` (not in git). `peel_v8_final.py` writes `outputs/26_districts_v8_FINAL/` and
checks the peel, Iota and final maps against the assignment hashes of the published maps. `peel_v8_render.py`
and `v8_house_2024.py` read that folder, so run them after it. `peel_v7_gs.py` writes `outputs/26_districts_v7_GS/`
and `peel_v7_ss_gs.py` (run after it; it starts from those peel maps) adds `ss_grid/` to it.

Final map: S = Σ(1 − PP)² = 8.3805, mean PP 0.447, min 0.138, max 0.640, largest population deviation 553.
