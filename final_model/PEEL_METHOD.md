# Peeling: a non-catchment district generator

Code: `peel_generator.py` (algorithm) and `peel_v5.py` (pipeline that produced `outputs/runs/26_districts_v5/`).
Status (2026-12-08): works. It is the first non-catchment method that produces valid ±15,000 maps on the
current NY block graph (288,496 blocks, ideal 776,971 people per district). It also beats the catchment maps on
S = Σ(1 − PP)² before any optimizer runs (about 11.8 vs about 14.26).

---

## 1. Why a new method was needed

Every earlier non-catchment family (A–H in `search_space.json`) failed at ±15k:

- **Concurrent / sequential PP growth** lets 26 districts grow at once. Districts close around unclaimed
  areas, and those blocks can no longer be reached by any district that still has room. 2–7M people
  were stranded.
- **Random-frontier growth** reaches every block, but ends 0.56–1.4M people off ideal. That is far more
  than the population repair can fix.

Catchment labels avoid enclosure by splitting the state into equal-population territories up front.
Peeling avoids it a different way: **only one district grows at a time, and the unassigned remainder is
never allowed to split.**

---

## 2. The peel, step by step

Inputs: block adjacency graph, block populations, block coordinates (EPSG:5070), and block area,
perimeter and shared-edge lengths from `measure_boundaries`, the same data the PP growth and optimizers use.

For district k = 1 … 25:

1. **Target.** R = people not yet assigned, m = districts left (26 − k + 1). Target = R / m.
   The target is recomputed for every district, so misses don't accumulate. A district that lands
   200 over makes the remaining targets slightly smaller.
2. **Starting block.** Compute the population-weighted center of the unassigned remainder. The seed is the
   populated unassigned block farthest from that center, so it sits on the outer rim of what's left.
   (`seed_rule='random_far'` instead picks randomly among the 20 farthest.) The seed must itself pass the
   connectivity test in step 4.
3. **Candidate scoring.** Candidates are unassigned blocks touching the district. Each gets
   `score = PP_after − w · (distance from block to district center) / r`, where:
   - `PP_after = 4π·A′/P′²` is the district's Polsby-Popper score if the block were added
     (A′ = area + block area, P′ = perimeter + block perimeter − 2 · edge shared with the district);
   - the *district center* is its current area-weighted centroid, updated after every addition;
   - `r = sqrt(target area / π)`, the radius of a circle with the area this district should end up with
     (target population × remainder area ÷ remainder population). It makes the distance unitless:
     roughly 0–1 inside a reasonably shaped district;
   - `w` is the mixing weight (`mix`). `growth='pp'` uses only PP (w = 0); `growth='centroid'` uses only
     the distance (−distance).
4. **Admission tests,** tried on the 64 best-scoring candidates in order:
   - *Population:* the block may not push the district past target + 400 (`slack`).
   - *Remainder stays connected:* removing the block from the unassigned set must not split it. Check:
     BFS from one of the block's unassigned neighbors (not through the block itself), trying to reach all
     its other unassigned neighbors, capped at 3,000 visited blocks. If it reaches them all, the block
     is safe. Otherwise each unreached neighbor's piece is explored:
     - a piece fully explored under the cap is a small **pocket** that would be cut off;
     - at most one piece may hit the cap (the main remainder). If two do, the code runs an exact
       `connected_components` on the whole remainder. That fallback is rare: 15 times in the PP-only
       run, 0 in the mixed runs.
   - *Pocket absorption:* if pockets would be cut off, the block is accepted only if the district can
     swallow every pocket whole and still stay ≤ target + 400. The pockets are then added with it. They
     touch the block, so the district stays connected. Otherwise the block is marked *blocked* and the
     next candidate is tried. Blocked marks are cleared after 200 accepted blocks, because the remainder
     has changed by then.
5. **Stop** when the district reaches target − 200 (half the slack), or when no candidate can be admitted.
6. District 26 is the whole remainder. It's one connected piece by construction, and its population is
   whatever is left, which is within a few hundred people of ideal because every earlier district hit its
   moving target.

Guarantees: every district is connected, every block is assigned, and the maximum deviation in all runs
was 384–513 people, well inside ±10,000. No population repair runs. One peel takes about 27 s.

### Why PP alone fails and the distance term fixes it

Greedy PP judges one block at a time. With jagged block edges, the "best next block" is often a large
rural block or a notch-filler, and over 10,000+ steps the district drifts into sprawling, tentacled shapes
(district PP 0.05–0.26, S = 20.4). In catchment families the labels stop that drift; a peeled district
has nothing holding it back. The distance term pulls growth toward a disk around the district's own
center, and the PP term still decides between blocks at similar distances, filling notches and smoothing
the boundary. Even a small pull fixes most of it: w = 0.05 already gives S ≈ 12.5.

---

## 3. Optional concurrent pass (`peel_generator.concurrent_from`)

This tests the idea of feeding the peeled districts' centers into the concurrent builder:

1. For each district, snap its population-weighted center to the nearest populated block inside it.
   Those 26 blocks become the seeds.
2. Run the existing concurrent PP growth (`_grow_compactness`, cap and guard at ideal ± 15k) with the
   previous map as `preferred` labels, the same mechanism as the `prior_assignment` reseed policy.
   Labels are a soft filter: a district takes its own labeled blocks first.
3. Legacy `_rebalance` repair if needed (so far it has needed 0 transfers), then `validate_plan`.

Findings:

- **With no labels, or labels on only each district's core (30–85% of its population), concurrent growth
  strands 6–13k blocks.** That's the original enclosure failure. The full peel map must be the label set.
- With full labels, a pass changes boundary blocks a little: it helps sometimes (w = 1.0: 12.92 → 12.73;
  w = 0.2: 11.94 → 11.81), but it doesn't keep improving (a second pass is often worse). The pipeline
  keeps every pass as its own map.

---

## 4. Exploratory results (seed 2026, ±15k, before optimizers)

| Growth rule | Peel S | Best after concurrent pass(es) | min PP |
|---|---|---|---|
| PP only (w = 0) | 20.41 | 20.38 | 0.05 |
| w = 0.05 | 12.55 | 12.15 | 0.15 |
| w = 0.1 | 11.88 | — | 0.16 |
| w = 0.15 | 11.88 | — | 0.18 |
| **w = 0.2** | 11.94 | **11.81** | 0.18 |
| w = 0.3 | 12.14 | — | 0.17 |
| w = 0.5 | 12.40 | — | 0.17 |
| w = 1.0 | 12.92 | 12.73 | 0.17 |
| w = 3.0 | 13.49 | 13.41 | 0.17 |
| distance only | 13.80 | 13.44 | 0.17 |
| w = 0.3, random_far seeds 1–4 | 12.09–12.14 | — | 0.17 |

"—" means neither pass improved on the peel. The order in which districts are peeled barely matters
(random_far changes S by ±0.04), so variety has to come from elsewhere (section 7). S is computed
from block area/perimeter/shared edges (`peel_generator.score_S`) and matches the geometry-dissolve PP
to about 10 decimal places.

Catchment comparison: the best catchment maps in the v4 runs were S ≈ 14.26.

---

## 5. The v5 pipeline (`peel_v5.py`)

Run (resumes automatically; finished maps and stages are skipped):

```bash
/usr/bin/caffeinate -i /opt/anaconda3/envs/DSgeneral/bin/python -u peel_v5.py
```

1. **Creation** (3 forked worker processes, inputs loaded once and shared copy-on-write): 14 peel
   configurations (PP only; w = 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 3; distance only; w = 0.2 with
   random_far seeds 1–4). Each is followed by up to 2 concurrent passes.
2. **Optimizers** (4 workers): the original peels `peel_w0.2`, `peel_w0.1`, `peel_w0.5` and
   `peel_w0.05` (chosen by the user; no random-far or concurrent-pass maps, set in `OPTIMIZER_SOURCES`)
   each run the sweep runner's chain
   `pp_ls_large → iota → pp_ls_small`. It uses the runner's own `execute_job`, `search_space.json`
   settings and time caps (2,400 s, 5,400 s, 1,800 s). Each step starts from the previous step's result
   and saves checkpoints if it times out.
   **This optimizer phase was stopped by the user and never finished.** The partial
   `stages/opt_pp_ls_large_peel_w*` folders (checkpoints only) are leftovers; ignore them. The
   optimizer chain was redone in v6 with Iota re-peel instead (section 8).
3. **Summary:** `REPORT.md` and `ranked_maps.csv` (all maps, sorted by S, with folder paths).

### Output layout (`outputs/runs/26_districts_v5/`)

```
REPORT.md, ranked_maps.csv, optimizer_sources.json, console.log
stages/
  peel_w0.2/                      a peel configuration
    result/                       saved with the sweep runner's save_map
      districts.gpkg              <- drag into QGIS (layer "districts")
      plan.csv (+ plan.csvt)      GEOID20 -> district_id (joinable to block shapefile)
      district_stats.csv, metrics.json, map.png, run_settings.json, artifact_hashes.json
    build_snapshots.gpkg          <- build process for QGIS (layer "build_frames")
    peel_log.json                 per-district target, population, blocks, seed, timing
    step_of.npy                   order each block was assigned in (for re-making snapshots)
  peel_w0.2_conc1/result/         concurrent pass 1 map (same files)
  peel_w0.2_conc2/result/         concurrent pass 2 map
  opt_pp_ls_large_<source>/result/        optimizer outputs (+ checkpoint_map_* if a cap was hit)
  opt_iota_opt_pp_ls_large_<source>/...
  opt_pp_ls_small_opt_iota_.../...
```

### Viewing the build in QGIS

`build_snapshots.gpkg` → layer `build_frames` has one polygon per (district, growth fraction), with
fractions 25/50/75/100% of each district's blocks in the order they were added: 104 frames in total.

Fields: `district_id` (= `peel_order`), `fraction`, `frame_start`, `frame_end`, `time_start`,
`time_end`, `blocks`, `population`.

- A partial shape is visible only on its own frame. A finished district (fraction 1.0) stays visible
  from its completion frame through frame 104.
- **Animate:** Layer Properties → Temporal → *Dynamic temporal control*, configuration *Separate fields
  for start and end date/time*, start = `time_start`, end = `time_end`. In the Temporal Controller
  panel, set the range to 2000-01-01 00:01 → 01:45 with a step of 1 minute (1 minute = 1 frame).
- **Static frame N:** filter the layer with `"frame_start" <= N AND "frame_end" >= N`.
- Style by `district_id` (categorized) so the colors match the final map.

---

## 6. Parameters

| Parameter | Value | Meaning |
|---|---|---|
| `slack` | 400 people | district may overshoot its target by this much; stops at target − slack/2 |
| `cap` | 3,000 blocks | local BFS budget before a cut test counts as "large" |
| `mix` (w) | 0.1–0.2 best | weight of the distance term |
| `growth` | `mix` | `pp`, `centroid`, or `mix` |
| `seed_rule` | `farthest` | or `random_far` (random among 20 farthest) |
| candidates tried per step | 64 | best-scoring candidates tested for admission |
| blocked reset | 200 accepts | blocked candidates are retried after the remainder changes |

---

## 7. Known limits and next ideas

- **Deterministic.** With `farthest`, the seed only affects the concurrent pass. For many distinct maps,
  vary w per district, use other sweep orders (clockwise along the boundary, or starting from the
  densest corner first), or add small random noise to the score.
- **The last districts get the leftover shape.** In practice the last districts have scored fine
  (PP 0.2–0.35), because peeling from the rim leaves a compact core. On other states this may not hold.
- **The concurrent pass needs full labels.** Without them, enclosure returns.
- **Not yet in the sweep runner** (`district_experiment_sweep.py`). Adding it as a creation family means
  editing the hashed runner files, so the paused `experiment_sweep_8h5_20261208b` run would have to start
  fresh instead of resuming.

---

## 8. Iota re-peel and the v6 chain

The original Iota optimizer rebuilt a pair of neighboring districts by growing both at once from two seed
blocks. Starting from peel maps, it found **no** improvements: 4 of 10 pairs stranded blocks, and the
other 6 were valid but worse, because pure PP growth sprawls. Re-peel fixes this by rebuilding each pair
with the peel itself.

**How a pair is rebuilt** (`iota_optimizer.optimize_assignments(..., seed_mode="repeel")`):

1. Merge districts a and b into one region, keeping only the subgraph of their blocks.
2. Find the two blocks of the region that are farthest apart (block centroids, using a convex hull).
3. For each of those two blocks as the start: run `peel(..., districts=2, growth="mix",
   mix=repeel_mix, first_seed=start)`.
   - District one grows from the start to half the pair's population, with score PP − w·dist/r.
     It uses the same BFS remainder test, so the rest can't be cut off.
   - District two is whatever is left.
4. Flip the labels if needed, so the new pair lines up with the old one (most blocks keep their label).
   Check that both districts are connected and within tolerance.
5. Keep the better of the two rebuilds only if it lowers the pair's Σ(1 − PP)².

**Schedule** (`pair_schedule="changed"`):
- Sweep 1 tries every adjacent pair.
- Each later sweep tries only pairs where at least one district changed in the previous sweep.
- It stops when a sweep accepts nothing.

The rebuild is deterministic: rerunning w0.2 reproduced the saved map exactly.

**v6 chain** (`peel_v6.py`, outputs in `outputs/runs/26_districts_v6/`): peel → Iota re-peel
(`repeel_mix = 0.1`, at most 20 sweeps) → PP least-squares (`pp_large` settings, 2,400 s cap). It ran on
peel w = 0.05, 0.1, 0.2 and 0.5.

| Map | Peel S | After re-peel S | After PP least-squares S |
|---|---|---|---|
| w0.05 | 12.548 | 10.063 | 8.881 |
| w0.1 | 11.875 | 9.579 | 8.757 |
| **w0.2** | 11.936 | 9.729 | **8.734** |
| w0.5 | 12.396 | 9.800 | 8.803 |

Re-peel accounts for most of the gain (about −2.3); PP least-squares adds about −1.0. All parameters
are in V6_RUN_SETTINGS.md.

**Note:** `iota_optimizer.py` still defaults to `seed_mode="farthest"`. Pass `seed_mode="repeel"` to
get this behavior.

