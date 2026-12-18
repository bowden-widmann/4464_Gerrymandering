"""Rebuild neighboring district pairs from opposite sides of their border.

Each proposal keeps the pair's combined territory fixed. Default seeding
(seed_mode="farthest"): the two blocks of the merged pair that are farthest
apart (block centroids) become the seeds, one deterministic try per pair.
Legacy seeding (seed_mode="border"): seed_trials random adjacent border-block
pairs. Both districts then grow concurrently by projected PP. Only connected,
population-valid replacements that improve the plan's sum((1 - PP)**2) are
accepted. The source plan is never changed.

Re-peel seeding (seed_mode="repeel"): the pair is rebuilt as a two-district
peel (PEEL_METHOD.md). District one starts at one of the two farthest-apart
blocks and grows by PP - repeel_mix * distance/r to exactly half the pair's
population, never splitting the rest; district two is the remainder. Both
ends are tried as the start (two deterministic tries per pair). The rebuilt
pair cannot strand blocks.

Pair schedule (pair_schedule="changed"): pass 1 tries every adjacent pair;
each later pass tries only adjacent pairs where at least one of the two
districts was reassigned blocks in the previous pass. It stops when a pass
changes nothing. pair_schedule="all" retries every pair each pass (legacy).

Fast screening (fast_screen=True, re-peel mode only): each district's exact
polygon score is cached until that district changes, and a proposal is
scored exactly (polygon union) only if its boundary-length PP score
(peel_generator.plan_pp, equal to the exact PP to rounding on this graph)
beats the current pair by more than -screen_margin. Acceptance still uses the
exact score. Added for the v7 grid search.

Re-peel variants (v7 Iota variants):
    repeel_objective  growth score inside the two-district peel (see peel_generator.peel):
                      "own" (district's own PP, original), "sum_sq" (district + remainder
                      sum of squares), "chebyshev" (higher of the two lower PPs wins)
    repeel_seed       "farthest_pair" (both ends of the farthest-apart blocks, 2 tries) or
                      "pop_center" (creation rule: the populated block farthest from the
                      pair's population center, 1 try)
    repeel_acceptance "least_squares" (pair sum of squares must drop) or "chebyshev"
                      (pair's lower PP must rise; ties broken by sum of squares)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import shapely
from scipy import sparse
from scipy.spatial import ConvexHull

from compactness_generator import _grow_compactness, measure_boundaries
from concurrent_generator import _rebalance
from district_generator import GenerationOptions, GraphOptions, load_or_build_graph, validate_plan
from plan_statistics import calculate_district_statistics, load_statistics_inputs
from progress_maps import render_snapshot, save_snapshot


def _pair_score(geometry, assignment, a, b):
    """Score two dissolved districts, using the same geometry formula as saved stats."""
    scores = []
    for district in (a, b):
        polygon = shapely.union_all(geometry[assignment == district])
        pp = 4 * np.pi * shapely.area(polygon) / shapely.length(polygon) ** 2
        scores.append((1 - pp) ** 2)
    return float(sum(scores))


def _district_costs(geometry, assignment, districts):
    """Exact (1 - PP)^2 for each listed district label of a local assignment."""
    out = []
    for district in districts:
        polygon = shapely.union_all(geometry[assignment == district])
        pp = 4 * np.pi * shapely.area(polygon) / shapely.length(polygon) ** 2
        out.append((1 - pp) ** 2)
    return out


def _pair_key(costs, acceptance):
    """Comparison key for a pair; lower is better. costs are (1 - PP)^2 per district."""
    costs = [float(c) for c in costs]
    if acceptance == "chebyshev":  # worst district first (max (1-PP)^2 = lowest PP), then sum of squares
        return (max(costs), sum(costs))
    return (sum(costs),)


def _key_better(new, old, tol=1e-10):
    if new[0] < old[0] - tol:
        return True
    return len(new) > 1 and abs(new[0] - old[0]) <= tol and new[1] < old[1] - tol


def _border_edges(weighted, assignment):
    # Require a measured polygon boundary; graph-only water bridges are excluded.
    left, right = sparse.triu(weighted, k=1).nonzero()
    different = assignment[left] != assignment[right]
    pairs = {}
    for u, v in zip(left[different], right[different]):
        a, b = int(assignment[u]), int(assignment[v])
        if a > b:
            a, b, u, v = b, a, v, u
        pairs.setdefault((a, b), []).append((int(u), int(v)))
    return pairs


def _farthest_pair(points):
    """Return indices (i, j) of the two points farthest apart (exact, via convex hull)."""
    if len(points) < 3:
        return 0, len(points) - 1
    try:
        candidates = ConvexHull(points).vertices
    except Exception:  # degenerate (collinear) point set
        candidates = np.arange(len(points))
    hull = points[candidates]
    dist = np.square(hull[:, None, :] - hull[None, :, :]).sum(-1)
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    return int(candidates[i]), int(candidates[j])


def optimize_assignments(graph, population, geometry, assignment, tolerance,
                         seed_trials=4, random_seed=2026, progress_callback=None, *,
                         boundary_data=None, max_sweeps=None, resume_state=None,
                         checkpoint_callback=None, stop_callback=None, run_info=None,
                         seed_mode="farthest", pair_schedule="changed", repeel_mix=0.1,
                         fast_screen=False, screen_margin=1e-6, repeel_objective="own",
                         repeel_seed="farthest_pair", repeel_acceptance="least_squares", pair_callback=None):
    """Sample pairs with optional exact pair-cursor/RNG checkpoint continuation.

    A checkpoint is emitted before each pass and after each processed pair. Its
    assignment and JSON state must be saved together by the caller.
    """
    if seed_trials < 1 or (max_sweeps is not None and max_sweeps < 1):
        raise ValueError("seed_trials and max_sweeps must be positive")
    if seed_mode not in ("farthest", "border", "repeel") or pair_schedule not in ("changed", "all"):
        raise ValueError("seed_mode must be farthest/border and pair_schedule changed/all")
    if (repeel_objective not in ("own", "sum_sq", "chebyshev") or repeel_seed not in ("farthest_pair", "pop_center")
            or repeel_acceptance not in ("least_squares", "chebyshev")):
        raise ValueError("bad repeel_objective / repeel_seed / repeel_acceptance")
    assignment = np.asarray(assignment, dtype=np.int16).copy()
    population, geometry = np.asarray(population), np.asarray(geometry)
    districts = int(assignment.max()) + 1
    options = GenerationOptions(districts=districts, population_tolerance=tolerance)
    validate_plan(graph, population, assignment, options)
    area, perimeter, weighted = (boundary_data if boundary_data is not None
                                 else measure_boundaries(graph, geometry))
    ideal = float(population.sum()) / districts
    centroids = (shapely.get_coordinates(shapely.centroid(geometry))
                 if seed_mode in ("farthest", "repeel") else None)
    rng = np.random.default_rng(random_seed)
    state = dict(resume_state or {})
    if "rng_state" in state:
        rng.bit_generator.state = state["rng_state"]
    changes = list(state.get("changes", []))
    sweep = int(state.get("sweep", 0))
    if run_info is None:
        run_info = {}
    exact_cost = {}  # district -> exact (1 - PP)^2, valid until the district changes (fast_screen)
    screen_stats = dict(proposals=0, exact_scored=0)

    def checkpoint():
        state.update(rng_state=rng.bit_generator.state, changes=changes, sweep=sweep)
        if checkpoint_callback is not None:
            checkpoint_callback(assignment, state)

    if progress_callback is not None:
        progress_callback(sweep, assignment, 0)
    while not state.get("done", False):
        if "pairs" not in state:
            if max_sweeps is not None and sweep >= max_sweeps:
                state.update(done=True, stop_reason="sweep_limit")
                checkpoint()
                break
            all_pairs = sorted(_border_edges(weighted, assignment).items())
            previous = state.get("changed_last_pass")
            if pair_schedule == "changed" and previous is not None:
                previous = set(previous)
                all_pairs = [(ab, e) for ab, e in all_pairs if ab[0] in previous or ab[1] in previous]
                if not all_pairs:
                    state.update(done=True, stop_reason="no_pairs_touching_changed_districts")
                    checkpoint()
                    break
            sweep += 1
            state.update(pairs=[[a, b, edges] for (a, b), edges in all_pairs],
                         cursor=0, accepted=0, changed_this_pass=[])
            checkpoint()
        for pair_index in range(state["cursor"], len(state["pairs"])):
            if stop_callback is not None:
                stop_callback()
            a, b, edges = state["pairs"][pair_index]
            edges = [(u, v) for u, v in edges if assignment[u] == a and assignment[v] == b]
            if edges:
                members = np.flatnonzero((assignment == a) | (assignment == b))
                local_graph = graph[members][:, members].tocsr()
                local_weighted = weighted[members][:, members].tocsr()
                local_population, local_geometry = population[members], geometry[members]
                local_assignment = (assignment[members] == b).astype(np.int16)
                pair_total = int(local_population.sum())
                local_tolerance = int(np.floor(tolerance - abs(pair_total / 2 - ideal)))
                screen = fast_screen and seed_mode == "repeel"
                if seed_mode == "repeel":
                    from peel_generator import plan_pp
                    local_bounds = (area[members], perimeter[members], local_weighted)
                    if screen:
                        for district, label in ((a, 0), (b, 1)):
                            if district not in exact_cost:
                                exact_cost[district] = _district_costs(local_geometry, local_assignment, [label])[0]
                        before_costs = [exact_cost[a], exact_cost[b]]
                        fast_before = _pair_key(np.square(1 - plan_pp(local_assignment, *local_bounds, 2)),
                                                repeel_acceptance)
                    else:
                        before_costs = _district_costs(local_geometry, local_assignment, [0, 1])
                    before_key = _pair_key(before_costs, repeel_acceptance)
                    before = sum(before_costs)
                    best_key, best_costs = before_key, before_costs
                else:
                    before = _pair_score(local_geometry, local_assignment, 0, 1)
                best, best_assignment, best_seeds = before, None, None
                if local_tolerance >= 0 and seed_mode == "repeel":
                    from peel_generator import peel
                    pts = centroids[members]
                    starts = _farthest_pair(pts) if repeel_seed == "farthest_pair" else [None]
                    attempts = []
                    for start in starts:
                        if stop_callback is not None:
                            stop_callback()
                        attempt = dict(start=start, status="peel_failed")
                        attempts.append(attempt)
                        try:
                            proposal, peel_log = peel(local_graph, local_population, pts,
                                                      (area[members], perimeter[members], local_weighted),
                                                      districts=2, growth="mix", mix=repeel_mix, first_seed=start,
                                                      objective=repeel_objective)
                            proposal = proposal.astype(np.int16)
                            grown_label = 0
                            if np.count_nonzero(proposal == local_assignment) < len(proposal) / 2:
                                proposal = 1 - proposal  # keep labels aligned with the old pair
                                grown_label = 1
                            attempt.update(status="invalid", proposal=proposal.copy(), grown_label=grown_label,
                                           iter_of=peel_log.get("iter_of"), seed=peel_log["districts"][0]["seed"])
                            totals = np.bincount(proposal, weights=local_population, minlength=2)
                            validate_plan(local_graph, local_population, proposal,
                                          GenerationOptions(districts=2, population_tolerance=local_tolerance))
                        except (RuntimeError, ValueError):
                            continue
                        if np.max(np.abs(totals - ideal)) > tolerance:
                            attempt["status"] = "population"
                            continue
                        if screen:
                            screen_stats["proposals"] += 1
                            fast = _pair_key(np.square(1 - plan_pp(proposal, *local_bounds, 2)), repeel_acceptance)
                            attempt["fast_key"] = fast
                            if fast[0] >= fast_before[0] + screen_margin:
                                attempt["status"] = "screened_out"
                                continue
                            screen_stats["exact_scored"] += 1
                        costs = _district_costs(local_geometry, proposal, [0, 1])
                        key = _pair_key(costs, repeel_acceptance)
                        attempt.update(status="scored", costs=costs)
                        if _key_better(key, best_key):
                            best_key, best_costs, best = key, costs, sum(costs)
                            best_assignment = proposal.copy()
                            best_seeds = (int(members[peel_log["districts"][0]["seed"]]), -1)
                    if pair_callback is not None:
                        pair_callback(dict(sweep=sweep, pair_index=pair_index, a=a, b=b, members=members,
                                           local_assignment=local_assignment.copy(), before_costs=before_costs,
                                           attempts=attempts, accepted=best_assignment is not None,
                                           best_assignment=best_assignment, best_costs=best_costs))
                elif local_tolerance >= 0:
                    if seed_mode == "farthest":
                        pts = centroids[members]
                        i, j = _farthest_pair(pts)
                        # Give each seed to the district whose current centroid it is nearer.
                        ca = pts[local_assignment == 0].mean(0)
                        cb = pts[local_assignment == 1].mean(0)
                        if (np.hypot(*(pts[i] - ca)) + np.hypot(*(pts[j] - cb))
                                > np.hypot(*(pts[j] - ca)) + np.hypot(*(pts[i] - cb))):
                            i, j = j, i
                        trial_seeds = [(int(members[i]), int(members[j]))]
                    else:
                        trial_ids = rng.choice(len(edges), size=min(seed_trials, len(edges)), replace=False)
                        trial_seeds = [edges[int(t)] for t in trial_ids]
                    for seed_a, seed_b in trial_seeds:
                        if stop_callback is not None:
                            stop_callback()
                        seeds = np.searchsorted(members, (seed_a, seed_b))
                        try:
                            proposal, totals = _grow_compactness(
                                local_graph, local_population, area[members], perimeter[members],
                                local_weighted, seeds, np.full(len(members), -1, dtype=np.int16),
                                rng, "concurrent", max_population=ideal + tolerance, verbose=False)
                            repair_options = GenerationOptions(districts=2,
                                population_tolerance=local_tolerance, concurrent_max_transfers=100)
                            deviation = np.max(np.abs(totals - pair_total / 2))
                            if deviation > local_tolerance + 5000:
                                continue
                            if deviation > local_tolerance:
                                totals, _ = _rebalance(local_graph, local_population, proposal,
                                                       totals, repair_options, rng)
                            validate_plan(local_graph, local_population, proposal, repair_options)
                        except (RuntimeError, ValueError):
                            continue
                        if np.max(np.abs(totals - ideal)) > tolerance:
                            continue
                        score = _pair_score(local_geometry, proposal, 0, 1)
                        if score < best - 1e-10:
                            best, best_assignment = score, proposal.copy()
                            best_seeds = (seed_a, seed_b)
                if best_assignment is not None:
                    changed = int(np.count_nonzero(best_assignment != local_assignment))
                    assignment[members] = np.where(best_assignment == 0, a, b)
                    if screen:
                        exact_cost[a], exact_cost[b] = best_costs
                    change = {"sweep": sweep, "district_a": a + 1, "district_b": b + 1,
                              "seed_a_index": best_seeds[0], "seed_b_index": best_seeds[1],
                              "blocks_changed": changed, "pair_least_squares_before": before,
                              "pair_least_squares_after": best}
                    if seed_mode == "repeel":
                        change.update(pair_min_pp_before=1 - np.sqrt(max(before_costs)),
                                      pair_min_pp_after=1 - np.sqrt(max(best_costs)))
                    changes.append(change)
                    state["accepted"] += 1
                    state["changed_this_pass"] = sorted(set(state["changed_this_pass"]) | {a, b})
                    print(f"Iota pass {sweep}: {a+1}/{b+1}, {before:.8f} -> {best:.8f}", flush=True)
            state["cursor"] = pair_index + 1
            checkpoint()
        if progress_callback is not None:
            progress_callback(sweep, assignment, state["accepted"])
        if state["accepted"] == 0:
            state.update(done=True, stop_reason="sampled_complete_pass_without_improvement")
        state["changed_last_pass"] = state.get("changed_this_pass", [])
        state.pop("pairs", None)
        checkpoint()
    validate_plan(graph, population, assignment, options)
    run_info.update(stop_reason=state.get("stop_reason", "sweep_limit"), sweeps=sweep,
                    seed_mode=seed_mode, pair_schedule=pair_schedule, repeel_mix=repeel_mix,
                    fast_screen=fast_screen, repeel_objective=repeel_objective, repeel_seed=repeel_seed,
                    repeel_acceptance=repeel_acceptance, **({"screen_" + k: v for k, v in screen_stats.items()}
                                                if fast_screen else {}))
    return assignment, changes, sweep


def optimize_saved_plan(plan_dir, seed_trials=4, random_seed=2026, snapshots=False,
                        output_root=None):
    plan_dir = Path(plan_dir).resolve()
    settings_path = plan_dir / "run_settings.json"
    if not settings_path.exists():
        settings_path = plan_dir.parent / "run_settings.json"
    settings = json.loads(settings_path.read_text())
    source_csv = plan_dir / "plan_optimized.csv"
    if not source_csv.exists():
        source_csv = plan_dir / "plan.csv"
    if not source_csv.exists():
        candidates = list(plan_dir.glob("plan_*.csv"))
        if len(candidates) != 1:
            raise ValueError("Expected exactly one source plan CSV")
        source_csv = candidates[0]
    source = pd.read_csv(source_csv, dtype={"GEOID20": str})
    if source.GEOID20.duplicated().any():
        raise ValueError("Source plan contains duplicate block IDs")
    project = Path(__file__).resolve().parent.parent  # project root (copied into final_model/)
    graph_options = GraphOptions(**settings.get(
        "graph_options", {"projected_crs": settings.get("projected_crs", "EPSG:5070")}))
    shapefile = Path(settings.get("shapefile", project / "data/ny/shapefiles/tl_2026_36_tabblock20.shp"))
    census_csv = Path(settings.get("census_p1_csv", project / "data/ny/census_block_pop/DECENNIALPL2020.P1-Data.csv"))
    all_ids, all_population, _, all_graph, _ = load_or_build_graph(
        shapefile, project / "outputs/shared/ny_block_adjacency.npz", graph_options)
    lookup = {block_id: i for i, block_id in enumerate(all_ids)}
    try:
        selected = np.array([lookup[block_id] for block_id in source.GEOID20], dtype=np.int32)
    except KeyError as error:
        raise ValueError(f"Source block absent from graph: {error}") from error
    graph = all_graph[selected][:, selected].tocsr()
    population = all_population[selected]
    assignment = source.district_id.to_numpy(dtype=np.int16) - 1
    tolerance = int(settings["generation_options"]["population_tolerance"])
    districts = int(settings["generation_options"]["districts"])
    validate_plan(graph, population, assignment,
                  GenerationOptions(districts=districts, population_tolerance=tolerance))
    all_geometry, all_census = load_statistics_inputs(
        shapefile, census_csv, all_ids, graph_options.projected_crs)
    geometry = all_geometry.iloc[selected].reset_index(drop=True)
    census = all_census.iloc[selected].reset_index(drop=True)
    _, before_stats = calculate_district_statistics(
        geometry, census, assignment, population.sum() / districts)
    output_root = (Path(output_root).resolve() if output_root is not None else
                   plan_dir.parent.parent if settings_path == plan_dir.parent / "run_settings.json"
                   else plan_dir.parent)
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = output_root / ("optimization_" + str(districts) + "d_iota_" +
                               datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") +
                               "_" + uuid4().hex[:6])
    output_dir.mkdir(parents=True, exist_ok=False)
    snapshot_files = []

    def progress(sweep, state, accepted):
        if sweep == 0:
            name = "iota_00_source"
        elif accepted == 0:
            name = f"iota_pass_{sweep:02d}_final_no_swap"
        elif sweep in (1, 2, 4, 8):
            name = f"iota_pass_{sweep:02d}_after_swaps"
        else:
            return
        snapshot_files.append((save_snapshot(output_dir / "snapshots", name,
                                              source.GEOID20, state), name))

    optimized, changes, sweeps = optimize_assignments(
        graph, population, geometry.to_numpy(), assignment, tolerance,
        seed_trials, random_seed, progress if snapshots else None)
    districts_gdf, stats = calculate_district_statistics(
        geometry, census, optimized, population.sum() / districts)
    before = float(np.square(1 - before_stats.polsby_popper).sum())
    after = float(np.square(1 - stats.polsby_popper).sum())
    if after > before + 1e-8:
        raise RuntimeError("Exact saved PP objective worsened")
    (output_dir / "run_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    pd.DataFrame({"GEOID20": source.GEOID20, "district_id": optimized + 1}).to_csv(
        output_dir / "plan_optimized.csv", index=False)
    (output_dir / "plan_optimized.csvt").write_text('"String","Integer"\n')
    stats.to_csv(output_dir / "district_stats_optimized.csv", index=False)
    districts_gdf.to_file(output_dir / "districts_optimized.gpkg", layer="districts",
                          driver="GPKG", engine="pyogrio")
    for change in changes:
        change["seed_a_geoid"] = str(source.GEOID20.iloc[change.pop("seed_a_index")])
        change["seed_b_geoid"] = str(source.GEOID20.iloc[change.pop("seed_b_index")])
    pd.DataFrame(changes).to_csv(output_dir / "accepted_changes.csv", index=False)
    details = {"source_plan": str(plan_dir), "source_plan_csv": str(source_csv),
               "method": "iota neighbor-pair concurrent PP regrowth",
               "seed_trials_per_pair": seed_trials, "random_seed": random_seed,
               "sweeps": sweeps, "accepted_swaps": len(changes),
               "stopped_reason": "complete_sweep_without_swap",
               "least_squares_before": before, "least_squares_after": after,
               "population_tolerance": tolerance, "district_count": districts,
               "block_count": len(source)}
    (output_dir / "optimization_details.json").write_text(json.dumps(details, indent=2) + "\n")
    if snapshots:
        for csv_path, name in snapshot_files:
            render_snapshot(csv_path, geometry, f"Iota · {name.replace('_', ' ')}")
    print(f"Saved iota result to {output_dir}", flush=True)
    return output_dir, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan_dir", type=Path)
    parser.add_argument("--seed-trials", type=int, default=4,
                        help="Random border edges tried per neighboring pair and sweep")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-root", type=Path,
                        help="Folder in which to save the new Iota optimization run")
    parser.add_argument("--snapshots", action="store_true",
                        help="Save labeled maps before and after selected full passes")
    args = parser.parse_args()
    optimize_saved_plan(args.plan_dir, args.seed_trials, args.seed, args.snapshots,
                        args.output_root)


if __name__ == "__main__":
    main()
