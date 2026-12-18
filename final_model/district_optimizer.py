"""Improve an existing district plan with coarse-to-fine connected patch changes.

Choose least squares across districts or Chebyshev minimax deviation from a
Polsby-Popper score of 1. Chebyshev ties are broken by least squares. Only
improving changes that preserve population and graph connectivity are accepted.
Source plans are read-only.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from district_generator import GraphOptions, GenerationOptions, load_or_build_graph, validate_plan
from plan_statistics import calculate_district_statistics, load_statistics_inputs


def _score(area, perimeter):
    pp = 4 * np.pi * area / np.square(perimeter)
    return np.square(1 - pp)


def _objective_values(district_scores, criterion):
    least_squares = float(np.sum(district_scores))
    maximum_deviation = float(np.sqrt(np.max(district_scores)))
    return (least_squares, maximum_deviation) if criterion == "least_squares" else (maximum_deviation, least_squares)


def _improves(candidate, current, criterion, tolerance=1e-12):
    if candidate[0] < current[0] - tolerance:
        return True
    return (criterion == "chebyshev" and abs(candidate[0] - current[0]) <= tolerance
            and candidate[1] < current[1] - tolerance)


def _other_maximums(district_scores):
    """Maximum PP deviation outside each ordered pair of districts."""
    deviations = np.sqrt(district_scores)
    count = len(deviations)
    result = np.zeros((count, count), dtype=float)
    for a in range(count):
        for b in range(a + 1, count):
            result[a, b] = result[b, a] = float(np.max(np.delete(deviations, (a, b)), initial=0.0))
    return result


def _connected_after_changes(graph, assignment, district, changes):
    mask = assignment == district
    for node, new_district in changes:
        mask[node] = new_district == district
    if not mask.any():
        return False
    return connected_components(graph[mask][:, mask], directed=False, return_labels=False) == 1


def _connected_patch(graph, assignment, district, seed, limit, rng):
    """Grow a connected, roughly compact patch from a boundary block."""
    patch = []
    seen = {int(seed)}
    frontier = deque([int(seed)])
    while frontier and len(patch) < limit:
        node = frontier.popleft()
        patch.append(node)
        neighbors = graph.indices[graph.indptr[node]:graph.indptr[node + 1]]
        for neighbor in rng.permutation(neighbors):
            neighbor = int(neighbor)
            if neighbor not in seen and assignment[neighbor] == district:
                seen.add(neighbor)
                frontier.append(neighbor)
    return patch


def _patch_perimeters(weighted, assignment, block_perimeter, perimeter, a, b, patch_a, patch_b):
    """Compute exact perimeters after simultaneous two-sided patch exchange."""
    changes = {node: b for node in patch_a}
    changes.update({node: a for node in patch_b})
    result_a = perimeter[a] - block_perimeter[patch_a].sum() + block_perimeter[patch_b].sum()
    result_b = perimeter[b] - block_perimeter[patch_b].sum() + block_perimeter[patch_a].sum()
    for node, new_owner in changes.items():
        old_owner = int(assignment[node])
        start, end = weighted.indptr[node], weighted.indptr[node + 1]
        for neighbor, length in zip(weighted.indices[start:end], weighted.data[start:end]):
            neighbor = int(neighbor)
            if neighbor in changes and neighbor < node:
                continue
            old_neighbor = int(assignment[neighbor])
            new_neighbor = changes.get(neighbor, old_neighbor)
            if old_owner == old_neighbor:
                if old_owner == a:
                    result_a += 2 * length
                elif old_owner == b:
                    result_b += 2 * length
            if new_owner == new_neighbor:
                if new_owner == a:
                    result_a -= 2 * length
                elif new_owner == b:
                    result_b -= 2 * length
    return result_a, result_b


def optimize_assignments(graph, population, geometry, assignment, tolerance, max_steps=500,
                         patch_sizes=(256, 128, 64, 32, 16, 8, 4), patch_trials=400,
                         random_seed=2026, criterion="least_squares", *,
                         boundary_data=None, exact_acceptance=False, checkpoint_callback=None,
                         stop_callback=None, run_info=None):
    """Return improved assignment and a log of accepted moves or swaps."""
    import shapely

    assignment = np.asarray(assignment, dtype=np.int16).copy()
    population = np.asarray(population, dtype=np.int64)
    geometry = np.asarray(geometry, dtype=object)
    districts = int(assignment.max()) + 1
    if graph.shape != (len(assignment), len(assignment)):
        raise ValueError("Assignment and graph sizes differ")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if patch_trials < 0 or any(size < 2 for size in patch_sizes):
        raise ValueError("patch_trials must be nonnegative and patch sizes at least 2")
    if criterion not in ("least_squares", "chebyshev"):
        raise ValueError("criterion must be least_squares or chebyshev")
    options = GenerationOptions(districts=districts, population_tolerance=tolerance)
    validate_plan(graph, population, assignment, options)

    if boundary_data is None:
        from compactness_generator import measure_boundaries
        boundary_data = measure_boundaries(graph, geometry)
    block_area, block_perimeter, weighted = boundary_data
    left, right = sparse.triu(graph, k=1).nonzero()
    shared_length = np.asarray(weighted[left, right]).ravel()
    shared = np.zeros((len(assignment), districts), dtype=float)
    np.add.at(shared, (left, assignment[right]), shared_length)
    np.add.at(shared, (right, assignment[left]), shared_length)

    area = np.bincount(assignment, weights=block_area, minlength=districts)
    inside = assignment[left] == assignment[right]
    perimeter = (
        np.bincount(assignment, weights=block_perimeter, minlength=districts)
        - 2 * np.bincount(assignment[left[inside]], weights=shared_length[inside], minlength=districts)
    )
    if exact_acceptance:
        for d in range(districts):
            polygon = shapely.union_all(geometry[assignment == d])
            area[d], perimeter[d] = shapely.area(polygon), shapely.length(polygon)
    totals = np.bincount(assignment, weights=population, minlength=districts).astype(np.int64)
    ideal = int(population.sum()) / districts
    district_scores = _score(area, perimeter)
    old_values = _objective_values(district_scores, criterion)
    initial_values = old_values
    other_maximums = _other_maximums(district_scores) if criterion == "chebyshev" else None
    log = []

    def candidate_values(a, b, new_area_a, new_perim_a, new_area_b, new_perim_b):
        score_a = _score(new_area_a, new_perim_a)
        score_b = _score(new_area_b, new_perim_b)
        least_squares = old_values[1 if criterion == "chebyshev" else 0] + (
            score_a + score_b - district_scores[a] - district_scores[b]
        )
        if criterion == "least_squares":
            return least_squares, np.zeros_like(least_squares)
        maximum = np.maximum(np.maximum(np.sqrt(score_a), np.sqrt(score_b)), other_maximums[a, b])
        return maximum, least_squares

    def exact_candidate(changes, a, b):
        proposed = assignment.copy()
        for node, owner in changes:
            proposed[node] = owner
        candidate_scores = district_scores.copy()
        measurements = {}
        for d in (a, b):
            polygon = shapely.union_all(geometry[proposed == d])
            measurements[d] = (float(shapely.area(polygon)), float(shapely.length(polygon)))
            candidate_scores[d] = _score(*measurements[d])
        values = _objective_values(candidate_scores, criterion)
        return values, measurements

    def apply_changes(changes, a, b, kind, predicted_values, phase):
        nonlocal old_values, district_scores, other_maximums
        measurements = None
        if exact_acceptance:
            values, measurements = exact_candidate(changes, a, b)
            if not _improves(values, old_values, criterion, tolerance=1e-10):
                return False
        for node, new_district in changes:
            old_district = int(assignment[node])
            neighbors = weighted.indices[weighted.indptr[node]:weighted.indptr[node + 1]]
            weights = weighted.data[weighted.indptr[node]:weighted.indptr[node + 1]]
            for neighbor, weight in zip(neighbors, weights):
                shared[neighbor, old_district] -= weight
                shared[neighbor, new_district] += weight
            assignment[node] = new_district
        for district in (a, b):
            mask = assignment == district
            area[district] = float(block_area[mask].sum())
            perimeter[district] = float(block_perimeter[mask].sum())
            in_district = (assignment[left] == district) & (assignment[right] == district)
            perimeter[district] -= 2 * float(shared_length[in_district].sum())
            totals[district] = int(population[mask].sum())
        if measurements is not None:
            for d, (exact_area, exact_perimeter) in measurements.items():
                area[d], perimeter[d] = exact_area, exact_perimeter
        district_scores = _score(area, perimeter)
        new_values = _objective_values(district_scores, criterion)
        if not _improves(new_values, old_values, criterion, tolerance=1e-10):
            raise RuntimeError("A proposed change did not improve the exact objective")
        previous_values = old_values
        old_values = new_values
        if criterion == "chebyshev":
            other_maximums = _other_maximums(district_scores)
        log.append({"step": len(log) + 1, "phase": phase, "kind": kind,
                    "block_a": int(changes[0][0]),
                    "block_b": int(changes[-1][0]) if len(changes) > 1 else None,
                    "blocks_changed": len(changes), "district_a": a + 1,
                    "district_b": b + 1, "objective": new_values[0],
                    "improvement": previous_values[0] - new_values[0],
                    "tie_breaker_least_squares": new_values[1] if criterion == "chebyshev" else new_values[0]})

        if checkpoint_callback is not None:
            checkpoint_callback(assignment, {"changes": log, "phase": phase})
        return True

    if run_info is None:
        run_info = {}
    run_info["stop_reason"] = "fine_step_limit"
    rng = np.random.default_rng(random_seed)
    for size in patch_sizes:
        accepted = 0
        feasible_count = 0
        better_count = 0
        connected_count = 0
        # Refresh boundary seeds after an accepted change, so the next proposal
        # uses the current map. A random boundary edge supplies both seeds.
        border = assignment[left] != assignment[right]
        boundary_index = np.flatnonzero(border)
        for trial in range(patch_trials):
            if stop_callback is not None:
                stop_callback()
            if not len(boundary_index):
                break
            edge = int(boundary_index[rng.integers(len(boundary_index))])
            seed_a, seed_b = int(left[edge]), int(right[edge])
            a, b = int(assignment[seed_a]), int(assignment[seed_b])
            patch_a = _connected_patch(graph, assignment, a, seed_a, size, rng)
            if len(patch_a) < max(2, size // 2):
                continue
            # First consider transferring the whole patch in one direction.
            # This can move large low-population areas without forcing an
            # exchange that adds unnecessary boundary on the other side.
            pop_a = int(population[patch_a].sum())
            best = None
            if (abs(totals[a] - pop_a - ideal) <= tolerance
                    and abs(totals[b] + pop_a - ideal) <= tolerance):
                feasible_count += 1
                new_perim_a, new_perim_b = _patch_perimeters(
                    weighted, assignment, block_perimeter, perimeter, a, b, patch_a, []
                )
                values = tuple(float(x) for x in candidate_values(
                    a, b, area[a] - block_area[patch_a].sum(), new_perim_a,
                    area[b] + block_area[patch_a].sum(), new_perim_b
                ))
                if _improves(values, old_values, criterion):
                    best = (values, [])
            # Grow the opposite patch far enough to find a population-matched
            # prefix. Every prefix is connected and touches the other district.
            patch_b_full = _connected_patch(graph, assignment, b, seed_b, 2 * size, rng)
            if len(patch_b_full) >= max(2, size // 2):
                prefix_pop_b = np.cumsum(population[patch_b_full])
                valid_prefixes = np.arange(max(2, size // 2) - 1, len(patch_b_full))
                feasible = valid_prefixes[
                    (np.abs(totals[a] - pop_a + prefix_pop_b[valid_prefixes] - ideal) <= tolerance)
                    & (np.abs(totals[b] + pop_a - prefix_pop_b[valid_prefixes] - ideal) <= tolerance)
                ]
                if len(feasible):
                    feasible_count += 1
                    closest = feasible[np.argmin(np.abs(prefix_pop_b[feasible] - pop_a))]
                    choices = np.unique(np.r_[closest, rng.choice(feasible, size=min(3, len(feasible)), replace=False)])
                    for last in choices:
                        patch_b = patch_b_full[:int(last) + 1]
                        new_area_a = area[a] - block_area[patch_a].sum() + block_area[patch_b].sum()
                        new_area_b = area[b] - block_area[patch_b].sum() + block_area[patch_a].sum()
                        new_perim_a, new_perim_b = _patch_perimeters(
                            weighted, assignment, block_perimeter, perimeter, a, b, patch_a, patch_b
                        )
                        values = tuple(float(x) for x in candidate_values(
                            a, b, new_area_a, new_perim_a, new_area_b, new_perim_b
                        ))
                        if (_improves(values, old_values, criterion)
                                and (best is None or values < best[0])):
                            best = (values, patch_b)
            if best is None:
                continue
            better_count += 1
            values, patch_b = best
            changes = [(node, b) for node in patch_a] + [(node, a) for node in patch_b]
            if not _connected_after_changes(graph, assignment, a, changes):
                continue
            if not _connected_after_changes(graph, assignment, b, changes):
                continue
            connected_count += 1
            if not apply_changes(changes, a, b, "patch_swap" if patch_b else "patch_move", values, f"patch_{size}"):
                continue
            accepted += 1
            boundary_index = np.flatnonzero(assignment[left] != assignment[right])
        print(f"Patch size {size}: {accepted} accepted in {patch_trials} trials "
              f"({feasible_count} population-feasible, {better_count} improving, "
              f"{connected_count} connected); "
              f"objective {old_values[0]:.6f}", flush=True)

    for step in range(max_steps):
        if stop_callback is not None:
            stop_callback()
        border = assignment[left] != assignment[right]
        edge_a, edge_b = left[border], right[border]
        edge_length = shared_length[border]
        if not len(edge_a):
            run_info["stop_reason"] = "no_boundary"
            break

        # Consider each node once per adjacent target district.
        move_key = np.unique(np.r_[
            edge_a * districts + assignment[edge_b],
            edge_b * districts + assignment[edge_a],
        ])
        nodes = move_key // districts
        target = move_key % districts
        source = assignment[nodes]
        new_source_pop = totals[source] - population[nodes]
        new_target_pop = totals[target] + population[nodes]
        allowed = ((np.abs(new_source_pop - ideal) <= tolerance)
                   & (np.abs(new_target_pop - ideal) <= tolerance))
        nodes, source, target = nodes[allowed], source[allowed], target[allowed]
        source_perimeter = perimeter[source] - block_perimeter[nodes] + 2 * shared[nodes, source]
        target_perimeter = perimeter[target] + block_perimeter[nodes] - 2 * shared[nodes, target]
        move_primary, move_secondary = candidate_values(
            source, target, area[source] - block_area[nodes], source_perimeter,
            area[target] + block_area[nodes], target_perimeter
        )

        # Exchange adjacent boundary blocks simultaneously. Connectivity is
        # checked on the final two-district assignment, not an intermediate move.
        district_a, district_b = assignment[edge_a], assignment[edge_b]
        swap_pop_a = totals[district_a] - population[edge_a] + population[edge_b]
        swap_pop_b = totals[district_b] - population[edge_b] + population[edge_a]
        allowed = ((np.abs(swap_pop_a - ideal) <= tolerance)
                   & (np.abs(swap_pop_b - ideal) <= tolerance))
        swap_a, swap_b = edge_a[allowed], edge_b[allowed]
        swap_district_a, swap_district_b = district_a[allowed], district_b[allowed]
        swap_shared = edge_length[allowed]
        swap_area_a = area[swap_district_a] - block_area[swap_a] + block_area[swap_b]
        swap_area_b = area[swap_district_b] - block_area[swap_b] + block_area[swap_a]
        swap_perimeter_a = (
            perimeter[swap_district_a] - block_perimeter[swap_a]
            + 2 * shared[swap_a, swap_district_a] + block_perimeter[swap_b]
            - 2 * (shared[swap_b, swap_district_a] - swap_shared)
        )
        swap_perimeter_b = (
            perimeter[swap_district_b] - block_perimeter[swap_b]
            + 2 * shared[swap_b, swap_district_b] + block_perimeter[swap_a]
            - 2 * (shared[swap_a, swap_district_b] - swap_shared)
        )
        swap_primary, swap_secondary = candidate_values(
            swap_district_a, swap_district_b, swap_area_a, swap_perimeter_a,
            swap_area_b, swap_perimeter_b
        )

        candidates = []
        move_allowed = move_primary < old_values[0] - 1e-12
        swap_allowed = swap_primary < old_values[0] - 1e-12
        if criterion == "chebyshev":
            move_allowed |= ((np.abs(move_primary - old_values[0]) <= 1e-12)
                             & (move_secondary < old_values[1] - 1e-12))
            swap_allowed |= ((np.abs(swap_primary - old_values[0]) <= 1e-12)
                             & (swap_secondary < old_values[1] - 1e-12))
        candidates.extend((float(move_primary[i]), float(move_secondary[i]), "move", i)
                          for i in np.flatnonzero(move_allowed))
        candidates.extend((float(swap_primary[i]), float(swap_secondary[i]), "swap", i)
                          for i in np.flatnonzero(swap_allowed))
        candidates.sort()
        chosen = None
        for primary, secondary, kind, i in candidates:
            if kind == "move":
                node, a, b = int(nodes[i]), int(source[i]), int(target[i])
                changes = ((node, b),)
                if not _connected_after_changes(graph, assignment, a, changes):
                    continue
                chosen = ((primary, secondary), kind, changes, a, b)
            else:
                node_a, node_b = int(swap_a[i]), int(swap_b[i])
                a, b = int(swap_district_a[i]), int(swap_district_b[i])
                changes = ((node_a, b), (node_b, a))
                if not _connected_after_changes(graph, assignment, a, changes):
                    continue
                if not _connected_after_changes(graph, assignment, b, changes):
                    continue
                chosen = ((primary, secondary), kind, changes, a, b)
            values, kind, changes, a, b = chosen
            if apply_changes(changes, a, b, kind, values, "fine"):
                break
            chosen = None
        if chosen is None:
            run_info["stop_reason"] = "no_improving_valid_fine_proposal"
            break
        if (step + 1) % 25 == 0:
            print(f"Fine tuning: {step + 1} changes; {criterion} objective {old_values[0]:.6f}", flush=True)

    validate_plan(graph, population, assignment, options)
    print(f"Optimization complete: {len(log)} changes; objective {initial_values[0]:.6f} → {old_values[0]:.6f}")
    return assignment, log, initial_values[0], old_values[0]


def optimize_saved_plan(plan_dir, max_steps=500, patch_sizes=(256, 128, 64, 32, 16, 8, 4),
                        patch_trials=400, random_seed=2026, criterion="least_squares"):
    plan_dir = Path(plan_dir).resolve()
    run_dir = plan_dir.parent
    settings_path = plan_dir / "run_settings.json"
    if settings_path.exists():
        output_root = plan_dir.parent
    else:
        settings_path = run_dir / "run_settings.json"
        output_root = run_dir.parent
    settings = json.loads(settings_path.read_text())
    source_plan_csv = plan_dir / "plan_optimized.csv"
    if not source_plan_csv.exists():
        source_plan_csv = plan_dir / "plan.csv"
        if not source_plan_csv.exists():
            source_candidates = list(plan_dir.glob("plan_*.csv"))
            if len(source_candidates) != 1:
                raise ValueError("Expected one source plan CSV in the plan directory")
            source_plan_csv = source_candidates[0]
    source = pd.read_csv(source_plan_csv, dtype={"GEOID20": str})
    if source["GEOID20"].duplicated().any():
        raise ValueError("Source plan has duplicate block IDs")
    project_dir = Path(__file__).resolve().parent.parent  # project root (copied into a model folder)
    shapefile = Path(settings.get(
        "shapefile", project_dir / "data/ny/shapefiles/tl_2026_36_tabblock20.shp"))
    census_csv = Path(settings.get(
        "census_p1_csv", project_dir / "data/ny/census_block_pop/DECENNIALPL2020.P1-Data.csv"))
    graph_options = GraphOptions(**settings["graph_options"])
    full_ids, full_pop, full_xy, full_graph, bridges = load_or_build_graph(
        shapefile, project_dir / "outputs/shared/ny_block_adjacency.npz", graph_options
    )
    lookup = {block_id: i for i, block_id in enumerate(full_ids)}
    try:
        selected = np.array([lookup[block_id] for block_id in source["GEOID20"]], dtype=np.int32)
    except KeyError as error:
        raise ValueError(f"Source plan contains a block absent from the graph: {error}") from error
    omitted = int(settings.get("omitted_water_only_blocks",
                               settings.get("removed_water_blocks", 0)))
    if len(selected) != len(full_ids) - omitted:
        raise ValueError("Source plan block count does not match its run settings")
    ids, pop = full_ids[selected], full_pop[selected]
    graph = full_graph[selected][:, selected].tocsr()
    assignment = source["district_id"].to_numpy(dtype=np.int16) - 1
    tolerance = int(settings["generation_options"]["population_tolerance"])
    districts_count = int(settings["generation_options"]["districts"])
    validate_plan(graph, pop, assignment, GenerationOptions(
        districts=districts_count, population_tolerance=tolerance
    ))
    full_geometry, full_census = load_statistics_inputs(
        shapefile, census_csv, full_ids, graph_options.projected_crs
    )
    geometry = full_geometry.iloc[selected].reset_index(drop=True)
    census = full_census.iloc[selected].reset_index(drop=True)
    optimized, log, before, after = optimize_assignments(
        graph, pop, geometry.to_numpy(), assignment, tolerance, max_steps=max_steps,
        patch_sizes=patch_sizes, patch_trials=patch_trials, random_seed=random_seed,
        criterion=criterion
    )
    ideal = int(pop.sum()) / districts_count
    districts, stats = calculate_district_statistics(geometry, census, optimized, ideal)
    final_scores = np.square(1 - stats["polsby_popper"].to_numpy())
    exact_after = _objective_values(final_scores, criterion)[0]
    if abs(exact_after - after) > 1e-8:
        raise ValueError("Incremental compactness does not match dissolved geometry")
    source_stats_csv = plan_dir / "district_stats_optimized.csv"
    if not source_stats_csv.exists():
        source_stats_csv = next(plan_dir.glob("district_stats_*.csv"))
    original_stats = pd.read_csv(source_stats_csv)
    source_scores = np.square(1 - original_stats["polsby_popper"].to_numpy())
    exact_before = _objective_values(source_scores, criterion)[0]
    if abs(exact_before - before) > 1e-8:
        raise ValueError("Source compactness does not match block geometry")
    if not _improves((exact_after, float(final_scores.sum()) if criterion == "chebyshev" else 0.0),
                     (exact_before, float(source_scores.sum()) if criterion == "chebyshev" else 0.0),
                     criterion, tolerance=1e-10):
        raise RuntimeError("No improving connected patch or boundary change was found")

    output_name = (f"optimization_{districts_count}d_pp_{criterion}_"
                   f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}_{uuid4().hex[:6]}")
    output_dir = output_root / output_name
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "run_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    pd.DataFrame({"GEOID20": ids, "district_id": optimized + 1}).to_csv(
        output_dir / "plan_optimized.csv", index=False
    )
    (output_dir / "plan_optimized.csvt").write_text('"String","Integer"\n')
    stats.to_csv(output_dir / "district_stats_optimized.csv", index=False)
    districts.to_file(output_dir / "districts_optimized.gpkg", layer="districts", driver="GPKG", engine="pyogrio")
    for row in log:
        row["block_a"] = str(ids[row["block_a"]])
        row["block_b"] = str(ids[row["block_b"]]) if row["block_b"] is not None else None
    pd.DataFrame(log).to_csv(output_dir / "accepted_changes.csv", index=False)
    previous_changes = plan_dir / "accepted_changes_all.csv"
    if not previous_changes.exists():
        previous_changes = plan_dir / "accepted_changes.csv"
    if previous_changes.exists():
        combined = pd.concat([pd.read_csv(previous_changes, dtype={"block_a": str, "block_b": str,
                                                               "GEOID20": str}),
                              pd.DataFrame(log)], ignore_index=True)
        combined["step"] = np.arange(1, len(combined) + 1)
    else:
        combined = pd.DataFrame(log)
    combined.to_csv(output_dir / "accepted_changes_all.csv", index=False)
    prior_details_path = plan_dir / "optimization_details.json"
    prior_details = json.loads(prior_details_path.read_text()) if prior_details_path.exists() else None
    details = {
        "source_plan": str(plan_dir), "source_plan_csv": str(source_plan_csv),
        "original_source_plan": prior_details.get("original_source_plan", prior_details["source_plan"])
        if prior_details else str(plan_dir),
        "method": "coarse-to-fine connected patch swaps, boundary moves, and adjacent one-for-one swaps",
        "criterion": criterion,
        "objective": ("sum((1 - polsby_popper)^2)" if criterion == "least_squares"
                      else "max(abs(1 - polsby_popper)) with least-squares tie-breaker"),
        "max_steps": max_steps,
        "patch_sizes": list(patch_sizes), "patch_trials_per_size": patch_trials,
        "random_seed": random_seed,
        "accepted_patch_changes": sum(row["phase"].startswith("patch_") for row in log),
        "blocks_moved_in_patch_changes": sum(row["blocks_changed"] for row in log if row["phase"].startswith("patch_")),
        "accepted_changes": len(log), "population_tolerance": tolerance,
        "total_accepted_changes": len(combined),
        "fine_tuning_stopped_reason": "local_optimum" if sum(row["phase"] == "fine" for row in log) < max_steps else "step_limit",
        "stopped_reason": "local_optimum" if sum(row["phase"] == "fine" for row in log) < max_steps else "step_limit",
        "district_count": districts_count, "block_count": len(ids),
        "objective_before": exact_before, "objective_after": exact_after,
        "least_squares_before": float(source_scores.sum()),
        "least_squares_after": float(final_scores.sum()),
        "maximum_pp_deviation_before": float(np.sqrt(source_scores.max())),
        "maximum_pp_deviation_after": float(np.sqrt(final_scores.max())),
        "objective_original": (
            prior_details.get("objective_original",
                              prior_details.get("objective_before", exact_before))
            if prior_details and prior_details.get("criterion") == criterion
            else (prior_details.get("least_squares_before", exact_before)
                  if prior_details and criterion == "least_squares"
                  else (1 - prior_details["minimum_pp_before"]
                        if prior_details and criterion == "chebyshev"
                        and "minimum_pp_before" in prior_details else exact_before))
        ),
        "mean_pp_before": float(original_stats["polsby_popper"].mean()),
        "mean_pp_after": float(stats["polsby_popper"].mean()),
        "minimum_pp_before": float(original_stats["polsby_popper"].min()),
        "minimum_pp_after": float(stats["polsby_popper"].min()),
        "maximum_population_deviation": float(np.max(np.abs(stats["population"] - ideal))),
        "projected_crs": graph_options.projected_crs,
        "recorded_bridge_edges": len(bridges),
    }
    (output_dir / "optimization_details.json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"Saved optimized plan to {output_dir}")
    return output_dir, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan_dir", type=Path, help="Completed source plan directory")
    parser.add_argument("--max-steps", type=int, default=500, help="Maximum accepted fine-tuning changes")
    parser.add_argument("--patch-sizes", type=int, nargs="+", default=[256, 128, 64, 32, 16, 8, 4],
                        help="Connected patch sizes, in coarse-to-fine order")
    parser.add_argument("--patch-trials", type=int, default=400,
                        help="Random boundary proposals at each patch size")
    parser.add_argument("--seed", type=int, default=2026, help="Patch proposal random seed")
    parser.add_argument("--criterion", choices=("least_squares", "chebyshev"),
                        default="least_squares", help="Compactness objective (default: least_squares)")
    args = parser.parse_args()
    optimize_saved_plan(args.plan_dir, max_steps=args.max_steps,
                        patch_sizes=tuple(args.patch_sizes), patch_trials=args.patch_trials,
                        random_seed=args.seed, criterion=args.criterion)


if __name__ == "__main__":
    main()
