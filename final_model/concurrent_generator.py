"""Concurrent, population-aware growth on the cached census-block graph.

Block population, adjacency, and block-center coordinates guide allocation.
Growth and boundary transfer do not score compactness, race, elections, or any
other demographic attribute.
"""

from __future__ import annotations

import heapq

import numpy as np
from scipy.sparse.csgraph import connected_components


def _choose_seeds(pop, xy, districts, rng, method="current",
                  candidate_count=8, weighted_graph=None,
                  seed_distance_cap_m=5_000.0):
    """Choose seeds, with optional historical equal-population catchments."""
    positive = np.flatnonzero(pop > 0)
    if len(positive) < districts:
        raise ValueError("Not enough populated blocks for distinct district seeds")
    seeds = []
    preferred = np.full(len(pop), -1, dtype=np.int16)
    if method == "population_kmeans_plus_plus":
        from seed_selection import population_weighted_kmeans_plus_plus

        return population_weighted_kmeans_plus_plus(
            pop, xy, districts, rng, seed_distance_cap_m), preferred
    nearest_seed_hops = None
    if method == "graph_farthest":
        if weighted_graph is None:
            raise ValueError("graph_farthest requires the adjacency graph")
        nearest_seed_hops = np.full(len(pop), np.inf)

    def split(nodes, count):
        if count == 1:
            populated = nodes[pop[nodes] > 0]
            center = np.average(xy[populated], axis=0, weights=pop[populated])
            distance2 = np.sum((xy[populated] - center) ** 2, axis=1)
            preferred[nodes] = len(seeds)
            if method == "current":
                seeds.append(int(populated[np.argmin(distance2)]))
            elif method == "graph_farthest":
                if not seeds:
                    chosen = int(populated[np.argmin(distance2)])
                else:
                    # Maximize distance to the nearest existing seed, measured
                    # in graph edges, within this population catchment.
                    hops = nearest_seed_hops[populated]
                    farthest = populated[hops == hops.max()]
                    chosen = int(farthest[np.argmax(pop[farthest])])
                seeds.append(chosen)
                from scipy.sparse.csgraph import shortest_path

                nearest_seed_hops[:] = np.minimum(
                    nearest_seed_hops,
                    shortest_path(weighted_graph, directed=False,
                                  unweighted=True, indices=chosen),
                )
            else:
                from seed_selection import choose_starting_block

                seeds.append(choose_starting_block(
                    pop, xy, nodes, rng, method, candidate_count, weighted_graph
                ))
            return
        left_count = count // 2
        weighted_center = np.average(xy[nodes], axis=0, weights=pop[nodes])
        centered = xy[nodes] - weighted_center
        if np.count_nonzero(pop[nodes]) > 1:
            covariance = np.cov(centered.T, aweights=pop[nodes])
        else:
            covariance = np.cov(centered.T)
        _, vectors = np.linalg.eigh(covariance)
        direction = vectors[:, -1]
        angle = rng.uniform(-0.4, 0.4)
        rotation = np.array(((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))))
        direction = rotation @ direction
        order = nodes[np.argsort(centered @ direction, kind="stable")]
        target = pop[nodes].sum() * left_count / count
        cut = int(np.searchsorted(np.cumsum(pop[order]), target)) + 1
        cut = min(max(cut, left_count), len(order) - (count - left_count))
        split(order[:cut], left_count)
        split(order[cut:], count - left_count)

    split(np.arange(len(pop)), districts)
    return seeds, preferred


def _grow_together(graph, pop, xy, districts, rng, catchment_bias=1.0,
                   starting_block_method="current", seed_candidates_per_catchment=8,
                   weighted_graph=None, fixed_seeds=None, allow_displacement=False,
                   displacement_log=None, preferred_assignments=None, progress_callback=None):
    """Advance the least populated district by one adjacent block per turn."""
    n = len(pop)
    if fixed_seeds is None:
        seeds, preferred = _choose_seeds(
            pop, xy, districts, rng, starting_block_method,
            seed_candidates_per_catchment, weighted_graph
        )
    else:
        seeds = list(map(int, fixed_seeds))
        preferred = (np.full(n, -1, dtype=np.int16) if preferred_assignments is None
                     else np.asarray(preferred_assignments, dtype=np.int16))
    assignment = np.full(n, -1, dtype=np.int16)
    totals = np.zeros(districts, dtype=np.int64)
    frontiers = [[] for _ in range(districts)]
    seen = np.zeros((districts, n), dtype=bool)
    versions = np.zeros(districts, dtype=np.int64)
    active = []
    ideal = int(pop.sum()) / districts
    sizes = np.ones(districts, dtype=np.int64)
    boundary = [set() for _ in range(districts)] if allow_displacement else None
    displaced_nodes = set()
    displacement_count = 0

    def add_frontier(node, district):
        for neighbor in graph.indices[graph.indptr[node]:graph.indptr[node + 1]]:
            if assignment[neighbor] < 0 and not seen[district, neighbor]:
                seen[district, neighbor] = True
                priority = rng.random() + catchment_bias * int(preferred[neighbor] != district)
                heapq.heappush(frontiers[district], (priority, int(neighbor)))
            elif boundary is not None and assignment[neighbor] >= 0 and assignment[neighbor] != district:
                boundary[district].add(int(neighbor))
                boundary[int(assignment[neighbor])].add(int(node))

    def displace_for(district):
        nonlocal displacement_count
        if displacement_count >= options_displacement_limit:
            return False
        candidates = []
        for node in boundary[district]:
            owner = int(assignment[node])
            if owner < 0 or owner == district or node in displaced_nodes or sizes[owner] <= 1:
                continue
            if totals[owner] <= totals[district] + int(pop[node]):
                continue
            neighbors = graph.indices[graph.indptr[node]:graph.indptr[node + 1]]
            if not np.any(assignment[neighbors] == district):
                continue
            opens_frontier = bool(np.any(assignment[neighbors] < 0))
            candidates.append((opens_frontier, int(totals[owner] - totals[district]),
                               -float(np.linalg.norm(xy[node] - xy[seeds[district]])), node, owner))
        for _, _, _, node, owner in sorted(candidates, reverse=True)[:64]:
            # During growth use only a local sufficient condition for donor
            # connectivity. Ambiguous articulation cases are left to repair.
            neighbors = graph.indices[graph.indptr[node]:graph.indptr[node + 1]]
            own = neighbors[assignment[neighbors] == owner]
            if len(own) > 1:
                first_neighbors = graph.indices[graph.indptr[own[0]]:graph.indptr[own[0] + 1]]
                if not np.all(np.isin(own[1:], first_neighbors)):
                    continue
            if sizes[owner] <= 1:
                continue
            assignment[node] = district
            totals[district] += int(pop[node])
            totals[owner] -= int(pop[node])
            sizes[district] += 1
            sizes[owner] -= 1
            displaced_nodes.add(node)
            displacement_count += 1
            add_frontier(node, district)
            versions[district] += 1
            versions[owner] += 1
            heapq.heappush(active, (totals[district] / ideal, rng.random(), versions[district], district))
            heapq.heappush(active, (totals[owner] / ideal, rng.random(), versions[owner], owner))
            if displacement_log is not None:
                displacement_log.append((int(node), owner, district, int(pop[node]), "growth"))
            return True
        return False

    options_displacement_limit = min(5_000, n)

    for district, seed in enumerate(seeds):
        assignment[seed] = district
        totals[district] = int(pop[seed])
    for district, seed in enumerate(seeds):
        add_frontier(seed, district)
        heapq.heappush(active, (totals[district] / ideal, rng.random(), 0, district))

    assigned_count = districts
    if progress_callback is not None:
        progress_callback(assignment, assigned_count)
    while active:
        _, _, version, district = heapq.heappop(active)
        if version != versions[district]:
            continue
        frontier = frontiers[district]
        while frontier and assignment[frontier[0][1]] >= 0:
            heapq.heappop(frontier)
        if not frontier:
            if allow_displacement and assigned_count < n and totals[district] < ideal:
                displace_for(district)
            continue
        _, node = heapq.heappop(frontier)
        assignment[node] = district
        totals[district] += int(pop[node])
        sizes[district] += 1
        assigned_count += 1
        if progress_callback is not None and (assigned_count % 1000 == 0 or assigned_count == n):
            progress_callback(assignment, assigned_count)
        add_frontier(node, district)
        versions[district] += 1
        heapq.heappush(active, (totals[district] / ideal, rng.random(), versions[district], district))
    if assigned_count != n:
        raise RuntimeError(f"Concurrent growth left {n - assigned_count:,} blocks unassigned")
    return assignment, totals, seeds


def _grow_together_from_center(graph, pop, xy, block_area, districts, rng,
                               starting_block_method="current",
                               seed_candidates_per_catchment=8, weighted_graph=None):
    """Grow all districts, choosing each frontier block nearest its current centroid.

    The centroid is updated exactly from the projected area and centroid of
    every block already assigned to the district. Only graph-adjacent,
    unassigned blocks are eligible, so every growth step preserves contiguity.
    """
    n = len(pop)
    seeds, _ = _choose_seeds(
        pop, xy, districts, rng, starting_block_method,
        seed_candidates_per_catchment, weighted_graph
    )
    assignment = np.full(n, -1, dtype=np.int16)
    totals = np.zeros(districts, dtype=np.int64)
    district_area = np.zeros(districts, dtype=float)
    centroid_moment = np.zeros((districts, 2), dtype=float)
    frontiers = [set() for _ in range(districts)]
    versions = np.zeros(districts, dtype=np.int64)
    active = []
    ideal = int(pop.sum()) / districts

    def add_frontier(node, district):
        for neighbor in graph.indices[graph.indptr[node]:graph.indptr[node + 1]]:
            if assignment[neighbor] < 0:
                frontiers[district].add(int(neighbor))

    for district, seed in enumerate(seeds):
        assignment[seed] = district
        totals[district] = int(pop[seed])
        district_area[district] = float(block_area[seed])
        centroid_moment[district] = block_area[seed] * xy[seed]
    for district, seed in enumerate(seeds):
        add_frontier(seed, district)
        heapq.heappush(active, (totals[district] / ideal, rng.random(), 0, district))

    assigned_count = districts
    while active:
        _, _, version, district = heapq.heappop(active)
        if version != versions[district]:
            continue
        frontier = frontiers[district]
        frontier.difference_update([node for node in frontier if assignment[node] >= 0])
        if not frontier:
            continue
        candidates = np.fromiter(frontier, dtype=np.int32)
        center = centroid_moment[district] / district_area[district]
        delta = xy[candidates] - center
        distance2 = np.einsum("ij,ij->i", delta, delta)
        node = int(candidates[np.argmin(distance2)])
        frontier.remove(node)
        assignment[node] = district
        totals[district] += int(pop[node])
        district_area[district] += float(block_area[node])
        centroid_moment[district] += block_area[node] * xy[node]
        assigned_count += 1
        add_frontier(node, district)
        versions[district] += 1
        heapq.heappush(active, (totals[district] / ideal, rng.random(), versions[district], district))
    if assigned_count != n:
        raise RuntimeError(f"Center-based growth left {n - assigned_count:,} blocks unassigned")
    return assignment, totals, seeds


def _connected_after_removal(graph, assignment, donor, node, district_sizes):
    """Check an individual transfer without altering the donor district."""
    if district_sizes[donor] <= 1:
        return False
    neighbors = graph.indices[graph.indptr[node]:graph.indptr[node + 1]]
    own = neighbors[assignment[neighbors] == donor]
    if len(own) <= 1:
        return True
    # Most border blocks have neighbors connected locally even after removal.
    for first in own[1:]:
        adjacent = graph.indices[graph.indptr[own[0]]:graph.indptr[own[0] + 1]]
        if first not in adjacent:
            break
    else:
        return True
    # Most ordinary boundary blocks have a short alternate route around them.
    # Find that route locally before slicing the entire district subgraph.
    targets = set(int(neighbor) for neighbor in own)
    reached = {int(own[0])}
    queue = [int(own[0])]
    head = 0
    while head < len(queue) and len(reached) <= 128:
        current = queue[head]
        head += 1
        for neighbor in graph.indices[graph.indptr[current]:graph.indptr[current + 1]]:
            neighbor = int(neighbor)
            if neighbor != node and assignment[neighbor] == donor and neighbor not in reached:
                reached.add(neighbor)
                queue.append(neighbor)
        if targets.issubset(reached):
            return True
    keep = assignment == donor
    keep[node] = False
    return connected_components(graph[keep][:, keep], directed=False, return_labels=False) == 1


def _rebalance(graph, pop, assignment, totals, options, rng, transfer_log=None):
    """Transfer adjacent border blocks from larger to smaller districts."""
    districts = options.districts
    ideal = int(pop.sum()) / districts
    sizes = np.bincount(assignment, minlength=districts)
    pair_boundary = {}

    def refresh(node):
        owner = int(assignment[node])
        neighbors = graph.indices[graph.indptr[node]:graph.indptr[node + 1]]
        for recipient in range(districts):
            candidates = pair_boundary.get((owner, recipient))
            if candidates is not None:
                candidates.discard(node)
        for recipient in set(assignment[neighbors]) - {owner}:
            pair_boundary.setdefault((owner, int(recipient)), set()).add(node)

    for node in range(len(pop)):
        refresh(node)

    max_transfers = options.concurrent_max_transfers
    if max_transfers < 1:
        raise ValueError("concurrent_max_transfers must be positive")
    for transfer in range(max_transfers):
        if np.all(np.abs(totals - ideal) <= options.population_tolerance):
            return totals, transfer
        moved = False
        ranked_pairs = sorted(
            ((int(totals[donor] - totals[recipient]), donor, recipient)
             for (donor, recipient), nodes in pair_boundary.items()
             if nodes and totals[donor] > totals[recipient]),
            reverse=True,
        )
        for gap, donor, recipient in ranked_pairs:
            candidates = pair_boundary[(donor, recipient)]
            ranked_nodes = sorted(
                ((int(pop[node]) * (gap - int(pop[node])), rng.random(), node)
                 for node in candidates if 0 < pop[node] < gap),
                reverse=True,
            )
            for _, _, node in ranked_nodes:
                if not _connected_after_removal(graph, assignment, donor, node, sizes):
                    continue
                assignment[node] = recipient
                if transfer_log is not None:
                    transfer_log.append((int(node), donor, recipient, int(pop[node]), "population_repair"))
                totals[donor] -= int(pop[node])
                totals[recipient] += int(pop[node])
                sizes[donor] -= 1
                sizes[recipient] += 1
                for adjacent_district in range(districts):
                    existing = pair_boundary.get((donor, adjacent_district))
                    if existing is not None:
                        existing.discard(node)
                for changed in (node, *graph.indices[graph.indptr[node]:graph.indptr[node + 1]]):
                    refresh(int(changed))
                moved = True
                break
            if moved:
                break
        if not moved:
            break
        if (transfer + 1) % 500 == 0:
            print(f"Concurrent repair: {transfer + 1:,} transfers; maximum deviation {np.max(np.abs(totals - ideal)):,.0f}")
    raise RuntimeError(
        f"Concurrent growth could not meet tolerance after {transfer + 1:,} transfers; "
        f"maximum deviation {np.max(np.abs(totals - ideal)):,.0f} people"
    )


def generate_concurrent_plan(graph, pop, xy, options, seed, block_area=None,
                             block_choice="random", fixed_seeds=None, seed_log=None,
                             allow_displacement=False, displacement_log=None,
                             preferred_assignments=None):
    """Grow all districts together, then exchange border blocks until balanced."""
    from district_generator import validate_plan

    if options.districts < 1 or options.districts > len(pop):
        raise ValueError("Invalid number of districts")
    if graph.shape != (len(pop), len(pop)) or xy.shape != (len(pop), 2):
        raise ValueError("Graph, population, and coordinates have inconsistent sizes")
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Input graph must be connected")
    ideal = int(pop.sum()) / options.districts
    if pop.max() > ideal + options.population_tolerance:
        raise ValueError("At least one block exceeds the maximum district population")
    if not 0 <= options.concurrent_catchment_bias <= 1:
        raise ValueError("concurrent_catchment_bias must be between 0 and 1")
    if not 0 <= options.concurrent_initial_deviation_fraction <= 1:
        raise ValueError("concurrent_initial_deviation_fraction must be between 0 and 1")
    if block_choice not in {"random", "center"}:
        raise ValueError("block_choice must be 'random' or 'center'")
    if fixed_seeds is not None:
        fixed_seeds = np.asarray(fixed_seeds, dtype=np.int64)
        if (fixed_seeds.shape != (options.districts,)
                or np.any((fixed_seeds < 0) | (fixed_seeds >= len(pop)))
                or len(np.unique(fixed_seeds)) != options.districts):
            raise ValueError("fixed_seeds must contain one distinct valid block index per district")
        if block_choice != "random":
            raise ValueError("fixed_seeds currently supports random-frontier growth only")
    if preferred_assignments is not None:
        preferred_assignments = np.asarray(preferred_assignments)
        if preferred_assignments.shape != (len(pop),) or fixed_seeds is None:
            raise ValueError("preferred_assignments requires fixed_seeds and one assignment per block")
    from seed_selection import STARTING_BLOCK_METHODS, distance_graph

    if options.starting_block_method not in STARTING_BLOCK_METHODS:
        raise ValueError(f"Unknown starting block method: {options.starting_block_method}")
    if options.seed_candidates_per_catchment < 1:
        raise ValueError("seed_candidates_per_catchment must be positive")
    weighted_graph = distance_graph(graph, xy) if options.starting_block_method == "graph_center" else None
    if block_choice == "center":
        block_area = np.asarray(block_area, dtype=float)
        if block_area.shape != (len(pop),) or np.any(~np.isfinite(block_area)) or np.any(block_area <= 0):
            raise ValueError("Center-based growth requires positive projected block areas aligned to the graph")

    last_error = None
    for attempt in range(options.plan_attempts):
        used_seed = seed + attempt
        rng = np.random.default_rng(used_seed)
        if block_choice == "center":
            assignment, totals, seeds = _grow_together_from_center(
                graph, pop, xy, block_area, options.districts, rng,
                options.starting_block_method, options.seed_candidates_per_catchment,
                weighted_graph
            )
        else:
            attempt_displacements = []
            assignment, totals, seeds = _grow_together(
                graph, pop, xy, options.districts, rng, options.concurrent_catchment_bias,
                options.starting_block_method, options.seed_candidates_per_catchment,
                weighted_graph, fixed_seeds, allow_displacement,
                attempt_displacements, preferred_assignments,
            )
        initial_deviation = float(np.max(np.abs(totals - ideal)))
        print(f"Concurrent growth: maximum initial deviation {initial_deviation:,.0f} people")
        if initial_deviation > max(
            10 * options.population_tolerance,
            options.concurrent_initial_deviation_fraction * ideal,
        ):
            last_error = RuntimeError("Growth left a large imbalance; retrying with new catchments")
            print(f"Concurrent attempt {attempt + 1} skipped: {last_error}")
            continue
        try:
            totals, transfers = _rebalance(
                graph, pop, assignment, totals, options, rng,
                attempt_displacements if allow_displacement else None,
            )
            validate_plan(graph, pop, assignment, options)
            print(f"Concurrent plan balanced after {transfers:,} transfers")
            if seed_log is not None:
                seed_log[:] = seeds
            if displacement_log is not None:
                displacement_log[:] = attempt_displacements
            return assignment, totals, used_seed
        except RuntimeError as error:
            last_error = error
            print(f"Concurrent attempt {attempt + 1} failed: {error}")
    raise RuntimeError(f"No valid concurrent plan after {options.plan_attempts} attempts: {last_error}")
