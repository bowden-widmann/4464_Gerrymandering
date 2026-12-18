"""Concurrent district growth that scores adjacent blocks by Polsby–Popper change."""

from __future__ import annotations

import heapq

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from concurrent_generator import _choose_seeds, _rebalance


class IncompleteGrowthError(RuntimeError):
    """Growth stopped before coverage; preserve the partial map for diagnosis."""

    def __init__(self, message, assignment, totals):
        super().__init__(message)
        self.assignment = assignment.copy()
        self.totals = totals.copy()


def measure_boundaries(graph, geometry):
    """Return projected block areas, perimeters, and graph-edge shared lengths."""
    import shapely

    polygons = geometry.to_numpy() if hasattr(geometry, "to_numpy") else np.asarray(geometry)
    if len(polygons) != graph.shape[0]:
        raise ValueError("Block geometry must be aligned with the generation graph")
    boundaries = shapely.boundary(polygons)
    area = shapely.area(polygons)
    perimeter = shapely.length(boundaries)
    if np.any(~np.isfinite(area)) or np.any(area <= 0) or np.any(perimeter <= 0):
        raise ValueError("Every block needs positive projected area and perimeter")
    left, right = sparse.triu(graph, k=1).nonzero()
    shared = np.empty(len(left), dtype=float)
    for start in range(0, len(left), 20_000):
        end = min(start + 20_000, len(left))
        shared[start:end] = shapely.length(
            shapely.intersection(boundaries[left[start:end]], boundaries[right[start:end]])
        )
    weighted = sparse.csr_matrix(
        (np.r_[shared, shared], (np.r_[left, right], np.r_[right, left])),
        shape=graph.shape,
    )
    weighted.sort_indices()
    return area, perimeter, weighted


def _grow_compactness(graph, pop, area, perimeter, weighted, seeds, preferred, rng,
                      growth_order="concurrent", max_population=None,
                      progress_callback=None, feasible_lower=None, verbose=True,
                      finish_uncapped=False, finish_log=None):
    """Choose each district's next block by PP, with selectable turn order.

    finish_uncapped: if capped/guarded growth stalls with blocks unassigned,
    lift the cap and guard once and keep growing by PP into the leftover
    territory (population repair must then fix the overshoot). Off by default.
    """
    districts = len(seeds)
    n = len(pop)
    ideal = float(pop.sum()) / districts
    assignment = np.full(n, -1, dtype=np.int16)
    assignment[seeds] = np.arange(districts, dtype=np.int16)
    totals = pop[seeds].astype(np.int64).copy()
    district_area = area[seeds].copy()
    district_perimeter = perimeter[seeds].copy()
    # An unassigned block's total shared boundary with each district. The
    # matrix is small enough for the NY graph (26 x roughly 289,000 blocks).
    shared_to_district = np.zeros((districts, n), dtype=np.float32)
    frontiers = [set() for _ in range(districts)]
    versions = np.zeros(districts, dtype=np.int64)
    active = []

    def extend_frontier(node, district):
        start, end = weighted.indptr[node:node + 2]
        neighbors = weighted.indices[start:end]
        free = assignment[neighbors] < 0
        candidates = neighbors[free]
        shared_to_district[district, candidates] += weighted.data[start:end][free]
        frontiers[district].update(map(int, candidates))

    for district, seed in enumerate(seeds):
        extend_frontier(int(seed), district)
        heapq.heappush(active, (totals[district] / ideal, rng.random(), 0, district))

    assigned_count = districts
    if progress_callback is not None:
        progress_callback(assignment, assigned_count)
    deferred = set()
    last_deferred_requeue_count = -1

    def preserves_remaining_access(node, district):
        """Do not strand a hungry district or cut the free graph apart."""
        neighbors = graph.indices[graph.indptr[node]:graph.indptr[node + 1]]
        free_neighbors = neighbors[assignment[neighbors] < 0]
        if (totals[district] + pop[node] < feasible_lower
                and len(frontiers[district]) == 1 and len(free_neighbors) == 0):
            return False
        for other in range(districts):
            if (other != district and totals[other] < feasible_lower
                    and node in frontiers[other] and len(frontiers[other]) == 1):
                return False
        if np.all(totals >= feasible_lower):
            return True
        return True
    current_district = 0
    has_catchments = bool(np.any(preferred >= 0))
    exhausted = np.zeros(districts, dtype=bool)
    finishing = False
    while True:
      while assigned_count < n:
          if growth_order == "sequential":
              while (current_district < districts and
                     (totals[current_district] >= ideal or exhausted[current_district])):
                  current_district += 1
              if current_district < districts:
                  district = current_district
              else:
                  available = np.flatnonzero(~exhausted)
                  if len(available) == 0:
                      break
                  district = int(available[np.argmin(totals[available])])
          else:
              if not active:
                  if not deferred or assigned_count == last_deferred_requeue_count:
                      break
                  for waiting in deferred:
                      heapq.heappush(active, (totals[waiting] / ideal, rng.random(),
                                              versions[waiting], waiting))
                  deferred.clear()
                  last_deferred_requeue_count = assigned_count
              if assigned_count - last_deferred_requeue_count >= 1000 and deferred:
                  for waiting in deferred:
                      heapq.heappush(active, (totals[waiting] / ideal, rng.random(),
                                              versions[waiting], waiting))
                  deferred.clear()
                  last_deferred_requeue_count = assigned_count
              _, _, version, district = heapq.heappop(active)
              if version != versions[district]:
                  continue
          frontier = frontiers[district]
          candidates = np.fromiter(frontier, dtype=np.int32)
          if len(candidates) == 0:
              exhausted[district] = True
              continue
          candidates = candidates[assignment[candidates] < 0]
          if max_population is not None:
              candidates = candidates[totals[district] + pop[candidates] <= max_population]
          if len(candidates) == 0:
              exhausted[district] = True
              continue
          # Equal-population spatial catchments limit early cross-district
          # encroachment. If none of this district's own catchment is reachable,
          # it may still grow across the catchment boundary and assign every block.
          own_catchment = candidates[preferred[candidates] == district]
          if len(own_catchment):
              candidates = own_catchment
          elif has_catchments and growth_order == "sequential" and current_district < districts:
              # Complete this district's own catchment before opening another
              # one. The final coverage phase may cross catchment boundaries.
              current_district += 1
              continue
          # The PP before this move is constant for all candidates, so ranking
          # by the resulting PP is exactly ranking by improvement (or least loss).
          next_area = district_area[district] + area[candidates]
          next_perimeter = (district_perimeter[district] + perimeter[candidates]
                            - 2 * shared_to_district[district, candidates])
          score = 4 * np.pi * next_area / np.square(next_perimeter)
          if feasible_lower is None:
              node = int(candidates[np.argmax(score)])
          else:
              node = None
              for index in np.argsort(score)[::-1]:
                  candidate = int(candidates[index])
                  if preserves_remaining_access(candidate, district):
                      node = candidate
                      break
              if node is None:
                  if growth_order == "sequential":
                      # No eligible move: advance instead of retrying forever.
                      exhausted[district] = True
                  deferred.add(district)
                  continue
          if feasible_lower is None:
              frontier.remove(node)
          else:
              for other_frontier in frontiers:
                  other_frontier.discard(node)
          assignment[node] = district
          totals[district] += int(pop[node])
          district_area[district] += float(area[node])
          district_perimeter[district] += float(perimeter[node]
                                                 - 2 * shared_to_district[district, node])
          assigned_count += 1
          if progress_callback is not None:
              progress_callback(assignment, assigned_count)
          extend_frontier(node, district)
          versions[district] += 1
          if growth_order == "concurrent":
              heapq.heappush(active, (totals[district] / ideal, rng.random(), versions[district], district))
          if verbose and assigned_count % 25_000 == 0:
              print(f"Compactness growth: {assigned_count:,}/{n:,} blocks assigned; "
                    f"district {district + 1}, frontier {len(frontier):,}, "
                    f"turn {current_district + 1}")
      if assigned_count == n or not finish_uncapped or finishing:
          break
      finishing = True
      if finish_log is not None:
          finish_log.update(stalled_unassigned=int(n - assigned_count),
                            stalled_population=int(pop[assignment < 0].sum()),
                            stalled_max_total=int(totals.max()),
                            stalled_assignment=assignment.copy(),
                            stalled_totals=totals.copy())
      max_population = None
      feasible_lower = None
      exhausted[:] = False
      deferred.clear()
      active.clear()
      current_district = districts
      for district in range(districts):
          frontiers[district] = {int(v) for v in frontiers[district] if assignment[v] < 0}
          heapq.heappush(active, (totals[district] / ideal, rng.random(),
                                  versions[district], district))
    if assigned_count != n:
        raise IncompleteGrowthError(
            f"Compactness growth left {n - assigned_count:,} blocks unassigned; "
            f"district populations {totals.tolist()}", assignment, totals)
    return assignment, totals


def generate_compactness_plan(graph, pop, xy, geometry, options, seed, seed_log=None,
                              growth_order="concurrent", progress_callback=None,
                              fixed_seeds=None, feasible_growth=False):
    """Grow by PP, repair population, and return only a fully valid plan."""
    from district_generator import validate_plan
    from seed_selection import STARTING_BLOCK_METHODS, distance_graph

    if geometry is None:
        raise ValueError("Compactness growth requires projected block geometry")
    if growth_order not in {"concurrent", "sequential"}:
        raise ValueError("growth_order must be 'concurrent' or 'sequential'")
    if graph.shape != (len(pop), len(pop)) or xy.shape != (len(pop), 2):
        raise ValueError("Graph, population, and coordinates have inconsistent sizes")
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Input graph must be connected")
    if options.starting_block_method not in STARTING_BLOCK_METHODS | {"graph_farthest", "population_kmeans_plus_plus"}:
        raise ValueError(f"Unknown starting block method: {options.starting_block_method}")
    if fixed_seeds is not None:
        fixed_seeds = np.asarray(fixed_seeds, dtype=np.int32)
        if (fixed_seeds.shape != (options.districts,)
                or np.any((fixed_seeds < 0) | (fixed_seeds >= len(pop)))
                or len(np.unique(fixed_seeds)) != options.districts):
            raise ValueError("fixed_seeds must be distinct valid block indices, one per district")
    area, perimeter, weighted = measure_boundaries(graph, geometry)
    weighted_graph = (distance_graph(graph, xy) if options.starting_block_method == "graph_center"
                      else graph if options.starting_block_method == "graph_farthest" else None)
    ideal = float(pop.sum()) / options.districts
    last_error = None
    for attempt in range(options.plan_attempts):
        used_seed = seed + attempt
        rng = np.random.default_rng(used_seed)
        if fixed_seeds is None:
            seeds, preferred = _choose_seeds(
                pop, xy, options.districts, rng, options.starting_block_method,
                options.seed_candidates_per_catchment, weighted_graph,
                options.seed_distance_cap_m,
            )
        else:
            seeds = fixed_seeds
            preferred = np.full(len(pop), -1, dtype=np.int16)
        try:
            assignment, totals = _grow_compactness(
                graph, pop, area, perimeter, weighted, np.asarray(seeds), preferred, rng,
                growth_order, progress_callback=(
                    None if progress_callback is None else
                    lambda state, count: progress_callback(attempt + 1, state, count)
                ),
                max_population=(ideal + options.population_tolerance
                                if feasible_growth else None),
                feasible_lower=(ideal - options.population_tolerance
                                if feasible_growth else None),
            )
        except RuntimeError as error:
            last_error = error
            print(f"Compactness attempt {attempt + 1} failed during growth: {error}")
            continue
        initial_deviation = float(np.max(np.abs(totals - ideal)))
        print(f"Compactness growth: maximum initial deviation {initial_deviation:,.0f} people")
        if initial_deviation > max(
            10 * options.population_tolerance,
            options.concurrent_initial_deviation_fraction * ideal,
        ):
            last_error = RuntimeError("Growth left a large imbalance; retrying with new seeds")
            print(f"Compactness attempt {attempt + 1} skipped: {last_error}")
            continue
        try:
            totals, transfers = _rebalance(graph, pop, assignment, totals, options, rng)
            validate_plan(graph, pop, assignment, options)
            print(f"Compactness plan balanced after {transfers:,} transfers")
            if seed_log is not None:
                seed_log[:] = seeds
            return assignment, totals, used_seed
        except RuntimeError as error:
            last_error = error
            print(f"Compactness attempt {attempt + 1} failed: {error}")
    raise RuntimeError(f"No valid compactness plan after {options.plan_attempts} attempts: {last_error}")
