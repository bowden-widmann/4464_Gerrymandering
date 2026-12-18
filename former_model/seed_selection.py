"""Starting-block choices shared by sequential and concurrent generators."""

from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import dijkstra


STARTING_BLOCK_METHODS = {"current", "population_center", "graph_center"}


def population_weighted_kmeans_plus_plus(pop, xy, districts, rng,
                                         distance_cap_m=5_000.0):
    """Sample distinct populated seeds with weight population × nearest-seed distance².

    This is k-means++ initialization only: it creates no clusters or catchments.
    Distances use the input projected centroid coordinates in meters. Capping
    squared distance prevents sparse, remote geography from consuming seeds
    out of proportion to its population.
    """
    populated = np.flatnonzero(pop > 0)
    if len(populated) < districts:
        raise ValueError("Not enough populated blocks for distinct district seeds")
    if distance_cap_m <= 0:
        raise ValueError("distance_cap_m must be positive")
    weights = np.asarray(pop[populated], dtype=np.float64)
    coordinates = np.asarray(xy[populated], dtype=np.float64)
    selected = np.zeros(len(populated), dtype=bool)
    nearest_distance2 = np.full(len(populated), np.inf, dtype=np.float64)
    seeds = []
    for _ in range(districts):
        scores = (weights if not seeds else
                  weights * np.minimum(nearest_distance2, distance_cap_m ** 2))
        scores = np.where(selected, 0.0, scores)
        total = float(scores.sum())
        if not np.isfinite(total) or total <= 0:
            scores = np.where(selected, 0.0, weights)
            total = float(scores.sum())
        choice = int(rng.choice(len(populated), p=scores / total))
        selected[choice] = True
        seeds.append(int(populated[choice]))
        delta = coordinates - coordinates[choice]
        nearest_distance2 = np.minimum(nearest_distance2, np.einsum("ij,ij->i", delta, delta))
    return np.asarray(seeds, dtype=np.int32)


def distance_graph(graph, xy):
    """Weight existing adjacency edges by projected centroid distance in meters."""
    weighted = graph.tocsr().astype(float).copy()
    rows = np.repeat(np.arange(graph.shape[0]), np.diff(weighted.indptr))
    weighted.data = np.maximum(
        1.0, np.linalg.norm(xy[rows] - xy[weighted.indices], axis=1)
    )
    return weighted


def edge_population_catchment(pop, xy, available, target, rng):
    """Take about one district's population from a random outer edge."""
    direction = rng.normal(size=2)
    direction /= np.linalg.norm(direction)
    order = available[np.argsort(-(xy[available] @ direction), kind="stable")]
    cumulative = np.cumsum(pop[order], dtype=np.int64)
    stop = int(np.searchsorted(cumulative, target, side="left")) + 1
    return order[:max(1, min(stop, len(order)))]


def choose_starting_block(pop, xy, catchment, rng, method, candidate_count,
                          weighted_graph=None, allowed=None, candidate_pool=None):
    """Choose a spatial or approximate graph medoid from a population catchment."""
    if method not in {"population_center", "graph_center"}:
        raise ValueError(f"Unknown center-based starting block method: {method}")
    if candidate_count < 1 or len(catchment) == 0:
        raise ValueError("A catchment and at least one seed candidate are required")
    populated = catchment[pop[catchment] > 0]
    nodes = populated if len(populated) else catchment
    weights = pop[nodes].astype(float) if len(populated) else np.ones(len(nodes))
    center = np.average(xy[nodes], axis=0, weights=weights)
    pool = nodes if candidate_pool is None else np.asarray(candidate_pool)
    populated_pool = pool[pop[pool] > 0]
    pool = populated_pool if len(populated_pool) else pool
    distance2 = np.sum(np.square(xy[pool] - center), axis=1)
    count = min(candidate_count, len(pool))
    closest = pool[np.argsort(distance2, kind="stable")[:count]]
    if method == "population_center":
        return int(rng.choice(closest))

    if weighted_graph is None:
        raise ValueError("Graph-center seeds require a weighted adjacency graph")
    # Search central candidates plus a few spatially different alternatives.
    central_count = max(1, (count + 1) // 2)
    candidates = list(map(int, closest[:central_count]))
    if len(candidates) < count:
        remaining_pool = pool[~np.isin(pool, candidates)]
        extras = rng.choice(remaining_pool,
                            size=min(count - len(candidates), len(remaining_pool)),
                            replace=False)
        candidates.extend(map(int, extras))
    if allowed is None:
        allowed = np.ones(len(pop), dtype=bool)
    remaining_nodes = np.flatnonzero(allowed)
    local_index = np.full(len(pop), -1, dtype=np.int32)
    local_index[remaining_nodes] = np.arange(len(remaining_nodes), dtype=np.int32)
    local_graph = weighted_graph[allowed][:, allowed]
    anchor_count = min(64, len(nodes))
    anchors = rng.choice(nodes, size=anchor_count, replace=False,
                         p=weights / weights.sum())
    paths = dijkstra(local_graph, directed=False,
                     indices=local_index[np.asarray(candidates, dtype=np.int32)])
    if paths.ndim == 1:
        paths = paths[None, :]
    # Population-weighted sampling makes the mean estimate emphasize where
    # people live without multiplying that emphasis a second time.
    mean_distance = np.mean(paths[:, local_index[anchors]], axis=1)
    finite = np.isfinite(mean_distance)
    return int(candidates[int(np.argmin(mean_distance))]) if finite.any() else int(closest[0])
