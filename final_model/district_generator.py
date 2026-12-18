"""Graph construction and connected, population-balanced district generation.

The notebook is the user-facing entry point. This module keeps the long-running
geometry and graph operations reusable and testable outside Jupyter.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class GraphOptions:
    projected_crs: str = "EPSG:5070"
    min_shared_boundary_m: float = 0.1
    water_bridge_max_m: float = 5_000.0
    manual_bridges: tuple[tuple[str, str], ...] = ()
    query_chunk_size: int = 256


@dataclass(frozen=True)
class GenerationOptions:
    districts: int = 27
    population_tolerance: int = 25_000
    seed_attempts_per_district: int = 30
    plan_attempts: int = 4
    frontier_jitter_m: float = 100.0
    connectivity_check_every: int = 100
    concurrent_max_transfers: int = 30_000
    concurrent_catchment_bias: float = 0.75
    concurrent_initial_deviation_fraction: float = 0.1
    starting_block_method: str = "current"
    seed_candidates_per_catchment: int = 8
    seed_distance_cap_m: float = 5_000.0


def _source_key(shapefile: Path, options: GraphOptions) -> str:
    parts = []
    for suffix in (".shp", ".shx", ".dbf", ".prj"):
        path = shapefile.with_suffix(suffix)
        stat = path.stat()
        parts.append((path.name, stat.st_size, stat.st_mtime_ns))
    content = json.dumps((parts, options.__dict__), sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()


def _csr_from_edges(n: int, left: np.ndarray, right: np.ndarray) -> sparse.csr_matrix:
    rows = np.concatenate((left, right))
    cols = np.concatenate((right, left))
    graph = sparse.coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n, n)).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data[:] = 1
    graph.sort_indices()
    return graph


def _build_rook_graph(geometry, options: GraphOptions) -> sparse.csr_matrix:
    import shapely

    tree = shapely.STRtree(geometry)
    n = len(geometry)
    edge_left, edge_right = [], []
    for start in range(0, n, options.query_chunk_size):
        stop = min(start + options.query_chunk_size, n)
        pairs = tree.query(geometry[start:stop], predicate="intersects")
        left = pairs[0] + start
        right = pairs[1]
        keep = left < right
        left, right = left[keep], right[keep]
        if len(left):
            shared = shapely.length(
                shapely.intersection(shapely.boundary(geometry[left]), shapely.boundary(geometry[right]))
            )
            keep = shared > options.min_shared_boundary_m
            edge_left.extend(left[keep].tolist())
            edge_right.extend(right[keep].tolist())
        if start and start % 25_600 == 0:
            print(f"Checked {start:,} / {n:,} blocks for shared boundaries")
    return _csr_from_edges(n, np.asarray(edge_left, dtype=np.int32), np.asarray(edge_right, dtype=np.int32))


def _add_edges(graph: sparse.csr_matrix, edges: list[tuple[int, int]]) -> sparse.csr_matrix:
    if not edges:
        return graph
    arr = np.asarray(edges, dtype=np.int32)
    addition = _csr_from_edges(graph.shape[0], arr[:, 0], arr[:, 1])
    graph = (graph + addition).tocsr()
    graph.data[:] = 1
    graph.sort_indices()
    return graph


def _bridge_components(graph, geometry, ids, options: GraphOptions):
    import shapely

    lookup = {block_id: i for i, block_id in enumerate(ids)}
    manual = []
    for first, second in options.manual_bridges:
        if first not in lookup or second not in lookup:
            raise ValueError(f"Manual bridge has an unknown block ID: {first}, {second}")
        manual.append((lookup[first], lookup[second]))
    graph = _add_edges(graph, manual)
    added = [(ids[a], ids[b], "manual", float(shapely.distance(geometry[a], geometry[b]))) for a, b in manual]
    tree = shapely.STRtree(geometry)

    for _ in range(20):
        count, labels = connected_components(graph, directed=False)
        if count == 1:
            return graph, added
        if options.water_bridge_max_m <= 0:
            break
        sizes = np.bincount(labels)
        largest = int(np.argmax(sizes))
        new_edges = []
        # Search each smaller component for its closest other component within
        # the chosen distance. Querying the largest one would be wasteful.
        for component in range(count):
            if component == largest:
                continue
            members = np.flatnonzero(labels == component)
            best = None
            for start in range(0, len(members), 32):
                source = members[start:start + 32]
                pairs = tree.query(geometry[source], predicate="dwithin", distance=options.water_bridge_max_m)
                left = source[pairs[0]]
                right = pairs[1]
                keep = labels[right] != component
                left, right = left[keep], right[keep]
                if not len(left):
                    continue
                distances = shapely.distance(geometry[left], geometry[right])
                # Point-only touches are not water crossings.
                distances = np.where(distances > 1e-6, distances, np.inf)
                j = int(np.argmin(distances))
                distance = float(distances[j])
                if np.isfinite(distance) and (best is None or distance < best[2]):
                    best = (int(left[j]), int(right[j]), distance)
            if best is not None:
                new_edges.append(best)
        if not new_edges:
            break
        graph = _add_edges(graph, [(a, b) for a, b, _ in new_edges])
        added.extend((ids[a], ids[b], "water", distance) for a, b, distance in new_edges)
        print(f"Connected {len(new_edges):,} component pairs; {count:,} components before this pass")

    count, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    raise ValueError(
        f"Adjacency graph still has {count} components; largest sizes: {sorted(sizes, reverse=True)[:10]}. "
        "Increase water_bridge_max_m or add inspected manual_bridges."
    )


def load_or_build_graph(shapefile: str | Path, cache_path: str | Path, options: GraphOptions):
    """Return (ids, populations, projected centroid coordinates, CSR adjacency, bridge log)."""
    shapefile, cache_path = Path(shapefile), Path(cache_path)
    source_key = _source_key(shapefile, options)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if str(cached["source_key"]) == source_key:
                graph = sparse.csr_matrix(
                    (cached["data"], cached["indices"], cached["indptr"]),
                    shape=(len(cached["ids"]), len(cached["ids"])),
                )
                print(f"Loaded cached adjacency from {cache_path}")
                return cached["ids"], cached["pop"], cached["xy"], graph, json.loads(str(cached["bridges_json"]))

    import geopandas as gpd
    import shapely

    blocks = gpd.read_file(shapefile, engine="pyogrio", columns=["GEOID20", "POP20"])
    ids = blocks["GEOID20"].astype(str).to_numpy(dtype="U15")
    pop = blocks["POP20"].to_numpy(dtype=np.int64)
    if len(set(ids)) != len(ids) or np.any(pop < 0):
        raise ValueError("Block IDs must be unique and population must be nonnegative")
    if blocks.crs is None:
        raise ValueError("Shapefile has no coordinate reference system")
    blocks = blocks.to_crs(options.projected_crs)
    geometry = blocks.geometry.to_numpy()
    invalid = ~shapely.is_valid(geometry)
    if invalid.any():
        print(f"Repairing {int(invalid.sum()):,} invalid polygons")
        geometry[invalid] = shapely.make_valid(geometry[invalid])
    xy = np.column_stack((shapely.get_x(shapely.centroid(geometry)), shapely.get_y(shapely.centroid(geometry))))
    graph = _build_rook_graph(geometry, options)
    print(f"Rook graph: {graph.nnz // 2:,} edges")
    graph, bridges = _bridge_components(graph, geometry, ids, options)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        source_key=source_key,
        ids=ids,
        pop=pop,
        xy=xy,
        data=graph.data,
        indices=graph.indices,
        indptr=graph.indptr,
        bridges_json=json.dumps(bridges),
    )
    print(f"Saved adjacency cache to {cache_path}")
    return ids, pop, xy, graph, bridges


def restrict_graph_to_land(ids, pop, xy, graph, land_area):
    """Select blocks with Census land area and their existing graph edges.

    This filter does not add connections between separated land masses.
    Returns aligned IDs, populations, coordinates, adjacency, and row indices.
    """
    land_area = np.asarray(land_area)
    if land_area.shape != (len(ids),):
        raise ValueError("Land areas must align with graph block IDs")
    keep = land_area > 0
    if not keep.any():
        raise ValueError("No land blocks remain")
    selected = np.flatnonzero(keep)
    return ids[keep], pop[keep], xy[keep], graph[keep][:, keep].tocsr(), selected


def remove_listed_water_blocks(ids, pop, xy, graph, land_area, csv_path, bridge_edges=()):
    """Remove exactly the water-only GEOID20 values in a user-supplied CSV.

    Reject invalid IDs, land-bearing blocks, recorded bridge endpoints, and
    selections that disconnect the graph. Return aligned arrays and indices.
    """
    csv_path = Path(csv_path)
    with csv_path.open(newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "GEOID20" not in reader.fieldnames:
            raise ValueError(f"{csv_path} must contain a GEOID20 column")
        listed = [row["GEOID20"].strip() for row in reader]
    if not listed or any(not block_id for block_id in listed):
        raise ValueError("Water removal CSV must contain nonempty GEOID20 values")
    if len(set(listed)) != len(listed):
        raise ValueError("Water removal CSV contains duplicate GEOID20 values")
    if graph.shape != (len(ids), len(ids)) or len(pop) != len(ids) or xy.shape != (len(ids), 2):
        raise ValueError("Graph and block arrays must be aligned")
    land_area = np.asarray(land_area)
    if land_area.shape != (len(ids),):
        raise ValueError("Land area must align with block IDs")
    lookup = {block_id: i for i, block_id in enumerate(ids)}
    unknown = sorted(set(listed) - lookup.keys())
    if unknown:
        raise ValueError(f"Water removal CSV has unknown GEOID20 values: {unknown[:10]}")
    selected_for_removal = np.array([lookup[block_id] for block_id in listed], dtype=np.int32)
    land_blocks = [block_id for block_id in listed if land_area[lookup[block_id]] > 0]
    if land_blocks:
        raise ValueError(f"Water removal CSV includes land-bearing blocks: {land_blocks[:10]}")
    bridge_endpoints = {block_id for first, second, *_ in bridge_edges for block_id in (first, second)}
    required = sorted(bridge_endpoints.intersection(listed))
    if required:
        raise ValueError(f"Water removal CSV includes recorded bridge endpoints: {required}")
    keep = np.ones(len(ids), dtype=bool)
    keep[selected_for_removal] = False
    trimmed_graph = graph[keep][:, keep].tocsr()
    components = connected_components(trimmed_graph, directed=False, return_labels=False)
    if components != 1:
        raise ValueError(f"Removing listed water blocks disconnects the graph into {components} components")
    details = {
        "removal_csv": str(csv_path),
        "removed_water_blocks": int(len(listed)),
        "removed_water_population": int(pop[~keep].sum()),
        "retained_water_population": int(pop[keep & (land_area == 0)].sum()),
    }
    return ids[keep], pop[keep], xy[keep], trimmed_graph, np.flatnonzero(keep), details


def trim_exterior_water(ids, pop, xy, graph, land_area, geometry, required_ids=()):
    """Keep land, enclosed water, and water needed to connect the graph.

    Enclosed water lies in a hole of the union of land-bearing block polygons.
    For the remaining water, a multi-source shortest-path search links the
    retained components using as few water nodes as the selected paths require.
    Existing graph edges, including documented water bridges, are preserved;
    no new adjacency edges are invented.

    Return aligned arrays, the induced graph, source indices, and policy counts.
    """
    import shapely

    n = len(ids)
    land_area = np.asarray(land_area)
    geometry = np.asarray(geometry, dtype=object)
    if graph.shape != (n, n) or len(pop) != n or xy.shape != (n, 2):
        raise ValueError("Graph and block arrays must be aligned")
    if land_area.shape != (n,) or geometry.shape != (n,):
        raise ValueError("Land area and geometry must be aligned with block IDs")
    land = land_area > 0
    if not land.any():
        raise ValueError("No land-bearing blocks remain")

    land_union = shapely.union_all(geometry[land])
    land_parts = land_union.geoms if hasattr(land_union, "geoms") else (land_union,)
    holes = [shapely.Polygon(ring) for part in land_parts for ring in part.interiors]
    enclosed = np.zeros(n, dtype=bool)
    water_indices = np.flatnonzero(~land)
    if holes:
        hole_tree = shapely.STRtree(holes)
        points = shapely.point_on_surface(geometry[water_indices])
        pairs = hole_tree.query(points, predicate="within")
        enclosed[water_indices[pairs[0]]] = True

    lookup = {block_id: i for i, block_id in enumerate(ids)}
    try:
        required = sorted({lookup[block_id] for block_id in required_ids})
    except KeyError as error:
        raise ValueError(f"Required bridge endpoint is absent from the graph: {error}") from error
    keep = land | enclosed
    keep[required] = True
    count, labels = connected_components(graph[keep][:, keep], directed=False)
    if count > 1:
        # Search only the excluded water nodes. All retained components are
        # sources with zero cost; entering an excluded water node costs one.
        base_label = np.full(n, -1, dtype=np.int32)
        base_label[keep] = labels
        owner = np.full(n, -1, dtype=np.int32)
        distance = np.full(n, np.iinfo(np.int32).max, dtype=np.int32)
        parent = np.full(n, -1, dtype=np.int32)
        queue = []
        for node in np.flatnonzero(~keep):
            neighbors = graph.indices[graph.indptr[node]:graph.indptr[node + 1]]
            for component in np.unique(base_label[neighbors][base_label[neighbors] >= 0]):
                heapq.heappush(queue, (1, int(component), int(node), -1))

        candidates = []
        while queue:
            steps, component, node, previous = heapq.heappop(queue)
            if owner[node] >= 0:
                if owner[node] != component:
                    candidates.append((steps + int(distance[node]) - 1,
                                       component, int(owner[node]), previous, node))
                continue
            owner[node], distance[node], parent[node] = component, steps, previous
            for neighbor in graph.indices[graph.indptr[node]:graph.indptr[node + 1]]:
                neighbor = int(neighbor)
                if keep[neighbor]:
                    other = int(base_label[neighbor])
                    if other != component:
                        candidates.append((steps, component, other, node, -1))
                elif owner[neighbor] >= 0:
                    other = int(owner[neighbor])
                    if other != component:
                        candidates.append((steps + int(distance[neighbor]),
                                           component, other, node, neighbor))
                else:
                    heapq.heappush(queue, (steps + 1, component, neighbor, node))

        roots = np.arange(count, dtype=np.int32)

        def root(component):
            while roots[component] != component:
                roots[component] = roots[roots[component]]
                component = int(roots[component])
            return component

        def include_path(node):
            while node >= 0:
                keep[node] = True
                node = int(parent[node])

        links = 0
        for _, first, second, endpoint_a, endpoint_b in sorted(candidates):
            first_root, second_root = root(first), root(second)
            if first_root == second_root:
                continue
            roots[second_root] = first_root
            include_path(endpoint_a)
            include_path(endpoint_b)
            links += 1
            if links == count - 1:
                break
        if links != count - 1:
            raise ValueError("Existing graph cannot connect all land components")

    selected = np.flatnonzero(keep)
    trimmed_graph = graph[keep][:, keep].tocsr()
    if connected_components(trimmed_graph, directed=False, return_labels=False) != 1:
        raise ValueError("Water trimming disconnected the graph")
    details = {
        "enclosed_water_blocks": int(enclosed.sum()),
        "connector_water_blocks": int((keep & ~land & ~enclosed).sum()),
        "required_bridge_water_blocks": int((~land[required]).sum()),
        "removed_water_blocks": int((~keep).sum()),
        "removed_water_population": int(pop[~keep].sum()),
        "retained_water_population": int(pop[keep & ~land].sum()),
        "components_before_water_connectors": int(count),
    }
    return ids[keep], pop[keep], xy[keep], trimmed_graph, selected, details


def bridge_disconnected_graph(graph, geometry, ids, options: GraphOptions):
    """Apply the generator's existing distance-limited component bridges."""
    return _bridge_components(graph, geometry, ids, options)


def _connected_remaining(graph: sparse.csr_matrix, remaining: np.ndarray, region: np.ndarray) -> bool:
    keep = remaining & ~region
    if not keep.any():
        return False
    return connected_components(graph[keep][:, keep], directed=False, return_labels=False) == 1


def _grow_one_region(graph, pop, xy, remaining, lower, target, upper, rng, options,
                     weighted_graph=None, seed_override=None, reserved=None,
                     preferred_region=None):
    import heapq

    available = np.flatnonzero(remaining)
    n = len(pop)
    attempts = options.seed_attempts_per_district if seed_override is None else min(1 if preferred_region is not None else 4, options.seed_attempts_per_district)
    for attempt in range(attempts):
        if seed_override is not None:
            seed = int(seed_override)
        elif options.starting_block_method == "current":
            direction = rng.normal(size=2)
            direction /= np.linalg.norm(direction)
            scores = xy[available] @ direction
            top = available[np.argpartition(scores, -min(64, len(scores)))[-min(64, len(scores)):]]
            seed = int(rng.choice(top))
        else:
            from seed_selection import edge_population_catchment, choose_starting_block

            catchment = edge_population_catchment(pop, xy, available, target, rng)
            seed = choose_starting_block(
                pop, xy, catchment, rng, options.starting_block_method,
                options.seed_candidates_per_catchment, weighted_graph, remaining,
                candidate_pool=catchment[:min(64, len(catchment))]
            )
        region = np.zeros(n, dtype=bool)
        queued = np.zeros(n, dtype=bool)
        frontier = [(0.0, seed)]
        queued[seed] = True
        region_pop = 0
        since_check = 0
        failed_connectivity_checks = 0
        while frontier:
            _, node = heapq.heappop(frontier)
            if region[node] or not remaining[node]:
                continue
            if region_pop + pop[node] > upper:
                continue
            region[node] = True
            region_pop += int(pop[node])
            since_check += 1
            for neighbor in graph.indices[graph.indptr[node]:graph.indptr[node + 1]]:
                if remaining[neighbor] and not queued[neighbor] and (reserved is None or not reserved[neighbor]):
                    queued[neighbor] = True
                    distance = float(np.linalg.norm(xy[neighbor] - xy[seed]))
                    preference_penalty = 1_000_000.0 if preferred_region is not None and not preferred_region[neighbor] else 0.0
                    heapq.heappush(frontier, (distance + preference_penalty + rng.uniform(0, options.frontier_jitter_m), int(neighbor)))
            if region_pop >= target and since_check >= options.connectivity_check_every:
                if _connected_remaining(graph, remaining, region):
                    return region, region_pop, seed
                since_check = 0
                failed_connectivity_checks += 1
                if seed_override is not None and failed_connectivity_checks >= (100 if preferred_region is not None else 10):
                    break
        # The frontier was exhausted or all reachable additions exceeded upper.
        if lower <= region_pop <= upper and _connected_remaining(graph, remaining, region):
            return region, region_pop, seed
    raise RuntimeError(f"Could not carve a connected district with population in [{lower:,}, {upper:,}]")


def validate_plan(graph, pop, assignments, options: GenerationOptions):
    if len(assignments) != len(pop) or np.any(assignments < 0):
        raise ValueError("Some blocks are unassigned")
    if set(np.unique(assignments)) != set(range(options.districts)):
        raise ValueError("Plan does not contain exactly the requested districts")
    ideal = int(pop.sum()) / options.districts
    totals = np.bincount(assignments, weights=pop, minlength=options.districts).astype(np.int64)
    if np.any(np.abs(totals - ideal) > options.population_tolerance):
        raise ValueError(f"Population tolerance exceeded: {totals.tolist()}")
    for district in range(options.districts):
        mask = assignments == district
        if connected_components(graph[mask][:, mask], directed=False, return_labels=False) != 1:
            raise ValueError(f"District {district + 1} is disconnected")
    if totals.sum() != pop.sum():
        raise ValueError("Plan population does not match source population")
    return totals


def _generate_sequential_plan(graph, pop, xy, options: GenerationOptions, seed: int,
                              fixed_seeds=None, seed_log=None, prior_assignments=None):
    """Sequential seeded growth: carve K-1 regions, keeping the remainder connected.

    This uses the same seed-and-eat idea as simultaneous growth, but checks the
    unassigned remainder before each carve. It avoids leaving trapped blocks
    that no later district can reach. Every result is fully validated.
    """
    if options.districts < 1 or options.districts > len(pop):
        raise ValueError("Invalid number of districts")
    if graph.shape != (len(pop), len(pop)) or xy.shape != (len(pop), 2):
        raise ValueError("Graph, population, and coordinates have inconsistent sizes")
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Input graph must be connected")
    ideal = int(pop.sum()) / options.districts
    if pop.max() > ideal + options.population_tolerance:
        raise ValueError("At least one block exceeds the maximum district population")
    from seed_selection import STARTING_BLOCK_METHODS, distance_graph

    if options.starting_block_method not in STARTING_BLOCK_METHODS:
        raise ValueError(f"Unknown starting block method: {options.starting_block_method}")
    if options.seed_candidates_per_catchment < 1:
        raise ValueError("seed_candidates_per_catchment must be positive")
    if fixed_seeds is not None:
        fixed_seeds = np.asarray(fixed_seeds, dtype=np.int64)
        if (fixed_seeds.shape != (options.districts,)
                or np.any((fixed_seeds < 0) | (fixed_seeds >= len(pop)))
                or len(np.unique(fixed_seeds)) != options.districts):
            raise ValueError("fixed_seeds must contain one distinct valid block index per district")
    if prior_assignments is not None:
        prior_assignments = np.asarray(prior_assignments)
        if prior_assignments.shape != (len(pop),) or fixed_seeds is None:
            raise ValueError("prior_assignments requires fixed_seeds and one assignment per block")
    weighted_graph = distance_graph(graph, xy) if options.starting_block_method == "graph_center" else None
    lower_global = int(np.ceil(ideal - options.population_tolerance))
    upper_global = int(np.floor(ideal + options.population_tolerance))
    last_error = None
    for plan_attempt in range(options.plan_attempts):
        rng = np.random.default_rng(seed + plan_attempt)
        remaining = np.ones(len(pop), dtype=bool)
        assignments = np.full(len(pop), -1, dtype=np.int16)
        chosen_seeds = []
        remaining_pop = int(pop.sum())
        try:
            for district in range(options.districts - 1):
                later = options.districts - district - 1
                lower = max(lower_global, remaining_pop - later * upper_global)
                upper = min(upper_global, remaining_pop - later * lower_global)
                if lower > upper:
                    raise RuntimeError("Remaining population cannot fit within tolerance")
                target = int(np.clip(round(remaining_pop / (later + 1)), lower, upper))
                reserved = None
                if fixed_seeds is not None:
                    reserved = np.zeros(len(pop), dtype=bool)
                    reserved[fixed_seeds[district + 1:]] = True
                try:
                    region, region_pop, chosen_seed = _grow_one_region(
                        graph, pop, xy, remaining, lower, target, upper, rng, options,
                        weighted_graph=weighted_graph,
                        seed_override=None if fixed_seeds is None else fixed_seeds[district],
                        reserved=reserved,
                        preferred_region=None if prior_assignments is None else prior_assignments == district,
                    )
                except RuntimeError:
                    if prior_assignments is None:
                        raise
                    region = remaining & (prior_assignments == district)
                    region_pop = int(pop[region].sum())
                    if (not lower <= region_pop <= upper
                            or connected_components(graph[region][:, region], directed=False,
                                                    return_labels=False) != 1
                            or not _connected_remaining(graph, remaining, region)):
                        raise
                    chosen_seed = int(fixed_seeds[district])
                    print(f"District {district + 1}: reused its prior connected region after center growth could not finish")
                assignments[region] = district
                chosen_seeds.append(chosen_seed)
                remaining[region] = False
                remaining_pop -= region_pop
                print(f"District {district + 1:2d}/{options.districts}: {region_pop:,} people; {int(region.sum()):,} blocks")
            assignments[remaining] = options.districts - 1
            chosen_seeds.append(int(fixed_seeds[-1]) if fixed_seeds is not None else int(np.flatnonzero(remaining)[0]))
            totals = validate_plan(graph, pop, assignments, options)
            if seed_log is not None:
                seed_log[:] = chosen_seeds
            return assignments, totals, seed + plan_attempt
        except RuntimeError as error:
            last_error = error
            print(f"Plan attempt {plan_attempt + 1} failed: {error}")
    raise RuntimeError(f"No valid plan after {options.plan_attempts} attempts: {last_error}")


def generate_plan(
    graph, pop, xy, options: GenerationOptions, seed: int,
    method: str = "sequential", block_area=None, block_geometry=None, fixed_seeds=None,
    seed_log=None, prior_assignments=None, displacement_log=None,
    progress_callback=None,
    feasible_growth=False,
):
    """Generate a validated plan using the requested population-balanced method.

    New generation methods can be added here without changing the notebook's
    output or statistics workflow.
    """
    if method == "sequential":
        return _generate_sequential_plan(graph, pop, xy, options, seed, fixed_seeds,
                                         seed_log, prior_assignments)
    if method == "sequential_compactness":
        from compactness_generator import generate_compactness_plan

        return generate_compactness_plan(graph, pop, xy, block_geometry, options, seed,
                                         seed_log, growth_order="sequential",
                                         progress_callback=progress_callback,
                                         fixed_seeds=fixed_seeds,
                                         feasible_growth=feasible_growth)
    if method == "concurrent":
        from concurrent_generator import generate_concurrent_plan

        return generate_concurrent_plan(graph, pop, xy, options, seed, fixed_seeds=fixed_seeds,
                                        seed_log=seed_log,
                                        preferred_assignments=prior_assignments)
    if method == "flexible":
        from concurrent_generator import generate_concurrent_plan

        return generate_concurrent_plan(
            graph, pop, xy, options, seed, fixed_seeds=fixed_seeds,
            seed_log=seed_log, allow_displacement=True,
            displacement_log=displacement_log,
            preferred_assignments=prior_assignments,
        )
    if method == "concurrent_center":
        from concurrent_generator import generate_concurrent_plan

        return generate_concurrent_plan(graph, pop, xy, options, seed, block_area=block_area, block_choice="center")
    if method == "concurrent_compactness":
        from compactness_generator import generate_compactness_plan

        return generate_compactness_plan(graph, pop, xy, block_geometry, options, seed,
                                         seed_log, progress_callback=progress_callback,
                                         fixed_seeds=fixed_seeds,
                                         feasible_growth=feasible_growth)
    raise ValueError(
        f"Unknown generation method {method!r}; choose 'sequential', 'concurrent', 'flexible', 'concurrent_center', 'sequential_compactness', or 'concurrent_compactness'"
    )
