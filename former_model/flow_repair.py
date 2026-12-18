"""PP-aware population repair that can push people along chains of districts.

Used after capped growth stalls and the cap is lifted (``finish_uncapped``):
undersized districts may be enclosed far from the oversized ones, so a
pairwise larger->smaller repair cannot close million-person gaps. Each step
picks the district farthest from ideal, finds the nearest district on the
other side of ideal in the district adjacency graph (direct neighbors first),
and shifts a chunk of people edge by edge along that path, recipient end
first. Each edge moves border blocks chosen by the smallest increase in the
two districts' (1 - PP)^2 per person (incremental area/perimeter, the same
approximation used during growth). A block moves only if a local search
proves the donor stays connected. Stops when every district is within the
tolerance. Exact dissolved PP and validate_plan are still applied afterwards.
"""
import time
from collections import deque

import numpy as np
from scipy import sparse


DEBUG_HOOK = None


class FlowRepairError(RuntimeError):
    pass


def _district_geometry(assignment, area, perimeter, weighted, districts):
    coo = sparse.triu(weighted, k=1).tocoo()
    same = assignment[coo.row] == assignment[coo.col]
    internal = np.bincount(assignment[coo.row[same]], weights=coo.data[same], minlength=districts)
    total_area = np.bincount(assignment, weights=area, minlength=districts)
    total_perimeter = np.bincount(assignment, weights=perimeter, minlength=districts) - 2 * internal
    return total_area, total_perimeter


def flow_repair(graph, pop, area, perimeter, weighted, assignment, tolerance, rng=None,
                chunk=20_000, max_seconds=None, stop=None, transfer_log=None,
                local_search_limit=512, max_zero_population_moves=400, strategy='diffuse'):
    """Repair ``assignment`` in place; return (totals, stats). Raises FlowRepairError."""
    started = time.monotonic()
    districts = int(assignment.max()) + 1
    pop = np.asarray(pop)
    ideal = pop.sum() / districts
    totals = np.bincount(assignment, weights=pop, minlength=districts).astype(np.int64)
    sizes = np.bincount(assignment, minlength=districts)
    d_area, d_perim = _district_geometry(assignment, area, perimeter, weighted, districts)
    coo = sparse.triu(graph, k=1).tocoo()
    edge_l, edge_r = coo.row.astype(np.int64), coo.col.astype(np.int64)
    both_l, both_r = np.r_[edge_l, edge_r], np.r_[edge_r, edge_l]
    indptr, indices = graph.indptr, graph.indices
    w_indptr, w_indices, w_data = weighted.indptr, weighted.indices, weighted.data
    stats = dict(moves=0, zero_population_moves=0, steps=0, chain_steps=0, blocked_edges=0,
                 people_moved=0, max_path_length=0)

    def score(a_area, a_perim, b_area, b_perim):
        pa = 4 * np.pi * a_area / np.square(a_perim)
        pb = 4 * np.pi * b_area / np.square(b_perim)
        return np.square(1 - pa) + np.square(1 - pb)

    def shared_with(node, district):
        s, e = w_indptr[node], w_indptr[node + 1]
        return float(w_data[s:e][assignment[w_indices[s:e]] == district].sum())

    def removable(node, donor):
        if sizes[donor] <= 1:
            return False
        nbrs = indices[indptr[node]:indptr[node + 1]]
        own = nbrs[assignment[nbrs] == donor]
        if len(own) <= 1:
            return True
        targets = set(map(int, own))
        reached = {int(own[0])}
        queue = deque([int(own[0])])
        while queue and len(reached) <= local_search_limit:
            current = queue.popleft()
            for nb in indices[indptr[current]:indptr[current + 1]]:
                nb = int(nb)
                if nb != node and nb not in reached and assignment[nb] == donor:
                    reached.add(nb)
                    queue.append(nb)
                    targets.discard(nb)
                    if not targets:
                        return True
            targets.discard(current)
            if not targets:
                return True
        return False  # conservative: unproven moves are rejected

    def move(node, a, b):
        sa, sb = shared_with(node, a), shared_with(node, b)
        d_area[a] -= area[node]; d_perim[a] += -perimeter[node] + 2 * sa
        d_area[b] += area[node]; d_perim[b] += perimeter[node] - 2 * sb
        assignment[node] = b
        totals[a] -= int(pop[node]); totals[b] += int(pop[node])
        sizes[a] -= 1; sizes[b] += 1
        stats['moves'] += 1
        stats['people_moved'] += int(pop[node])
        if pop[node] == 0:
            stats['zero_population_moves'] += 1
        if transfer_log is not None:
            transfer_log.append((int(node), int(a), int(b), int(pop[node]), 'flow_repair'))

    def shift(a, b, amount):
        """Move about ``amount`` people from district a into neighbor b."""
        moved, zero_moves = 0, 0
        while moved < amount - 25:
            mask = (assignment[both_l] == a) & (assignment[both_r] == b)
            cands = np.unique(both_l[mask])
            if len(cands) == 0:
                break
            remaining = amount - moved
            populated = cands[(pop[cands] > 0) & (pop[cands] <= remaining + 0.25 * tolerance)]
            use_zero = len(populated) == 0
            if use_zero:
                if zero_moves >= max_zero_population_moves:
                    break
                cands = cands[pop[cands] == 0]
                if len(cands) == 0:
                    break
            else:
                cands = populated
            sub = weighted[cands]
            rows = np.repeat(np.arange(len(cands)), np.diff(sub.indptr))
            owner = assignment[sub.indices]
            sa = np.bincount(rows, weights=sub.data * (owner == a), minlength=len(cands))
            sb = np.bincount(rows, weights=sub.data * (owner == b), minlength=len(cands))
            new = score(d_area[a] - area[cands], d_perim[a] - perimeter[cands] + 2 * sa,
                        d_area[b] + area[cands], d_perim[b] + perimeter[cands] - 2 * sb)
            delta = new - score(d_area[a], d_perim[a], d_area[b], d_perim[b])
            key = delta if use_zero else delta / pop[cands]
            took = 0
            batch = 16 if use_zero else 64
            for index in np.argsort(key):
                if took >= batch:
                    break
                node = int(cands[index])
                if assignment[node] != a or pop[node] > amount - moved + 0.25 * tolerance:
                    continue
                nbrs = indices[indptr[node]:indptr[node + 1]]
                if not np.any(assignment[nbrs] == b) or not removable(node, a):
                    continue
                move(node, a, b)
                moved += int(pop[node])
                took += 1
                if use_zero:
                    zero_moves += 1
                if moved >= amount - 25:
                    break
            if took == 0:
                break
            if use_zero is False and moved >= amount - 25:
                break
        return moved

    blocked = {}
    retries = 0
    while True:
        dev = totals - ideal
        if np.max(np.abs(dev)) <= tolerance:
            stats['seconds'] = time.monotonic() - started
            return totals, stats
        if stop is not None:
            stop()
        if max_seconds is not None and time.monotonic() - started > max_seconds:
            raise FlowRepairError(f"flow repair time limit; max deviation {np.max(np.abs(dev)):,.0f}")
        stats['steps'] += 1
        mask = assignment[edge_l] != assignment[edge_r]
        pairs = np.unique(np.c_[assignment[edge_l[mask]], assignment[edge_r[mask]]], axis=0)
        adjacency = [set() for _ in range(districts)]
        for x, y in pairs:
            adjacency[x].add(int(y)); adjacency[y].add(int(x))
        progressed = False
        blocked_before = stats['blocked_edges']
        for start in np.argsort(-np.abs(dev)):
            start = int(start)
            if abs(dev[start]) <= tolerance:
                break
            deficit = dev[start] < 0
            if strategy == 'diffuse':
                # Trade with the neighbor whose population differs most (half the gap).
                options = [y for y in adjacency[start]
                           if (dev[y] > dev[start] + tolerance if deficit else dev[y] < dev[start] - tolerance)
                           and blocked.get((y, start) if deficit else (start, y), -1) < stats['steps']]
                if not options:
                    continue
                y = max(options, key=lambda v: abs(dev[v] - dev[start]))
                a, b = (y, start) if deficit else (start, y)
                amount = int(min(chunk, abs(dev[y] - dev[start]) / 2))
                moved = shift(a, b, amount)
                if moved == 0:
                    blocked[(a, b)] = stats['steps'] + 10
                    stats['blocked_edges'] += 1
                    continue
                progressed = True
                break
            # BFS from the extreme district to the nearest district on the other side of ideal,
            # preferring ones outside tolerance at equal path length.
            parent = {start: None}
            frontier, found = [start], None
            while frontier and found is None:
                nxt = []
                for x in frontier:
                    for y in adjacency[x]:
                        edge = (y, x) if deficit else (x, y)  # donor -> recipient orientation
                        if y in parent or blocked.get(edge, -1) >= stats['steps']:
                            continue
                        parent[y] = x
                        nxt.append(y)
                hits = [y for y in nxt if (dev[y] > 0 if deficit else dev[y] < 0)]
                if hits:
                    found = max(hits, key=lambda y: abs(dev[y]))
                frontier = nxt
            if found is None:
                continue
            path = [found]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            if not deficit:
                path.reverse()
            # path: donor, ..., recipient
            amount = int(min(chunk, abs(dev[path[0]]), abs(dev[path[-1]])))
            amount = max(amount, int(min(abs(dev[start]), 2_000)))
            stats['max_path_length'] = max(stats['max_path_length'], len(path) - 1)
            if len(path) > 2:
                stats['chain_steps'] += 1
            for i in range(len(path) - 1, 0, -1):
                a, b = path[i - 1], path[i]
                moved = shift(a, b, amount)
                if moved == 0:
                    blocked[(a, b)] = stats['steps'] + 10
                    stats['blocked_edges'] += 1
                if moved > 0:
                    progressed = True
                amount = moved
                if amount <= 0:
                    break
            if progressed:
                break
        if progressed:
            retries = 0
        elif retries < 60 and (stats['blocked_edges'] > blocked_before or blocked):
            if stats['blocked_edges'] == blocked_before:
                blocked.clear()  # every route was blocked: retry them all
            retries += 1
            continue
        if not progressed:
            worst = int(np.argmax(np.abs(totals - ideal)))
            diag = []
            for y in sorted(adjacency[worst]):
                a, b = (y, worst) if totals[worst] < ideal else (worst, y)
                m = (assignment[both_l] == a) & (assignment[both_r] == b)
                c = np.unique(both_l[m])
                diag.append((y, int(totals[y] - ideal), len(c), int((pop[c] > 0).sum()),
                             sum(removable(int(v), a) for v in c[:200]),
                             blocked.get((a, b), -1) >= stats['steps']))
            stats['worst'] = (worst, int(totals[worst] - ideal), diag)
            if DEBUG_HOOK is not None:
                DEBUG_HOOK(locals())
            raise FlowRepairError(
                f"flow repair stuck; max deviation {np.max(np.abs(totals - ideal)):,.0f}; {stats}")

