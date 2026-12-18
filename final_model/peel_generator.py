"""Peeling generator: build districts one at a time from the edge inward.

Each district grows alone by Polsby-Popper (PP) greedy from a seed on the
outer edge of the unassigned remainder, and stops at that remainder's exact
per-district share. A block is admitted only if the remainder stays one
connected piece. The only exception is a small pocket the district can absorb
whole without overshooting. The last district is whatever remains. No
catchment labels are used.

`peel_then_concurrent` then feeds the peeled districts' population centers
into the concurrent PP builder and iterates (Lloyd-style). It keeps the best
valid map by S = sum((1 - PP)^2).
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np
from scipy.sparse.csgraph import connected_components

from compactness_generator import IncompleteGrowthError, _grow_compactness
from concurrent_generator import _rebalance
from district_generator import GenerationOptions, validate_plan


def plan_pp(assignment, area, perimeter, weighted, districts):
    """Return PP per district from block area, perimeter, and shared edges."""
    coo = weighted.tocoo()
    inside = assignment[coo.row] == assignment[coo.col]
    internal = np.bincount(assignment[coo.row[inside]], weights=coo.data[inside], minlength=districts)
    a = np.bincount(assignment, weights=area, minlength=districts)
    p = np.bincount(assignment, weights=perimeter, minlength=districts) - internal  # each pair counted twice
    return 4 * np.pi * a / np.square(p)


def score_S(assignment, boundaries, districts=26):
    pp = plan_pp(assignment, *boundaries, districts)
    return float(np.square(1 - pp).sum()), pp


class _Remainder:
    """Unassigned-block set with a local cut test for removing one block."""

    def __init__(self, graph, cap):
        self.indptr, self.indices = graph.indptr, graph.indices
        self.free = np.ones(graph.shape[0], dtype=bool)
        self.graph = graph
        self.cap = cap
        self.global_checks = 0

    def neighbors(self, v):
        return self.indices[self.indptr[v]:self.indptr[v + 1]]

    def _bfs(self, start, banned, targets):
        """BFS in free minus banned. Return (component, reached targets, exhausted)."""
        seen = {start}
        queue = deque([start])
        reached = {start} & targets
        while queue:
            if len(seen) > self.cap:
                return seen, reached, False
            u = queue.popleft()
            for w in self.neighbors(u):
                w = int(w)
                if w not in seen and self.free[w] and w not in banned:
                    seen.add(w)
                    if w in targets:
                        reached.add(w)
                        if len(reached) == len(targets) and len(seen) <= self.cap:
                            # Every neighbor is already connected; nothing gets cut off.
                            return seen, reached, None
                    queue.append(w)
        return seen, reached, True

    def pockets_if_removed(self, v, pop):
        """Return the pieces cut off from the main remainder if v is removed.

        Each pocket is a list of blocks. An empty list means removing v is
        safe and cuts nothing off.
        """
        nbrs = {int(u) for u in self.neighbors(v) if self.free[u] and u != v}
        if len(nbrs) <= 1:
            return []
        banned = {v}
        comps = []  # (blocks, exhausted)
        left = set(nbrs)
        while left:
            start = left.pop()
            seen, reached, exhausted = self._bfs(start, banned, nbrs)
            if exhausted is None or (not comps and reached >= nbrs):
                return []
            left -= reached
            comps.append((seen, exhausted))
        large = [c for c in comps if c[1] is False]
        if len(large) > 1:
            return self._global_pockets(v, pop)
        if large:
            return [list(c[0]) for c in comps if c[1]]
        # Every piece was fully explored (the remainder is small): the
        # piece with the most people is the main remainder.
        comps.sort(key=lambda c: pop[list(c[0])].sum(), reverse=True)
        return [list(c[0]) for c in comps[1:]]

    def _global_pockets(self, v, pop):
        self.global_checks += 1
        mask = self.free.copy()
        mask[v] = False
        idx = np.flatnonzero(mask)
        count, labels = connected_components(self.graph[idx][:, idx], directed=False)
        if count == 1:
            return []
        sizes = np.bincount(labels, weights=pop[idx])
        main = int(np.argmax(sizes))
        return [list(idx[labels == c]) for c in range(count) if c != main]


def peel(graph, pop, xy, boundaries, districts=26, slack=400, cap=3000, rng=None,
         seed_rule='farthest', progress=None, growth='pp', mix=1.0, first_seed=None, objective='own'):
    """Return (assignment, log). Every district is connected and the remainder stays connected throughout.

    objective (the PP part of each candidate's score; the distance term
    -mix * d / r is subtracted afterwards when growth='mix'):
        'own'       PP of the growing district only (original greedy rule)
        'sum_sq'    -[(1 - PP_district)^2 + (1 - PP_remainder)^2]
        'chebyshev' min(PP_district, PP_remainder)
    The remainder is every unassigned block, so the last two are meant for
    districts=2 (Iota re-peel), where the remainder is the second district.
    """
    if objective not in ('own', 'sum_sq', 'chebyshev'):
        raise ValueError('objective must be own, sum_sq or chebyshev')
    area, perimeter, weighted = boundaries
    wptr, widx, wdat = weighted.indptr, weighted.indices, weighted.data
    n = len(pop)
    assignment = np.full(n, -1, dtype=np.int32)
    rem = _Remainder(graph, cap)
    log = dict(districts=[], global_checks=0)
    step_of = np.full(n, -1, dtype=np.int32)  # order in which each block was assigned
    iter_of = np.full(n, -1, dtype=np.int32)  # growth iteration that took each block (seed = 0; a pocket shares its iteration)
    iteration = [0]
    counter = [0]
    t0 = time.time()
    two_sided = objective != 'own'
    if two_sided:
        tot_len = np.asarray(weighted.sum(axis=1)).ravel()  # measured shared boundary per block
        assigned_len = np.zeros(n)  # boundary shared with any assigned block
        wcoo = weighted.tocoo()
    for k in range(districts):
        free_idx = np.flatnonzero(rem.free)
        R = float(pop[free_idx].sum())
        m = districts - k
        if m == 1:
            assignment[free_idx] = k
            step_of[free_idx] = counter[0] + np.arange(len(free_idx))
            counter[0] += len(free_idx)
            rem.free[free_idx] = False
            log['districts'].append(dict(k=k, pop=R, target=R, blocks=len(free_idx)))
            break
        target = R / m
        # Seed: the populated free block farthest from the remainder's population center.
        populated = free_idx[pop[free_idx] > 0]
        center = np.average(xy[populated], axis=0, weights=pop[populated])
        order = np.argsort(-np.square(xy[populated] - center).sum(1))
        if seed_rule == 'random_far':
            order = order[rng.permutation(min(20, len(order)))]
        seed = None
        if k == 0 and first_seed is not None:
            if rem.pockets_if_removed(int(first_seed), pop):
                raise RuntimeError('peel: first_seed would split the remainder')
            order = []
            seed = int(first_seed)
        for cand in order[:200]:
            cand = int(populated[cand])
            if not rem.pockets_if_removed(cand, pop):
                seed = cand
                break
        if seed is None:
            raise RuntimeError(f'peel: no safe seed for district {k}')
        d_area = d_perim = d_pop = 0.0
        d_mx = d_my = 0.0  # area-weighted coordinate sums
        radius = np.sqrt(target / max(pop[free_idx].sum(), 1) * area[free_idx].sum() / np.pi)
        shared = {}  # free frontier block -> shared boundary length with district k
        rem_area = rem_perim = 0.0
        if two_sided:  # area and perimeter of the remainder (all free blocks)
            fr = rem.free
            rem_area = float(area[fr].sum())
            both = fr[wcoo.row] & fr[wcoo.col]
            rem_perim = float(perimeter[fr].sum() - wcoo.data[both].sum())  # each pair listed twice

        def add(b):
            nonlocal d_area, d_perim, d_pop, d_mx, d_my, rem_area, rem_perim
            row = slice(wptr[b], wptr[b + 1])
            nb, ln = widx[row], wdat[row]
            if two_sided:
                rem_area -= area[b]
                rem_perim += -perimeter[b] + 2 * (tot_len[b] - assigned_len[b])
                assigned_len[nb] += ln
            own = assignment[nb] == k
            d_area += area[b]
            d_mx += area[b] * xy[b, 0]
            d_my += area[b] * xy[b, 1]
            d_perim += perimeter[b] - 2 * ln[own].sum()
            d_pop += pop[b]
            assignment[b] = k
            step_of[b] = counter[0]
            iter_of[b] = iteration[0]
            counter[0] += 1
            rem.free[b] = False
            shared.pop(b, None)
            for j, l in zip(nb[~own], ln[~own]):
                if rem.free[j]:
                    shared[int(j)] = shared.get(int(j), 0.0) + float(l)
            # Unit-adjacent blocks with no measured shared edge (point contacts)
            for j in rem.neighbors(b):
                if rem.free[j] and int(j) not in shared:
                    shared[int(j)] = 0.0

        iteration[0] = 0
        add(seed)
        blocked = set()
        accepted_since_unblock = 0
        while d_pop < target - 0.5 * slack and shared:
            cands = np.fromiter((c for c in shared if c not in blocked), dtype=np.int64)
            if len(cands) == 0:
                break
            fits = d_pop + pop[cands] <= target + slack
            cands = cands[fits]
            if len(cands) == 0:
                break
            sh = np.fromiter((shared[c] for c in cands), dtype=float, count=len(cands))
            score = 4 * np.pi * (d_area + area[cands]) / np.square(d_perim + perimeter[cands] - 2 * sh)
            if two_sided:
                ra = rem_area - area[cands]
                rp = rem_perim - perimeter[cands] + 2 * (tot_len[cands] - assigned_len[cands])
                pp_r = np.where(rp > 0, 4 * np.pi * ra / np.square(np.where(rp > 0, rp, 1)), 0.0)
                score = (-(np.square(1 - score) + np.square(1 - pp_r)) if objective == 'sum_sq'
                         else np.minimum(score, pp_r))
            if growth != 'pp':
                dist = np.hypot(xy[cands, 0] - d_mx / d_area, xy[cands, 1] - d_my / d_area) / radius
                score = -dist if growth == 'centroid' else score - mix * dist
            took = False
            for i in np.argsort(-score)[:64]:
                c = int(cands[i])
                pockets = rem.pockets_if_removed(c, pop)
                extra = sum(pop[p].sum() for p in pockets)
                if pockets and d_pop + pop[c] + extra > target + slack:
                    blocked.add(c)
                    continue
                iteration[0] += 1
                add(c)
                for p in pockets:
                    for b in p:  # The pocket touched c, so it stays connected to the district.
                        add(b)
                took = True
                accepted_since_unblock += 1
                if accepted_since_unblock >= 200 and blocked:
                    blocked.clear()
                    accepted_since_unblock = 0
                break
            if not took:
                if blocked and accepted_since_unblock:
                    blocked.clear()
                    accepted_since_unblock = 0
                    continue
                # Every top candidate was blocked: give up on this district.
                break
        log['districts'].append(dict(k=k, pop=d_pop, target=target, blocks=int((assignment == k).sum()),
                                     seed=seed, seconds=round(time.time() - t0, 1)))
        if two_sided:
            log['districts'][-1].update(pp_tracked=4 * np.pi * d_area / d_perim ** 2,
                                        remainder_pp_tracked=4 * np.pi * rem_area / rem_perim ** 2)
        if progress:
            progress(k, d_pop, target)
    log['global_checks'] = rem.global_checks
    log['seconds'] = time.time() - t0
    log['step_of'] = step_of
    log['iter_of'] = iter_of
    return assignment, log


def snapped_centers(assignment, pop, xy, districts):
    """Return each district's populated block nearest its population center."""
    seeds = np.empty(districts, dtype=np.int64)
    for k in range(districts):
        idx = np.flatnonzero((assignment == k) & (pop > 0))
        c = np.average(xy[idx], axis=0, weights=pop[idx])
        seeds[k] = idx[np.argmin(np.square(xy[idx] - c).sum(1))]
    return seeds


def repair_options(tolerance, max_transfers=1000):
    return GenerationOptions(districts=26, population_tolerance=tolerance, plan_attempts=1,
                             concurrent_max_transfers=max_transfers, concurrent_catchment_bias=0,
                             concurrent_initial_deviation_fraction=.1, starting_block_method='current',
                             seed_candidates_per_catchment=8, seed_distance_cap_m=5000)


def concurrent_from(graph, pop, boundaries, seeds, preferred, rng, tolerance, admission=150000):
    """Run concurrent PP growth (cap and guard) from seeds, then legacy repair.

    Return (assignment, info). Raise RuntimeError if the result is invalid.
    """
    ideal = pop.sum() / 26
    info = {}
    try:
        a, totals = _grow_compactness(graph, pop, *boundaries, np.asarray(seeds), preferred, rng,
                                      growth_order='concurrent', max_population=ideal + tolerance,
                                      feasible_lower=ideal - tolerance, verbose=False)
    except IncompleteGrowthError as e:
        info['failure'] = 'incomplete_growth'
        info['stranded'] = int((e.assignment < 0).sum()) if getattr(e, 'assignment', None) is not None else None
        raise RuntimeError(str(e)[:120]) from e
    info['initial_deviation'] = float(np.max(np.abs(totals - ideal)))
    if info['initial_deviation'] > admission:
        raise RuntimeError(f"deviation {info['initial_deviation']:.0f} over admission")
    if info['initial_deviation'] > tolerance:
        log = []
        totals, _ = _rebalance(graph, pop, a, totals, repair_options(tolerance), rng, log)
        info['transfers'] = len(log)
    validate_plan(graph, pop, a, repair_options(tolerance))
    return a, info
