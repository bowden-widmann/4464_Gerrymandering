"""Deprecated districting algorithm (Report.pdf, Appendix A): concurrent Polsby-Popper growth.

    1. Pick 26 random populated starting blocks (uniform).
    2. Grow all 26 districts concurrently: each turn, the least-populated district that can still grow
       takes the adjacent free block that maximizes its own PP. A district stops at ideal + T
       (the cap), and may not take the last free frontier block while it is below ideal - T (the guard).
    3. If growth stalls with blocks unassigned, lift the cap and guard; districts that can still reach
       free blocks keep growing by PP until every block is assigned (they become oversized).
    4-5. Push population out of oversized districts into undersized ones, along chains of adjacent
       districts, until every district is within T (flow_repair.py).

This is the code path the experiment runner (district_experiment_sweep.py, creation()) used for
family A with feasibility "cap_guard_finish" and repair "flow". It usually fails: growth strands
millions of people (often on Long Island) and the repair cannot close the gap. A failure is reported,
and the stalled / finished assignments are still saved so the failure can be mapped.

Run:  /opt/anaconda3/envs/DSgeneral/bin/python -u former_model/run_former_model.py [--seed 2026] [--tolerance 15000]
Output: former_model/outputs/appendix_a_seed<seed>_T<tolerance>/
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import pipeline_io as d
from compactness_generator import IncompleteGrowthError, _grow_compactness, measure_boundaries
from district_generator import GraphOptions, validate_plan
from flow_repair import FlowRepairError, flow_repair


def save_partial(folder, name, assignment, inputs):
    """Plan CSV with -1 for unassigned blocks (district_id 0), for mapping a failed attempt."""
    pd.DataFrame({'GEOID20': inputs['ids'], 'district_id': assignment.astype(int) + 1}).to_csv(
        folder / f'{name}_plan.csv', index=False)
    (folder / f'{name}_plan.csvt').write_text('"String","Integer"\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--tolerance', type=int, default=15000)
    ap.add_argument('--repair-seconds', type=float, default=600, help='time cap for flow repair')
    args = ap.parse_args()

    out = d.OUTPUTS / f'appendix_a_seed{args.seed}_T{args.tolerance}'
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    inputs = d.load_inputs(d.PROJECT, GraphOptions())
    inputs['boundaries'] = measure_boundaries(inputs['graph'], inputs['geometry'])
    graph, pop = inputs['graph'], inputs['population']
    ideal = pop.sum() / 26
    print(f'inputs loaded {time.time() - t0:.0f}s', flush=True)

    # Same random streams as the experiment runner (replicate = seed, iteration 1).
    home_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 0]))
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 101]))
    seeds = home_rng.choice(np.flatnonzero(pop > 0), 26, replace=False)
    preferred = np.full(len(pop), -1, dtype=np.int16)
    pd.DataFrame({'district_id': np.arange(1, 27), 'GEOID20': inputs['ids'][seeds],
                  'population': pop[seeds]}).to_csv(out / 'seeds.csv', index=False)

    details = dict(seed=args.seed, tolerance=args.tolerance, ideal=ideal)
    finish_log = {}
    try:
        assignment, totals = _grow_compactness(
            graph, pop, *inputs['boundaries'], seeds, preferred, rng, growth_order='concurrent',
            max_population=ideal + args.tolerance, feasible_lower=ideal - args.tolerance,
            verbose=False, finish_uncapped=True, finish_log=finish_log)
    except IncompleteGrowthError as e:
        save_partial(out, 'incomplete', e.assignment, inputs)
        details.update(result='failed: growth could not assign every block', message=str(e))
        (out / 'result.json').write_text(json.dumps(details, indent=1, default=float))
        print(details['result'], flush=True)
        return
    if 'stalled_assignment' in finish_log:
        stalled = finish_log['stalled_assignment']
        save_partial(out, 'stalled', stalled, inputs)
        left = stalled < 0
        details.update(stalled_unassigned_blocks=int(left.sum()), stalled_unassigned_people=int(pop[left].sum()))
        print(f"capped growth stalled: {left.sum():,} blocks / {pop[left].sum():,} people unassigned", flush=True)
    save_partial(out, 'finished', assignment, inputs)
    details['deviation_after_finish'] = float(np.max(np.abs(totals - ideal)))
    print(f"after uncapped finish: max deviation {details['deviation_after_finish']:,.0f}", flush=True)

    try:
        if details['deviation_after_finish'] > args.tolerance:
            totals, stats = flow_repair(graph, pop, *inputs['boundaries'], assignment, args.tolerance,
                                        max_seconds=args.repair_seconds)
            details['flow_repair'] = {k: v for k, v in stats.items() if k != 'worst'}
        job = dict(id=f'appendix_a_seed{args.seed}', kind='creation', family='A', replicate=args.seed,
                   tolerance=args.tolerance, config={'catchment': False})
        validate_plan(graph, pop, assignment, d.options(job))
        metric = d.save_map(out / 'map', assignment, inputs, job, details, [args.tolerance])
        details.update(result='valid map', S=metric['S'], mean_pp=metric['mean_pp'])
    except (FlowRepairError, RuntimeError, ValueError) as e:
        save_partial(out, 'repair_failed', assignment, inputs)
        details.update(result='failed: population repair', message=str(e))
    (out / 'result.json').write_text(json.dumps(details, indent=1, default=float))
    print(details['result'], f'({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
