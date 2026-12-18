"""v8 FINAL run: peel (w=0.25) -> Iota sum-of-squares re-peel (mix=0.25) -> PP least squares to convergence.

Chosen by the user on 2026-12-15 from the v7 sum-of-squares grid (config w0.25_m0.25).
This script records everything needed for the progress maps; peel_v8_render.py draws them.

Settings
    Peel:     peel_generator.peel(districts=26, seed_rule='farthest', growth='mix', mix=0.25,
              objective='own', slack=400)                     -- identical to v7 peel/w0.25 (hash-checked against EXPECTED)
    Iota:     iota_optimizer.optimize_assignments(tolerance=15000, seed_mode='repeel',
              repeel_objective='sum_sq', repeel_seed='farthest_pair', repeel_acceptance='least_squares',
              repeel_mix=0.25, pair_schedule='changed', max_sweeps=20, fast_screen=True)
              -- identical to v7 ss_grid/w0.25_m0.25 Iota (hash-checked)
    Smoother: district_optimizer.optimize_assignments(criterion='least_squares', patch_sizes=(32,16,8,4),
              patch_trials=400, max_steps=10**7, exact_acceptance=True, random_seed=802026+round,
              tolerance=max(500, ceil(largest deviation of the Iota map)))
              Rounds repeat (patch phase, then fine phase to its local optimum) until a round accepts
              nothing (converged) or the 12 h wall limit is hit. Every accepted change is logged and
              checkpointed; re-running resumes from the checkpoint.

Output: final_model/outputs/26_districts_v8_FINAL/ (set V8_OUT to write elsewhere)
    1_peel/   map/ (save_map), peel_log.json, step_of.npy, iter_of.npy, centers.csv
    2_iota/   result/ (save_map), accepted_changes.csv, pass_maps/pass_XX.npy, pairs/*.pkl, pairs_index.csv
    3_smooth/ result/ (save_map), changes.csv, moved_blocks.csv, checkpoint.npy, state.json, rounds.csv
Run:  /opt/anaconda3/envs/DSgeneral/bin/python -u peel_v8_final.py
"""
from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline_io as d
import peel_generator as pg
from compactness_generator import measure_boundaries
from district_generator import GraphOptions

ROOT = Path(os.environ.get('V8_OUT', d.OUTPUTS / '26_districts_v8_FINAL'))
# Assignment hashes of the published maps, so a fresh clone (no outputs/) can check its run.
EXPECTED = {'peel': '9982eb7ada28d3ad5eb1f6f879907088bb4410746631373f576be43fc7fb4759',
            'iota': '468e1867a12433bc136605b9620466c4767f71a8ec5f233ba34da418d4bb1a70',
            'final': '19ee4218fb15f8d55dc1c2a4775ecd77161308a0e1bdd879693c9465de3045ee'}
W, MIX = 0.25, 0.25
TOL = 15000
TOLERANCES = [500, 10000, 15000, 25000, 50000]
PATCH_SIZES = (32, 16, 8, 4)
PP_SEED = 2026 + 800000
WALL_LIMIT = 12 * 3600
INPUTS = None


def job(name, arm, source, tolerance=TOL):
    return dict(id=name, kind='creation' if arm == 'peel' else 'optimizer', family='PEEL', replicate=0,
                tolerance=tolerance, arm=arm, source=str(source) if source else None, config={'catchment': False})


def ahash(a):
    import hashlib
    return hashlib.sha256(np.asarray(a, dtype='<i2').tobytes()).hexdigest()


def check(name, assignment):
    if ahash(assignment) != EXPECTED[name]:
        if name == 'final':
            print('final: DIFFERS from the published final map', flush=True)
            return
        raise SystemExit(f'{name} differs from the published {name} map; stopping before smoothing')
    print(f'{name}: identical to the published {name} map', flush=True)


# ------------------------------------------------------------------ 1. peel
def stage_peel():
    out = ROOT / '1_peel'
    I = INPUTS
    if not (out / 'map').exists():
        t = time.time()
        a, log = pg.peel(I['graph'], I['population'], I['xy'], I['boundaries'],
                         rng=np.random.default_rng(2026), seed_rule='farthest', growth='mix', mix=W)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / 'step_of.npy', log.pop('step_of'))
        np.save(out / 'iter_of.npy', log.pop('iter_of'))
        d.write_json(out / 'peel_log.json', dict(w=W, **log))
        # Population-weighted center of the unassigned area when each district started (what the seed rule uses).
        pop, xy, rows = I['population'], I['xy'], []
        for k, info in enumerate(log['districts']):
            free = np.flatnonzero((a >= k) & (pop > 0))
            c = np.average(xy[free], axis=0, weights=pop[free])
            seed = info.get('seed')
            rows.append(dict(district=k + 1, center_x=c[0], center_y=c[1], seed_index=seed,
                             seed_geoid=I['ids'][seed] if seed is not None else None,
                             seed_x=xy[seed, 0] if seed is not None else None,
                             seed_y=xy[seed, 1] if seed is not None else None,
                             population=info['pop'], target=info['target'], blocks=info['blocks']))
        pd.DataFrame(rows).to_csv(out / 'centers.csv', index=False)
        d.save_map(out / 'map', a, I, job('v8_peel_w0.25', 'peel', None),
                   dict(peel_w=W, seed_rule='farthest', growth='mix', objective='own', slack=400,
                        seconds=time.time() - t), TOLERANCES)
    a = d.read_assignment(out / 'map', I)
    check('peel', a)
    return a


# ------------------------------------------------------------------ 2. Iota
def stage_iota(src):
    out = ROOT / '2_iota'
    I = INPUTS
    if not (out / 'result').exists():
        from iota_optimizer import optimize_assignments
        (out / 'pass_maps').mkdir(parents=True, exist_ok=True)
        (out / 'pairs').mkdir(exist_ok=True)
        index = []

        def on_pass(sweep, assignment, accepted):
            np.save(out / 'pass_maps' / f'pass_{sweep:02d}.npy', np.asarray(assignment, dtype=np.int16))

        def on_pair(info):
            name = f"pass{info['sweep']:02d}_{info['pair_index']:03d}_d{info['a'] + 1}_d{info['b'] + 1}.pkl"
            with open(out / 'pairs' / name, 'wb') as f:
                pickle.dump(info, f, protocol=pickle.HIGHEST_PROTOCOL)
            best = sum(info['best_costs']) if info['accepted'] else None
            index.append(dict(file=name, pass_=info['sweep'], pair_index=info['pair_index'],
                              district_a=info['a'] + 1, district_b=info['b'] + 1, blocks=len(info['members']),
                              accepted=info['accepted'], pair_S_before=sum(info['before_costs']), pair_S_after=best,
                              attempts=';'.join(x['status'] for x in info['attempts'])))
            pd.DataFrame(index).rename(columns={'pass_': 'pass'}).to_csv(out / 'pairs_index.csv', index=False)

        t, c = time.time(), time.process_time()
        info = {}
        res, changes, _ = optimize_assignments(
            I['graph'], I['population'], I['geometry'].to_numpy(), src, TOL, boundary_data=I['boundaries'],
            seed_mode='repeel', pair_schedule='changed', repeel_mix=MIX, max_sweeps=20, run_info=info,
            fast_screen=True, repeel_objective='sum_sq', repeel_seed='farthest_pair',
            repeel_acceptance='least_squares', progress_callback=on_pass, pair_callback=on_pair)
        pd.DataFrame(changes).to_csv(out / 'accepted_changes.csv', index=False)
        d.save_map(out / 'result', res, I, job('v8_iota', 'iota_repeel', ROOT / '1_peel/map'),
                   dict(info, peel_w=W, repeel_mix=MIX, accepted_changes=len(changes),
                        seconds=time.time() - t, cpu_seconds=time.process_time() - c), TOLERANCES)
    a = d.read_assignment(out / 'result', I)
    check('iota', a)
    return a


# ------------------------------------------------------------------ 3. smoothing
def stage_smooth(src):
    from district_optimizer import optimize_assignments
    out = ROOT / '3_smooth'
    I = INPUTS
    if (out / 'result').exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    tol = max(500, int(np.ceil(d.read_json(ROOT / '2_iota/result/metrics.json')['max_deviation'])))
    state_path, ck = out / 'state.json', out / 'checkpoint.npy'
    if state_path.exists() and ck.exists():
        state = json.loads(state_path.read_text())
        a = np.load(ck)
        print(f"resuming smoothing at step {state['step']}, round {state['round']}", flush=True)
    else:
        state = dict(step=0, round=0, tolerance=tol, converged=False)
        a = src.copy()
    prev = {'a': np.asarray(a, dtype=np.int16).copy()}
    t0 = time.time()
    first_new = {'cpu': time.process_time()}
    ids = I['ids']

    def save_state():
        tmp = out / 'checkpoint.tmp.npy'
        np.save(tmp, prev['a'])
        os.replace(tmp, ck)
        state_path.write_text(json.dumps(state, indent=1))

    changes_f = open(out / 'changes.csv', 'a')
    moved_f = open(out / 'moved_blocks.csv', 'a')
    if state['step'] == 0:
        changes_f.write('step,round,phase,kind,district_a,district_b,blocks_changed,S,improvement,wall_seconds\n')
        moved_f.write('step,block_index,GEOID20,from_district,to_district\n')

    class WallLimit(Exception):
        pass

    def stop(*_):
        if time.time() - t0 >= WALL_LIMIT:
            raise WallLimit

    def keep(assignment, meta):
        cur = np.asarray(assignment, dtype=np.int16)
        moved = np.flatnonzero(cur != prev['a'])
        e = meta['changes'][-1]
        state['step'] += 1
        s = state['step']
        changes_f.write(f"{s},{state['round']},{meta.get('phase')},{e['kind']},{e['district_a']},{e['district_b']},"
                        f"{len(moved)},{e['objective']:.10f},{e['improvement']:.10f},{time.time() - t0:.1f}\n")
        for b in moved:
            moved_f.write(f"{s},{b},{ids[b]},{prev['a'][b] + 1},{cur[b] + 1}\n")
        changes_f.flush(), moved_f.flush()
        prev['a'] = cur.copy()
        save_state()

    rounds = []
    stop_reason = 'converged'
    try:
        while True:
            r = state['round']
            before = state['step']
            info = {}
            rt = time.time()
            print(f'smoothing round {r} (tolerance ±{tol})', flush=True)
            optimize_assignments(I['graph'], I['population'], I['geometry'].to_numpy(), prev['a'], tol,
                                 max_steps=10 ** 7, patch_sizes=PATCH_SIZES, patch_trials=400,
                                 random_seed=PP_SEED + r, criterion='least_squares', boundary_data=I['boundaries'],
                                 exact_acceptance=True, checkpoint_callback=keep, stop_callback=stop, run_info=info)
            rounds.append(dict(round=r, accepted=state['step'] - before, stop_reason=info.get('stop_reason'),
                               seconds=time.time() - rt))
            pd.DataFrame(rounds).to_csv(out / 'rounds.csv', index=False)
            state['round'] += 1
            save_state()
            if state['step'] == before:
                state['converged'] = True
                save_state()
                break
    except WallLimit:
        stop_reason = f'wall limit {WALL_LIMIT / 3600:.0f} h; best checkpoint saved'
        rounds.append(dict(round=state['round'], accepted=None, stop_reason='wall_limit',
                           seconds=time.time() - t0))
        pd.DataFrame(rounds).to_csv(out / 'rounds.csv', index=False)
    changes_f.close(), moved_f.close()
    d.save_map(out / 'result', prev['a'], I, job('v8_smooth', 'pp_ls', ROOT / '2_iota/result', tolerance=tol),
               dict(criterion='least_squares', patch_sizes=list(PATCH_SIZES), patch_trials=400, max_steps=10 ** 7,
                    random_seed_base=PP_SEED, smoother_tolerance=tol, accepted_changes=state['step'],
                    rounds=state['round'], converged=state['converged'], stop=stop_reason,
                    seconds_this_session=time.time() - t0,
                    cpu_seconds_this_session=time.process_time() - first_new['cpu']), sorted({tol, *TOLERANCES}))
    print(f'smoothing done: {stop_reason}; {state["step"]} changes', flush=True)
    if state['converged']:
        check('final', prev['a'])


def main():
    global INPUTS
    ROOT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    INPUTS = d.load_inputs(d.PROJECT, GraphOptions())
    INPUTS['boundaries'] = measure_boundaries(INPUTS['graph'], INPUTS['geometry'])
    print(f'inputs loaded {time.time() - t:.0f}s', flush=True)
    a1 = stage_peel()
    a2 = stage_iota(a1)
    stage_smooth(a2)
    print(f'done in {(time.time() - t) / 3600:.2f} h', flush=True)


if __name__ == '__main__':
    main()
