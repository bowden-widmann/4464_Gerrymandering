"""v7 Iota variants: new re-peel growth objectives and seed rules, from the grid's best peel map.

Start map: 26_districts_v7_GS/peel/w0.1/map (best grid config w0.1/mix0.2, before Iota).
Fixed: repeel_mix 0.2 (distance term -0.2*d/r in every growth score), pair_schedule "changed",
fast_screen, tolerance +/-15,000.

Each run optimizes every step with its own criterion:
    name              growth objective   seed rule        Iota acceptance  smoother criterion
    ss_farthest       sum_sq             farthest_pair    least_squares    least_squares
    ss_popcenter      sum_sq             pop_center       least_squares    least_squares
    cheb_farthest     chebyshev          farthest_pair    chebyshev        chebyshev
    cheb_popcenter    chebyshev          pop_center       chebyshev        chebyshev
    greedy_popcenter  own (original)     pop_center       least_squares    least_squares
Reference (already run): greedy_farthest = grid config w0.1_m0.2 (configs/w0.1_m0.2).
Smoother: search_space.json pp_large, seed 2026+800000, 1,200 s CPU cap (same as the grid).

Output: 26_districts_v7_GS/iota_variants/<name>/{2_iota,3_smooth}/result/ (save_map folders),
VARIANTS.md, variants_results.csv, variants_district_pp.csv; PNGs copied to 26_districts_v7_GS/maps/.
Re-running skips finished stages:
    /opt/anaconda3/envs/DSgeneral/bin/python -u peel_v7_variants.py [--report]
"""
from __future__ import annotations

import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import numpy as np
import pandas as pd

import pipeline_io as d
import peel_v7_gs as gs
from compactness_generator import measure_boundaries
from district_generator import GraphOptions

GS = gs.ROOT
ROOT = GS / 'iota_variants'
SOURCE = GS / 'peel/w0.1/map'
MIX = 0.2
PEEL_W = 0.1  # w of SOURCE (recorded in metrics)
TOL, TOLERANCES = gs.TOL, gs.TOLERANCES
PP_CPU_SECONDS = gs.PP_CPU_SECONDS
WORKERS = 2
RUNS = {
    'ss_farthest': dict(objective='sum_sq', seed='farthest_pair', criterion='least_squares'),
    'ss_popcenter': dict(objective='sum_sq', seed='pop_center', criterion='least_squares'),
    'cheb_farthest': dict(objective='chebyshev', seed='farthest_pair', criterion='chebyshev'),
    'cheb_popcenter': dict(objective='chebyshev', seed='pop_center', criterion='chebyshev'),
    'greedy_popcenter': dict(objective='own', seed='pop_center', criterion='least_squares'),
}
REFERENCE = ('greedy_farthest', GS / 'configs/w0.1_m0.2',
             dict(objective='own', seed='farthest_pair', criterion='least_squares'))
INPUTS = None


def iota(name, cfg):
    out = ROOT / name / '2_iota'
    if (out / 'result').exists():
        return out / 'result'
    from iota_optimizer import optimize_assignments
    I = INPUTS
    with gs.logged(out / 'console.log'):
        t, c = time.time(), time.process_time()
        info = {}
        res, changes, _ = optimize_assignments(
            I['graph'], I['population'], I['geometry'].to_numpy(), d.read_assignment(SOURCE, I), TOL,
            boundary_data=I['boundaries'], seed_mode='repeel', pair_schedule='changed', repeel_mix=MIX,
            max_sweeps=20, run_info=info, fast_screen=True, repeel_objective=cfg['objective'],
            repeel_seed=cfg['seed'], repeel_acceptance=cfg['criterion'])
        pd.DataFrame(changes).to_csv(out / 'accepted_changes.csv', index=False)
        d.save_map(out / 'result', res, I, gs.job(f'{name}_iota', 'iota_repeel', SOURCE),
                   dict(info, peel_w=PEEL_W, repeel_mix=MIX, accepted_changes=len(changes), seconds=time.time() - t,
                        cpu_seconds=time.process_time() - c), TOLERANCES)
    return out / 'result'


def smooth(name, cfg, src, tolerance=None):
    """tolerance: population bound for the smoother (default TOL)."""
    tol = int(tolerance or TOL)
    out = ROOT / name / '3_smooth'
    if (out / 'result').exists():
        return out / 'result'
    from district_optimizer import optimize_assignments
    I = INPUTS
    space = d.read_json(d.MODEL / 'search_space.json')
    a = d.read_assignment(src, I)
    m0 = d.read_json(src / 'metrics.json')
    latest = {'a': a.copy()}
    traj = [dict(cpu_seconds=0.0, wall_seconds=0.0, S=m0['S'], max_dev=1 - m0['min_pp'], accepted=0)]
    c0, t0 = time.process_time(), time.time()

    class TimeUp(Exception):
        pass

    def stop(*_):
        if time.process_time() - c0 >= PP_CPU_SECONDS:
            raise TimeUp

    def keep(assignment, meta):
        latest['a'] = np.asarray(assignment).copy()
        e = meta['changes'][-1]
        S = e['tie_breaker_least_squares']
        traj.append(dict(cpu_seconds=time.process_time() - c0, wall_seconds=time.time() - t0, S=S,
                         max_dev=e['objective'] if cfg['criterion'] == 'chebyshev' else None,
                         accepted=len(meta['changes']), phase=meta.get('phase')))

    info = {}
    with gs.logged(out / 'console.log'):
        try:
            res, changes, _, _ = optimize_assignments(
                I['graph'], I['population'], I['geometry'].to_numpy(), a, tol,
                **dict(space['pp_large'], criterion=cfg['criterion']), random_seed=gs.PP_SEED,
                boundary_data=I['boundaries'], exact_acceptance=True, checkpoint_callback=keep,
                stop_callback=stop, run_info=info)
            info.update(accepted_changes=len(changes), stop='finished')
        except TimeUp:
            res = latest['a']
            info.update(stop=f'CPU cap {PP_CPU_SECONDS}s, best checkpoint saved', accepted_changes=len(traj) - 1)
        pd.DataFrame(traj).to_csv(out / 'trajectory.csv', index=False)
        d.save_map(out / 'result', res, I, dict(gs.job(f'{name}_smooth', f'pp_{cfg["criterion"]}_large', src), tolerance=tol),
                   dict(info, smoother_tolerance=tol, criterion=cfg['criterion'], settings=space['pp_large'], random_seed=gs.PP_SEED,
                        cpu_cap=PP_CPU_SECONDS, cpu_seconds=time.process_time() - c0,
                        seconds=time.time() - t0), sorted({500, tol, *TOLERANCES}))
    return out / 'result'


def run(name):
    cfg = RUNS[name]
    t = time.time()
    m2 = iota(name, cfg)
    print(f'[{time.strftime("%H:%M")}] {name} iota S={d.read_json(m2 / "metrics.json")["S"]:.4f} '
          f'({time.time() - t:.0f}s)', flush=True)
    m3 = smooth(name, cfg, m2)
    print(f'[{time.strftime("%H:%M")}] {name} smooth S={d.read_json(m3 / "metrics.json")["S"]:.4f} '
          f'({time.time() - t:.0f}s total)', flush=True)
    return name


# ------------------------------------------------------------------ report
def folders():
    out = [(REFERENCE[0], REFERENCE[2], REFERENCE[1] / '2_iota/result', REFERENCE[1] / '3_smooth/result')]
    for name, cfg in RUNS.items():
        out.append((name, cfg, ROOT / name / '2_iota/result', ROOT / name / '3_smooth/result'))
    return out


def report():
    rows, pp_rows = [], []
    for name, cfg, *paths in folders():
        for stage, p in zip(('2_iota', '3_smooth'), paths):
            if not (p / 'metrics.json').exists():
                continue
            m = d.read_json(p / 'metrics.json')
            st = pd.read_csv(p / 'district_stats.csv')
            pp = st.polsby_popper.to_numpy()
            det = m.get('details', {})
            rows.append(dict(run=name, growth_objective=cfg['objective'], seed_rule=cfg['seed'],
                             criterion=cfg['criterion'], stage=stage, S=m['S'], mean_pp=pp.mean(),
                             median_pp=np.median(pp), min_pp=pp.min(), max_pp=pp.max(), std_pp=pp.std(),
                             n_pp_below_0_2=int((pp < 0.2).sum()), n_pp_below_0_3=int((pp < 0.3).sum()),
                             worst_district=int(st.district_id[np.argmin(pp)]),
                             max_abs_deviation=m['max_deviation'], accepted=det.get('accepted_changes'),
                             passes=det.get('sweeps') if stage == '2_iota' else None,
                             cpu_minutes=(det.get('cpu_seconds') or 0) / 60,
                             gpkg=str((p / 'districts.gpkg').relative_to(GS))))
            pp_rows += [dict(run=name, stage=stage, district_id=i, polsby_popper=v)
                        for i, v in zip(st.district_id, pp)]
            png = p / 'map.png'
            if png.exists():
                (GS / 'maps').mkdir(exist_ok=True)
                shutil.copy2(png, GS / 'maps' / f'variant_{name}_{stage}.png')
    if not rows:
        return
    df, pp = pd.DataFrame(rows), pd.DataFrame(pp_rows)
    ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / 'variants_results.csv', index=False)
    pp.to_csv(ROOT / 'variants_district_pp.csv', index=False)
    pp[pp.stage == '3_smooth'].pivot(index='district_id', columns='run', values='polsby_popper').to_csv(
        ROOT / 'variants_district_pp_smoothed_wide.csv')
    figures(df, pp)
    fin = df[df.stage == '3_smooth'].sort_values('S')
    lines = ['# v7 Iota variants', '', f'Start map: `peel/w0.1/map` (S {d.read_json(SOURCE / "metrics.json")["S"]:.4f}). '
             f'Re-peel mix {MIX} in every growth score; tolerance ±{TOL:,}; smoother pp_large, '
             f'{PP_CPU_SECONDS:,} s CPU. Each run uses its own criterion for growth, Iota acceptance and smoothing. '
             '`greedy_farthest` is the grid search result w0.1_m0.2 (reference).', '',
             '## After smoothing (ranked by S)', '',
             '| Run | growth | seed | criterion | S smoothed | S Iota | mean PP | median | min PP | max PP | #PP<0.2 | max dev |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in fin.itertuples():
        s_io = df[(df.run == r.run) & (df.stage == '2_iota')].S.iloc[0]
        lines.append(f'| {r.run} | {r.growth_objective} | {r.seed_rule} | {r.criterion} | {r.S:.4f} | {s_io:.4f} | '
                     f'{r.mean_pp:.4f} | {r.median_pp:.4f} | {r.min_pp:.4f} | {r.max_pp:.4f} | {r.n_pp_below_0_2} | '
                     f'{r.max_abs_deviation:,.0f} |')
    lines += ['', '## After Iota', '', '| Run | S | mean PP | min PP | max PP | rebuilds accepted | passes | CPU min |',
              '|---|---|---|---|---|---|---|---|']
    for r in df[df.stage == '2_iota'].sort_values('S').itertuples():
        lines.append(f'| {r.run} | {r.S:.4f} | {r.mean_pp:.4f} | {r.min_pp:.4f} | {r.max_pp:.4f} | {r.accepted} | '
                     f'{r.passes} | {r.cpu_minutes:.1f} |')
    lines += ['', 'Files: `variants_results.csv`, `variants_district_pp.csv`, `variants_district_pp_smoothed_wide.csv`. '
              'Maps: `../maps/variant_*` and `../maps/variants_montage_2_iota.png`, `../maps/variants_montage_3_smooth.png`; QGIS: `districts.gpkg` in each result folder.']
    (ROOT / 'VARIANTS.md').write_text('\n'.join(lines) + '\n')
    print('report', ROOT / 'VARIANTS.md', flush=True)


def figures(df, pp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import geopandas as gpd
    from matplotlib.colors import ListedColormap
    maps = GS / 'maps'
    ink, muted, grid = '#1f1f1f', '#6b6b6b', '#e4e4e4'
    fin = df[df.stage == '3_smooth'].sort_values('S')
    if len(fin):
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(fin) + 1.2))
        for i, r in enumerate(fin.itertuples()):
            v = pp[(pp.run == r.run) & (pp.stage == '3_smooth')].polsby_popper.to_numpy()
            ax.plot([v.min(), v.max()], [i, i], color=grid, lw=2, zorder=1)
            ax.scatter(v, np.full(len(v), i), s=22, color='#2370cd', alpha=.75, edgecolor='white', lw=.6, zorder=2)
            ax.text(1.01, i, f'S={r.S:.3f}, min={r.min_pp:.3f}', transform=ax.get_yaxis_transform(), va='center',
                    fontsize=9, color=muted)
        ax.set_yticks(range(len(fin)), fin.run)
        ax.invert_yaxis()
        ax.set_xlabel('Polsby–Popper of each district (after smoothing)')
        ax.set_title('District PP by Iota variant, best S at top', loc='left', color=ink)
        ax.grid(axis='x', color=grid, lw=.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(maps / 'variants_district_pp_strip.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
    palette = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('Set3').colors)
    for stage in ('2_iota', '3_smooth'):
        items = [(n, p) for n, _, *ps in folders() for s, p in zip(('2_iota', '3_smooth'), ps)
                 if s == stage and (p / 'districts.gpkg').exists()]
        if not items:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
        for ax in axes.flat:
            ax.set_axis_off()
        for ax, (n, p) in zip(axes.flat, items):
            gpd.read_file(p / 'districts.gpkg').plot(column='district_id', cmap=ListedColormap(palette[:26]), ax=ax,
                                                      edgecolor='#333333', lw=.15)
            r = df[(df.run == n) & (df.stage == stage)].iloc[0]
            ax.set_title(f'{n}: S={r.S:.3f}, min PP={r.min_pp:.3f}', fontsize=10)
        fig.tight_layout()
        fig.savefig(maps / f'variants_montage_{stage}.png', dpi=110, bbox_inches='tight')
        plt.close(fig)


def main():
    global INPUTS
    if '--report' in sys.argv:
        report()
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    INPUTS = d.load_inputs(d.PROJECT, GraphOptions())
    INPUTS['boundaries'] = measure_boundaries(INPUTS['graph'], INPUTS['geometry'])
    print(f'inputs loaded {time.time() - t:.0f}s', flush=True)
    with ProcessPoolExecutor(WORKERS, mp_context=mp.get_context('fork')) as ex:
        futures = {ex.submit(run, n): n for n in RUNS}
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as e:  # a crashed or killed worker is reported, not hung on
                print(f'FAILED {futures[f]}: {e!r}', flush=True)
            report()
    report()
    print(f'done in {(time.time() - t) / 3600:.2f} h', flush=True)


if __name__ == '__main__':
    main()
