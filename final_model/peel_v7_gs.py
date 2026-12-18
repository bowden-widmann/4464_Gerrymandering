"""v7 grid search: peel -> Iota re-peel -> PP least-squares smoothing.

Grid (farthest seed rule only, tolerance +/-15,000):
    PEEL_W  peel distance weight w in score PP - w * d / r   (initial peeling)
    MIX     Iota re-peel distance weight (repeel_mix)         (pair rebuilds)
The smoother is not tuned: every Iota map gets the same PP least-squares run
(search_space.json pp_large, exact acceptance, seed 2026+800000) with the same
CPU-time budget (PP_CPU_SECONDS of process time, so parallel load does not
change the budget). Iota uses fast_screen=True (same result as v6, faster).

Layout (final_model/outputs/26_districts_v7_GS/):
    peel/w{W}/map/                 peel map, shared by every MIX (+ peel_log.json)
    configs/w{W}_m{M}/2_iota/      Iota re-peel result/ + accepted_changes.csv + console.log
    configs/w{W}_m{M}/3_smooth/    PP least-squares result/ + trajectory.csv + console.log
    maps/                          every map PNG (all stages) + montage/heatmap figures
    grid_results.csv, district_pp.csv, smoothing_trajectories.csv, REPORT.md
Every result/ or map/ folder is a save_map folder: districts.gpkg (QGIS), plan.csv,
district_stats.csv, metrics.json, map.png. Re-running skips finished stages:
    /opt/anaconda3/envs/DSgeneral/bin/python -u peel_v7_gs.py            # run + report
    /opt/anaconda3/envs/DSgeneral/bin/python -u peel_v7_gs.py --report   # report only
"""
from __future__ import annotations

import contextlib
import itertools
import multiprocessing as mp
import shutil
import sys
import time

import numpy as np
import pandas as pd

import pipeline_io as d
import peel_generator as pg
from compactness_generator import measure_boundaries
from district_generator import GraphOptions

ROOT = d.OUTPUTS / '26_districts_v7_GS'
PEEL_W = [0.1, 0.15, 0.2, 0.3]
MIX = [0.05, 0.1, 0.2, 0.4]
TOL, TOLERANCES = 15000, [10000, 15000, 25000, 50000]
PP_CPU_SECONDS = 1200
PP_SEED = 2026 + 800000
WORKERS = 3
INPUTS = None


def tag(x):
    return f'{x:g}'


def job(name, arm, source):
    return dict(id=name, kind='optimizer' if arm != 'peel' else 'creation', family='PEEL', replicate=0,
                tolerance=TOL, arm=arm, source=str(source) if source else None, config={'catchment': False})


@contextlib.contextmanager
def logged(path):
    """Send this worker's stdout to a file (optimizers print a line per step)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f, contextlib.redirect_stdout(f):
        yield


def make_peel(w):
    out = ROOT / 'peel' / f'w{tag(w)}'
    if not (out / 'map').exists():
        I = INPUTS
        a, log = pg.peel(I['graph'], I['population'], I['xy'], I['boundaries'],
                         rng=np.random.default_rng(2026), seed_rule='farthest', growth='mix', mix=w)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / 'step_of.npy', log.pop('step_of'))
        log.pop('iter_of', None)
        d.write_json(out / 'peel_log.json', dict(w=w, **log))
        d.save_map(out / 'map', a, I, job(f'peel_w{tag(w)}', 'peel', None),
                   dict(peel_w=w, seed_rule='farthest', seconds=log['seconds']), TOLERANCES)
    m = d.read_json(out / 'map/metrics.json')
    print(f'peel w={tag(w)}: S={m["S"]:.4f}', flush=True)
    return out / 'map'


def iota(name, w, mix, src):
    out = ROOT / 'configs' / name / '2_iota'
    if (out / 'result').exists():
        return out / 'result'
    from iota_optimizer import optimize_assignments
    I = INPUTS
    with logged(out / 'console.log'):
        t, c = time.time(), time.process_time()
        info = {}
        res, changes, _ = optimize_assignments(
            I['graph'], I['population'], I['geometry'].to_numpy(), d.read_assignment(src, I), TOL,
            boundary_data=I['boundaries'], seed_mode='repeel', pair_schedule='changed', repeel_mix=mix,
            max_sweeps=20, run_info=info, fast_screen=True)
        pd.DataFrame(changes).to_csv(out / 'accepted_changes.csv', index=False)
        d.save_map(out / 'result', res, I, job(f'{name}_iota', 'iota_repeel', src),
                   dict(info, peel_w=w, repeel_mix=mix, accepted_changes=len(changes),
                        seconds=time.time() - t, cpu_seconds=time.process_time() - c), TOLERANCES)
    return out / 'result'


def smooth(name, w, mix, src):
    out = ROOT / 'configs' / name / '3_smooth'
    if (out / 'result').exists():
        return out / 'result'
    from district_optimizer import optimize_assignments
    I = INPUTS
    space = d.read_json(d.MODEL / 'search_space.json')
    a = d.read_assignment(src, I)
    start_S = d.read_json(src / 'metrics.json')['S']
    latest = {'a': a.copy()}
    traj = [dict(cpu_seconds=0.0, wall_seconds=0.0, S=start_S, accepted=0)]
    c0, t0 = time.process_time(), time.time()

    class TimeUp(Exception):
        pass

    def stop(*_):
        if time.process_time() - c0 >= PP_CPU_SECONDS:
            raise TimeUp

    def keep(assignment, meta):
        latest['a'] = np.asarray(assignment).copy()
        ch = meta['changes']
        traj.append(dict(cpu_seconds=time.process_time() - c0, wall_seconds=time.time() - t0,
                         S=ch[-1]['objective'], accepted=len(ch), phase=meta.get('phase')))

    info = {}
    with logged(out / 'console.log'):
        try:
            res, changes, _, _ = optimize_assignments(
                I['graph'], I['population'], I['geometry'].to_numpy(), a, TOL,
                **dict(space['pp_large'], criterion='least_squares'), random_seed=PP_SEED,
                boundary_data=I['boundaries'], exact_acceptance=True, checkpoint_callback=keep,
                stop_callback=stop, run_info=info)
            info.update(accepted_changes=len(changes), stop='finished')
        except TimeUp:
            res = latest['a']
            info.update(stop=f'CPU cap {PP_CPU_SECONDS}s, best checkpoint saved', accepted_changes=len(traj) - 1)
        pd.DataFrame(traj).to_csv(out / 'trajectory.csv', index=False)
        d.save_map(out / 'result', res, I, job(f'{name}_smooth', 'pp_ls_large', src),
                   dict(info, peel_w=w, repeel_mix=mix, settings=space['pp_large'], random_seed=PP_SEED,
                        cpu_cap=PP_CPU_SECONDS, cpu_seconds=time.process_time() - c0,
                        seconds=time.time() - t0), TOLERANCES)
    return out / 'result'


def chain(cfg):
    w, mix = cfg
    name = f'w{tag(w)}_m{tag(mix)}'
    t = time.time()
    src = ROOT / 'peel' / f'w{tag(w)}' / 'map'
    m2 = iota(name, w, mix, src)
    s2 = d.read_json(m2 / 'metrics.json')['S']
    print(f'[{time.strftime("%H:%M")}] {name} iota S={s2:.4f} ({time.time() - t:.0f}s)', flush=True)
    m3 = smooth(name, w, mix, m2)
    s3 = d.read_json(m3 / 'metrics.json')['S']
    print(f'[{time.strftime("%H:%M")}] {name} smooth S={s3:.4f} ({time.time() - t:.0f}s total)', flush=True)
    return name


# ------------------------------------------------------------------ report
STAGES = [('1_peel', 'peel/w{w}/map'), ('2_iota', 'configs/{n}/2_iota/result'),
          ('3_smooth', 'configs/{n}/3_smooth/result')]


def collect():
    rows, pp_rows = [], []
    for w, mix in itertools.product(PEEL_W, MIX):
        n = f'w{tag(w)}_m{tag(mix)}'
        for stage, pat in STAGES:
            p = ROOT / pat.format(w=tag(w), n=n)
            if not (p / 'metrics.json').exists():
                continue
            m = d.read_json(p / 'metrics.json')
            st = pd.read_csv(p / 'district_stats.csv')
            pp = st.polsby_popper.to_numpy()
            det = m.get('details', {})
            rows.append(dict(config=n, peel_w=w, repeel_mix=mix, stage=stage, S=m['S'],
                             mean_pp=pp.mean(), median_pp=np.median(pp), min_pp=pp.min(), max_pp=pp.max(),
                             std_pp=pp.std(), n_pp_below_0_2=int((pp < 0.2).sum()),
                             n_pp_below_0_3=int((pp < 0.3).sum()),
                             worst_district=int(st.district_id[np.argmin(pp)]),
                             max_abs_deviation=m['max_deviation'],
                             iota_accepted=det.get('accepted_changes') if stage == '2_iota' else None,
                             iota_sweeps=det.get('sweeps') if stage == '2_iota' else None,
                             smooth_accepted=det.get('accepted_changes') if stage == '3_smooth' else None,
                             wall_seconds=det.get('seconds'), cpu_seconds=det.get('cpu_seconds'),
                             gpkg=str((p / 'districts.gpkg').relative_to(ROOT))))
            for did, v in zip(st.district_id, pp):
                pp_rows.append(dict(config=n, peel_w=w, repeel_mix=mix, stage=stage, district_id=did,
                                    polsby_popper=v, cost=(1 - v) ** 2))
    return pd.DataFrame(rows), pd.DataFrame(pp_rows)


def copy_maps():
    maps = ROOT / 'maps'
    maps.mkdir(exist_ok=True)
    for w in PEEL_W:
        p = ROOT / 'peel' / f'w{tag(w)}' / 'map/map.png'
        if p.exists():
            shutil.copy2(p, maps / f'w{tag(w)}_1_peel.png')
    for w, mix in itertools.product(PEEL_W, MIX):
        n = f'w{tag(w)}_m{tag(mix)}'
        for stage in ('2_iota', '3_smooth'):
            p = ROOT / 'configs' / n / stage / 'result/map.png'
            if p.exists():
                shutil.copy2(p, maps / f'{n}_{stage}.png')


def figures(df, pp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    maps = ROOT / 'maps'
    ink, muted, grid = '#1f1f1f', '#6b6b6b', '#e4e4e4'
    blues = LinearSegmentedColormap.from_list('blues', ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': muted, 'ytick.color': muted, 'axes.edgecolor': grid})

    # Heatmaps: S after Iota and after smoothing (darker = lower S = better).
    stages = [s for s in ('2_iota', '3_smooth') if (df.stage == s).any()]
    if stages:
        fig, axes = plt.subplots(1, len(stages), figsize=(5.2 * len(stages), 4.4), squeeze=False)
        for ax, s in zip(axes[0], stages):
            g = df[df.stage == s].pivot(index='peel_w', columns='repeel_mix', values='S').reindex(
                index=PEEL_W, columns=MIX)
            v = g.to_numpy(dtype=float)
            im = ax.imshow(-v, cmap=blues, aspect='auto')
            lo, hi = np.nanmin(v), np.nanmax(v)
            for (i, j), x in np.ndenumerate(v):
                if np.isfinite(x):
                    dark = (hi - x) / max(hi - lo, 1e-9) > 0.55
                    ax.text(j, i, f'{x:.3f}', ha='center', va='center', fontsize=10,
                            color='white' if dark else ink, fontweight='bold' if x == lo else 'normal')
            ax.set_xticks(range(len(MIX)), [tag(m) for m in MIX])
            ax.set_yticks(range(len(PEEL_W)), [tag(w) for w in PEEL_W])
            ax.set_xlabel('Iota re-peel mix')
            ax.set_ylabel('peel distance weight w')
            ax.set_title({'2_iota': 'S after Iota re-peel', '3_smooth': 'S after PP smoothing'}[s], loc='left')
            for side in ax.spines.values():
                side.set_visible(False)
        fig.suptitle('S = Σ(1 − PP)² by grid point (darker = lower S; bold = best)', x=0.02, ha='left',
                     fontsize=11, color=muted)
        fig.tight_layout()
        fig.savefig(maps / 'grid_heatmap_S.png', dpi=150, bbox_inches='tight')
        plt.close(fig)

    # PP of every district, one row per config, sorted by smoothed S.
    fin = df[df.stage == '3_smooth'].sort_values('S')
    if len(fin):
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(fin) + 1.2))
        for i, r in enumerate(fin.itertuples()):
            v = pp[(pp.config == r.config) & (pp.stage == '3_smooth')].polsby_popper.to_numpy()
            ax.plot([v.min(), v.max()], [i, i], color=grid, lw=2, zorder=1)
            ax.scatter(v, np.full(len(v), i), s=22, color='#2370cd', alpha=.75, edgecolor='white', lw=.6, zorder=2)
            ax.text(1.01, i, f'S={r.S:.3f}', transform=ax.get_yaxis_transform(), va='center', fontsize=9, color=muted)
        ax.set_yticks(range(len(fin)), fin.config)
        ax.invert_yaxis()
        ax.set_xlabel('Polsby–Popper of each district (after smoothing)')
        ax.set_title('District PP by configuration, best S at top', loc='left')
        ax.grid(axis='x', color=grid, lw=.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(maps / 'district_pp_strip.png', dpi=150, bbox_inches='tight')
        plt.close(fig)

    # Smoothing trajectories: best config highlighted, rest gray.
    tr = []
    for p in sorted(ROOT.glob('configs/*/3_smooth/trajectory.csv')):
        t = pd.read_csv(p)
        t['config'] = p.parent.parent.name
        tr.append(t)
    if tr:
        tr = pd.concat(tr)
        tr.to_csv(ROOT / 'smoothing_trajectories.csv', index=False)
        best = fin.config.iloc[0] if len(fin) else None
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for c, t in tr.groupby('config'):
            hl = c == best
            ax.step(t.cpu_seconds / 60, t.S, where='post', color='#1b64be' if hl else '#c4c4c4',
                    lw=2 if hl else 1, zorder=3 if hl else 1)
            if hl:
                ax.text(t.cpu_seconds.iloc[-1] / 60, t.S.iloc[-1], f'  {c}', va='center', color=ink, fontsize=9)
        ax.set_xlabel('smoother CPU minutes')
        ax.set_ylabel('S = Σ(1 − PP)²')
        ax.set_title('PP smoothing progress per configuration (best in blue)', loc='left')
        ax.grid(color=grid, lw=.6)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(maps / 'smoothing_trajectories.png', dpi=150, bbox_inches='tight')
        plt.close(fig)

    # Montage of every smoothed map, grid laid out as w (rows) x mix (columns).
    import geopandas as gpd
    from matplotlib.colors import ListedColormap
    palette = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('Set3').colors)
    for s in stages:
        fig, axes = plt.subplots(len(PEEL_W), len(MIX), figsize=(4 * len(MIX), 3.2 * len(PEEL_W)))
        for (i, w), (j, mix) in itertools.product(enumerate(PEEL_W), enumerate(MIX)):
            ax = axes[i, j]
            ax.set_axis_off()
            n = f'w{tag(w)}_m{tag(mix)}'
            p = ROOT / 'configs' / n / s / 'result/districts.gpkg'
            if not p.exists():
                continue
            g = gpd.read_file(p)
            g.plot(column='district_id', cmap=ListedColormap(palette[:26]), ax=ax, edgecolor='#333333', lw=.15)
            S = df[(df.config == n) & (df.stage == s)].S.iloc[0]
            ax.set_title(f'w={tag(w)}, mix={tag(mix)}: S={S:.3f}', fontsize=10)
        fig.tight_layout()
        fig.savefig(maps / f'montage_{s}.png', dpi=110, bbox_inches='tight')
        plt.close(fig)


def report():
    df, pp = collect()
    if df.empty:
        return
    df.to_csv(ROOT / 'grid_results.csv', index=False)
    pp.to_csv(ROOT / 'district_pp.csv', index=False)
    wide = pp[pp.stage == '3_smooth'].pivot(index='district_id', columns='config', values='polsby_popper')
    wide.to_csv(ROOT / 'district_pp_smoothed_wide.csv')
    copy_maps()
    figures(df, pp)
    fin = df[df.stage == '3_smooth'].sort_values('S')
    io = df[df.stage == '2_iota'].sort_values('S')
    lines = ['# 26_districts_v7_GS: grid search over peel w × Iota re-peel mix', '',
             f'Chain: peel (farthest seed, PP − w·d/r) → Iota re-peel (repeel_mix, pair_schedule="changed", '
             f'fast_screen) → PP least-squares smoothing (pp_large, exact acceptance, seed {PP_SEED}, '
             f'{PP_CPU_SECONDS:,} s CPU cap per map). Tolerance ±{TOL:,}. S = Σ(1 − PP)², lower is better.', '',
             f'Grid: w ∈ {{{", ".join(map(tag, PEEL_W))}}} × mix ∈ {{{", ".join(map(tag, MIX))}}} '
             f'({len(PEEL_W) * len(MIX)} configs).', '',
             '## Ranking after smoothing', '',
             '| Rank | Config | S smoothed | S Iota | S peel | mean PP | median | min PP | max PP | #PP<0.2 | max dev |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for k, r in enumerate(fin.itertuples(), 1):
        s_io = df[(df.config == r.config) & (df.stage == '2_iota')].S.iloc[0]
        s_pe = df[(df.config == r.config) & (df.stage == '1_peel')].S.iloc[0]
        lines.append(f'| {k} | {r.config} | {r.S:.4f} | {s_io:.4f} | {s_pe:.4f} | {r.mean_pp:.4f} | '
                     f'{r.median_pp:.4f} | {r.min_pp:.4f} | {r.max_pp:.4f} | {r.n_pp_below_0_2} | '
                     f'{r.max_abs_deviation:,.0f} |')
    lines += ['', '## Iota stage', '', '| Config | S Iota | accepted pair rebuilds | passes | CPU min |',
              '|---|---|---|---|---|']
    for r in io.itertuples():
        lines.append(f'| {r.config} | {r.S:.4f} | {r.iota_accepted} | {r.iota_sweeps} | '
                     f'{(r.cpu_seconds or 0) / 60:.1f} |')
    lines += ['', 'Files: `grid_results.csv` (every config × stage), `district_pp.csv` (PP of every district, '
              'long), `district_pp_smoothed_wide.csv`, `smoothing_trajectories.csv`. Maps: `maps/` (every stage '
              'PNG, montages, heatmap); QGIS layers: `districts.gpkg` in each result folder.']
    (ROOT / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print('report', ROOT / 'REPORT.md', flush=True)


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
    ctx = mp.get_context('fork')
    with ctx.Pool(min(WORKERS, len(PEEL_W))) as pool:
        pool.map(make_peel, PEEL_W)
    # Longest-first is unknown; interleave w so concurrent jobs differ.
    configs = sorted(itertools.product(PEEL_W, MIX), key=lambda c: (MIX.index(c[1]), PEEL_W.index(c[0])))
    with ctx.Pool(WORKERS, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(chain, configs):
            report()
    report()
    print(f'done in {(time.time() - t) / 3600:.2f} h', flush=True)


if __name__ == '__main__':
    main()
