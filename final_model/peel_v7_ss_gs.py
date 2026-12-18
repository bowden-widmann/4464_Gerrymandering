"""v7 grid search for the sum-of-squares / farthest-two-blocks Iota variant.

Chain: peel (farthest seed, own-PP growth, PP - w*d/r)
    -> Iota re-peel (repeel_objective="sum_sq", repeel_seed="farthest_pair",
       repeel_acceptance="least_squares", distance weight mix, fast_screen)
    -> PP least-squares smoother (pp_large, seed 2026+800000, 1,200 s CPU cap).
Grid: W x MIX. Peel maps are shared with the first grid (26_districts_v7_GS/peel/).
Smoother bound: max(500, largest deviation of the Iota map). The w0.1/mix0.2 Iota map is reused from
iota_variants/ss_farthest; its smoothing is rerun here at the new bound.

Output: 26_districts_v7_GS/ss_grid/w{W}_m{M}/{2_iota,3_smooth}/result/ (save_map folders),
SS_GRID.md, ss_grid_results.csv, ss_grid_district_pp.csv; PNGs and figures in 26_districts_v7_GS/maps/ (prefix ss_).
Re-running skips finished stages:
    /opt/anaconda3/envs/DSgeneral/bin/python -u peel_v7_ss_gs.py [--report]
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import pipeline_io as d
import peel_v7_gs as gs
import peel_v7_variants as pv
from compactness_generator import measure_boundaries
from district_generator import GraphOptions

GS = gs.ROOT
ROOT = GS / 'ss_grid'
# Grid points: the first 3x3 block, then the extension above 0.2 requested on 2026-12-15.
CONFIGS = (list(itertools.product([0.05, 0.1, 0.2], [0.1, 0.2, 0.3]))
           + list(itertools.product([0.25, 0.3], [0.25, 0.3]))
           # Gap fill requested on 2026-12-17: the m = 0.25 column and the w = 0.25 / 0.3 rows.
           + [(0.05, 0.25), (0.1, 0.25), (0.2, 0.25), (0.25, 0.1), (0.25, 0.2), (0.3, 0.1), (0.3, 0.2)])
W = sorted({w for w, _ in CONFIGS})
MIX = sorted({m for _, m in CONFIGS})
REUSED = {(0.1, 0.2): GS / 'iota_variants/ss_farthest'}
CFG = dict(objective='sum_sq', seed='farthest_pair', criterion='least_squares')
WORKERS = 3
SMOOTH_TOL = 500  # smoother bound = max(SMOOTH_TOL, largest deviation of the Iota map)


def folder(w, mix, stage='3_smooth'):
    """Iota of the reused point lives in iota_variants; every smoothing run lives in ss_grid."""
    if stage == '2_iota' and (w, mix) in REUSED:
        return REUSED[(w, mix)]
    return ROOT / f'w{gs.tag(w)}_m{gs.tag(mix)}'


def run(w, mix):
    """Iota + smoothing for one grid point (reuses peel_v7_variants code with its globals set)."""
    pv.INPUTS = gs.INPUTS
    pv.MIX = mix
    pv.PEEL_W = w
    pv.SOURCE = GS / 'peel' / f'w{gs.tag(w)}' / 'map'
    pv.ROOT = ROOT
    name = f'w{gs.tag(w)}_m{gs.tag(mix)}'
    t = time.time()
    m2 = folder(w, mix, '2_iota') / '2_iota/result'
    if not m2.exists():
        m2 = pv.iota(name, CFG)
    print(f'[{time.strftime("%H:%M")}] {name} iota S={d.read_json(m2 / "metrics.json")["S"]:.4f} '
          f'({time.time() - t:.0f}s)', flush=True)
    tol = max(SMOOTH_TOL, int(np.ceil(d.read_json(m2 / 'metrics.json')['max_deviation'])))
    m3 = pv.smooth(name, CFG, m2, tolerance=tol)
    print(f'[{time.strftime("%H:%M")}] {name} smooth S={d.read_json(m3 / "metrics.json")["S"]:.4f} '
          f'({time.time() - t:.0f}s total)', flush=True)
    return name


def report():
    rows, pp_rows = [], []
    for w, mix in CONFIGS:
        n = f'w{gs.tag(w)}_m{gs.tag(mix)}'
        for stage, p in (('1_peel', GS / 'peel' / f'w{gs.tag(w)}' / 'map'),
                         ('2_iota', folder(w, mix, '2_iota') / '2_iota/result'),
                         ('3_smooth', folder(w, mix) / '3_smooth/result')):
            if not (p / 'metrics.json').exists():
                continue
            m = d.read_json(p / 'metrics.json')
            st = pd.read_csv(p / 'district_stats.csv')
            pp = st.polsby_popper.to_numpy()
            det = m.get('details', {})
            rows.append(dict(config=n, peel_w=w, repeel_mix=mix, stage=stage, S=m['S'], mean_pp=pp.mean(),
                             median_pp=np.median(pp), min_pp=pp.min(), max_pp=pp.max(), std_pp=pp.std(),
                             n_pp_below_0_2=int((pp < 0.2).sum()), worst_district=int(st.district_id[np.argmin(pp)]),
                             max_abs_deviation=m['max_deviation'],
                             smoother_tolerance=det.get('smoother_tolerance') if stage == '3_smooth' else None,
                             accepted=det.get('accepted_changes') if stage != '1_peel' else None,
                             passes=det.get('sweeps') if stage == '2_iota' else None,
                             cpu_minutes=(det.get('cpu_seconds') or 0) / 60 if stage != '1_peel' else None,
                             gpkg=str((p / 'districts.gpkg').relative_to(GS))))
            pp_rows += [dict(config=n, stage=stage, district_id=i, polsby_popper=v) for i, v in zip(st.district_id, pp)]
            if stage != '1_peel' and (p / 'map.png').exists():
                (GS / 'maps').mkdir(exist_ok=True)
                shutil.copy2(p / 'map.png', GS / 'maps' / f'ss_{n}_{stage}.png')
    if not rows:
        return
    df, pp = pd.DataFrame(rows), pd.DataFrame(pp_rows)
    ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / 'ss_grid_results.csv', index=False)
    pp.to_csv(ROOT / 'ss_grid_district_pp.csv', index=False)
    pp[pp.stage == '3_smooth'].pivot(index='district_id', columns='config', values='polsby_popper').to_csv(
        ROOT / 'ss_grid_district_pp_smoothed_wide.csv')
    figures(df, pp)
    fin = df[df.stage == '3_smooth'].sort_values('S')
    lines = ['# v7 sum-of-squares / farthest-two-blocks grid', '',
             'Iota growth score −[(1−PP_district)² + (1−PP_remainder)²] − mix·d/r, seed = both ends of the pair\'s '
             'farthest-apart blocks, least-squares acceptance and smoother (pp_large, '
             f'{gs.PP_CPU_SECONDS:,} s CPU). Peel: own-PP growth − w·d/r. Peel and Iota tolerance ±{gs.TOL:,}; '
             f'smoother bound ±max({SMOOTH_TOL}, largest deviation of the Iota map) (column "bound"). '
             'The Iota map of w0.1_m0.2 is reused from `iota_variants/ss_farthest`; its smoothing is rerun here.', '',
             'Grid: w ∈ {0.05, 0.1, 0.2} × mix ∈ {0.1, 0.2, 0.3}, extended with w ∈ {0.25, 0.3} × mix ∈ {0.25, 0.3} '
             f'({len(CONFIGS)} configs; heatmap cells not in the grid are blank).', '',
             '## Ranking after smoothing', '',
             '| Rank | Config | S smoothed | S Iota | S peel | mean PP | median | min PP | max PP | #PP<0.2 | max dev | bound |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for k, r in enumerate(fin.itertuples(), 1):
        s = {st: df[(df.config == r.config) & (df.stage == st)].S.iloc[0] for st in ('1_peel', '2_iota')}
        lines.append(f'| {k} | {r.config} | {r.S:.4f} | {s["2_iota"]:.4f} | {s["1_peel"]:.4f} | {r.mean_pp:.4f} | '
                     f'{r.median_pp:.4f} | {r.min_pp:.4f} | {r.max_pp:.4f} | {r.n_pp_below_0_2} | '
                     f'{r.max_abs_deviation:,.0f} | ±{r.smoother_tolerance:,.0f} |')
    lines += ['', '## Iota stage', '', '| Config | S Iota | min PP | rebuilds accepted | passes | CPU min |',
              '|---|---|---|---|---|---|']
    for r in df[df.stage == '2_iota'].sort_values('S').itertuples():
        lines.append(f'| {r.config} | {r.S:.4f} | {r.min_pp:.4f} | {r.accepted} | {r.passes} | {r.cpu_minutes:.1f} |')
    lines += ['', 'Files: `ss_grid_results.csv`, `ss_grid_district_pp.csv`, `ss_grid_district_pp_smoothed_wide.csv`. '
              'Maps: `../maps/ss_*`; QGIS: `districts.gpkg` in each result folder.']
    (ROOT / 'SS_GRID.md').write_text('\n'.join(lines) + '\n')
    print('report', ROOT / 'SS_GRID.md', flush=True)


def figures(df, pp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import geopandas as gpd
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    maps = GS / 'maps'
    ink, muted = '#1f1f1f', '#6b6b6b'
    blues = LinearSegmentedColormap.from_list('blues', ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
    stages = [s for s in ('2_iota', '3_smooth') if (df.stage == s).any()]
    fig, axes = plt.subplots(1, len(stages), figsize=(4.6 * len(stages), 3.8), squeeze=False)
    for ax, s in zip(axes[0], stages):
        v = df[df.stage == s].pivot(index='peel_w', columns='repeel_mix', values='S').reindex(index=W, columns=MIX)
        v = v.to_numpy(dtype=float)
        ax.imshow(-v, cmap=blues, aspect='auto')
        lo, hi = np.nanmin(v), np.nanmax(v)
        for (i, j), x in np.ndenumerate(v):
            if np.isfinite(x):
                ax.text(j, i, f'{x:.3f}', ha='center', va='center', fontsize=10,
                        color='white' if (hi - x) / max(hi - lo, 1e-9) > 0.55 else ink,
                        fontweight='bold' if x == lo else 'normal')
        ax.set_xticks(range(len(MIX)), [gs.tag(m) for m in MIX])
        ax.set_yticks(range(len(W)), [gs.tag(w) for w in W])
        ax.set_xlabel('Iota re-peel mix')
        ax.set_ylabel('peel distance weight w')
        ax.set_title({'2_iota': 'S after Iota (sum-of-squares growth)', '3_smooth': 'S after PP smoothing'}[s],
                     loc='left', fontsize=10)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle('Sum-of-squares / farthest-two-blocks grid: S = Σ(1 − PP)² (darker = lower; bold = best)',
                 x=0.02, ha='left', fontsize=10, color=muted)
    fig.tight_layout()
    fig.savefig(maps / 'ss_grid_heatmap_S.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    palette = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('Set3').colors)
    fig, axes = plt.subplots(len(W), len(MIX), figsize=(4 * len(MIX), 3.2 * len(W)))
    for (i, w), (j, mix) in itertools.product(enumerate(W), enumerate(MIX)):
        ax = axes[i, j]
        ax.set_axis_off()
        p = folder(w, mix) / '3_smooth/result/districts.gpkg'
        if not p.exists():
            continue
        gpd.read_file(p).plot(column='district_id', cmap=ListedColormap(palette[:26]), ax=ax,
                              edgecolor='#333333', lw=.15)
        r = df[(df.config == f'w{gs.tag(w)}_m{gs.tag(mix)}') & (df.stage == '3_smooth')].iloc[0]
        ax.set_title(f'w={gs.tag(w)}, mix={gs.tag(mix)}: S={r.S:.3f}, min PP={r.min_pp:.3f}', fontsize=9)
    fig.tight_layout()
    fig.savefig(maps / 'ss_grid_montage_3_smooth.png', dpi=110, bbox_inches='tight')
    plt.close(fig)


def main():
    if '--report' in sys.argv:
        report()
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    gs.INPUTS = d.load_inputs(d.PROJECT, GraphOptions())
    gs.INPUTS['boundaries'] = measure_boundaries(gs.INPUTS['graph'], gs.INPUTS['geometry'])
    print(f'inputs loaded {time.time() - t:.0f}s', flush=True)
    for w in W:  # peel maps (shared with the first grid; new ones take ~30 s)
        gs.make_peel(w)
    todo = list(CONFIGS)
    todo.sort(key=lambda c: (MIX.index(c[1]), W.index(c[0])))
    with ProcessPoolExecutor(WORKERS, mp_context=mp.get_context('fork')) as ex:
        futures = {ex.submit(run, w, m): (w, m) for w, m in todo}
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as e:
                print(f'FAILED {futures[f]}: {e!r}', flush=True)
            report()
    report()
    print(f'done in {(time.time() - t) / 3600:.2f} h', flush=True)


if __name__ == '__main__':
    main()
