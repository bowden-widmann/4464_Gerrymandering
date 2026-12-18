"""Draw the v8 FINAL progress maps from what peel_v8_final.py recorded.

Usage:
    /opt/anaconda3/envs/DSgeneral/bin/python -u peel_v8_render.py creation
    /opt/anaconda3/envs/DSgeneral/bin/python -u peel_v8_render.py iota [--pairs FILE1,FILE2,...]
    /opt/anaconda3/envs/DSgeneral/bin/python -u peel_v8_render.py smooth
Output: 26_districts_v8_FINAL/maps/{1_creation,2_iota,3_smooth}/ (PNG) and 26_districts_v8_FINAL/qgis/ (GeoPackages).
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import shapely

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import pipeline_io as d  # noqa: E402
from district_generator import GraphOptions  # noqa: E402
from peel_generator import plan_pp  # noqa: E402

ROOT = d.OUTPUTS / '26_districts_v8_FINAL'
MAPS = ROOT / 'maps'
QGIS = ROOT / 'qgis'
FOCUS = [1, 2, 23, 24, 25, 26]
PALETTE = [matplotlib.colors.to_hex(c) for c in list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('Set3').colors)][:26]
PALETTE[14], PALETTE[15] = '#bc80bd', '#ccebc5'  # tab20's two greys would look like 'not yet assigned'
GREY, EDGE, NEW = '#e3e3e3', '#222222', '#d62728'
I = GEOM = GS = None
CACHE = {}


# ------------------------------------------------------------------ helpers
def load():
    global I, GEOM, GS
    from compactness_generator import measure_boundaries
    I = d.load_inputs(d.PROJECT, GraphOptions())
    I['boundaries'] = measure_boundaries(I['graph'], I['geometry'])
    g = I['geometry']
    GS = gpd.GeoSeries(g.geometry.values if hasattr(g, 'geometry') else g.values, crs=g.crs)
    GEOM = GS.values


def dissolve(idx):
    """Union of block indices (cached by content)."""
    idx = np.sort(np.asarray(idx))
    key = (len(idx), hash(idx.tobytes()))
    if key not in CACHE:
        CACHE[key] = shapely.union_all(GEOM[idx]) if len(idx) else None
    return CACHE[key]


def state_outline():
    return dissolve(np.arange(len(GEOM)))


NYC = None


def nyc_box():
    global NYC
    if NYC is None:
        from pyproj import Transformer
        t = Transformer.from_crs(4326, GS.crs, always_xy=True)
        xs, ys = t.transform([-74.27, -73.69, -74.27, -73.69], [40.49, 40.49, 40.92, 40.92])
        NYC = (min(xs), min(ys), max(xs), max(ys))
    return NYC


def window(geoms, min_half=600.0, pad=0.35, aspect=4 / 3):
    x0, y0, x1, y1 = shapely.bounds(shapely.union_all(geoms))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw = max((x1 - x0) / 2 * (1 + pad), min_half)
    hh = max((y1 - y0) / 2 * (1 + pad), min_half / aspect)
    if hw / hh < aspect:
        hw = hh * aspect
    else:
        hh = hw / aspect
    return (cx - hw, cy - hh, cx + hw, cy + hh)


def draw_districts(ax, assign, labels=True, highlight=(), alpha=1.0, edge_lw=0.6, label_size=8):
    """Full-extent drawing: grey state, then each assigned district dissolved."""
    gpd.GeoSeries([state_outline()]).plot(ax=ax, color=GREY, edgecolor='none')
    present = [k for k in range(26) if (assign == k).any()]
    shapes = {k: dissolve(np.flatnonzero(assign == k)) for k in present}
    gpd.GeoSeries([shapes[k] for k in present]).plot(ax=ax, color=[PALETTE[k] for k in present],
                                                     edgecolor=EDGE, linewidth=edge_lw, alpha=alpha)
    for k in highlight:
        if k in shapes:
            gpd.GeoSeries([shapes[k]]).boundary.plot(ax=ax, color=NEW, linewidth=2.2)
    if labels:
        for k in present:
            p = shapes[k].representative_point()
            ax.text(p.x, p.y, str(k + 1), ha='center', va='center', fontsize=label_size, fontweight='bold',
                    color='#111111', clip_on=True)
    return shapes


def full_map(assign, title, path, highlight=(), points=(), legend=(), inset=True):
    """State map with a NYC inset. points: list of (x, y, marker, color, size, label)."""
    if inset:
        fig, (ax, ia) = plt.subplots(1, 2, figsize=(17, 9), dpi=130, gridspec_kw=dict(width_ratios=[2.4, 1]))
    else:
        fig, ax = plt.subplots(figsize=(13, 9.5), dpi=130)
    draw_districts(ax, assign, highlight=highlight)
    for x, y, mk, col, sz, _ in points:
        ax.scatter([x], [y], marker=mk, c=col, s=sz, edgecolor='black' if mk != '+' else None, linewidth=0.8,
                   zorder=5)
    ax.set_axis_off()
    ax.set_title(title, loc='left', fontsize=13)
    if inset:
        bx = nyc_box()
        draw_districts(ia, assign, highlight=highlight, edge_lw=0.5, label_size=9)
        for x, y, mk, col, sz, _ in points:
            if bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3]:
                ia.scatter([x], [y], marker=mk, c=col, s=sz, edgecolor='black' if mk != '+' else None,
                           linewidth=0.8, zorder=5)
        ia.set_xlim(bx[0], bx[2]), ia.set_ylim(bx[1], bx[3])
        ia.set_xticks([]), ia.set_yticks([])
        ia.set_xlabel(''), ia.set_ylabel('')
        ia.set_title('New York City (detail)', fontsize=11)
        ax.add_patch(matplotlib.patches.Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fill=False,
                                                  edgecolor='#555555', linewidth=1, linestyle='--'))
    handles = [Patch(facecolor=GREY, edgecolor='#999999', label='Not yet assigned')] if (assign < 0).any() else []
    handles += [Line2D([], [], marker=mk, linestyle='', color=col, markersize=10 if mk != '+' else 12,
                       markeredgecolor='black' if mk != '+' else col, label=lab) for _, _, mk, col, _, lab in points if lab]
    handles += list(legend)
    if handles:
        ax.legend(handles=handles, loc='upper left', fontsize=10, frameon=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def zoom_map(assign, win, title, path, new=(), points=(), legend=(), extra_note=None):
    """Block-level map of a window. new: block indices outlined in red."""
    idx = GS.sindex.query(shapely.box(*win))
    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=130)
    sub = assign[idx]
    colors = np.where(sub >= 0, np.array(PALETTE + [GREY])[np.where(sub >= 0, sub, 26)], GREY)
    gpd.GeoSeries(GEOM[idx]).plot(ax=ax, color=list(colors), edgecolor='white', linewidth=0.35)
    for k in np.unique(sub[sub >= 0]):
        part = idx[sub == k]
        gpd.GeoSeries([shapely.union_all(GEOM[part])]).boundary.plot(ax=ax, color=EDGE, linewidth=1.1)
    if len(new):
        gpd.GeoSeries(GEOM[np.asarray(new)]).boundary.plot(ax=ax, color=NEW, linewidth=2.4)
    for x, y, mk, col, sz, _ in points:
        ax.scatter([x], [y], marker=mk, c=col, s=sz, edgecolor='black' if mk != '+' else None, linewidth=0.8,
                   zorder=5)
    ax.set_xlim(win[0], win[2]), ax.set_ylim(win[1], win[3])
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel(''), ax.set_ylabel('')
    ax.set_title(title, loc='left', fontsize=12)
    w_km = (win[2] - win[0]) / 1000
    ax.text(0.99, 0.01, f'window width ≈ {w_km:,.1f} km', transform=ax.transAxes, ha='right', va='bottom',
            fontsize=8, color='#444444', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
    if extra_note:
        ax.text(0.01, 0.01, extra_note, transform=ax.transAxes, ha='left', va='bottom', fontsize=9,
                bbox=dict(facecolor='white', alpha=0.85, edgecolor='#999999'))
    handles = [Patch(facecolor=GREY, edgecolor='#999999', label='Not yet assigned')] if (sub < 0).any() else []
    if len(new):
        handles.append(Patch(facecolor='none', edgecolor=NEW, linewidth=2, label='Block(s) added this step'))
    handles += [Line2D([], [], marker=mk, linestyle='', color=col, markersize=11, markeredgecolor='black',
                       label=lab) for _, _, mk, col, _, lab in points if lab]
    handles += list(legend)
    if handles:
        ax.legend(handles=handles, loc='upper left', fontsize=9, frameon=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------ creation
def creation():
    out = MAPS / '1_creation'
    final = d.read_assignment(ROOT / '1_peel/map', I)
    iter_of = np.load(ROOT / '1_peel/iter_of.npy')
    centers = pd.read_csv(ROOT / '1_peel/centers.csv')
    pop = I['population']
    for k in range(26):  # full map after each district
        a = np.where(final <= k, final, -1)
        full_map(a, f'Peel: after district {k + 1} of 26', out / 'full_after_each_district' / f'after_district_{k + 1:02d}.png',
                 highlight=[k])
        print('full', k + 1, flush=True)
    for D in FOCUS:
        k = D - 1
        f = out / f'district_{D:02d}'
        before = np.where(final < k, final, -1)
        mine = np.flatnonzero(final == k)
        if D == 26:
            full_map(np.where(final <= k, final, -1),
                     'District 26: the remaining unassigned area becomes the last district (no seed, no growth)',
                     f / '6_finished.png', highlight=[k])
            continue
        c = centers.iloc[k]
        pts = [(c.center_x, c.center_y, '+', 'black', 260, 'Center of unassigned area (population-weighted)'),
               (c.seed_x, c.seed_y, '*', NEW, 420, f'Seed for district {D}')]
        # 1. center and seed: frame the unassigned area
        free = np.flatnonzero(final >= k)
        win = window(GEOM[free], pad=0.08)
        fig_title = f'District {D}: seed = populated unassigned block farthest from the center of the unassigned area'
        if D <= 2:
            full_map(before, fig_title, f / '1_center_and_seed.png', points=pts)
        else:
            zoom_full_window(before, win, fig_title, f / '1_center_and_seed.png', pts)
        # 2-4 zoomed iterations 1..3, 5 after 10
        seed_pt = [(c.seed_x, c.seed_y, '*', NEW, 300, f'Seed for district {D}')]
        win3 = window(GEOM[mine[iter_of[mine] <= 3]], min_half=500)
        for it in (1, 2, 3):
            grown = mine[iter_of[mine] <= it]
            a = before.copy()
            a[grown] = k
            added = mine[iter_of[mine] == it]
            zoom_map(a, win3, f'District {D}: iteration {it} ({len(grown)} block(s), '
                     f'{int(pop[grown].sum()):,} people)', f / f'{it + 1}_iteration_{it}.png', new=added, points=seed_pt)
        grown = mine[iter_of[mine] <= 10]
        a = before.copy()
        a[grown] = k
        zoom_map(a, window(GEOM[grown], min_half=700), f'District {D}: after 10 iterations ({len(grown)} blocks, '
                 f'{int(pop[grown].sum()):,} people)', f / '5_iteration_10.png',
                 new=mine[iter_of[mine] == 10], points=seed_pt)
        full_map(np.where(final <= k, final, -1), f'District {D} finished: {len(mine):,} blocks, '
                 f'{int(pop[mine].sum()):,} people', f / '6_finished.png', highlight=[k], points=seed_pt)
        print('focus', D, flush=True)
    # QGIS layers
    QGIS.mkdir(parents=True, exist_ok=True)
    rows = [dict(district_id=k + 1, peel_order=k + 1, geometry=dissolve(np.flatnonzero(final == k))) for k in range(26)]
    gpd.GeoDataFrame(rows, crs=GS.crs).to_file(QGIS / 'creation.gpkg', layer='peel_districts', driver='GPKG')
    pts = []
    for r in centers.itertuples():
        pts.append(dict(district_id=r.district, kind='center', geometry=shapely.Point(r.center_x, r.center_y)))
        if not np.isnan(r.seed_x):
            pts.append(dict(district_id=r.district, kind='seed', geometry=shapely.Point(r.seed_x, r.seed_y)))
    gpd.GeoDataFrame(pts, crs=GS.crs).to_file(QGIS / 'creation.gpkg', layer='centers_and_seeds', driver='GPKG')
    fb = [dict(district_id=D, iteration=int(iter_of[b]), GEOID20=I['ids'][b], geometry=GEOM[b])
          for D in FOCUS[:-1] for b in np.flatnonzero((final == D - 1) & (iter_of >= 0) & (iter_of <= 10))]
    gpd.GeoDataFrame(fb, crs=GS.crs).to_file(QGIS / 'creation.gpkg', layer='focus_first_10_iterations', driver='GPKG')


def zoom_full_window(assign, win, title, path, pts):
    """District-level (dissolved) map over a window, for the center/seed view of later districts."""
    fig, ax = plt.subplots(figsize=(12, 9), dpi=130)
    draw_districts(ax, assign)
    for x, y, mk, col, sz, _ in pts:
        ax.scatter([x], [y], marker=mk, c=col, s=sz, edgecolor='black' if mk != '+' else None, linewidth=0.8, zorder=5)
    ax.set_xlim(win[0], win[2]), ax.set_ylim(win[1], win[3])
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel(''), ax.set_ylabel('')
    ax.set_title(title, loc='left', fontsize=12)
    handles = [Patch(facecolor=GREY, edgecolor='#999999', label='Not yet assigned')]
    handles += [Line2D([], [], marker=mk, linestyle='', color=col, markersize=12 if mk != '+' else 14,
                       markeredgecolor='black' if mk != '+' else col, label=lab) for _, _, mk, col, _, lab in pts]
    ax.legend(handles=handles, loc='upper left', fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------ Iota
def pick_pairs(index):
    """3 accepted (largest gain, one in NYC, one upstate) + 2 rejected, all from pass 1."""
    p1 = index[index['pass'] == 1].copy()
    cx = {}
    for r in p1.itertuples():
        info = pickle.load(open(ROOT / '2_iota/pairs' / r.file, 'rb'))
        c = I['xy'][info['members']].mean(0)
        cx[r.file] = c
    bx = nyc_box()
    p1['nyc'] = [bx[0] <= cx[f][0] <= bx[2] and bx[1] <= cx[f][1] <= bx[3] for f in p1.file]
    p1['gain'] = p1.pair_S_before - p1.pair_S_after
    acc, rej = p1[p1.accepted], p1[~p1.accepted]
    chosen = []
    if len(acc):
        chosen.append(acc.sort_values('gain').iloc[-1].file)
        for cond in (acc.nyc, ~acc.nyc):
            c = acc[cond & ~acc.file.isin(chosen)]
            if len(c):
                chosen.append(c.sort_values('gain').iloc[-1].file)
    for cond in (rej.nyc, ~rej.nyc):
        c = rej[cond & rej.attempts.str.contains('scored|screened')]
        if len(c):
            chosen.append(c.iloc[0].file)
    return chosen


def iota(pairs=None):
    out = MAPS / '2_iota'
    passes = sorted((ROOT / '2_iota/pass_maps').glob('pass_*.npy'))
    S = {}
    for p in passes[:6]:  # start + first 5 passes
        a = np.load(p).astype(np.int16)
        s = float(np.square(1 - plan_pp(a, *I['boundaries'], 26)).sum())
        n = int(p.stem.split('_')[1])
        S[n] = s
        name = 'Iota: starting map (peel result)' if n == 0 else f'Iota: after pass {n}'
        full_map(a, f'{name}; S = {s:.3f}', out / 'passes' / f'pass_{n:02d}.png')
        print('pass', n, flush=True)
    index = pd.read_csv(ROOT / '2_iota/pairs_index.csv')
    chosen = pairs or pick_pairs(index)
    for name in chosen:
        draw_pair(name, out / 'pairs' / Path(name).stem)
        print('pair', name, flush=True)
    (out / 'pairs_drawn.txt').write_text('\n'.join(chosen) + '\n')


def draw_pair(name, f):
    info = pickle.load(open(ROOT / '2_iota/pairs' / name, 'rb'))
    m, la = info['members'], info['local_assignment']
    a_id, b_id = info['a'], info['b']
    state = np.load(sorted((ROOT / '2_iota/pass_maps').glob('pass_*.npy'))[0]).astype(np.int16)
    # Map state when the pair was tried: rebuild from pass map before this pass plus earlier accepted pairs.
    state = state_before_pair(info)
    lb = (I['boundaries'][0][m], I['boundaries'][1][m], I['boundaries'][2][m][:, m].tocsr())
    pp_before = plan_pp(la, *lb, 2)
    atts = [x for x in info['attempts'] if x.get('proposal') is not None]
    if info['accepted']:
        att = next(x for x in atts if np.array_equal(x['proposal'], info['best_assignment']))
    else:
        def score(x):
            return sum(x['costs']) if 'costs' in x else (x['fast_key'][-1] if 'fast_key' in x else np.inf)
        att = min(atts, key=score)
    prop, g, it = att['proposal'], att['grown_label'], att['iter_of']
    pp_after = plan_pp(prop, *lb, 2)
    grown_id = a_id if g == 0 else b_id
    win = window(GEOM[m], pad=0.15, min_half=800)
    seed = m[att['seed']]
    sp = [(I['xy'][seed, 0], I['xy'][seed, 1], '*', NEW, 380, 'Seed (one end of the farthest-apart blocks)')]
    label = f'districts {a_id + 1} and {b_id + 1}'
    s_before = float(np.square(1 - pp_before).sum())
    s_after = float(np.square(1 - pp_after).sum())
    full_pair = lambda a, t, p, **k: zoom_full_window_pair(a, win, t, p, **k)  # noqa: E731
    full_pair(state, f'Iota pass {info["sweep"]}: {label} before (PP {pp_before[0]:.3f}, {pp_before[1]:.3f}; '
              f'pair score {s_before:.3f})', f / '1_before.png', highlight=[a_id, b_id])
    blank = state.copy()
    blank[m] = -1
    full_pair(blank, f'{label} unassigned; district {grown_id + 1} is regrown from the seed', f / '2_unassigned_seed.png',
              pts=sp)
    grown_local = np.flatnonzero(prop == g)
    win3 = window(GEOM[m[grown_local[it[grown_local] <= 3]]], min_half=500)
    for k in (1, 2, 3):
        a = blank.copy()
        sel = grown_local[it[grown_local] <= k]
        a[m[sel]] = grown_id
        zoom_map(a, win3, f'Regrowing district {grown_id + 1}: iteration {k}', f / f'{k + 2}_iteration_{k}.png',
                 new=m[grown_local[it[grown_local] == k]], points=sp)
    a = blank.copy()
    a[m[grown_local]] = grown_id
    full_pair(a, f'District {grown_id + 1} rebuilt to half the pair population; the rest becomes the other district',
              f / '6_first_district_built.png', highlight=[grown_id], pts=sp)
    a = state.copy()
    a[m] = np.where(prop == 0, a_id, b_id)
    verdict = 'ACCEPTED' if info['accepted'] else 'REJECTED (pair score did not improve)'
    full_pair(a, f'Both rebuilt: PP {pp_after[0]:.3f}, {pp_after[1]:.3f}; pair score {s_before:.3f} → {s_after:.3f}: {verdict}',
              f / '7_both_new_districts.png', highlight=[a_id, b_id])


def state_before_pair(info):
    """Map state just before this pair was tried: the pass's starting map plus earlier accepted pairs of the pass."""
    sweep = info['sweep']
    a = np.load(ROOT / '2_iota/pass_maps' / f'pass_{sweep - 1:02d}.npy').astype(np.int16)
    index = pd.read_csv(ROOT / '2_iota/pairs_index.csv')
    earlier = index[(index['pass'] == sweep) & (index.pair_index < info['pair_index']) & index.accepted]
    for r in earlier.itertuples():
        e = pickle.load(open(ROOT / '2_iota/pairs' / r.file, 'rb'))
        a[e['members']] = np.where(e['best_assignment'] == 0, e['a'], e['b'])
    return a


def zoom_full_window_pair(assign, win, title, path, highlight=(), pts=()):
    fig, ax = plt.subplots(figsize=(12, 9), dpi=130)
    draw_districts(ax, assign, highlight=highlight)
    for x, y, mk, col, sz, _ in pts:
        ax.scatter([x], [y], marker=mk, c=col, s=sz, edgecolor='black', linewidth=0.8, zorder=5)
    ax.set_xlim(win[0], win[2]), ax.set_ylim(win[1], win[3])
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel(''), ax.set_ylabel('')
    ax.set_title(title, loc='left', fontsize=11)
    handles = [Patch(facecolor=GREY, edgecolor='#999999', label='Unassigned')] if (assign < 0).any() else []
    handles += [Line2D([], [], marker=mk, linestyle='', color=col, markersize=12, markeredgecolor='black', label=lab)
                for _, _, mk, col, _, lab in pts]
    if highlight:
        handles.append(Patch(facecolor='none', edgecolor=NEW, linewidth=2, label='Pair being rebuilt'))
    if handles:
        ax.legend(handles=handles, loc='upper left', fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------ smoothing
def smooth():
    out = MAPS / '3_smooth'
    ch = pd.read_csv(ROOT / '3_smooth/changes.csv')
    mv = pd.read_csv(ROOT / '3_smooth/moved_blocks.csv', dtype={'GEOID20': str})
    a = d.read_assignment(ROOT / '2_iota/result', I).astype(np.int16)
    start = a.copy()
    fine_drawn = 0
    groups = dict(tuple(mv.groupby('step')))
    for r in ch.itertuples():
        g = groups[r.step]
        before = a.copy()
        a[g.block_index.to_numpy()] = g.to_district.to_numpy() - 1
        patch = str(r.phase).startswith('patch')
        if patch or fine_drawn < 5:
            fine_drawn += 0 if patch else 1
            blocks = g.block_index.to_numpy()
            win = window(GEOM[blocks], min_half=450)
            what = (f'patch phase (size ≤{str(r.phase).split("_")[1]})' if patch else 'fine phase (single block)')
            for tag, st in (('a_before', before), ('b_after', a)):
                zoom_map(st, win, f'Smoothing step {r.step} [{what}], {r.kind}: districts {r.district_a} ↔ {r.district_b}, '
                         f'{len(blocks)} block(s) {"before" if tag == "a_before" else "after"}',
                         out / f'step_{r.step:04d}_{r.phase}_{tag}.png', new=blocks,
                         extra_note=f'S after = {r.S:.4f} (−{r.improvement:.4f})' if tag == 'b_after' else None)
            print('step', r.step, r.phase, flush=True)
    final = d.read_assignment(ROOT / '3_smooth/result', I)
    if not np.array_equal(final, a):
        print('WARNING: replayed smoothing differs from saved result', flush=True)
    m = d.read_json(ROOT / '3_smooth/result/metrics.json')
    full_map(final, f'Final map after smoothing: S = {m["S"]:.4f}, min PP {m["min_pp"]:.3f}, '
             f'max deviation {m["max_deviation"]:,.0f}', out / 'final_map.png')
    borders(start, final, ch, mv)


def borders(start, final, ch, mv):
    """Which borders smoothing changed most (net change from the Iota map to the final map)."""
    names = pd.read_csv(I['census_csv'], usecols=['GEO_ID', 'NAME'], skiprows=[1], dtype=str)
    names['GEOID20'] = names.GEO_ID.str.removeprefix('1000000US')
    county = names.set_index('GEOID20').NAME.str.split(', ').str[-2].reindex(I['ids']).to_numpy()
    moved = np.flatnonzero(start != final)
    area = shapely.area(GEOM[moved]) / 1e6
    df = pd.DataFrame(dict(block=moved, frm=start[moved] + 1, to=final[moved] + 1, pop=I['population'][moved],
                           area_km2=area, county=county[moved]))
    df['border'] = [f'{min(x, y)}–{max(x, y)}' for x, y in zip(df.frm, df.to)]
    steps = ch.assign(border=[f'{min(x, y)}–{max(x, y)}' for x, y in zip(ch.district_a, ch.district_b)])
    agg = df.groupby('border').agg(blocks_moved=('block', 'size'), people_moved=('pop', 'sum'),
                                   area_moved_km2=('area_km2', 'sum'),
                                   counties=('county', lambda s: ', '.join(s.value_counts().index[:3])))
    agg['accepted_steps'] = steps.groupby('border').size().reindex(agg.index).fillna(0).astype(int)
    agg['S_improvement'] = steps.groupby('border').improvement.sum().reindex(agg.index).fillna(0)
    agg = agg.sort_values('S_improvement', ascending=False)
    agg.to_csv(ROOT / '3_smooth/border_changes.csv')
    lines = ['# Borders changed most by smoothing', '',
             'Net change from the Iota map to the final map, by district border. Sorted by total S improvement '
             'from accepted steps on that border.', '',
             '| Border | S improvement | accepted steps | blocks moved | people moved | area moved (km²) | counties |',
             '|---|---|---|---|---|---|---|']
    for b, r in agg.iterrows():
        lines.append(f'| {b} | {r.S_improvement:.4f} | {r.accepted_steps} | {r.blocks_moved:,} | {r.people_moved:,} | '
                     f'{r.area_moved_km2:,.1f} | {r.counties} |')
    (ROOT / '3_smooth/BORDER_CHANGES.md').write_text('\n'.join(lines) + '\n')
    QGIS.mkdir(parents=True, exist_ok=True)
    last = mv.groupby('block_index').step.max()
    gdf = gpd.GeoDataFrame(df.assign(last_step=last.reindex(df.block).to_numpy(), GEOID20=I['ids'][df.block]),
                           geometry=list(GEOM[df.block]), crs=GS.crs)
    gdf.to_file(QGIS / 'smoothing_changes.gpkg', layer='changed_blocks', driver='GPKG')


def main():
    load()
    what = sys.argv[1]
    if what == 'creation':
        creation()
    elif what == 'iota':
        pairs = sys.argv[sys.argv.index('--pairs') + 1].split(',') if '--pairs' in sys.argv else None
        iota(pairs)
    elif what == 'smooth':
        smooth()


if __name__ == '__main__':
    main()
