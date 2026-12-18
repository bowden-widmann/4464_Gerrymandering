"""Data loading and map saving shared by the model scripts in this folder.

Functions are copied verbatim from the project-root files they came from:
    district_experiment_sweep.py   serial, encoded, sha, atomic_bytes, write_json, read_json,
                                   options, read_assignment, save_map
    iterative_center_generator.py  load_inputs, add_land_statistics
Only these helpers are needed, so the large experiment runner (which imports every old
generator) is not part of this folder. Scripts import it as `import pipeline_io as d`.

Paths: input data stays in the project root (PROJECT): data/ny/..., outputs/shared/ny_block_adjacency.npz,
removable_water_blocks.csv. MODEL is this folder; OUTPUTS is MODEL/outputs.
"""
from __future__ import annotations

# Keep numerical libraries single-threaded before importing them or forking.
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'
os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/district_sweep_matplotlib')

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pyogrio
from scipy.sparse.csgraph import connected_components

from district_generator import (GenerationOptions, GraphOptions, load_or_build_graph,
                                remove_listed_water_blocks, validate_plan)
from plan_statistics import calculate_district_statistics, load_statistics_inputs

MODEL = Path(__file__).resolve().parent
PROJECT = MODEL.parent
OUTPUTS = MODEL / 'outputs'


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def encoded(value):
    return json.dumps(value, sort_keys=True, default=serial, allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def write_json(path, value):
    atomic_bytes(path, encoded(value) + b'\n')


def read_json(path):
    return json.loads(Path(path).read_text())


def options(job):
    cfg = job['config']
    return GenerationOptions(districts=26, population_tolerance=job['tolerance'], plan_attempts=1,
                             concurrent_max_transfers=cfg.get('repair_max_transfers', 1000),
                             concurrent_catchment_bias=cfg.get('catchment_bias', 0),
                             concurrent_initial_deviation_fraction=.1,
                             starting_block_method='current', seed_candidates_per_catchment=8,
                             seed_distance_cap_m=cfg.get('distance_cap_m', 5000))


def read_assignment(folder, inputs):
    df = pd.read_csv(Path(folder) / 'plan.csv', dtype={'GEOID20': str})
    if df.GEOID20.duplicated().any() or not np.array_equal(df.GEOID20.to_numpy(), inputs['ids']):
        raise ValueError('Source IDs/order differ from frozen current inputs')
    assignment=df.district_id.to_numpy(dtype=np.int16) - 1
    metric_path=Path(folder)/'metrics.json'
    if metric_path.exists():
        recorded=read_json(metric_path)
        if hashlib.sha256(np.asarray(assignment,dtype='<i2').tobytes()).hexdigest()!=recorded['assignment_hash']:
            raise ValueError('Immutable source assignment changed')
    return assignment


def save_map(folder, assignment, inputs, job, details, tolerances, checkpoint_only=False):
    """Commit complete validated artifacts atomically; raw checkpoint survives timeout."""
    totals = validate_plan(inputs['graph'], inputs['population'], assignment, options(job))
    if folder.exists():
        return read_json(folder / 'metrics.json')
    temp = folder.with_name(folder.name + '.building_' + uuid4().hex[:8])
    temp.mkdir(parents=True)
    districts, stats = calculate_district_statistics(inputs['geometry'], inputs['census'], assignment,
                                                    inputs['population'].sum() / 26)
    if not np.array_equal(totals, stats.population.to_numpy()):
        raise ValueError('Exact statistics population differs from graph validation')
    add_land_statistics(stats, districts, assignment, inputs)
    stats['graph_component_count']=1  # Established by validate_plan above.
    districts['graph_component_count']=1
    pp = stats.polsby_popper.to_numpy()
    deviation = float(np.max(np.abs(stats.deviation_people)))
    metric = dict(job_id=job['id'], sequence=job.get('sequence'), family=job['family'],
                  replicate=job['replicate'], tolerance=job['tolerance'], iteration=job.get('iteration', 0),
                  kind=job['kind'], arm=job.get('arm', 'none'), source=job.get('source'),
                  catchment_origin=job['config']['catchment'],
                  effective_catchment=bool(job['config']['catchment'] and job.get('iteration') == 1),
                  reseed_label_policy=(job['config'].get('centroid_catchment_policy','none') if (job.get('iteration') or 1) > 1 else None),
                  S=float(np.square(1 - pp).sum()), mean_pp=float(pp.mean()), min_pp=float(pp.min()),
                  median_pp=float(np.median(pp)), max_pp=float(pp.max()), std_pp=float(pp.std()),
                  max_deviation=deviation, population_min=int(totals.min()), population_max=int(totals.max()),
                  satisfied_tolerances=[t for t in tolerances if deviation <= t],
                  assignment_hash=hashlib.sha256(np.asarray(assignment, dtype='<i2').tobytes()).hexdigest(),
                  block_count=len(assignment), checkpoint=checkpoint_only, path=str(folder.resolve()),
                  details=details)
    pd.DataFrame({'GEOID20': inputs['ids'], 'district_id': assignment + 1}).to_csv(temp / 'plan.csv', index=False)
    (temp / 'plan.csvt').write_text('"String","Integer"\n')
    stats.to_csv(temp / 'district_stats.csv', index=False)
    districts.to_file(temp / 'districts.gpkg', layer='districts', driver='GPKG', engine='pyogrio')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(12, 9), dpi=120)
    palette = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('Set3').colors)
    districts.plot(column='district_id', cmap=ListedColormap(palette[:26]), ax=ax,
                   edgecolor='#333333', linewidth=.2)
    ax.set_axis_off()
    ax.set_title(f"{job['id']} {'CHECKPOINT' if checkpoint_only else ''}\n"
                 f"S={metric['S']:.8f} · mean PP={metric['mean_pp']:.5f} · T=±{job['tolerance']:,}")
    fig.savefig(temp / 'map.png', bbox_inches='tight')
    plt.close(fig)
    write_json(temp / 'metrics.json', metric)
    write_json(temp / 'run_settings.json', dict(graph_options=asdict(GraphOptions()),
               generation_options=asdict(options(job)), removed_water_blocks=inputs['trim_details']['removed_water_blocks']))
    write_json(temp / 'artifact_hashes.json', {p.name: sha(p) for p in temp.iterdir() if p.is_file()})
    os.replace(temp, folder)
    return metric


def load_inputs(project, graph_options):
    shapefile = project / "data/ny/shapefiles/tl_2026_36_tabblock20.shp"
    census_csv = project / "data/ny/census_block_pop/DECENNIALPL2020.P1-Data.csv"
    ids_all, pop_all, xy_all, graph_all, bridges = load_or_build_graph(
        shapefile, project / "outputs/shared/ny_block_adjacency.npz", graph_options
    )
    geometry_all, census_all = load_statistics_inputs(
        shapefile, census_csv, ids_all, graph_options.projected_crs
    )
    areas = pyogrio.read_dataframe(
        shapefile, columns=["GEOID20", "ALAND20"], read_geometry=False
    )
    areas["GEOID20"] = areas["GEOID20"].astype(str)
    land_area = areas.set_index("GEOID20").loc[ids_all]["ALAND20"].to_numpy(dtype=np.int64)
    ids, pop, xy, graph, selected, trim_details = remove_listed_water_blocks(
        ids_all, pop_all, xy_all, graph_all, land_area,
        project / "removable_water_blocks.csv", bridge_edges=bridges,
    )
    geometry = geometry_all.iloc[selected].reset_index(drop=True)
    census = census_all.iloc[selected].reset_index(drop=True)
    land = land_area[selected] > 0
    land_graph = graph[land][:, land].tocsr()
    return {
        "ids": ids, "population": pop, "xy": xy, "graph": graph,
        "geometry": geometry, "census": census, "land": land,
        "land_graph": land_graph, "bridges": bridges,
        "trim_details": trim_details, "shapefile": shapefile,
        "census_csv": census_csv,
    }


def add_land_statistics(stats, districts, assignments, inputs):
    land_assignment = assignments[inputs["land"]]
    land_pop = inputs["population"][inputs["land"]]
    components = []
    separated = []
    for district in range(len(stats)):
        mask = land_assignment == district
        count, labels = connected_components(
            inputs["land_graph"][mask][:, mask], directed=False
        )
        by_component = np.bincount(labels, weights=land_pop[mask])
        components.append(int(count))
        separated.append(int(by_component.sum() - by_component.max()))
    stats["land_component_count"] = components
    stats["population_outside_largest_land_component"] = separated
    for column in ("land_component_count", "population_outside_largest_land_component"):
        districts[column] = stats[column].to_numpy()
