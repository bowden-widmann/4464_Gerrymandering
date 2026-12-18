"""Save and render labeled block-assignment snapshots for district runs."""

from __future__ import annotations

from pathlib import Path
import os
import tempfile

import numpy as np
import pandas as pd


def save_snapshot(folder, name, ids, assignment, assigned_count=None):
    """Save an exact intermediate assignment; zero means not yet assigned."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    assignment = np.asarray(assignment)
    if assigned_count is None:
        assigned_count = int(np.count_nonzero(assignment >= 0))
    if assigned_count != int(np.count_nonzero(assignment >= 0)):
        raise ValueError("Snapshot assigned count does not match assignments")
    path = folder / f"{name}.csv"
    pd.DataFrame({"GEOID20": ids, "district_id": assignment.astype(np.int32) + 1}).to_csv(
        path, index=False)
    print(f"Saved snapshot {name}: {assigned_count:,}/{len(assignment):,} blocks", flush=True)
    return path


def render_snapshot(csv_path, geometry, title):
    """Render each assigned district's actual union; blank areas are unassigned."""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gerrymandering_matplotlib"))
    import geopandas as gpd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    csv_path = Path(csv_path)
    assignments = pd.read_csv(csv_path, usecols=["district_id"]).district_id.to_numpy()
    if len(assignments) != len(geometry):
        raise ValueError("Snapshot does not align with block geometry")
    occupied = assignments > 0
    districts = gpd.GeoDataFrame(
        {"district_id": assignments[occupied]},
        geometry=geometry.iloc[np.flatnonzero(occupied)].reset_index(drop=True),
        crs=geometry.crs,
    ).dissolve(by="district_id", as_index=False)
    colors = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("Set3").colors)
    cmap = ListedColormap(colors[:26])
    norm = BoundaryNorm(np.arange(0.5, 27.5, 1), cmap.N)
    fig, ax = plt.subplots(figsize=(13, 9), dpi=160)
    districts.plot(column="district_id", ax=ax, cmap=cmap, norm=norm,
                   edgecolor="#353535", linewidth=0.25)
    xmin, ymin, xmax, ymax = geometry.total_bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title, fontsize=15)
    fig.text(0.5, 0.025,
             f"{int(occupied.sum()):,} / {len(assignments):,} blocks assigned · blank = unassigned",
             ha="center", fontsize=10)
    output = csv_path.with_suffix(".png")
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Rendered snapshot map: {output}", flush=True)
    return output
