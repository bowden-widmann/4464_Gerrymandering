"""Per-district geometry and 2020 Census P1 race statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd


# These seven P1 categories are mutually exclusive and sum to total population.
# P1 describes race, not Hispanic or Latino ethnicity (which is in P2).
RACE_COLUMNS = {
    "P1_003N": "white_alone",
    "P1_004N": "black_alone",
    "P1_005N": "american_indian_alaska_native_alone",
    "P1_006N": "asian_alone",
    "P1_007N": "native_hawaiian_pacific_islander_alone",
    "P1_008N": "some_other_race_alone",
    "P1_009N": "two_or_more_races",
}


def load_statistics_inputs(shapefile, census_p1_csv, ids, projected_crs):
    """Load and align block geometry and race counts once for a run."""
    import geopandas as gpd
    import shapely

    ids = np.asarray(ids, dtype="U15")
    blocks = gpd.read_file(shapefile, engine="pyogrio", columns=["GEOID20", "POP20"])
    blocks["GEOID20"] = blocks["GEOID20"].astype(str)
    if len(blocks) != len(ids) or blocks["GEOID20"].duplicated().any():
        raise ValueError("Shapefile block IDs are duplicated or do not match the graph size")
    if not np.array_equal(blocks["GEOID20"].to_numpy(), ids):
        blocks = blocks.set_index("GEOID20").loc[ids].reset_index()
    blocks = blocks.to_crs(projected_crs)
    invalid = ~shapely.is_valid(blocks.geometry.to_numpy())
    if invalid.any():
        print(f"Repairing {int(invalid.sum()):,} invalid block geometries for statistics")
        blocks.loc[invalid, "geometry"] = shapely.make_valid(blocks.geometry.to_numpy()[invalid])

    columns = ["GEO_ID", "P1_001N", *RACE_COLUMNS]
    census = pd.read_csv(census_p1_csv, usecols=columns, skiprows=[1], dtype={"GEO_ID": str})
    census["GEOID20"] = census["GEO_ID"].str.removeprefix("1000000US")
    if len(census) != len(ids) or census["GEOID20"].duplicated().any():
        raise ValueError("Census block IDs are duplicated or do not match the graph size")
    census = census.set_index("GEOID20").loc[ids]
    if not np.array_equal(census["P1_001N"].to_numpy(), blocks["POP20"].to_numpy()):
        raise ValueError("Census P1 total population does not match the shapefile")
    if not np.array_equal(census[list(RACE_COLUMNS)].sum(axis=1).to_numpy(), census["P1_001N"].to_numpy()):
        raise ValueError("P1 race categories do not sum to total population")
    return blocks.geometry, census[["P1_001N", *RACE_COLUMNS]].reset_index(drop=True)


def calculate_district_statistics(geometry, census, assignments, ideal_population):
    """Return (district polygons with attributes, district statistics table).

    Polsby–Popper = 4π × projected area / projected perimeter².
    The perimeter includes coastline and holes. No water-area adjustment is made.
    """
    import geopandas as gpd

    assignments = np.asarray(assignments)
    if len(geometry) != len(assignments) or len(census) != len(assignments):
        raise ValueError("Geometry, census, and assignments have different row counts")
    if np.any(assignments < 0):
        raise ValueError("Cannot calculate statistics for unassigned blocks")
    district_ids = assignments.astype(np.int32) + 1
    blocks = gpd.GeoDataFrame({"district_id": district_ids}, geometry=geometry, crs=geometry.crs)
    districts = blocks.dissolve(by="district_id", as_index=False)
    area = districts.geometry.area.to_numpy(dtype=float)
    perimeter = districts.geometry.length.to_numpy(dtype=float)
    if np.any(area <= 0) or np.any(perimeter <= 0):
        raise ValueError("At least one dissolved district has zero area or perimeter")
    compactness = 4 * np.pi * area / np.square(perimeter)
    if np.any(~np.isfinite(compactness)) or np.any(compactness > 1.0001):
        raise ValueError("Invalid Polsby–Popper score; inspect district geometries")

    race = census[["P1_001N", *RACE_COLUMNS]].copy()
    race["district_id"] = district_ids
    race = race.groupby("district_id", sort=True).sum().reset_index()
    race = race.rename(columns={"P1_001N": "population", **RACE_COLUMNS})
    stats = race.copy()
    stats["area_km2"] = area / 1_000_000
    stats["perimeter_km"] = perimeter / 1_000
    stats["polsby_popper"] = compactness
    stats["deviation_people"] = stats["population"] - ideal_population
    stats["deviation_percent"] = 100 * stats["deviation_people"] / ideal_population
    for name in RACE_COLUMNS.values():
        stats[f"{name}_pct"] = 100 * stats[name] / stats["population"]
    districts = districts.merge(stats, on="district_id", validate="one_to_one")
    return districts, stats
