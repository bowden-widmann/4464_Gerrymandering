"""Prepare the input data after cloning; run once from anywhere: python setup_data.py

GitHub refuses files over 100 MB, so the block shapefile's .shp (284 MB) is stored
xz-compressed. This script decompresses it and checks every input against the
SHA-256 of the files the final map was built from.
"""
import hashlib
import lzma
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHP = ROOT / "data/ny/shapefiles/tl_2026_36_tabblock20"

EXPECTED = {
    SHP.with_suffix(".shp"): "c8888894de0e949e5681f6ca47f6b567c7be349761a575b480eca7c24dd1f445",
    SHP.with_suffix(".shx"): "470a5287b1115341e6192246cb91f0f78cf29ee7cf3b0bb24dff4c0c145f0140",
    SHP.with_suffix(".dbf"): "585d3604020dea31c3305771e60650ade6963542939f68f131e01fba497ba7a9",
    SHP.with_suffix(".prj"): "0b9041e921d9ebb43247d314608fe9e38a0b008ee793067fc1806199ea1fb9dd",
    SHP.with_suffix(".cpg"): "3ad3031f5503a4404af825262ee8232cc04d4ea6683d42c5dd0a2f2a27ac9824",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    shp = SHP.with_suffix(".shp")
    if not shp.exists() or sha256(shp) != EXPECTED[shp]:
        print(f"Decompressing {shp.name} ...")
        temp = shp.with_suffix(".shp.part")
        with lzma.open(SHP.with_suffix(".shp.xz")) as src, open(temp, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        temp.replace(shp)
    for path, expected in EXPECTED.items():
        if sha256(path) != expected:
            raise SystemExit(f"{path.name} does not match the expected file")
    for path in (ROOT / "data/ny/census_block_pop/DECENNIALPL2020.P1-Data.csv",
                 ROOT / "removable_water_blocks.csv"):
        if not path.exists():
            raise SystemExit(f"Missing {path.relative_to(ROOT)}")
    print("Input data ready.")


if __name__ == "__main__":
    main()
