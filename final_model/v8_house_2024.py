"""2024 US House results for the v8 FINAL (smoothed) districts, styled like the poster's House maps.

Step 1 (any Python with geopandas):  python final_model/v8_house_2024.py data
    -> 26_districts_v8_FINAL/house_2024/house_2024_final.gpkg (layer final_house_2024) + house_2024_by_district.csv
Step 2 (QGIS's Python):  /Applications/QGIS.app/Contents/MacOS/python final_model/v8_house_2024.py png
    -> copies the hand-edited 'Poster 3-2' layout in memory, swaps in the new layer, exports the PNG.
       Reads gerrymandering_map.qgz but never saves it.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project root: data/ and gerrymandering_map.qgz
RUN = Path(__file__).resolve().parent / 'outputs/26_districts_v8_FINAL'
OUT = RUN / 'house_2024'
GPKG = OUT / 'house_2024_final.gpkg'
LAYER = 'final_house_2024'
TITLE = '2024 U.S. House Results by District (Final Map)'
PNG = OUT / 'house_2024_final.png'
COLORS = {'D +30 or more': '#1c408c', 'D +15 to 30': '#577ccc', 'D +5 to 15': '#8aafff', 'D under +5': '#c2d4ff',
          'R under +5': '#ffc4c4', 'R +5 to 15': '#ff8b8b', 'R +15 to 30': '#e04848', 'R +30 or more': '#a50f15'}


def rating(x):  # same bins as poster_election.py
    a = abs(x); side = 'D' if x > 0 else 'R'
    return f"{side} {'+30 or more' if a >= 30 else '+15 to 30' if a >= 15 else '+5 to 15' if a >= 5 else 'under +5'}"


def data():
    import pandas as pd, geopandas as gpd
    OUT.mkdir(exist_ok=True)
    plan = pd.read_csv(RUN / '3_smooth/result/plan.csv', dtype={'GEOID20': str})
    cols = ['G24COND', 'G24CONR', 'G24CONO']
    results = ROOT / 'data/ny/ny_2024_results_by_2020_blocks.csv'
    if not results.exists():
        # Redistricting Data Hub data may not be republished, so it is not in the repo.
        raise SystemExit(f'Missing {results}. Download it from the Redistricting Data Hub:\n'
                         '  https://redistrictingdatahub.org/dataset/new-york-2024-general-election-results-disaggregated-to-the-2020-block/\n'
                         'and save the CSV as data/ny/ny_2024_results_by_2020_blocks.csv')
    votes = pd.read_csv(results, dtype={'GEOID20': str},
                        usecols=['GEOID20'] + cols)
    m = plan.merge(votes, on='GEOID20', how='left')
    print('two-party House votes in plan / statewide', round(m[cols[:2]].sum().sum()), '/',
          round(votes[cols[:2]].sum().sum()))
    d = m.groupby('district_id')[cols].sum()
    tot = d.sum(axis=1)
    d['dem_pct'] = 100 * d.G24COND / tot
    d['rep_pct'] = 100 * d.G24CONR / tot
    d['margin'] = d.dem_pct - d.rep_pct          # + = D, - = R
    d['winner'] = d.margin.map(lambda x: 'D' if x > 0 else 'R')
    d['rating'] = d.margin.map(rating)
    d = d.round(2)
    d.to_csv(OUT / 'house_2024_by_district.csv')
    print(d[['dem_pct', 'rep_pct', 'margin', 'rating']].to_string())
    print(d.winner.value_counts().to_string())
    g = gpd.read_file(RUN / '3_smooth/result/districts.gpkg', layer='districts', engine='pyogrio')
    g = g[['district_id', 'population', 'polsby_popper', 'geometry']] if 'polsby_popper' in g else g[['district_id', 'geometry']]
    g.merge(d.reset_index(), on='district_id').to_file(GPKG, layer=LAYER, driver='GPKG', engine='pyogrio')
    print('wrote', GPKG)


def png():
    from qgis.core import (QgsApplication, QgsProject, QgsVectorLayer, QgsFillSymbol, QgsRendererCategory,
                           QgsCategorizedSymbolRenderer, QgsLayoutItemMap, QgsLayoutItemLabel, QgsLayoutExporter)
    from qgis.PyQt.QtGui import QColor
    QgsApplication.setPrefixPath('/Applications/QGIS.app/Contents/MacOS', True)
    app = QgsApplication([], False)
    QgsApplication.setPluginPath('/Applications/QGIS.app/Contents/PlugIns/qgis')
    app.initQgis()
    try:
        proj = QgsProject.instance()
        proj.read(str(ROOT / 'gerrymandering_map.qgz'))          # read only, never saved
        src = next(l for l in proj.layoutManager().printLayouts() if l.name().startswith('Poster 3-2'))
        print('copying', src.name(), flush=True)
        lay = src.clone(); lay.setName(src.name() + ' (v8 House copy, not saved)')
        proj.layoutManager().addLayout(lay)
        maps = [i for i in lay.items() if isinstance(i, QgsLayoutItemMap)]
        old = next(l for l in maps[0].layers() if isinstance(l, QgsVectorLayer))
        print(' replacing district layer:', old.name(), flush=True)
        house = QgsVectorLayer(f'{GPKG}|layername={LAYER}', LAYER, 'ogr')
        assert house.isValid(), GPKG
        renderer = old.renderer().clone()
        ref_cats = renderer.categories()               # keep references alive (avoids a dangling pointer)
        ref = ref_cats[0].symbol().clone()
        alpha = ref.color().alpha(); line = ref.symbolLayer(0)
        cats = []
        for r, c in COLORS.items():
            q = QColor(c)
            sym = QgsFillSymbol.createSimple({'color': f'{q.red()},{q.green()},{q.blue()},{alpha}',
                                              'outline_color': line.strokeColor().name(),
                                              'outline_width': str(line.strokeWidth())})
            cats.append(QgsRendererCategory(r, sym, r))
        house.setRenderer(QgsCategorizedSymbolRenderer('rating', cats))
        house.setLabelsEnabled(False)
        proj.addMapLayer(house, False)
        for m in maps:
            m.setLayers([house if l.id() == old.id() else l for l in m.layers()])
            m.setKeepLayerStyles(False)
        for it in lay.items():
            if isinstance(it, QgsLayoutItemLabel) and it.text().startswith('Completed Map'):
                it.setText(TITLE)
        s = QgsLayoutExporter.ImageExportSettings(); s.dpi = 300
        r = QgsLayoutExporter(lay).exportToImage(str(PNG), s)
        assert r == QgsLayoutExporter.Success, r
        print('exported', PNG)
    finally:
        app.exitQgis()


if __name__ == '__main__':
    {'data': data, 'png': png}[sys.argv[1]]()
