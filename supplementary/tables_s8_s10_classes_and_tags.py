"""Supplementary Tables S8 and S10, and the label-coverage numbers of Section 2.

S8   the 24 land-use classes: number of OSM tag values, dominant grids and pure grids (>= 70 %)
S10  the OSM tag values assigned to each class
Coverage: grids in the study area, grids with any OSM land use, grids kept by the 80 % coverage threshold,
and the share kept for grids whose dominant class is built-up or natural (including agricultural).
Inputs   config.OSM_TAG_CLASSES, config.DATASET, config.TILE, config.CLASS_FRACTIONS,
         config.OSM_POLYGONS (optional, for the polygon count)
Outputs  table_s8_classes.md, table_s10_tag_values.csv, table_s10_tag_values.md (in config.OUT_DIR)
"""
import os
import numpy as np
import pandas as pd
from common import C, Report
import dataset as D

DISCARDED = "Unknown / To Review"
COVERAGE = 0.80
BUILT_UP = ["Residential", "Commercial & Retail", "Industrial & Resource", "Transportation",
            "Civic & Institutional", "Storage & Logistics", "Utilities & Services", "Religious & Cultural"]
NATURAL = ["Natural Vegetation", "Agricultural", "Natural Landform", "Water & Wetlands"]


def read_lookup():
    L = pd.read_csv(C.OSM_TAG_CLASSES, dtype=str)
    L["cls"] = L["refined_labels"].str.strip("[]").str.replace("'", "", regex=False).str.strip()
    return L


def used_in(name):
    if name in D.UNRELIABLE:
        return "C (mapped, scored separately)"
    return "A, B, C" if name in D.CLASSES else "-"


def table_s8(L, say):
    g = D.load_grid(verbose=False)
    fr, types = g["lulc_fr"], g["lulc_types"]
    dom = fr.argmax(1)
    n_tags = L[L.cls != DISCARDED].groupby("cls").size()
    rows = []
    for j, name in enumerate(types):
        rows.append(dict(cls=name, tags=int(n_tags.get(name, 0)), dominant=int((dom == j).sum()),
                         pure=int((fr[:, j] >= D.PURITY).sum())))
    S8 = pd.DataFrame(rows).sort_values(["dominant", "cls"], ascending=[False, True], kind="stable")
    tile = np.load(C.TILE, allow_pickle=True)["spectral_1024"]
    n_bad = int(np.isnan(tile).any(axis=1).sum())

    say("## Table S8. The 24 land-use classes and their sample composition\n")
    say.table(["Class", "Tag values", "Dominant grids", "Pure grids", "Used in experiments"],
              [[r.cls, r.tags, f"{r.dominant:,}", f"{r.pure:,}", used_in(r.cls)] for r in S8.itertuples()] +
              [["All classes", int(S8.tags.sum()), f"{len(fr):,}", "", ""]])
    say(f"Distinct tag values {len(L):,}; assigned to a class {int((L.cls != DISCARDED).sum()):,}; "
        f"discarded {int((L.cls == DISCARDED).sum()):,}")
    say(f"Labeled grids without valid spectral features: {n_bad:,}\n")
    return list(S8.cls)


def table_s10(L, order):
    rows = []
    for name in order + [DISCARDED]:
        v = sorted(L.loc[L.cls == name, "labels"], key=lambda s: (s.lower(), s))
        rows.append(dict(cls="Discarded, not interpretable" if name == DISCARDED else name, n_values=len(v),
                         values=" · ".join(v)))
    S10 = pd.DataFrame(rows)
    S10.to_csv(os.path.join(C.OUT_DIR, "table_s10_tag_values.csv"), index=False)
    say = Report("table_s10_tag_values.md")
    say("## Table S10. OpenStreetMap tag values assigned to each land-use class\n")
    say.table(["Class", "Values", "Tag values"], [[r.cls, r.n_values, r.values] for r in S10.itertuples()])
    say.write()


def coverage(say):
    z = np.load(C.CLASS_FRACTIONS, allow_pickle=True)
    u, fr = z["union_total"], z["class_fractions_union"]
    types = [str(t) for t in z["landuse_types"]]
    has = u > 0
    dom = fr.argmax(1)
    say("## Label coverage\n")
    say(f"Grids in the study area {len(u):,}; with any OSM land use {int(has.sum()):,}; "
        f"with at least {COVERAGE:.0%} coverage {int((u >= COVERAGE).sum()):,}")
    for name, group in (("built-up", BUILT_UP), ("natural or agricultural", NATURAL)):
        m = has & np.isin(dom, [types.index(c) for c in group])
        kept = int((u[m] >= COVERAGE).sum())
        say(f"Dominant class {name}: {kept:,} of {int(m.sum()):,} grids kept ({kept / m.sum():.1%})")
    if os.path.exists(C.OSM_POLYGONS):
        import pyogrio
        say(f"OSM polygons with an assigned class: {pyogrio.read_info(C.OSM_POLYGONS)['features']:,}")
    say()


def main():
    L = read_lookup()
    say = Report("table_s8_classes.md")
    order = table_s8(L, say)
    coverage(say)
    say.write()
    table_s10(L, order)


if __name__ == "__main__":
    main()
