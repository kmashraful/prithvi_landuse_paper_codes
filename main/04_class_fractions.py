"""Share of each 480 m grid covered by the OSM polygons of each land-use class.

For every grid with an embedding, each class's fraction is the area of the union of that class's
polygons inside the grid, divided by the grid area; the total coverage is the area of the union of all
polygons. (OSM polygons can overlap, so the class fractions can sum to more than the total coverage.)
Inputs  config.EMBEDDING_RASTER (grid and valid-embedding mask), config.OSM_POLYGONS
Output  config.CLASS_FRACTIONS
"""
import time
import numpy as np
import rasterio
import geopandas as gpd
from shapely.geometry import box
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree
from shapely.validation import make_valid
import config as C

CELL = 480.0


def main():
    with rasterio.open(C.EMBEDDING_RASTER) as src:
        T = src.transform
        W, H = src.width, src.height
        crs_epsg = src.crs.to_epsg()
        valid = np.isfinite(src.read(1))
    ox, oy = T.c, T.f
    valid_rc = np.argwhere(valid)
    n_valid = len(valid_rc)
    print(f"grid {W} x {H}, {n_valid:,} grids with an embedding")

    t0 = time.time()
    osm = gpd.read_file(C.OSM_POLYGONS)
    classes = sorted(osm["label_refined"].unique())
    cls_idx = {c: i for i, c in enumerate(classes)}
    K = len(classes)
    poly_cls = osm["label_refined"].map(cls_idx).to_numpy()
    geoms = []
    for g in osm.geometry.to_numpy():
        if g is None or g.is_empty:
            geoms.append(g)
        elif not g.is_valid:
            geoms.append(make_valid(g))
        else:
            geoms.append(g)
    prepared = [prep(g) if (g is not None and not g.is_empty) else None for g in geoms]
    tree = STRtree(geoms)
    print(f"{len(osm):,} polygons, {K} classes ({time.time() - t0:.0f}s)")

    # area-weighted sum over polygons (identifies the grids touched by any polygon)
    cell_area = CELL * CELL
    frac = np.zeros((n_valid, K), dtype=np.float32)
    t0 = time.time()
    for i in range(n_valid):
        r, c = valid_rc[i]
        x0 = ox + c * CELL
        y1 = oy - r * CELL
        cellg = box(x0, y1 - CELL, x0 + CELL, y1)
        for idx in tree.query(cellg):
            idx = int(idx)
            pg = geoms[idx]
            if pg is None or pg.is_empty or prepared[idx] is None:
                continue
            if not prepared[idx].intersects(cellg):
                continue
            try:
                inter = pg.intersection(cellg)
            except Exception:
                inter = make_valid(pg).intersection(cellg)
            a = inter.area
            if a > 0:
                frac[i, poly_cls[idx]] += a / cell_area
    row = valid_rc[:, 0].astype(np.int32)
    col = valid_rc[:, 1].astype(np.int32)
    cell_id = (row.astype(np.int64) * W + col).astype(np.int64)
    summed = frac.sum(axis=1).astype(np.float32)
    print(f"area-weighted sums done ({time.time() - t0:.0f}s)")

    # union areas, per class and over all classes
    geoms_u = []
    for g in osm.geometry.to_numpy():
        geoms_u.append(g if (g is not None and not g.is_empty and g.is_valid) else
                       (make_valid(g) if g is not None else g))
    prepared_u = [prep(g) if (g is not None and not g.is_empty) else None for g in geoms_u]
    tree_u = STRtree(geoms_u)
    N = len(cell_id)
    cf_union = np.zeros((N, K), dtype=np.float32)
    union_total = np.zeros(N, dtype=np.float32)
    rows64, cols64 = row.astype(np.int64), col.astype(np.int64)
    t0 = time.time()
    for i in np.where(summed > 0)[0]:
        x0 = ox + cols64[i] * CELL
        y1 = oy - rows64[i] * CELL
        cellg = box(x0, y1 - CELL, x0 + CELL, y1)
        by_class, all_it = {}, []
        for idx in tree_u.query(cellg):
            idx = int(idx)
            pg = geoms_u[idx]
            if pg is None or pg.is_empty or prepared_u[idx] is None:
                continue
            if not prepared_u[idx].intersects(cellg):
                continue
            try:
                it = pg.intersection(cellg)
            except Exception:
                it = make_valid(pg).intersection(cellg)
            if it.is_empty or it.area <= 0:
                continue
            c = int(poly_cls[idx])
            by_class.setdefault(c, []).append(it)
            all_it.append(it)
        for c, lst in by_class.items():
            cf_union[i, c] = min(unary_union(lst).area / cell_area, 1.0)
        if all_it:
            union_total[i] = min(unary_union(all_it).area / cell_area, 1.0)
    print(f"union areas done ({time.time() - t0:.0f}s)")

    np.savez_compressed(C.CLASS_FRACTIONS, cell_id=cell_id, row=row, col=col,
                        class_fractions_union=cf_union, union_total=union_total, summed_total=summed,
                        landuse_types=np.array(classes, dtype=object), grid_W=W, grid_H=H, crs_epsg=crs_epsg,
                        transform=np.array([T.a, T.b, T.c, T.d, T.e, T.f], dtype=np.float64), cell_m=CELL)
    print(f"-> {C.CLASS_FRACTIONS}")


if __name__ == "__main__":
    main()
