"""The labeled grids: grids at least 80 % covered by OSM land-use polygons, with their embedding token.

Inputs  config.CLASS_FRACTIONS, config.EMBEDDING_RASTER
Output  config.DATASET
"""
import time
from collections import defaultdict
import numpy as np
import rasterio
from rasterio.windows import Window
import config as C

TAU = 0.80


def main():
    t0 = time.time()
    d = np.load(C.CLASS_FRACTIONS, allow_pickle=True)
    union = d["union_total"]
    cf = d["class_fractions_union"]
    classes = [str(s) for s in d["landuse_types"]]
    row = d["row"].astype(np.int64)
    col = d["col"].astype(np.int64)
    cid = d["cell_id"]
    W, H = int(d["grid_W"]), int(d["grid_H"])
    idx = np.where(union >= TAU)[0]
    fr, r, c, ci, cov = cf[idx], row[idx], col[idx], cid[idx], union[idx]
    N = len(idx)
    print(f"{N:,} labeled grids (coverage >= {TAU})")

    emb = np.full((N, 1024), np.nan, np.float32)
    BS = 256
    buckets = defaultdict(list)
    for i in range(N):
        buckets[(r[i] // BS, c[i] // BS)].append(i)
    with rasterio.open(C.EMBEDDING_RASTER) as src:
        for (br, bc), ii in buckets.items():
            r0, c0 = br * BS, bc * BS
            blk = src.read(window=Window(c0, r0, min(BS, W - c0), min(BS, H - r0)))
            for i in ii:
                emb[i] = blk[:, r[i] - r0, c[i] - c0]
    print(f"embeddings read; grids with missing values: {int(np.isnan(emb).any(1).sum())}")

    np.savez_compressed(C.DATASET, cell_id=ci, row=r.astype(np.int32), col=c.astype(np.int32),
                        embeddings=emb, lulc_fractions=fr.astype(np.float32),
                        lulc_types=np.array(classes, dtype=object), total_coverage=cov.astype(np.float32),
                        tau_star=TAU, grid_W=W, grid_H=H, crs_epsg=int(d["crs_epsg"]),
                        transform=d["transform"], cell_m=float(d["cell_m"]))
    print(f"-> {C.DATASET} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
