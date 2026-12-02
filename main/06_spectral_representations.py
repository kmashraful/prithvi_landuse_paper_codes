"""The two spectral representations of every labeled grid.

Tile        the tasseled-cap brightness, greenness, wetness and fourth component of the grid's 256 HLS pixels
            (16 x 16, 30 m), with the pixels sorted by descending brightness: 256 x 4 = 1,024 values.
Statistics  mean, standard deviation, 10th, 50th and 90th percentiles, and 90th minus 10th percentile of
            each component over the 256 pixels: 24 values.
Requires a CUDA GPU (CuPy).
Inputs   config.DATASET, config.HLS_RASTER
Outputs  config.TILE, config.STATISTICS
"""
import time
from collections import defaultdict
import cupy as cp
import numpy as np
import rasterio
from rasterio.windows import Window
import config as C
import dataset as D
import tasseled_cap as tc

SUB = 16
BLK = 256
F = 12


def main():
    d = np.load(C.DATASET, allow_pickle=True)
    cid = d["cell_id"]
    row = d["row"].astype(np.int64)
    col = d["col"].astype(np.int64)
    N = len(cid)
    buckets = defaultdict(list)
    per_edge = BLK // SUB
    for i in range(N):
        buckets[(int(row[i]) // per_edge, int(col[i]) // per_edge)].append(i)

    tile = np.full((N, SUB * SUB * F), np.nan, dtype=np.float32)
    coefs = cp.asarray(tc.TC_COEFS, dtype=cp.float32)
    t0 = time.time()
    with rasterio.open(C.HLS_RASTER) as src:
        Wpx, Hpx = src.width, src.height
        for (BR, BC), idxs in buckets.items():
            r0, c0 = BR * BLK, BC * BLK
            win = Window(c0, r0, min(BLK, Wpx - c0), min(BLK, Hpx - r0))
            chunk = src.read(window=win).astype(np.float32)[tc.BAND_REORDER_IDX, :, :]
            g = cp.asarray(chunk)
            comps = cp.tensordot(coefs, g, axes=([1], [0]))
            feat = cp.asnumpy(cp.concatenate([comps, g], axis=0))
            h, w = feat.shape[1], feat.shape[2]
            for i in idxs:
                lr = (int(row[i]) - BR * per_edge) * SUB
                lc = (int(col[i]) - BC * per_edge) * SUB
                if lr + SUB > h or lc + SUB > w:
                    continue
                t = feat[:, lr:lr + SUB, lc:lc + SUB].reshape(F, SUB * SUB).T
                tile[i] = tc.stable_sort_desc_by_brightness(t).reshape(-1)
    spectral_1024 = tile.reshape(N, SUB * SUB, F)[:, :, :4].reshape(N, -1).astype(np.float32)
    print(f"tile {spectral_1024.shape}; grids with missing pixels: {int(np.isnan(spectral_1024).any(1).sum())} "
          f"({time.time() - t0:.0f}s)")
    np.savez_compressed(C.TILE, cell_id=cid, spectral_1024=spectral_1024)

    filled = np.where(np.isfinite(spectral_1024), spectral_1024, 0.0).astype(np.float32)
    desc = D.desc24_from_spec1024(filled)
    np.savez_compressed(C.STATISTICS, desc24=desc, names=np.array(D.DESC24_NAMES, dtype=object), cell_id=cid)
    print(f"-> {C.TILE}, {C.STATISTICS}")


if __name__ == "__main__":
    main()
