"""Figure 8: where logistic regression and gradient-boosted trees assign different classes.

Share of grids in each 4.8 km square (10 x 10 grids) on which the two block cross-validated maps of
Experiment C differ, for each representation. Squares with fewer than five labeled grids are blank.
Inputs   maps_transfer_label_scarcity.npz (grid positions), map_block_cv.npz, config.STATE_BOUNDARIES
Outputs  figure8_map_classifier_disagreement.png (in config.FIG_DIR)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import config as C
import map_style as fm

BLOCK = 10


def main():
    z = np.load(os.path.join(C.OUT_DIR, "maps_transfer_label_scarcity.npz"))
    B = np.load(os.path.join(C.OUT_DIR, "map_block_cv.npz"))
    idx = np.arange(z["row"].size)
    r = z["row"][idx] // BLOCK
    c = z["col"][idx] // BLOCK
    key = r.astype(np.int64) * 100000 + c
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    keep_blk = cnt >= 5
    st = fm.states_5070(int(z["crs_epsg"]), ["Oregon", "Washington", "Idaho"])
    fig, axs = plt.subplots(1, 3, figsize=(7.48, 2.75), gridspec_kw=dict(wspace=0.04))
    fig.subplots_adjust(bottom=0.20, top=0.90)
    ox, oy = fm.grid_geo(z)
    br, bc = (uk // 100000).astype(np.int64), (uk % 100000).astype(np.int64)
    for ax, f, nm in ((axs[0], "emb", "(a) Embedding"), (axs[1], "desc24", "(b) Statistics"),
                      (axs[2], "spec1024", "(c) Tile")):
        dis = (B[f"pred_lin_{f}"] != B[f"pred_gbt_{f}"]).astype(float)
        rate = np.bincount(inv, weights=dis) / cnt
        code = np.digitize(rate, [0.10, 0.25, 0.50, 0.75]).astype(np.int16)
        A = np.full((br.max() - br.min() + 3, bc.max() - bc.min() + 3), -1, np.int16)
        A[(br - br.min() + 1)[keep_blk], (bc - bc.min() + 1)[keep_blk]] = code[keep_blk]
        ext = [ox + (bc.min() - 1) * BLOCK * fm.CELL, ox + (bc.max() + 2) * BLOCK * fm.CELL,
               oy - (br.max() + 2) * BLOCK * fm.CELL, oy - (br.min() - 1) * BLOCK * fm.CELL]
        fm.show(ax, np.ma.masked_less(A, 0), ext, [cc for _, cc in fm.SHARE])
        px, py_ = 0.04 * (ext[1] - ext[0]), 0.04 * (ext[3] - ext[2])
        fm.frame(ax, [ext[0] - px, ext[1] + px, ext[2] - py_, ext[3] + py_], st, nm,
                 f"different class on {dis.mean():.1%} of grids")
    fm.legend(fig, fm.SHARE, 5, anchor=(0.5, 0.185),
              title=f"Share of grids in each {BLOCK * fm.CELL / 1000:.1f} km square where the two models disagree")
    fm.save(fig, "figure8_map_classifier_disagreement.png")


if __name__ == "__main__":
    main()
