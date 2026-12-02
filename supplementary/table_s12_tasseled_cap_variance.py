"""Supplementary Table S12: share of the six-band HLS variance carried by the tasseled-cap components.

2,000 labeled grids are drawn at random (seed 42); their 16 x 16 summer-composite pixels are transformed with
the coefficients of Baig et al. (2014). For the first k = 1..4 components:
  share  sum of the component variances / total variance of the six bands
  R2     six-band variance recovered by a least-squares reconstruction of the bands from the k components
Inputs   config.HLS_RASTER, config.DATASET
Outputs  table_s12_tasseled_cap_variance.csv, table_s12_tasseled_cap_variance.md (in config.OUT_DIR)
"""
import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from common import C, Report
import dataset as D
from tasseled_cap import BAND_REORDER_IDX, TC_TABLE

N_GRIDS, SUB = 2000, 16
NAMES = ["Brightness", "+ Greenness", "+ Wetness", "+ Fourth component"]


def main():
    g = D.load_grid(verbose=False)
    row, col = g["row"], g["col"]
    pick = np.random.default_rng(D.SEED).choice(len(row), N_GRIDS, replace=False)
    px = []
    with rasterio.open(C.HLS_RASTER) as src:
        for i in pick:
            ch = src.read(window=Window(col[i] * SUB, row[i] * SUB, SUB, SUB)).astype(np.float64)
            px.append(ch[BAND_REORDER_IDX].reshape(6, -1).T)
    X = np.concatenate(px)
    X = X[np.isfinite(X).all(1)]
    Xc = X - X.mean(0)
    total = Xc.var(0).sum()
    T = np.array(TC_TABLE[:4], dtype=np.float64)
    gram = T @ T.T
    Z = Xc @ T.T
    rows, exact = [], []
    for k in range(1, 5):
        share = Z[:, :k].var(0).sum() / total
        B, *_ = np.linalg.lstsq(Z[:, :k], Xc, rcond=None)
        r2 = 1 - ((Xc - Z[:, :k] @ B) ** 2).sum() / (Xc ** 2).sum()
        rows.append(dict(components=k, variance_share=round(share, 4), reconstruction_r2=round(r2, 4)))
        exact.append((share, r2))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(C.OUT_DIR, "table_s12_tasseled_cap_variance.csv"), index=False)

    say = Report("table_s12_tasseled_cap_variance.md")
    say("## Table S12. Six-band variance captured by the tasseled-cap components\n")
    say(f"{len(X):,} pixels from {N_GRIDS:,} grids; coefficient row norms {np.round(np.diag(gram), 3)}, "
        f"largest absolute off-diagonal of the Gram matrix {np.abs(gram - np.diag(np.diag(gram))).max():.3f}\n")
    say.table(["Components kept", "Share of six-band variance", "Variance recovered by reconstruction (R2)"],
              [[n, f"{sh:.1%}", f"{r2:.1%}"] for n, (sh, r2) in zip(NAMES, exact)])
    say.write()


if __name__ == "__main__":
    main()
