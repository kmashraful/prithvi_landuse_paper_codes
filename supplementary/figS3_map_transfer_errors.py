"""Supplementary Figure S3: number of the ten gradient-boosted models that misclassify each grid in the
transfer maps (each state classified by the models trained in the other state).

Inputs   maps_transfer_label_scarcity.npz, maps_transfer_label_scarcity_summary.csv
         (from main/12_maps_transfer_label_scarcity.py), config.STATE_BOUNDARIES
Outputs  figureS3_map_transfer_errors.png (in config.FIG_DIR)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import C
import map_style as fm

GAP_NAME = "Oregon–Idaho boundary"


def main():
    z = np.load(os.path.join(C.OUT_DIR, "maps_transfer_label_scarcity.npz"))
    S = pd.read_csv(os.path.join(C.OUT_DIR, "maps_transfer_label_scarcity_summary.csv"))
    epsg = int(z["crs_epsg"])
    idx, _, sc, _, wrong_emb, wrong_stats, _, (k_idaho, k_oregon) = fm.transfer_arrays(z)
    st = fm.states_5070(epsg, ["Oregon", "Idaho"])
    fig, axs = plt.subplots(1, 2, figsize=(7.48, 3.25), gridspec_kw=dict(hspace=0.22, wspace=0.05), squeeze=False)
    fig.subplots_adjust(bottom=0.13, top=0.87)
    for col, (w, name, key) in enumerate(((wrong_emb, "Embedding", "emb"), (wrong_stats, "Statistics", "desc24"))):
        A, ext = fm.raster(z, idx[sc], np.digitize(w[sc], [1, 4, 8]).astype(np.int16))
        fm.show(axs[0, col], A, ext, [c for _, c in fm.ERR])
        px, py = 0.04 * (ext[1] - ext[0]), 0.04 * (ext[3] - ext[2])
        extp = [ext[0] - px, ext[1] + px, ext[2] - py, ext[3] + py]
        acc = {k: S[(S["map"] == "transfer") & (S["direction"] == k) & (S["representation"] == key)].iloc[0]
               for k in (k_idaho, k_oregon)}
        fm.frame(axs[0, col], extp, st, f"({'ab'[col]}) {GAP_NAME}: {name}",
                 f"accuracy Idaho {acc[k_idaho].accuracy_mean:.2f}, Oregon {acc[k_oregon].accuracy_mean:.2f}")
    fm.legend(fig, fm.ERR, 4, title="Models that misclassify the grid (of 10)", anchor=(0.5, 0.11))
    fm.save(fig, "figureS3_map_transfer_errors.png")


if __name__ == "__main__":
    main()
