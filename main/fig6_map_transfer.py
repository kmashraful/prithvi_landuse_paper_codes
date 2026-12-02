"""Figure 6: transfer maps across the Oregon-Idaho boundary.

Each state is classified by the ten gradient-boosted models trained in the other state.
Inputs   maps_transfer_label_scarcity.npz (from 12_maps_transfer_label_scarcity.py), config.STATE_BOUNDARIES
Outputs  figure6_map_transfer.png (in config.FIG_DIR)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import config as C
import map_style as fm

GAP_NAME = "Oregon–Idaho boundary"


def main():
    z = np.load(os.path.join(C.OUT_DIR, "maps_transfer_label_scarcity.npz"))
    epsg = int(z["crs_epsg"])
    idx, y, sc, oc, _, _, cl, _ = fm.transfer_arrays(z)
    st = fm.states_5070(epsg, ["Oregon", "Idaho"])
    A1, ext = fm.raster(z, idx[sc], y[sc])
    A2, _ = fm.raster(z, idx[sc], oc[sc])
    px, py = 0.04 * (ext[1] - ext[0]), 0.04 * (ext[3] - ext[2])
    extp = [ext[0] - px, ext[1] + px, ext[2] - py, ext[3] + py]
    W, MW = 7.48, 5.05
    MH = MW * (extp[3] - extp[2]) / (extp[1] - extp[0])
    TH, GAPY, BOT = 0.30, 0.25, 0.05
    H = 2 * (MH + TH) + GAPY + BOT
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes([0.0, (BOT + MH + TH + GAPY) / H, MW / W, MH / H])
    ax_b = fig.add_axes([0.0, BOT / H, MW / W, MH / H])
    fm.show(ax_a, A1, ext, [fm.CLASS_PAL[c] for c in cl])
    fm.frame(ax_a, extp, st, f"(a) {GAP_NAME}: OSM reference")
    fm.show(ax_b, A2, ext, [fm.EMB_C, fm.STAT_C, fm.RIGHT_C, fm.WRONG_C])
    fm.frame(ax_b, extp, st, f"(b) {GAP_NAME}: which representation transfers better")
    fm.legend(ax_a, [(c, fm.CLASS_PAL[c]) for c in cl], 1, title="OSM class", anchor=(1.02, 0.5), loc="center left")
    fm.legend(ax_b, [("Embedding", fm.EMB_C), ("Statistics", fm.STAT_C), ("Neither (both mostly right)", fm.RIGHT_C),
                     ("Neither (both mostly wrong)", fm.WRONG_C)], 1,
              title="Right in at least 3 more\nof the 10 draws", anchor=(1.02, 0.5), loc="center left")
    fm.save(fig, "figure6_map_transfer.png")


if __name__ == "__main__":
    main()
