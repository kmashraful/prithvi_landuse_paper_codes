"""Figure 4: land-use maps from 80 labels in the Portland-Salem window.

Inputs   maps_transfer_label_scarcity.npz (from 12_maps_transfer_label_scarcity.py), config.STATE_BOUNDARIES
Outputs  figure4_map_80_labels.png (in config.FIG_DIR)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pyproj import Transformer
from sklearn.metrics import f1_score
import config as C
import map_style as fm


def main():
    z = np.load(os.path.join(C.OUT_DIR, "maps_transfer_label_scarcity.npz"))
    cl = list(z["scarcity_classes"])
    idx, sc = z["scarcity_idx"], z["scarcity_scored"]
    y = z["scarcity_y"].astype(np.int16)
    t = int(z["scarcity_median_draw"])
    bounds = tuple(z["scarcity_window"])
    PL, PG = z["scarcity_pred_lin_emb"], z["scarcity_pred_gbt_stats"]
    labs = list(z["scarcity_labels_present"])
    oc = z["scarcity_outcome"].astype(np.int16)
    st = fm.states_5070(int(z["crs_epsg"]), ["Oregon", "Washington"])
    pal = [fm.CLASS_PAL[c] for c in cl]
    acc = lambda P: float(np.mean(P[sc] == y[sc]))
    f1 = lambda P: f1_score(y[sc], P[sc], labels=labs, average="macro", zero_division=0)
    sh = fm.shares(oc, sc)

    fig, axs = plt.subplots(2, 2, figsize=(7.48, 6.2), gridspec_kw=dict(hspace=0.36, wspace=0.06))
    fig.subplots_adjust(bottom=0.24, top=0.95)
    A, ext = fm.raster(z, idx[sc], y[sc], bounds)
    fm.show(axs[0, 0], A, ext, pal)
    fm.frame(axs[0, 0], ext, st, "(a) OSM reference: dominant class",
             f"{int(sc.sum()):,} scored grids; white = mixed or unlabeled")
    to = Transformer.from_crs(4326, int(z["crs_epsg"]), always_xy=True)
    for name, lon, lat in (("Portland", -122.68, 45.52), ("Salem", -123.03, 44.94)):
        x, yy = to.transform(lon, lat)
        axs[0, 0].plot(x, yy, marker="^", ms=4.5, mfc=fm.SURF, mec=fm.INK, mew=0.9, zorder=6)
        axs[0, 0].annotate(name, (x, yy), xytext=(4, 3), textcoords="offset points", fontsize=6.4, color=fm.INK,
                           zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc=fm.SURF, ec="none", alpha=0.85))
    for ax, P, lab, nm in ((axs[0, 1], PL, "(b)", "Linear model, embedding"),
                           (axs[1, 0], PG, "(c)", "Gradient-boosted trees, statistics")):
        A, _ = fm.raster(z, idx, P[t].astype(np.int16), bounds)
        fm.show(ax, A, ext, pal)
        fm.frame(ax, ext, st, f"{lab} {nm}",
                 f"this draw: accuracy {acc(P[t]):.2f}, macro-F1 {f1(P[t]):.2f}\n"
                 f"mean of 10 draws: {float(np.mean([acc(P[r]) for r in range(len(P))])):.2f}, "
                 f"{float(np.mean([f1(P[r]) for r in range(len(P))])):.2f}")
    A, _ = fm.raster(z, idx[sc], oc[sc], bounds)
    fm.show(axs[1, 1], A, ext, [fm.EMB_C, fm.STAT_C, fm.RIGHT_C, fm.WRONG_C])
    fm.frame(axs[1, 1], ext, st, "(d) Which model is right more often",
             f"linear embedding {sh[0]:.0%} of grids, GBT statistics {sh[1]:.0%};\n"
             f"neither: mostly right {sh[2]:.0%}, mostly wrong {sh[3]:.0%}")
    fm.legend(axs[1, 0], [(c, fm.CLASS_PAL[c]) for c in cl], 2, title="OSM class, panels (a)–(c)")
    hd = [Patch(facecolor=c, edgecolor="#9b9a95", lw=0.3) for c in (fm.EMB_C, fm.STAT_C, fm.RIGHT_C, fm.WRONG_C)]
    axs[1, 1].legend(hd, ["Linear model, embedding", "Gradient-boosted trees, statistics",
                          "Neither (both mostly right)", "Neither (both mostly wrong)"],
                     loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=1, frameon=False, fontsize=6.5,
                     handlelength=1.6, handleheight=1.1, handletextpad=0.5,
                     title="Right in at least 3 more of the 10 draws", title_fontsize=6.7)
    fm.save(fig, "figure4_map_80_labels.png")


if __name__ == "__main__":
    main()
