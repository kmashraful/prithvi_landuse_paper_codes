"""Figure 7: block cross-validated land-use maps (Experiment C, balanced sample).

(a) Logistic regression on the embedding over the study area. (b-d) Three 60 x 45 km windows with the OSM
reference, logistic regression on the embedding and gradient-boosted trees on the statistics.
Inputs   maps_transfer_label_scarcity.npz (grid positions), exp_c_predictions.npz, map_block_cv.npz,
         config.STATE_BOUNDARIES
Outputs  figure7_map_land_use.png (in config.FIG_DIR)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from pyproj import Transformer
from sklearn.metrics import f1_score
import config as C
import map_style as fm


def main():
    z = np.load(os.path.join(C.OUT_DIR, "maps_transfer_label_scarcity.npz"))
    Cz = np.load(os.path.join(C.OUT_DIR, "exp_c_predictions.npz"))
    B = np.load(os.path.join(C.OUT_DIR, "map_block_cv.npz"))
    cl = list(B["classes"])
    assert cl == list(Cz["classes"])
    F, MO = list(Cz["features"]), list(Cz["models"])
    pidx, py = Cz["pure_idx"], Cz["pure_y"]
    s8 = py != cl.index("Snow & Ice")
    labs8 = [k for k in range(len(cl)) if cl[k] != "Snow & Ice"]
    idx = np.arange(z["row"].size)
    pred, f1_cv = {}, {}
    for key, f, m, bk in (("emb", "emb", "logreg_tuned", "pred_lin_emb"),
                          ("stats", "desc24", "xgb_gpu", "pred_gbt_desc24")):
        oof = Cz["pure_oof"][F.index(f), MO.index(m)].astype(np.int16)
        f1_cv[key] = f1_score(py[s8], oof[s8], labels=labs8, average="macro")
        pred[key] = B[bk].astype(np.int16)
        assert pred[key].size == idx.size and np.array_equal(pred[key][pidx], oof)
    yref = B["y_dom"].astype(np.int16)
    epsg = int(z["crs_epsg"])
    st = fm.states_5070(epsg, ["Oregon", "Washington", "Idaho"])
    pal = [fm.CLASS_PAL[c] for c in cl]
    to = Transformer.from_crs(4326, epsg, always_xy=True)
    wins = []
    for name, lat, lon, towns in fm.LU_WINDOWS:
        cx, cy = to.transform(lon, lat)
        wins.append((name, (cx - fm.LU_WIN_KM[0] * 500, cy - fm.LU_WIN_KM[1] * 500,
                            cx + fm.LU_WIN_KM[0] * 500, cy + fm.LU_WIN_KM[1] * 500), towns))

    A, ext = fm.raster(z, idx, pred["emb"])
    px, py_ = 0.04 * (ext[1] - ext[0]), 0.04 * (ext[3] - ext[2])
    extp = [ext[0] - px, ext[1] + px, ext[2] - py_, ext[3] + py_]
    W, rw = 7.48, 3.2
    rh = rw * (extp[3] - extp[2]) / (extp[1] - extp[0])
    mL, gap, ww = 0.75, 0.07, 2.05
    wh = ww * fm.LU_WIN_KM[1] / fm.LU_WIN_KM[0]
    top, ttl, mid, hdr, rgap, bot = 0.06, 0.22, 0.14, 0.30, 0.07, 0.04
    H = top + ttl + rh + mid + hdr + 3 * wh + 2 * rgap + bot
    fig = plt.figure(figsize=(W, H))
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    ax0 = box(mL, H - top - ttl - rh, rw, rh)
    fm.show(ax0, A, ext, pal)
    fm.frame(ax0, extp, st, "(a) Predicted land use, linear model on the embedding")
    letters = "bcd"
    for (name, (x0, y0, x1, y1), _), L in zip(wins, letters):
        ax0.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=fm.INK, lw=0.8, zorder=6))
        ax0.annotate(L, (x0, y1), xytext=(-2, 2), textcoords="offset points", ha="right", va="bottom", fontsize=7,
                     color=fm.INK, zorder=7, bbox=dict(boxstyle="round,pad=0.12", fc=fm.SURF, ec="none", alpha=0.9))
    fm.legend(fig, [(c, fm.CLASS_PAL[c]) for c in cl], 1, title="Class, predicted or OSM reference",
              anchor=((mL + rw + 0.45) / W, (H - top - ttl - rh / 2) / H), loc="center left")

    rows = [("OSM reference\n(dominant class)", yref),
            (f"Linear model,\nembedding ({f1_cv['emb']:.2f})", pred["emb"]),
            (f"Gradient-boosted trees,\nstatistics ({f1_cv['stats']:.2f})", pred["stats"])]
    keep = yref >= 0
    ytop = H - top - ttl - rh - mid - hdr
    for r, (rlab, vals) in enumerate(rows):
        yb = ytop - (r + 1) * wh - r * rgap
        fig.text((mL - 0.06) / W, (yb + wh / 2) / H, rlab, rotation=90, ha="right", va="center",
                 fontsize=6.6, color=fm.INK, linespacing=1.2)
        for j, ((name, bnd, towns), L) in enumerate(zip(wins, letters)):
            ax = box(mL + j * (ww + gap), yb, ww, wh)
            A, e = fm.raster(z, idx[keep], vals[keep], bnd)
            fm.show(ax, A, e, pal)
            fm.frame(ax, e, None, f"({L}) {name}" if r == 0 else "")
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_edgecolor("#bdbcb7")
                s.set_linewidth(0.6)
            for t, lat, lon in towns:
                x, yy = to.transform(lon, lat)
                ax.plot(x, yy, marker="^", ms=4, mfc=fm.SURF, mec=fm.INK, mew=0.8, zorder=6)
                if r == 0:
                    ax.annotate(t, (x, yy), xytext=(4, 3), textcoords="offset points", fontsize=6.2, color=fm.INK,
                                zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc=fm.SURF, ec="none", alpha=0.85))
    fm.save(fig, "figure7_map_land_use.png")


if __name__ == "__main__":
    main()
