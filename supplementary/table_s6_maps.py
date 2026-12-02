"""Supplementary Table S6: quantitative evaluation of the maps.

(a) Transfer maps: per-class share of correct predictions, accuracy, macro-F1 and lead shares; west and east
    of the Cascade crest (121.5 W) in Oregon.
(b) Map from 80 labels: per-class share of correct predictions in the Portland-Salem window.
(c) Block cross-validated maps: share of grids on which logistic regression and gradient-boosted trees disagree,
    and accuracy on the pure grids outside the Experiment C sample.
(d) Block cross-validated maps: accuracy on pure grids and neighbor agreement, over the study area and in the
    three 60 x 45 km windows. Neighbor agreement of a grid is the share of its eight neighbors with the same
    mapped class, counting only neighbors whose reference class is in the class set; it is averaged over grids
    whose own reference class is in the class set and that have at least three such neighbors.
Inputs   maps_transfer_label_scarcity.npz, maps_transfer_label_scarcity_summary.csv, map_block_cv.npz,
         config.GRID_STATES
Outputs  table_s6_maps.md (in config.OUT_DIR)
"""
import os
import numpy as np
import pandas as pd
from pyproj import Transformer
from common import C, Report
import dataset as D
import map_style as fm

say = Report("table_s6_maps.md")
CASCADE_LON = -121.5


def grid_xy(z):
    ox, oy = fm.grid_geo(z)
    return ox + (z["col"] + 0.5) * fm.CELL, oy - (z["row"] + 0.5) * fm.CELL


def neighbor_agreement(row, col, mapped, ref):
    """Per-grid neighbor agreement (NaN where fewer than three eligible neighbors or ineligible grid)."""
    row, col = row.astype(np.int64), col.astype(np.int64)
    n = len(ref)
    pos = -np.ones((row.max() + 2, col.max() + 2), np.int64)
    pos[row, col] = np.arange(n)
    elig = ref >= 0
    same, cnt = np.zeros(n), np.zeros(n)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r2, c2 = row + dr, col + dc
            ok = (r2 >= 0) & (c2 >= 0)
            j = np.full(n, -1)
            j[ok] = pos[r2[ok], c2[ok]]
            has = j >= 0
            has[has] &= elig[j[has]]
            cnt += has
            same[has] += mapped[j[has]] == mapped[has]
    keep = (cnt >= 3) & elig
    return np.where(keep, same / np.maximum(cnt, 1), np.nan)


def panel_a(z, S, lon):
    say("(a) Transfer maps: share of correct predictions per reference class, mean over the ten models\n")
    keys = [("transfer_Idaho_to_Oregon", "Oregon, models trained in Idaho"),
            ("transfer_Oregon_to_Idaho", "Idaho, models trained in Oregon")]
    cl = list(z[f"{keys[0][0]}_classes"])
    d = {}
    for key, _ in keys:
        y, s = z[f"{key}_y"].astype(int), z[f"{key}_scored"]
        d[key] = (y, s, z[f"{key}_pred_emb"].astype(int), z[f"{key}_pred_stats"].astype(int), z[f"{key}_outcome"])
    y0, s0 = d[keys[0][0]][:2]
    order = np.argsort([-(y0[s0] == c).sum() for c in range(len(cl))], kind="stable")
    rows = []
    for c in order:
        row = [cl[c]]
        for key, _ in keys:
            y, s, PE, PS, _ = d[key]
            m = s & (y == c)
            row += [f"{int(m.sum()):,}", f"{np.mean(PE[:, m] == c):.3f}", f"{np.mean(PS[:, m] == c):.3f}"]
        rows.append(row)
    for lab, col in (("Accuracy, all grids", "accuracy_mean"), ("Macro-F1", "macro_f1_mean")):
        row = [lab]
        for key, _ in keys:
            r = S[(S["map"] == "transfer") & (S["direction"] == key)].set_index("representation")
            row += [f"{int(d[key][1].sum()):,}" if lab.startswith("Acc") else "",
                    f"{r.loc['emb', col]:.2f}", f"{r.loc['desc24', col]:.2f}"]
        rows.append(row)
    row_lead, row_neither = ["Grids where one representation leads"], ["Neither leads, mostly correct / incorrect"]
    for key, _ in keys:
        sh = fm.shares(d[key][4], d[key][1])
        row_lead += ["", f"{sh[0]:.0%}", f"{sh[1]:.0%}"]
        row_neither += ["", f"{sh[2]:.0%} / {sh[3]:.0%}", ""]
    rows += [row_lead, row_neither]
    hdr = ["True class"] + [f"{t}: {h}" for _, t in keys for h in ("grids", "embedding", "statistics")]
    say.table(hdr, rows)

    key = keys[0][0]
    y, s, PE, PS, oc = d[key]
    west = lon[z[f"{key}_idx"]] < CASCADE_LON
    for name, m in (("west of the Cascade crest", s & west), ("east of the Cascade crest", s & ~west)):
        say(f"Oregon {name}: {int(m.sum()):,} grids; accuracy embedding {np.mean(PE[:, m] == y[m]):.2f}, "
            f"statistics {np.mean(PS[:, m] == y[m]):.2f}; embedding leads on {np.mean(oc[m] == 0):.0%}, "
            f"statistics on {np.mean(oc[m] == 1):.0%}")
    nv = cl.index("Natural Vegetation")
    m = s & (y == nv)
    for name, P in (("embedding", PE), ("statistics", PS)):
        wrong = P[:, m][P[:, m] != nv]
        say(f"Oregon, most frequent incorrect prediction for Natural Vegetation ({name}): "
            f"{cl[int(np.bincount(wrong).argmax())]}")
    say()


def panel_b(z):
    say("(b) Map from 80 labels: share of correct predictions per reference class, mean over the ten draws\n")
    y, s = z["scarcity_y"].astype(int), z["scarcity_scored"]
    PL, PG = z["scarcity_pred_lin_emb"].astype(int), z["scarcity_pred_gbt_stats"].astype(int)
    cl = list(z["scarcity_classes"])
    rows = []
    for c in np.argsort([-(y[s] == k).sum() for k in range(len(cl))], kind="stable"):
        m = s & (y == c)
        if m.sum():
            rows.append([cl[c], f"{int(m.sum()):,}", f"{np.mean(PL[:, m] == c):.3f}", f"{np.mean(PG[:, m] == c):.3f}"])
    rows.append(["All", f"{int(s.sum()):,}", f"{np.mean(PL[:, s] == y[s]):.2f}", f"{np.mean(PG[:, s] == y[s]):.2f}"])
    say.table(["True class", "Grids", "Logistic regression, embedding", "GBT, statistics"], rows)
    Cs = pd.Series(np.round(z["scarcity_Cstar"], 4)).value_counts()
    fl, fg = z["scarcity_f1_lin"], z["scarcity_f1_gbt"]
    say("Selected C: " + ", ".join(f"{c:g} in {n} draws" for c, n in Cs.items()))
    say(f"Macro-F1 range: logistic regression, embedding {fl.min():.3f} to {fl.max():.3f}; "
        f"GBT, statistics {fg.min():.3f} to {fg.max():.3f}; logistic regression higher in {int((fl > fg).sum())} "
        f"of {len(fl)} draws\n")


def panels_cd(z, B, state):
    y, sc = B["y_dom"].astype(int), B["scored"]
    out = np.ones(len(y), bool)
    out[B["sample_idx"]] = False
    s = sc & out
    say(f"(c) Disagreement between logistic regression and GBT; accuracy on the {int(s.sum()):,} pure grids "
        "outside the Experiment C sample\n")
    regions = [("Oregon, west", B["oregon_west"]), ("Oregon, east", B["oregon_east"]),
               ("Washington", state == "Washington"), ("Idaho", state == "Idaho")]
    rows = []
    for f, name in (("emb", "Embedding"), ("desc24", "Statistics"), ("spec1024", "Tile")):
        dis = B[f"pred_lin_{f}"] != B[f"pred_gbt_{f}"]
        rows.append([name, f"{dis.mean():.1%}"] + [f"{dis[m].mean():.0%}" for _, m in regions] +
                    [f"{np.mean(B[f'pred_{k}_{f}'][s] == y[s]):.3f}" for k in ("lin", "gbt")])
    say.table(["Representation", f"All {len(y):,} grids"] + [n for n, _ in regions] +
              ["Accuracy, logistic regression", "Accuracy, GBT"], rows)
    say(f"Grids in blocks without sampled grids: {int((~B['in_sample_block']).sum()):,}\n")

    maps = {"OSM reference": y, "Logistic regression, embedding": B["pred_lin_emb"].astype(int),
            "GBT, statistics": B["pred_gbt_desc24"].astype(int)}
    agree = {k: neighbor_agreement(z["row"], z["col"], v, y) for k, v in maps.items()}
    x, yy = grid_xy(z)
    to = Transformer.from_crs(4326, int(z["crs_epsg"]), always_xy=True)
    areas = [("Study area", np.ones(len(y), bool))]
    for name, lat, lon, _ in fm.LU_WINDOWS:
        cx, cy = to.transform(lon, lat)
        hx, hy = fm.LU_WIN_KM[0] * 500, fm.LU_WIN_KM[1] * 500
        areas.append((name.split(",")[0], (x >= cx - hx) & (x <= cx + hx) & (yy >= cy - hy) & (yy <= cy + hy)))
    say("(d) Accuracy on pure grids and neighbor agreement of the block cross-validated maps\n")
    rows = []
    for name, w in areas:
        m = w & sc
        rows.append([name, f"{int(m.sum()):,}"] +
                    [f"{np.mean(maps[k][m] == y[m]):.3f}" for k in list(maps)[1:]] +
                    [f"{np.nanmean(agree[k][w]):.3f}" for k in maps])
    say.table(["Area", "Pure grids", "Accuracy, LR embedding", "Accuracy, GBT statistics",
               "Agreement, OSM reference", "Agreement, LR embedding", "Agreement, GBT statistics"], rows)
    say(f"Grids with at least three eligible neighbors: {int(np.isfinite(agree['OSM reference']).sum()):,}\n")


def main():
    z = np.load(os.path.join(C.OUT_DIR, "maps_transfer_label_scarcity.npz"))
    S = pd.read_csv(os.path.join(C.OUT_DIR, "maps_transfer_label_scarcity_summary.csv"))
    B = np.load(os.path.join(C.OUT_DIR, "map_block_cv.npz"))
    x, yy = grid_xy(z)
    lon = Transformer.from_crs(int(z["crs_epsg"]), 4326, always_xy=True).transform(x, yy)[0]
    say("## Table S6. Quantitative evaluation of the maps\n")
    panel_a(z, S, lon)
    panel_b(z)
    panels_cd(z, B, D.grid_states())
    say.write()


if __name__ == "__main__":
    main()
