"""Predictions for the transfer maps (Experiment B) and the map from 80 labels (Experiment A protocol).

Transfer maps     For each direction between Oregon and Idaho, the ten gradient-boosted models of Experiment B
                  are refitted with the same training draws and seeds and applied to every labeled grid of the
                  other state, for the embedding and the 24 statistics. The refitted models must reproduce the
                  out-of-state predictions saved by 09_experiment_b.py exactly.
Map from 80 labels  A 112 x 77 km window around Portland and Salem, Oregon. Each of ten draws takes ten pure
                  grids per class (eight classes) from outside the window and a 20 km buffer around it, and fits
                  logistic regression on the embedding (C tuned by blocked cross-validation within the draw)
                  and gradient-boosted trees on the statistics.
A grid is scored when its dominant class is in the class set and covers at least 70 % of the grid.
Inputs   config.DATASET, config.TILE, config.GRID_STATES, exp_b_predictions.npz
Outputs  maps_transfer_label_scarcity.npz, maps_transfer_label_scarcity_summary.csv (in config.OUT_DIR)
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.metrics import f1_score
import config as C
import dataset as D
import models as M

warnings.filterwarnings("ignore")

SEED = D.SEED
PURE = 0.70
CLASSES = ["Natural Vegetation", "Agricultural", "Natural Landform", "Residential", "Water & Wetlands",
           "Industrial & Resource", "Recreation & Leisure", "Commercial & Retail"]
DIRECTIONS = [("Idaho", "Oregon"), ("Oregon", "Idaho")]
WINDOW_LONLAT = (-123.35, 44.80, -122.25, 45.75)
BUFFER_M = 20_000.0
N_REP = 10
N_TRAIN_B = 150
SPACES_B = ["emb", "spec1024", "desc24"]
OUTCOMES = ["embedding_better", "statistics_better", "neither_mostly_right", "neither_mostly_wrong"]
OUT = os.path.join(C.OUT_DIR, "maps_transfer_label_scarcity.npz")


def local_labels(fr, types, classes):
    """Dominant class in the local class order (-1 outside the class set) and whether the grid is scored."""
    dom = fr.argmax(1)
    domf = fr.max(1)
    loc = -np.ones(fr.shape[1], np.int16)
    for c, name in enumerate(classes):
        loc[types.index(name)] = c
    y = loc[dom]
    return y, (y >= 0) & (domf >= PURE)


def outcome(right_a, right_b, margin=3):
    """0: A right in at least `margin` more models, 1: B likewise, 2: neither, mostly right, 3: neither, mostly wrong."""
    d = right_a - right_b
    mean = (right_a + right_b) / 2.0
    return np.where(d >= margin, 0, np.where(d <= -margin, 1, np.where(mean >= 5, 2, 3))).astype(np.int8)


def macro_f1(y, p, labels):
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)


def main():
    t0 = time.time()
    ns = D.load_all()
    fr = ns["lulc_fr"]
    types = [str(t) for t in ns["lulc_ty"]]
    X = {"emb": ns["X_emb"], "desc24": D.desc24_from_spec1024(ns["X_spec"])}
    ok = (~np.isnan(X["emb"]).any(axis=1)) & ns["spec_ok"]
    cx, cy = ns["cx"], ns["cy"]
    bx = np.floor(cx / 20000.0).astype(np.int64)
    by = np.floor(cy / 20000.0).astype(np.int64)
    ub, inv = np.unique(bx * 100000 + by, return_inverse=True)
    out = dict(row=ns["row"].astype(np.int32), col=ns["col"].astype(np.int32),
               transform=np.asarray(ns["transform"]), crs_epsg=ns["crs_epsg"])
    summary = []

    # transfer maps
    rb = np.random.default_rng(SEED)
    is_tr_blk = np.zeros(len(ub), bool)
    is_tr_blk[rb.choice(len(ub), int(0.60 * len(ub)), replace=False)] = True
    cell_tr_blk = is_tr_blk[inv]
    st = D.grid_states()
    region = {"Oregon": st == "Oregon", "Idaho": st == "Idaho"}
    zB = np.load(os.path.join(C.OUT_DIR, "exp_b_predictions.npz"))
    dt, ds, dr = zB["draw_test"], zB["draw_src"], zB["draw_rep"]
    yT, scT = local_labels(fr, types, CLASSES)
    for src, tgt in DIRECTIONS:
        key = f"transfer_{src}_to_{tgt}"
        pools = {n: np.where((fr[:, types.index(n)] >= PURE) & ok & region[src] & cell_tr_blk)[0] for n in CLASSES}
        disp = np.where(region[tgt] & ok)[0]
        test_idx = zB[f"set_state_{tgt}_out_idx"]
        pos = np.searchsorted(disp, test_idx)
        assert np.array_equal(disp[pos], test_idx)
        pred = {sp: np.zeros((N_REP, len(disp)), np.int8) for sp in ("emb", "desc24")}
        for rep in range(N_REP):
            rr = np.random.default_rng(SEED + 9173 * rep + len(src))
            parts = [(rr.choice(pools[n], min(N_TRAIN_B, pools[n].size), replace=False), c)
                     for c, n in enumerate(CLASSES) if pools[n].size]
            tri = np.concatenate([a for a, _ in parts])
            ytr = np.concatenate([np.full(len(a), c) for a, c in parts])
            di = int(np.where((dt == "state") & (ds == src) & (dr == rep))[0][0])
            ref = zB[f"pred_{di}_out_domain"]
            for sp in ("emb", "desc24"):
                m = M.make_xgb()
                m.fit(X[sp][tri], ytr)
                pred[sp][rep] = m.predict(X[sp][disp]).astype(np.int8)
                assert np.array_equal(pred[sp][rep][pos], ref[SPACES_B.index(sp), 1]), \
                    f"{key}, draw {rep}, {sp}: refitted model does not reproduce Experiment B"
        s, y = scT[disp], yT[disp]
        oc = outcome((pred["emb"] == y[None]).sum(0), (pred["desc24"] == y[None]).sum(0))
        print(f"{key}: 10 models x 2 representations reproduce Experiment B; {len(disp):,} grids, "
              f"{int(s.sum()):,} scored ({time.time() - t0:.0f}s)")
        for sp in ("emb", "desc24"):
            f1s = [macro_f1(y[s], pred[sp][r][s], range(len(CLASSES))) for r in range(N_REP)]
            acc = [float(np.mean(pred[sp][r][s] == y[s])) for r in range(N_REP)]
            summary.append(dict(map="transfer", direction=key, representation=sp, model="GBT",
                                grids_scored=int(s.sum()), macro_f1_mean=np.mean(f1s), accuracy_mean=np.mean(acc),
                                **{f"share_{n}": float(np.mean(oc[s] == k)) for k, n in enumerate(OUTCOMES)}))
        out.update({f"{key}_idx": disp.astype(np.int32), f"{key}_y": y, f"{key}_scored": s,
                    f"{key}_pred_emb": pred["emb"], f"{key}_pred_stats": pred["desc24"],
                    f"{key}_outcome": oc, f"{key}_classes": np.array(CLASSES)})

    # map from 80 labels
    to5070 = Transformer.from_crs(4326, ns["crs_epsg"], always_xy=True)
    x0, y0 = to5070.transform(WINDOW_LONLAT[0], WINDOW_LONLAT[1])
    x1, y1 = to5070.transform(WINDOW_LONLAT[2], WINDOW_LONLAT[3])
    xs, ys = sorted([x0, x1]), sorted([y0, y1])
    inwin = (cx >= xs[0]) & (cx <= xs[1]) & (cy >= ys[0]) & (cy <= ys[1])
    inbuf = ((cx >= xs[0] - BUFFER_M) & (cx <= xs[1] + BUFFER_M) &
             (cy >= ys[0] - BUFFER_M) & (cy <= ys[1] + BUFFER_M))
    yW, scW = local_labels(fr, types, CLASSES)
    dispW = np.where(inwin & ok)[0]
    poolsW = {name: np.where((fr[:, types.index(name)] >= PURE) & ok & ~inbuf)[0] for name in CLASSES}
    emb_path = D.memmap_file("features_emb", X["emb"])
    predW = {"lin_emb": np.zeros((N_REP, len(dispW)), np.int8), "gbt_stats": np.zeros((N_REP, len(dispW)), np.int8)}
    Cstar = np.zeros(N_REP)
    for rep in range(N_REP):
        rr = np.random.default_rng(SEED + 50000 + rep)
        tri = np.concatenate([rr.choice(poolsW[n], 10, replace=False) for n in CLASSES])
        ytr = np.repeat(np.arange(len(CLASSES)), 10)
        folds = M.inner_folds(ytr, inv[tri])
        loss = {Cv: M.task_inner_cv(emb_path, tri, ytr, folds, Cv, "ovr", len(CLASSES)) for Cv in M.C_GRID}
        Cstar[rep] = M.choose_C(loss)
        lin = M.make_lr("ovr", Cstar[rep]).fit(X["emb"][tri], ytr)
        predW["lin_emb"][rep] = lin.predict(X["emb"][dispW]).astype(np.int8)
        g = M.make_xgb()
        g.fit(X["desc24"][tri], ytr)
        predW["gbt_stats"][rep] = g.predict(X["desc24"][dispW]).astype(np.int8)
    s = scW[dispW]
    yw = yW[dispW][s]
    labs = sorted(set(yw.tolist()))
    f1 = {k: np.array([macro_f1(yw, predW[k][r][s], labs) for r in range(N_REP)]) for k in predW}
    diff = f1["lin_emb"] - f1["gbt_stats"]
    typical = int(np.argsort(diff)[(N_REP - 1) // 2])
    print(f"map from 80 labels: window {(xs[1] - xs[0]) / 1e3:.0f} x {(ys[1] - ys[0]) / 1e3:.0f} km, "
          f"{len(dispW):,} grids, {int(s.sum()):,} scored; selected C {np.round(Cstar, 5).tolist()}; "
          f"median draw {typical} ({time.time() - t0:.0f}s)")
    for k, lab in (("lin_emb", "logistic regression, tuned"), ("gbt_stats", "GBT")):
        acc = [float(np.mean(predW[k][r][s] == yw)) for r in range(N_REP)]
        summary.append(dict(map="label_scarcity", representation="emb" if k == "lin_emb" else "desc24", model=lab,
                            grids_scored=int(s.sum()), macro_f1_mean=f1[k].mean(), accuracy_mean=np.mean(acc),
                            macro_f1_median_draw=f1[k][typical],
                            draws_ahead=int((diff > 0).sum()) if k == "lin_emb" else np.nan))
    oc = outcome((predW["lin_emb"] == yW[dispW][None]).sum(0), (predW["gbt_stats"] == yW[dispW][None]).sum(0))
    out.update(scarcity_idx=dispW.astype(np.int32), scarcity_y=yW[dispW], scarcity_scored=s,
               scarcity_pred_lin_emb=predW["lin_emb"], scarcity_pred_gbt_stats=predW["gbt_stats"],
               scarcity_outcome=oc, scarcity_Cstar=Cstar, scarcity_median_draw=typical,
               scarcity_f1_lin=f1["lin_emb"], scarcity_f1_gbt=f1["gbt_stats"],
               scarcity_window=np.array([xs[0], ys[0], xs[1], ys[1]]), scarcity_classes=np.array(CLASSES),
               scarcity_labels_present=np.array(labs))

    np.savez_compressed(OUT, **out)
    pd.DataFrame(summary).to_csv(os.path.join(C.OUT_DIR, "maps_transfer_label_scarcity_summary.csv"), index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))
    print(f"-> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
