"""Experiment B: geographic transfer between Oregon and Idaho.

20 km blocks, 60 % used for training. In each state, ten draws of up to 150 pure grids per class from
its training blocks train every model; each model is scored on up to 120 pure grids per class from the
held-out blocks of its own state (training state) and from anywhere in the other state.
A second split, east and west of the Cascade crest (121.5 W), is also evaluated. It is not reported in
the paper, but it shares random streams with the bootstrap, so it is kept to reproduce the intervals.
Inputs   config.DATASET, config.TILE, config.GRID_STATES
Outputs  exp_b_metrics.csv, exp_b_cv_losses.csv, exp_b_predictions.npz (in config.OUT_DIR)
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pyproj import Transformer
from sklearn.metrics import f1_score, accuracy_score
import config as C
import dataset as D
import models as M

warnings.filterwarnings("ignore")

PURE = 0.70
BLOCK_KM = 20.0
TRAIN_BLOCK_FRAC = 0.60
SEED = D.SEED
CASCADE_LON = -121.5
A_NTRAIN, A_NTEST, N_REP = 100, 150, 10
B_NTRAIN, B_TESTCAP = 150, 120
A_CLASSES = ["Natural Vegetation", "Agricultural", "Natural Landform", "Residential",
             "Water & Wetlands", "Industrial & Resource", "Recreation & Leisure"]
B_CLASSES = A_CLASSES + ["Commercial & Retail"]
SPACES = ["emb", "spec1024", "desc24"]
MODELS = ["logreg", "xgboost", "logreg_tuned"]
CACHE = os.path.join(C.CACHE_DIR, "exp_b")


def main():
    t0 = time.time()
    ns = D.load_all()
    fr = ns["lulc_fr"]
    types = [str(t) for t in ns["lulc_ty"]]
    X = {"emb": ns["X_emb"], "spec1024": ns["X_spec"]}
    X["desc24"] = D.desc24_from_spec1024(ns["X_spec"])
    ok = (~np.isnan(X["emb"]).any(axis=1)) & ns["spec_ok"]

    bx = np.floor(ns["cx"] / (BLOCK_KM * 1000)).astype(np.int64)
    by = np.floor(ns["cy"] / (BLOCK_KM * 1000)).astype(np.int64)
    ub, inv = np.unique(bx * 100000 + by, return_inverse=True)
    rb = np.random.default_rng(SEED)
    is_tr_blk = np.zeros(len(ub), bool)
    is_tr_blk[rb.choice(len(ub), int(TRAIN_BLOCK_FRAC * len(ub)), replace=False)] = True
    cell_tr_blk = is_tr_blk[inv]

    # east and west of the Cascade crest
    to_ll = Transformer.from_crs(ns["crs_epsg"], 4326, always_xy=True)
    lon, _ = to_ll.transform(ns["cx"], ns["cy"])
    WEST = lon < CASCADE_LON
    region_of = {"West": WEST, "East": ~WEST}
    pool = {}
    for name in A_CLASSES:
        j = types.index(name)
        m = (fr[:, j] >= PURE) & ok
        for reg in ("West", "East"):
            rm = region_of[reg]
            pool[(name, reg, "train")] = np.where(m & rm & cell_tr_blk)[0]
            pool[(name, reg, "test")] = np.where(m & rm & ~cell_tr_blk)[0]
    rt = np.random.default_rng(SEED + 1)
    TESTS = {}
    for reg in ("West", "East"):
        idx, yy = [], []
        cap = min(A_NTEST, min(pool[(n, reg, "test")].size for n in A_CLASSES))
        for c, name in enumerate(A_CLASSES):
            p = pool[(name, reg, "test")]
            pick = p if p.size <= cap else rt.choice(p, cap, replace=False)
            idx.append(pick)
            yy.append(np.full(len(pick), c))
        TESTS[f"cascade_{reg}"] = (np.concatenate(idx), np.concatenate(yy), reg)
    draws = []
    for src, tgt in [("West", "East"), ("East", "West")]:
        cap_tr = min(A_NTRAIN, min(pool[(n, src, "train")].size for n in A_CLASSES))
        for rep in range(N_REP):
            rr = np.random.default_rng(SEED + 7919 * rep + len(src))
            tri, tryy = [], []
            for c, name in enumerate(A_CLASSES):
                p = pool[(name, src, "train")]
                tri.append(rr.choice(p, cap_tr, replace=False))
                tryy.append(np.full(cap_tr, c))
            draws.append(dict(test="cascade", src=src, tgt=tgt, rep=rep, K=len(A_CLASSES),
                              tri=np.concatenate(tri), y=np.concatenate(tryy),
                              sets={"in_domain": f"cascade_{src}", "out_domain": f"cascade_{tgt}"}))

    # Oregon and Idaho
    st = D.grid_states()
    P_ = {}
    for name in B_CLASSES:
        j = types.index(name)
        m = (fr[:, j] >= PURE) & ok
        for S in ("Oregon", "Idaho"):
            sm = m & (st == S)
            P_[(name, S, "train")] = np.where(sm & cell_tr_blk)[0]
            P_[(name, S, "test")] = np.where(sm & ~cell_tr_blk)[0]
            P_[(name, S, "all")] = np.where(sm)[0]
    rt = np.random.default_rng(SEED + 1)

    def build_test(S, which):
        idx, yy = [], []
        for c, name in enumerate(B_CLASSES):
            p = P_[(name, S, which)]
            if p.size == 0:
                continue
            k = min(B_TESTCAP, p.size)
            idx.append(rt.choice(p, k, replace=False))
            yy.append(np.full(k, c))
        return np.concatenate(idx), np.concatenate(yy)

    for S in ("Oregon", "Idaho"):
        a, b = build_test(S, "test")
        TESTS[f"state_{S}_in"] = (a, b, S)
        a, b = build_test(S, "all")
        TESTS[f"state_{S}_out"] = (a, b, S)
    for src, tgt in [("Oregon", "Idaho"), ("Idaho", "Oregon")]:
        for rep in range(N_REP):
            rr = np.random.default_rng(SEED + 9173 * rep + len(src))
            tri, tryy = [], []
            for c, name in enumerate(B_CLASSES):
                p = P_[(name, src, "train")]
                if p.size == 0:
                    continue
                k = min(B_NTRAIN, p.size)
                tri.append(rr.choice(p, k, replace=False))
                tryy.append(np.full(k, c))
            draws.append(dict(test="state", src=src, tgt=tgt, rep=rep, K=len(B_CLASSES),
                              tri=np.concatenate(tri), y=np.concatenate(tryy),
                              sets={"in_domain": f"state_{src}_in", "out_domain": f"state_{tgt}_out"}))
    for k, (a, b, r) in TESTS.items():
        print(f"  test set {k:<18} {len(a):>5} grids in {len(np.unique(inv[a])):>3} blocks")

    paths = {sp: D.memmap_file(f"features_{sp}", X[sp]) for sp in SPACES}
    pred = [[[{} for _ in MODELS] for _ in SPACES] for _ in draws]

    os.makedirs(CACHE, exist_ok=True)
    tag = [f"{d['test']}_{d['src']}_r{d['rep']}" for d in draws]
    for di, d in enumerate(draws):
        for si, sp in enumerate(SPACES):
            f = os.path.join(CACHE, f"xgb_{tag[di]}_{sp}.npz")
            if os.path.exists(f):
                z = np.load(f)
                for kind in d["sets"]:
                    pred[di][si][1][kind] = z[kind]
                continue
            m = M.make_xgb()
            m.fit(X[sp][d["tri"]], d["y"])
            for kind, ts in d["sets"].items():
                pred[di][si][1][kind] = m.predict(X[sp][TESTS[ts][0]]).astype(np.int16)
            np.savez(f, **pred[di][si][1])
    print(f"gradient-boosted trees done ({time.time() - t0:.0f}s)")

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["JOBLIB_TEMP_FOLDER"] = C.WORK_DIR
    folds = [M.inner_folds(d["y"], inv[d["tri"]]) for d in draws]
    jobs, keys, cost = [], [], []
    for di, d in enumerate(draws):
        ev = [TESTS[d["sets"]["in_domain"]][0], TESTS[d["sets"]["out_domain"]][0]]
        for si, sp in enumerate(SPACES):
            dim = X[sp].shape[1]
            jobs.append(delayed(M.task_fit_predict_cached)(CACHE, f"{tag[di]}_{sp}_default", paths[sp], d["tri"],
                                                           d["y"], ev, 1.0, "ovr", d["K"]))
            keys.append(("default", di, si, 1.0, None))
            cost.append(M.expected_cost(len(d["y"]), dim, 1.0, 1))
            for Cv in M.C_GRID:
                for fi, (a, b) in enumerate(folds[di]):
                    jobs.append(delayed(M.task_fold_loss_cached)(CACHE, f"{tag[di]}_{sp}_C{Cv:g}_f{fi}", paths[sp],
                                                                 d["tri"], d["y"], a, b, Cv, "ovr", d["K"]))
                    keys.append(("cv", di, si, Cv, fi))
                    cost.append(M.expected_cost(len(d["y"]) * 2 / 3, dim, Cv, 1))
    order = np.argsort(cost)[::-1]
    res = Parallel(n_jobs=C.N_JOBS, backend="loky", verbose=5)(jobs[i] for i in order)
    fl = {}
    for i, r in zip(order, res):
        kind, di, si, Cv, fi = keys[i]
        if kind == "default":
            pred[di][si][0]["in_domain"] = r[0].argmax(1).astype(np.int16)
            pred[di][si][0]["out_domain"] = r[1].argmax(1).astype(np.int16)
        else:
            fl.setdefault((di, si, Cv), {})[fi] = r
    loss = {k: float(np.mean([v[f] for f in sorted(v)])) for k, v in fl.items()}
    Cstar = np.zeros((len(draws), len(SPACES)))
    jobs, keys = [], []
    for di, d in enumerate(draws):
        ev = [TESTS[d["sets"]["in_domain"]][0], TESTS[d["sets"]["out_domain"]][0]]
        for si, sp in enumerate(SPACES):
            Cstar[di, si] = M.choose_C({Cv: loss[(di, si, Cv)] for Cv in M.C_GRID})
            if Cstar[di, si] == 1.0:
                pred[di][si][2] = dict(pred[di][si][0])
            else:
                jobs.append(delayed(M.task_fit_predict_cached)(CACHE, f"{tag[di]}_{sp}_tuned_C{Cstar[di, si]:g}",
                                                               paths[sp], d["tri"], d["y"], ev, Cstar[di, si], "ovr",
                                                               d["K"]))
                keys.append((di, si))
    res = Parallel(n_jobs=C.N_JOBS, backend="loky", verbose=1)(jobs)
    for (di, si), r in zip(keys, res):
        pred[di][si][2]["in_domain"] = r[0].argmax(1).astype(np.int16)
        pred[di][si][2]["out_domain"] = r[1].argmax(1).astype(np.int16)
    print(f"logistic regression done ({time.time() - t0:.0f}s)")

    rows = []
    for di, d in enumerate(draws):
        for si, sp in enumerate(SPACES):
            for mi, mo in enumerate(MODELS):
                for kind, ts in d["sets"].items():
                    ty = TESTS[ts][1]
                    yp = pred[di][si][mi][kind]
                    rows.append(dict(test=d["test"], src=d["src"], tgt=d["tgt"], kind=kind, rep=d["rep"],
                                     space=sp, model=mo,
                                     C=(1.0 if mo == "logreg" else Cstar[di, si] if mo == "logreg_tuned" else np.nan),
                                     macro_f1=f1_score(ty, yp, average="macro", zero_division=0),
                                     accuracy=accuracy_score(ty, yp)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.OUT_DIR, "exp_b_metrics.csv"), index=False)
    cv = pd.DataFrame([dict(test=draws[di]["test"], src=draws[di]["src"], rep=draws[di]["rep"], space=SPACES[si],
                            C=Cv, val_logloss=v, chosen=(Cv == Cstar[di, si])) for (di, si, Cv), v in loss.items()])
    cv.sort_values(["test", "src", "rep", "space", "C"]).to_csv(os.path.join(C.OUT_DIR, "exp_b_cv_losses.csv"),
                                                                 index=False)
    out = dict(spaces=np.array(SPACES), models=np.array(MODELS), Cstar=Cstar,
               draw_test=np.array([d["test"] for d in draws]), draw_src=np.array([d["src"] for d in draws]),
               draw_tgt=np.array([d["tgt"] for d in draws]), draw_rep=np.array([d["rep"] for d in draws]),
               draw_in=np.array([d["sets"]["in_domain"] for d in draws]),
               draw_out=np.array([d["sets"]["out_domain"] for d in draws]))
    for k, (a, b, r) in TESTS.items():
        out[f"set_{k}_idx"] = a
        out[f"set_{k}_y"] = b
        out[f"set_{k}_block"] = inv[a]
        out[f"set_{k}_region"] = np.array(r)
    for di in range(len(draws)):
        for kind in ("in_domain", "out_domain"):
            out[f"pred_{di}_{kind}"] = np.stack([np.stack([pred[di][si][mi][kind] for mi in range(len(MODELS))])
                                                 for si in range(len(SPACES))]).astype(np.int16)
    np.savez_compressed(os.path.join(C.OUT_DIR, "exp_b_predictions.npz"), **out)
    g = df[df.test == "state"].groupby(["model", "space", "kind"]).macro_f1.mean().unstack("kind")
    g["retention"] = g["out_domain"] / g["in_domain"]
    print("\nOregon-Idaho, mean macro-F1 and retention")
    print(g.round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
