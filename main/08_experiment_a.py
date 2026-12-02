"""Experiment A: label efficiency.

20 km blocks; 30 % of blocks hold the fixed test set (up to 300 pure grids per class); training draws of
10, 30, 100, 300 and 1,000 pure grids per class (10, 10, 8, 5 and 3 draws) from the other blocks.
Each draw trains logistic regression (default C = 1 and tuned C) and gradient-boosted trees on the
embedding, the tile and the 24 statistics, and scores the test set.
Inputs   config.DATASET, config.TILE
Outputs  exp_a_metrics.csv, exp_a_cv_losses.csv, exp_a_predictions.npz (in config.OUT_DIR)
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
import config as C
import dataset as D
import models as M

warnings.filterwarnings("ignore")

PURE = 0.70
BLOCK_KM = 20.0
TEST_FRAC = 0.30
SEED = D.SEED
N_GRID = [10, 30, 100, 300, 1000]
REPS = {10: 10, 30: 10, 100: 8, 300: 5, 1000: 3}
TEST_CAP = 300
CLASSES = ["Natural Vegetation", "Agricultural", "Natural Landform", "Residential", "Water & Wetlands",
           "Industrial & Resource", "Recreation & Leisure", "Commercial & Retail"]
SPACES = ["emb", "spec1024", "desc24"]
MODELS = ["logreg", "xgboost", "logreg_tuned"]
CACHE = os.path.join(C.CACHE_DIR, "exp_a")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def metrics(y, P, K):
    yp = P.argmax(1)
    try:
        auc = roc_auc_score(y, P, multi_class="ovr", average="macro", labels=np.arange(K))
    except Exception:
        auc = np.nan
    return auc, f1_score(y, yp, average="macro", zero_division=0), accuracy_score(y, yp)


def parallel(jobs, verbose):
    """Logistic jobs on single-threaded workers; the main process keeps its own thread settings."""
    old = {v: os.environ.get(v) for v in THREAD_VARS}
    for v in THREAD_VARS:
        os.environ[v] = "1"
    try:
        return Parallel(n_jobs=C.N_JOBS, backend="loky", verbose=verbose)(jobs)
    finally:
        for v, x in old.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x


def design(classes, fr, types, ok, cell_is_test, inv):
    """Fixed test set and the training draws."""
    pools_tr = {}
    rt = np.random.default_rng(SEED + 1)
    te_idx, te_y = [], []
    for c, name in enumerate(classes):
        j = types.index(name)
        m = (fr[:, j] >= PURE) & ok
        pools_tr[name] = np.where(m & ~cell_is_test)[0]
        p = np.where(m & cell_is_test)[0]
        pick = p if p.size <= TEST_CAP else rt.choice(p, TEST_CAP, replace=False)
        te_idx.append(pick)
        te_y.append(np.full(len(pick), c))
    te_idx = np.concatenate(te_idx)
    te_y = np.concatenate(te_y)
    draws = []
    for N in N_GRID:
        used = sum(min(N, pools_tr[n].size) for n in classes)
        for rep in range(REPS[N]):
            rr = np.random.default_rng(SEED + 1000 * N + rep)
            tri, tryy = [], []
            for c, name in enumerate(classes):
                p = pools_tr[name]
                k = min(N, p.size)
                tri.append(rr.choice(p, k, replace=False))
                tryy.append(np.full(k, c))
            draws.append(dict(N=N, used=used, rep=rep, tri=np.concatenate(tri), y=np.concatenate(tryy)))
    print(f"test set {len(te_y):,} grids in {len(np.unique(inv[te_idx]))} blocks; {len(draws)} draws")
    return te_idx, te_y, draws


def fit_all(X, paths, inv, te_idx, draws, K, cache, t0):
    """Gradient-boosted trees, default logistic regression and the tuned logistic regression for every draw."""
    P = np.full((len(draws), len(SPACES), len(MODELS), len(te_idx), K), np.nan)
    os.makedirs(cache, exist_ok=True)
    for di, d in enumerate(draws):
        for si, sp in enumerate(SPACES):
            f = os.path.join(cache, f"xgb_N{d['N']}r{d['rep']}_{sp}.npy")
            if os.path.exists(f):
                P[di, si, 1] = np.load(f)
                continue
            m = M.make_xgb()
            m.fit(X[sp][d["tri"]], d["y"])
            P[di, si, 1] = M.full_proba(m, X[sp][te_idx], K)
            np.save(f, P[di, si, 1])
    print(f"gradient-boosted trees done ({time.time() - t0:.0f}s)")

    folds = [M.inner_folds(d["y"], inv[d["tri"]]) for d in draws]
    tag = [f"N{d['N']}r{d['rep']}" for d in draws]
    jobs, keys, cost = [], [], []
    for di, d in enumerate(draws):
        for si, sp in enumerate(SPACES):
            dim = X[sp].shape[1]
            jobs.append(delayed(M.task_fit_predict_cached)(cache, f"{tag[di]}_{sp}_default", paths[sp], d["tri"],
                                                           d["y"], [te_idx], 1.0, "ovr", K))
            keys.append(("default", di, si, 1.0, None))
            cost.append(M.expected_cost(len(d["y"]), dim, 1.0, 1))
            for Cv in M.C_GRID:
                for fi, (a, b) in enumerate(folds[di]):
                    jobs.append(delayed(M.task_fold_loss_cached)(cache, f"{tag[di]}_{sp}_C{Cv:g}_f{fi}", paths[sp],
                                                                 d["tri"], d["y"], a, b, Cv, "ovr", K))
                    keys.append(("cv", di, si, Cv, fi))
                    cost.append(M.expected_cost(len(d["y"]) * 2 / 3, dim, Cv, 1))
    order = np.argsort(cost)[::-1]
    res = parallel([jobs[i] for i in order], 2)
    fl = {}
    for i, r in zip(order, res):
        kind, di, si, Cv, fi = keys[i]
        if kind == "default":
            P[di, si, 0] = r[0]
        else:
            fl.setdefault((di, si, Cv), {})[fi] = r
    loss = {k: float(np.mean([v[f] for f in sorted(v)])) for k, v in fl.items()}
    Cstar = np.full((len(draws), len(SPACES)), np.nan)
    jobs, keys = [], []
    for di, d in enumerate(draws):
        for si, sp in enumerate(SPACES):
            Cstar[di, si] = M.choose_C({Cv: loss[(di, si, Cv)] for Cv in M.C_GRID})
            if Cstar[di, si] == 1.0:
                P[di, si, 2] = P[di, si, 0]
            else:
                jobs.append(delayed(M.task_fit_predict_cached)(cache, f"{tag[di]}_{sp}_tuned_C{Cstar[di, si]:g}",
                                                               paths[sp], d["tri"], d["y"], [te_idx], Cstar[di, si],
                                                               "ovr", K))
                keys.append((di, si))
    res = parallel(jobs, 1)
    for (di, si), r in zip(keys, res):
        P[di, si, 2] = r[0]
    print(f"logistic regression done ({time.time() - t0:.0f}s)")
    return P, Cstar, loss


def metric_rows(te_y, P, Cstar, draws, K):
    rows = []
    for di, d in enumerate(draws):
        for si, sp in enumerate(SPACES):
            for mi, mo in enumerate(MODELS):
                auc, f1, acc = metrics(te_y, P[di, si, mi], K)
                rows.append(dict(n_per_class=d["N"], total_labels=d["used"], rep=d["rep"], space=sp, model=mo,
                                 C=(1.0 if mo == "logreg" else Cstar[di, si] if mo == "logreg_tuned" else np.nan),
                                 auc_ovr_macro=auc, macro_f1=f1, accuracy=acc))
    return pd.DataFrame(rows)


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
    itb = np.zeros(len(ub), bool)
    itb[rb.choice(len(ub), int(TEST_FRAC * len(ub)), replace=False)] = True
    cell_is_test = itb[inv]
    print(f"{len(ub):,} blocks of {BLOCK_KM:.0f} km, {int(itb.sum())} held out for testing")

    paths = {sp: D.memmap_file(f"features_{sp}", X[sp]) for sp in SPACES}
    os.environ["JOBLIB_TEMP_FOLDER"] = C.WORK_DIR

    K = len(CLASSES)
    te_idx, te_y, draws = design(CLASSES, fr, types, ok, cell_is_test, inv)
    P, Cstar, loss = fit_all(X, paths, inv, te_idx, draws, K, CACHE, t0)
    df = metric_rows(te_y, P, Cstar, draws, K)

    df.to_csv(os.path.join(C.OUT_DIR, "exp_a_metrics.csv"), index=False)
    cv = pd.DataFrame([dict(n_per_class=draws[di]["N"], rep=draws[di]["rep"], space=SPACES[si], C=Cv,
                            val_logloss=v, chosen=(Cv == Cstar[di, si])) for (di, si, Cv), v in loss.items()])
    cv.sort_values(["n_per_class", "rep", "space", "C"]).to_csv(os.path.join(C.OUT_DIR, "exp_a_cv_losses.csv"),
                                                                 index=False)
    np.savez_compressed(os.path.join(C.OUT_DIR, "exp_a_predictions.npz"),
                        probs=P, te_idx=te_idx, te_y=te_y, te_block=inv[te_idx],
                        draw_N=np.array([d["N"] for d in draws]), draw_used=np.array([d["used"] for d in draws]),
                        draw_rep=np.array([d["rep"] for d in draws]), Cstar=Cstar,
                        spaces=np.array(SPACES), models=np.array(MODELS), classes=np.array(CLASSES))
    g = df.groupby(["total_labels", "model", "space"]).auc_ovr_macro.mean().unstack("space")[SPACES]
    print("\nmacro-AUC, mean over draws")
    print(g.round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
