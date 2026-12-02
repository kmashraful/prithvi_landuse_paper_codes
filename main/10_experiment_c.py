"""Experiment C: land-use map production by spatial block cross-validation.

Two samples of 6,868 grids: the balanced sample (up to 1,000 pure grids per class) and the proportional
sample (grids drawn uniformly among those whose dominant class is one of the nine classes). Each sample
is split into five folds, stratified by class and grouped by 50 km block; the out-of-fold predictions of
the five folds are pooled. Models: class-weighted multinomial logistic regression (default C and tuned C)
and gradient-boosted trees, plus the alternative gradient-boosted configuration of Supplementary Table S7.
Inputs   config.DATASET, config.TILE, config.STATISTICS
Outputs  exp_c_metrics.csv, exp_c_perclass_f1.csv, exp_c_cv_losses.csv, exp_c_predictions.npz (in config.OUT_DIR);
         exp_c_{feature}_{sample}.npy sample matrices (in config.WORK_DIR, used by 13_maps_block_cv.py)
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import config as C
import dataset as D
import models as M

warnings.filterwarnings("ignore")

FEATURES = ["emb", "spec1024", "desc24"]
SAMPLINGS = ["pure", "random"]
MODELS = ["logreg", "xgb_gpu", "logreg_tuned"]
PURE_C = 0.70
CACHE = os.path.join(C.CACHE_DIR, "exp_c")


def main():
    t0 = time.time()
    g = D.load_grid()
    fr, lt = g["lulc_fr"], g["lulc_types"]
    gidx = D.class_indices(lt)
    K = len(D.CLASSES)
    blocks_all = D.spatial_blocks(g["cx"], g["cy"])
    ip, yp = D.balanced_pure_sample(fr, gidx, tau=PURE_C)
    ir, yr = D.random_argmax_sample(fr, gidx, len(yp))
    SAMP = {"pure": (ip, yp), "random": (ir, yr)}
    folds = {}
    for samp, (idx, y) in SAMP.items():
        sk = StratifiedGroupKFold(n_splits=D.N_FOLDS, shuffle=True, random_state=D.SEED)
        folds[samp] = list(sk.split(np.zeros(len(y)), y, groups=blocks_all[idx]))
        print(f"{samp:<7} {len(y):,} grids in {len(np.unique(blocks_all[idx]))} blocks of {D.BLOCK_KM:.0f} km")

    os.makedirs(CACHE, exist_ok=True)
    oof = {(f, s, m): np.full(len(SAMP[s][1]), -1, np.int16) for f in FEATURES for s in SAMPLINGS for m in MODELS}
    oof_alt = {(f, s): np.full(len(SAMP[s][1]), -1, np.int16) for f in FEATURES for s in SAMPLINGS}
    paths, Xs = {}, {}
    for feat in FEATURES:
        X_all = D.load_features(feat, verbose=False)
        for samp in SAMPLINGS:
            idx, y = SAMP[samp]
            X = X_all[idx]
            p = os.path.join(C.WORK_DIR, f"exp_c_{feat}_{samp}.npy")
            np.save(p, np.ascontiguousarray(X, dtype=np.float32))
            paths[(feat, samp)] = p
            Xs[(feat, samp)] = X
            for k, (tr, te) in enumerate(folds[samp]):
                sc = None
                for tag, maker, store in (("xgbalt", lambda: M.make_xgb_alternative(X.shape[1], K, D.SEED), oof_alt[(feat, samp)]),
                                          ("xgb", lambda: M.make_xgb_c(K, D.SEED), oof[(feat, samp, "xgb_gpu")])):
                    f = os.path.join(CACHE, f"{tag}_{feat}_{samp}_k{k}.npy")
                    if os.path.exists(f):
                        store[te] = np.load(f)
                        continue
                    sc = sc or StandardScaler().fit(X[tr])
                    m = maker()
                    m.fit(sc.transform(X[tr]), y[tr])
                    store[te] = m.predict(sc.transform(X[te]))
                    np.save(f, store[te])
        del X_all
    print(f"gradient-boosted trees done ({time.time() - t0:.0f}s)")

    # default logistic regression: fitted here, with multi-threaded BLAS, before the
    # one-thread settings below (lbfgs stops at a tolerance, so threading can change borderline grids)
    for feat in FEATURES:
        for samp in SAMPLINGS:
            y = SAMP[samp][1]
            X = Xs[(feat, samp)]
            for k, (tr, te) in enumerate(folds[samp]):
                m = M.make_lr("balanced", 1.0).fit(X[tr], y[tr])
                oof[(feat, samp, "logreg")][te] = M.full_proba(m, X[te], K).argmax(1)
    print(f"default logistic regression done ({time.time() - t0:.0f}s)")
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["JOBLIB_TEMP_FOLDER"] = C.WORK_DIR

    jobs, keys, cost = [], [], []
    for feat in FEATURES:
        for samp in SAMPLINGS:
            idx, y = SAMP[samp]
            grp = blocks_all[idx]
            dim = Xs[(feat, samp)].shape[1]
            for k, (tr, te) in enumerate(folds[samp]):
                fin = M.inner_folds(y[tr], grp[tr])
                for Cv in M.C_GRID:
                    for fi, (a, b) in enumerate(fin):
                        jobs.append(delayed(M.task_fold_loss_cached)(CACHE, f"{feat}_{samp}_k{k}_C{Cv:g}_f{fi}",
                                                                     paths[(feat, samp)], tr, y[tr], a, b, Cv,
                                                                     "balanced", K))
                        keys.append((feat, samp, k, Cv, fi))
                        cost.append(M.expected_cost(len(tr) * 2 / 3, dim, Cv, 1))
    order = np.argsort(cost)[::-1]
    res = Parallel(n_jobs=C.N_JOBS, backend="loky", verbose=5)(jobs[i] for i in order)
    fl = {}
    for i, r in zip(order, res):
        feat, samp, k, Cv, fi = keys[i]
        fl.setdefault((feat, samp, k, Cv), {})[fi] = r
    loss = {key: float(np.mean([v[f] for f in sorted(v)])) for key, v in fl.items()}
    Cstar = {}
    jobs, keys = [], []
    for feat in FEATURES:
        for samp in SAMPLINGS:
            y = SAMP[samp][1]
            for k, (tr, te) in enumerate(folds[samp]):
                c = M.choose_C({Cv: loss[(feat, samp, k, Cv)] for Cv in M.C_GRID})
                Cstar[(feat, samp, k)] = c
                if c == 1.0:
                    oof[(feat, samp, "logreg_tuned")][te] = oof[(feat, samp, "logreg")][te]
                else:
                    jobs.append(delayed(M.task_fit_predict_cached)(CACHE, f"{feat}_{samp}_k{k}_tuned_C{c:g}",
                                                                   paths[(feat, samp)], tr, y[tr], [te], c,
                                                                   "balanced", K))
                    keys.append((feat, samp, k))
    res = Parallel(n_jobs=C.N_JOBS, backend="loky", verbose=1)(jobs)
    for (feat, samp, k), r in zip(keys, res):
        oof[(feat, samp, "logreg_tuned")][folds[samp][k][1]] = r[0].argmax(1)
    print(f"tuned logistic regression done ({time.time() - t0:.0f}s)")

    rows, prows = [], []
    for feat in FEATURES:
        for samp in SAMPLINGS:
            y = SAMP[samp][1]
            for mo in MODELS:
                yp_ = oof[(feat, samp, mo)]
                assert (yp_ >= 0).all()
                per = f1_score(y, yp_, average=None, labels=range(K), zero_division=0)
                rows.append(dict(feature=feat, sampling=samp, model=mo, accuracy=accuracy_score(y, yp_),
                                 macro_f1=f1_score(y, yp_, average="macro", labels=range(K), zero_division=0),
                                 macro_f1_8=float(np.mean([per[i] for i, c in enumerate(D.CLASSES)
                                                           if c not in D.UNRELIABLE]))))
                for i, c in enumerate(D.CLASSES):
                    prows.append(dict(feature=feat, sampling=samp, model=mo, cls=c, f1=float(per[i])))
    df, pf = pd.DataFrame(rows), pd.DataFrame(prows)
    df.to_csv(os.path.join(C.OUT_DIR, "exp_c_metrics.csv"), index=False)
    pf.to_csv(os.path.join(C.OUT_DIR, "exp_c_perclass_f1.csv"), index=False)
    pd.DataFrame([dict(feature=f, sampling=s, fold=k, C=Cv, val_logloss=v, chosen=(Cv == Cstar[(f, s, k)]))
                  for (f, s, k, Cv), v in loss.items()]).sort_values(["feature", "sampling", "fold", "C"]).to_csv(
        os.path.join(C.OUT_DIR, "exp_c_cv_losses.csv"), index=False)
    out = dict(features=np.array(FEATURES), models=np.array(MODELS), classes=np.array(D.CLASSES),
               unreliable=np.array(sorted(D.UNRELIABLE)), purity=np.array(PURE_C))
    for samp in SAMPLINGS:
        idx, y = SAMP[samp]
        fold_of = np.full(len(y), -1, np.int8)
        for k, (tr, te) in enumerate(folds[samp]):
            fold_of[te] = k
        out[f"{samp}_idx"] = idx
        out[f"{samp}_y"] = y
        out[f"{samp}_block"] = blocks_all[idx]
        out[f"{samp}_fold"] = fold_of
        out[f"{samp}_oof"] = np.stack([np.stack([oof[(f, samp, m)] for m in MODELS]) for f in FEATURES])
        out[f"{samp}_oof_gbt_alternative"] = np.stack([oof_alt[(f, samp)] for f in FEATURES])
        out[f"{samp}_Cstar"] = np.array([[Cstar[(f, samp, k)] for k in range(len(folds[samp]))] for f in FEATURES])
    np.savez_compressed(os.path.join(C.OUT_DIR, "exp_c_predictions.npz"), **out)
    print("\n" + df.round(4).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
