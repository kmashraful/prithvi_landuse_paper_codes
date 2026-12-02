"""Land-use map of all labeled grids by spatial block cross-validation (Experiment C, balanced sample).

The five fold models of Experiment C (logistic regression with the C selected in each fold, and
gradient-boosted trees) are refitted for each representation and applied to every labeled grid. A grid
takes the prediction of the model whose test fold holds its 50 km block. Grids in blocks without any
sampled grid are assigned to fold (block id mod 5). The refitted models must reproduce the
out-of-fold predictions saved by 10_experiment_c.py exactly.
Inputs   config.DATASET, config.TILE, config.STATISTICS, config.GRID_STATES, exp_c_predictions.npz,
         exp_c_{feature}_pure.npy (written by 10_experiment_c.py)
Outputs  map_block_cv.npz (in config.OUT_DIR)
"""
import os
import time
import warnings
import numpy as np
from joblib import Parallel, delayed
from pyproj import Transformer
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
import config as C
import dataset as D
import models as M

warnings.filterwarnings("ignore")

CHUNK = 50_000
FEATURES = ["emb", "desc24", "spec1024"]
CASCADE_LON = -121.5


def lin_fold(train_path, rows, y, Cv, K, all_path):
    """Fit one fold's logistic regression; predict every labeled grid and the sample."""
    Xs = np.load(train_path, mmap_mode="r")
    m = M.make_lr("balanced", Cv).fit(np.asarray(Xs[rows]), y)
    Xa = np.load(all_path, mmap_mode="r")
    out = np.empty(Xa.shape[0], np.int16)
    for s in range(0, Xa.shape[0], CHUNK):
        out[s:s + CHUNK] = M.full_proba(m, np.asarray(Xa[s:s + CHUNK]), K).argmax(1)
    return out, M.full_proba(m, np.asarray(Xs), K).argmax(1).astype(np.int16)


def main():
    t0 = time.time()
    g = D.load_grid(verbose=False)
    N, K = len(g["cell_id"]), len(D.CLASSES)
    blocks = D.spatial_blocks(g["cx"], g["cy"])
    Z = np.load(os.path.join(C.OUT_DIR, "exp_c_predictions.npz"))
    F, MO = list(Z["features"]), list(Z["models"])
    pidx, py, pfold = Z["pure_idx"], Z["pure_y"].astype(np.int64), Z["pure_fold"].astype(int)
    assert np.array_equal(blocks[pidx], Z["pure_block"])
    nf = int(pfold.max()) + 1

    fold_of_block = {}
    for b, k in zip(blocks[pidx], pfold):
        assert fold_of_block.setdefault(int(b), int(k)) == k, "a block spans two folds"
    in_sample_block = np.isin(blocks, np.array(list(fold_of_block)))
    grid_fold = np.array([fold_of_block.get(int(b), int(np.mod(b, nf))) for b in blocks], np.int8)
    assert np.array_equal(grid_fold[pidx], pfold)
    print(f"{N:,} labeled grids; {int(in_sample_block.sum()):,} in the {len(fold_of_block)} blocks that hold "
          f"sampled grids, {int((~in_sample_block).sum()):,} in blocks without sampled grids")

    all_path = {f: D.memmap_file(f"features_filled_{f}", D.load_features(f, verbose=False)) for f in FEATURES}

    fits = {}
    for f in FEATURES:
        Xa = D.load_features(f, verbose=False)
        Xs = Xa[pidx]
        out = []
        for k in range(nf):
            tr = pfold != k
            sc = StandardScaler().fit(Xs[tr])
            m = M.make_xgb_c(K, D.SEED)
            m.fit(sc.transform(Xs[tr]), py[tr])
            on_all = np.concatenate([m.predict(sc.transform(Xa[s:s + CHUNK])) for s in range(0, N, CHUNK)])
            out.append((on_all.astype(np.int16), m.predict(sc.transform(Xs)).astype(np.int16)))
        fits[("gbt", f)] = out
        del Xa
        print(f"gradient-boosted folds fitted: {f} ({time.time() - t0:.0f}s)")

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["JOBLIB_TEMP_FOLDER"] = C.WORK_DIR
    jobs, keys = [], []
    for f in FEATURES:
        Cstar = Z["pure_Cstar"][F.index(f)]
        assert (Cstar != 1.0).all(), "a fold selected C = 1; its model is the default fit of 10_experiment_c.py"
        for k in range(nf):
            jobs.append(delayed(lin_fold)(os.path.join(C.WORK_DIR, f"exp_c_{f}_pure.npy"), np.where(pfold != k)[0],
                                          py[pfold != k], float(Cstar[k]), K, all_path[f]))
            keys.append(f)
    res = Parallel(n_jobs=min(10, C.N_JOBS), backend="loky", verbose=1)(jobs)
    for f in FEATURES:
        fits[("lin", f)] = [r for r, kf in zip(res, keys) if kf == f]
    print(f"logistic-regression folds fitted ({time.time() - t0:.0f}s)")

    pred = {}
    for (mk, f), fl in fits.items():
        stored = Z["pure_oof"][F.index(f), MO.index("logreg_tuned" if mk == "lin" else "xgb_gpu")]
        for k, (_, on_sample) in enumerate(fl):
            te = pfold == k
            bad = int((on_sample[te] != stored[te]).sum())
            assert bad == 0, f"{mk} {f} fold {k}: {bad} of {int(te.sum())} out-of-fold labels differ from Experiment C"
        p = np.full(N, -1, np.int16)
        for k, (on_all, _) in enumerate(fl):
            p[grid_fold == k] = on_all[grid_fold == k]
        assert (p >= 0).all() and np.array_equal(p[pidx], stored)
        pred[f"{mk}_{f}"] = p
        print(f"  {mk} {f}: all {nf} folds reproduce the out-of-fold labels of Experiment C")

    fr, types = g["lulc_fr"], g["lulc_types"]
    loc = -np.ones(fr.shape[1], np.int16)
    for c, name in enumerate(D.CLASSES):
        loc[types.index(name)] = c
    ydom = loc[fr.argmax(1)]
    scored = (ydom >= 0) & (fr.max(1) >= D.PURITY)
    out_sample = np.ones(N, bool)
    out_sample[pidx] = False
    s = scored & out_sample
    labs8 = [i for i, c in enumerate(D.CLASSES) if c not in D.UNRELIABLE]
    lon = Transformer.from_crs(g["crs_epsg"], 4326, always_xy=True).transform(g["cx"], g["cy"])[0]
    state = D.grid_states()
    assert state.size == N
    in_or = state == "Oregon"
    east, west = in_or & (lon >= CASCADE_LON), in_or & (lon < CASCADE_LON)
    print(f"\npure grids outside the sample: {int(s.sum()):,} (accuracy / eight-class macro-F1)")
    for key, p in pred.items():
        print(f"  {key:<14} {np.mean(p[s] == ydom[s]):.3f} / "
              f"{f1_score(ydom[s], p[s], labels=labs8, average='macro', zero_division=0):.3f}")
    print("\nshare of grids where logistic regression and gradient-boosted trees disagree:"
          " all / Oregon east / Oregon west of 121.5 W")
    for f in FEATURES:
        d = pred[f"lin_{f}"] != pred[f"gbt_{f}"]
        print(f"  {f:<9} {d.mean():.3f} / {d[east].mean():.3f} / {d[west].mean():.3f}")

    np.savez_compressed(os.path.join(C.OUT_DIR, "map_block_cv.npz"),
                        classes=np.array(D.CLASSES), grid_fold=grid_fold, in_sample_block=in_sample_block,
                        y_dom=ydom, scored=scored, sample_idx=pidx, oregon_east=east, oregon_west=west,
                        **{f"pred_{k}": v for k, v in pred.items()})
    print(f"-> map_block_cv.npz ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
