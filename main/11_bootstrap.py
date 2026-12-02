"""Paired, class-stratified spatial block bootstrap for Experiments A, B and C (2,000 replicates).

Every replicate resamples, within each class, the spatial blocks of the test grids with replacement, and
re-scores all representations and models on the same weights, so the differences are paired. In
Experiments A and B the training draws of each budget or direction are resampled as well.
Summary share            1 - (embedding - statistics) / (embedding - tile), with logistic regression
Linear-restriction cost  score with gradient-boosted trees minus score with logistic regression
Experiment B also holds a second split (west and east of the Cascade crest) that is not reported in the
paper; its test grids are part of the resampling sequence, so it is kept for exact reproduction.
Inputs   exp_a_predictions.npz, exp_b_predictions.npz, exp_b_metrics.csv, exp_c_predictions.npz,
         exp_c_metrics.csv (in config.OUT_DIR)
Outputs  bootstrap_exp_a.csv, crossover_exp_a.csv, bootstrap_exp_b.csv, bootstrap_exp_c.csv
Usage    python 11_bootstrap.py [A] [B] [C]
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import config as C
from bootstrap_utils import AUCPlan, block_weights, f1_weighted, summarise

SEED = 42
N_BOOT = 2000
OUT = C.OUT_DIR
SPACES = ["emb", "spec1024", "desc24"]
EMB, TILE, STATS = 0, 1, 2
FLAVOURS = {"default C": 0, "tuned C": 2}
GBT = 1
NAMES = ((EMB, "embedding"), (STATS, "statistics"), (TILE, "tile"))
ORDER = "cost order emb < stats < tile"


def run_A(rng):
    Z = np.load(os.path.join(OUT, "exp_a_predictions.npz"))
    P, y, blk = Z["probs"], Z["te_y"], Z["te_block"]
    used, K = Z["draw_used"], P.shape[-1]
    nd = P.shape[0]
    plans = [[[AUCPlan(P[d, s, m], y, K) for m in range(3)] for s in range(3)] for d in range(nd)]
    chk = max(abs(plans[d][s][m].macro(np.ones(len(y))) -
                  roc_auc_score(y, P[d, s, m], multi_class="ovr", average="macro", labels=np.arange(K)))
              for d in (0, nd // 2, nd - 1) for s in range(3) for m in range(3))
    print(f"[A] weighted AUC vs sklearn on unweighted data: max |difference| = {chk:.2e}")
    assert chk < 1e-12
    budgets = sorted(set(used.tolist()))
    groups = {b: np.where(used == b)[0] for b in budgets}

    def table(w):
        return np.array([[[plans[d][s][m].macro(w) for m in range(3)] for s in range(3)] for d in range(nd)])

    full = table(np.ones(len(y)))
    reps, picks = [], []
    t0 = time.time()
    for r in range(N_BOOT):
        reps.append(table(block_weights(blk, y, rng)))
        picks.append({b: rng.choice(groups[b], len(groups[b]), replace=True) for b in budgets})
        if (r + 1) % 500 == 0:
            print(f"[A] {r + 1} replicates ({time.time() - t0:.0f}s)")
    reps = np.array(reps)

    def agg(T, b, pick=None):
        idx = groups[b] if pick is None else pick
        return T[idx].mean(0)

    rows, cross_rows = [], []
    for flav, L in FLAVOURS.items():
        cross_pt = {b: agg(full, b)[EMB, L] - agg(full, b)[STATS, GBT] for b in budgets}
        cross_rep = {b: np.array([agg(reps[r], b, picks[r][b])[EMB, L] - agg(reps[r], b, picks[r][b])[STATS, GBT]
                                  for r in range(N_BOOT)]) for b in budgets}
        for b in budgets:
            pt = agg(full, b)
            rp = np.array([agg(reps[r], b, picks[r][b]) for r in range(N_BOOT)])
            cond = f"{b} labels"
            for s, nm in NAMES:
                summarise(rows, "A", cond, flav, f"macro-AUC {nm}, linear", pt[s, L], rp[:, s, L])
                if flav == "default C":
                    summarise(rows, "A", cond, "GBT", f"macro-AUC {nm}, GBT", pt[s, GBT], rp[:, s, GBT])
            summarise(rows, "A", cond, flav, "emb - stats, linear", pt[EMB, L] - pt[STATS, L],
                      rp[:, EMB, L] - rp[:, STATS, L])
            summarise(rows, "A", cond, flav, "stats - tile, linear", pt[STATS, L] - pt[TILE, L],
                      rp[:, STATS, L] - rp[:, TILE, L])
            summarise(rows, "A", cond, flav, "emb - tile, linear", pt[EMB, L] - pt[TILE, L],
                      rp[:, EMB, L] - rp[:, TILE, L])
            gs, gt = rp[:, EMB, L] - rp[:, STATS, L], rp[:, EMB, L] - rp[:, TILE, L]
            summarise(rows, "A", cond, flav, "summary share",
                      1 - (pt[EMB, L] - pt[STATS, L]) / (pt[EMB, L] - pt[TILE, L]),
                      np.where(gt > 0, 1 - gs / np.where(gt > 0, gt, 1), np.nan))
            summarise(rows, "A", cond, flav, "emb linear - stats GBT", cross_pt[b], cross_rep[b])
            summarise(rows, "A", cond, flav, "emb linear - tile GBT", pt[EMB, L] - pt[TILE, GBT],
                      rp[:, EMB, L] - rp[:, TILE, GBT])
            cost = rp[:, :, GBT] - rp[:, :, L]
            for s, nm in NAMES:
                summarise(rows, "A", cond, flav, f"linear-restriction cost {nm}", pt[s, GBT] - pt[s, L], cost[:, s])
            in_order = (cost[:, EMB] < cost[:, STATS]) & (cost[:, STATS] < cost[:, TILE])
            pcost = pt[:, GBT] - pt[:, L]
            rows.append(dict(experiment="A", condition=cond, flavour=flav, quantity=ORDER,
                             estimate=float((pcost[EMB] < pcost[STATS]) & (pcost[STATS] < pcost[TILE])),
                             lo95=np.nan, hi95=np.nan, share_positive=float(in_order.mean()), n_rep=N_BOOT))
            if flav == "default C":
                summarise(rows, "A", cond, "GBT", "emb - stats, GBT", pt[EMB, GBT] - pt[STATS, GBT],
                          rp[:, EMB, GBT] - rp[:, STATS, GBT])
                summarise(rows, "A", cond, "GBT", "emb - tile, GBT", pt[EMB, GBT] - pt[TILE, GBT],
                          rp[:, EMB, GBT] - rp[:, TILE, GBT])

        def locate(d):
            """Label budget where the linear embedding stops beating gradient-boosted trees on the statistics
            (linear interpolation in log budget)."""
            v = [d[b] for b in budgets]
            for i in range(len(budgets) - 1):
                if v[i] > 0 >= v[i + 1]:
                    f = v[i] / (v[i] - v[i + 1])
                    return 10 ** (np.log10(budgets[i]) + f * (np.log10(budgets[i + 1]) - np.log10(budgets[i])))
            return np.inf if v[-1] > 0 else (0.0 if v[0] <= 0 else np.nan)

        loc_pt = locate(cross_pt)
        locs = np.array([locate({b: cross_rep[b][r] for b in budgets}) for r in range(N_BOOT)])
        fin = locs[np.isfinite(locs) & (locs > 0)]
        cross_rows.append(dict(flavour=flav, crossover_estimate=loc_pt,
                               lo95=np.percentile(fin, 2.5) if len(fin) else np.nan,
                               hi95=np.percentile(fin, 97.5) if len(fin) else np.nan,
                               window_lo=budgets[2], window_hi=budgets[3],
                               share_in_window=float(((locs > budgets[2]) & (locs <= budgets[3])).mean()),
                               share_never_crosses=float(np.isinf(locs).mean()),
                               share_below_smallest=float((locs == 0).mean())))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "bootstrap_exp_a.csv"), index=False)
    pd.DataFrame(cross_rows).to_csv(os.path.join(OUT, "crossover_exp_a.csv"), index=False)
    print("[A] written bootstrap_exp_a.csv, crossover_exp_a.csv")


def run_B(rng):
    Z = np.load(os.path.join(OUT, "exp_b_predictions.npz"), allow_pickle=False)
    sets = sorted({k[4:-4] for k in Z.files if k.startswith("set_") and k.endswith("_idx")})
    S = {s: dict(y=Z[f"set_{s}_y"], block=Z[f"set_{s}_block"], region=str(Z[f"set_{s}_region"])) for s in sets}
    dt, ds, din, dout = Z["draw_test"], Z["draw_src"], Z["draw_in"], Z["draw_out"]
    nd = len(dt)
    pred = {(d, k): Z[f"pred_{d}_{k}"] for d in range(nd) for k in ("in_domain", "out_domain")}
    regions = sorted({v["region"] for v in S.values()})
    members = {r: [s for s in sets if S[s]["region"] == r] for r in regions}

    def weights(rng):
        w = {}
        for r in regions:
            ss = members[r]
            y = np.concatenate([S[s]["y"] for s in ss])
            b = np.concatenate([S[s]["block"] for s in ss])
            ww = np.zeros(len(y))
            for c in np.unique(y):
                m = y == c
                ub, inv = np.unique(b[m], return_inverse=True)
                ww[m] = np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub))[inv]
            off = 0
            for s in ss:
                n = len(S[s]["y"])
                w[s] = ww[off:off + n]
                off += n
        return w

    def f1s(w):
        F = np.zeros((nd, 3, 3, 2))
        for d in range(nd):
            for ki, (k, sn) in enumerate((("in_domain", din[d]), ("out_domain", dout[d]))):
                y, ww = S[sn]["y"], w[sn]
                K = int(max(y.max(), pred[(d, k)].max())) + 1
                for s in range(3):
                    for m in range(3):
                        f1, lab = f1_weighted(y, pred[(d, k)][s, m], ww, K)
                        F[d, s, m, ki] = f1[lab].mean()
        return F

    full = f1s({s: np.ones(len(v["y"])) for s, v in S.items()})
    met = pd.read_csv(os.path.join(OUT, "exp_b_metrics.csv"))
    chk = []
    for d in range(nd):
        for s, sp in enumerate(SPACES):
            for m, mo in enumerate(["logreg", "xgboost", "logreg_tuned"]):
                for ki, k in enumerate(("in_domain", "out_domain")):
                    q = met[(met.test == dt[d]) & (met.src == ds[d]) & (met.rep == Z["draw_rep"][d]) &
                            (met.space == sp) & (met.model == mo) & (met.kind == k)].macro_f1
                    chk.append(abs(float(q.iloc[0]) - full[d, s, m, ki]))
    print(f"[B] weighted macro-F1 vs exp_b_metrics.csv on unweighted data: max |difference| = {max(chk):.2e}")
    assert max(chk) < 1e-12
    conds = [("cascade", "Cascade crest"), ("state", "Oregon-Idaho")]
    dirs = {t: sorted(set(ds[dt == t])) for t, _ in conds}

    def retention(F, pick):
        out = {}
        for t, _ in conds:
            ins, outs = [], []
            for src in dirs[t]:
                idx = pick[(t, src)]
                ins.append(F[idx, :, :, 0].mean(0))
                outs.append(F[idx, :, :, 1].mean(0))
            out[t] = (np.mean(ins, 0), np.mean(outs, 0))
        return out

    base_pick = {(t, src): np.where((dt == t) & (ds == src))[0] for t, _ in conds for src in dirs[t]}
    pt = retention(full, base_pick)
    reps = []
    t0 = time.time()
    for r in range(N_BOOT):
        F = f1s(weights(rng))
        pick = {k: rng.choice(v, len(v), replace=True) for k, v in base_pick.items()}
        reps.append(retention(F, pick))
        if (r + 1) % 500 == 0:
            print(f"[B] {r + 1} replicates ({time.time() - t0:.0f}s)")
    rows = []
    for t, tn in conds:
        for flav, m in list(FLAVOURS.items()) + [("GBT", GBT)]:
            I, O = pt[t]
            R = O / I
            Ri = np.array([rp[t][1] / rp[t][0] for rp in reps])
            Ii = np.array([rp[t][0] for rp in reps])
            for s, nm in NAMES:
                summarise(rows, "B", tn, flav, f"retention {nm}", R[s, m], Ri[:, s, m])
                summarise(rows, "B", tn, flav, f"in-domain macro-F1 {nm}", I[s, m], Ii[:, s, m])
            summarise(rows, "B", tn, flav, "retention emb - stats", R[EMB, m] - R[STATS, m],
                      Ri[:, EMB, m] - Ri[:, STATS, m])
            summarise(rows, "B", tn, flav, "retention emb - tile", R[EMB, m] - R[TILE, m],
                      Ri[:, EMB, m] - Ri[:, TILE, m])
            summarise(rows, "B", tn, flav, "retention stats - tile", R[STATS, m] - R[TILE, m],
                      Ri[:, STATS, m] - Ri[:, TILE, m])
            summarise(rows, "B", tn, flav, "in-domain emb - stats", I[EMB, m] - I[STATS, m],
                      Ii[:, EMB, m] - Ii[:, STATS, m])
            summarise(rows, "B", tn, flav, "in-domain stats - tile", I[STATS, m] - I[TILE, m],
                      Ii[:, STATS, m] - Ii[:, TILE, m])
            summarise(rows, "B", tn, flav, "in-domain emb - tile", I[EMB, m] - I[TILE, m],
                      Ii[:, EMB, m] - Ii[:, TILE, m])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "bootstrap_exp_b.csv"), index=False)
    print("[B] written bootstrap_exp_b.csv")


def run_C(rng):
    Z = np.load(os.path.join(OUT, "exp_c_predictions.npz"))
    classes = [str(c) for c in Z["classes"]]
    K = len(classes)
    rel = np.array([c not in set(map(str, Z["unreliable"])) for c in classes])
    met = pd.read_csv(os.path.join(OUT, "exp_c_metrics.csv"))
    rows = []
    for samp, sn in (("pure", "balanced sample"), ("random", "proportional sample")):
        y, blk, oof = Z[f"{samp}_y"], Z[f"{samp}_block"], Z[f"{samp}_oof"]

        def score(w, use):
            out = np.zeros((3, 3))
            for f in range(3):
                for m in range(3):
                    f1, _ = f1_weighted(y, oof[f, m], w, K, labels=np.arange(K))
                    present = np.bincount(y, w, K) > 0
                    out[f, m] = f1[present & use].mean()
            return out

        full8, full9 = score(np.ones(len(y)), rel), score(np.ones(len(y)), np.ones(K, bool))
        chk = max(abs(full8[f, m] - float(met[(met.feature == fe) & (met.sampling == samp) &
                                              (met.model == mo)].macro_f1_8.iloc[0]))
                  for f, fe in enumerate(SPACES) for m, mo in enumerate(["logreg", "xgb_gpu", "logreg_tuned"]))
        print(f"[C] {samp}: eight-class macro-F1 vs exp_c_metrics.csv on unweighted data: max |difference| = {chk:.2e}")
        assert chk < 1e-12
        reps8, reps9 = [], []
        for r in range(N_BOOT):
            w = block_weights(blk, y, rng)
            reps8.append(score(w, rel))
            reps9.append(score(w, np.ones(K, bool)))
        for tag, full, reps in (("8 classes", full8, np.array(reps8)), ("9 classes (reference)", full9, np.array(reps9))):
            cond = f"{sn}, {tag}"
            for flav, L in FLAVOURS.items():
                for s, nm in NAMES:
                    summarise(rows, "C", cond, flav, f"macro-F1 {nm}, linear", full[s, L], reps[:, s, L])
                summarise(rows, "C", cond, flav, "emb - stats, linear", full[EMB, L] - full[STATS, L],
                          reps[:, EMB, L] - reps[:, STATS, L])
                summarise(rows, "C", cond, flav, "stats - tile, linear", full[STATS, L] - full[TILE, L],
                          reps[:, STATS, L] - reps[:, TILE, L])
                summarise(rows, "C", cond, flav, "emb linear - stats GBT", full[EMB, L] - full[STATS, GBT],
                          reps[:, EMB, L] - reps[:, STATS, GBT])
                summarise(rows, "C", cond, flav, "emb linear - tile GBT", full[EMB, L] - full[TILE, GBT],
                          reps[:, EMB, L] - reps[:, TILE, GBT])
                gs, gt = reps[:, EMB, L] - reps[:, STATS, L], reps[:, EMB, L] - reps[:, TILE, L]
                summarise(rows, "C", cond, flav, "summary share",
                          1 - (full[EMB, L] - full[STATS, L]) / (full[EMB, L] - full[TILE, L]),
                          np.where(gt > 0, 1 - gs / np.where(gt > 0, gt, 1), np.nan))
                cost = reps[:, :, GBT] - reps[:, :, L]
                for s, nm in NAMES:
                    summarise(rows, "C", cond, flav, f"linear-restriction cost {nm}", full[s, GBT] - full[s, L],
                              cost[:, s])
                pcost = full[:, GBT] - full[:, L]
                rows.append(dict(experiment="C", condition=cond, flavour=flav, quantity=ORDER,
                                 estimate=float((pcost[EMB] < pcost[STATS]) & (pcost[STATS] < pcost[TILE])),
                                 lo95=np.nan, hi95=np.nan,
                                 share_positive=float(((cost[:, EMB] < cost[:, STATS]) &
                                                       (cost[:, STATS] < cost[:, TILE])).mean()),
                                 n_rep=N_BOOT))
            for s, nm in NAMES:
                summarise(rows, "C", cond, "GBT", f"macro-F1 {nm}, GBT", full[s, GBT], reps[:, s, GBT])
            summarise(rows, "C", cond, "GBT", "emb - stats, GBT", full[EMB, GBT] - full[STATS, GBT],
                      reps[:, EMB, GBT] - reps[:, STATS, GBT])
            summarise(rows, "C", cond, "GBT", "emb - tile, GBT", full[EMB, GBT] - full[TILE, GBT],
                      reps[:, EMB, GBT] - reps[:, TILE, GBT])
        print(f"[C] {samp}: {len(np.unique(blk))} blocks resampled, {N_BOOT} replicates")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "bootstrap_exp_c.csv"), index=False)
    print("[C] written bootstrap_exp_c.csv")


if __name__ == "__main__":
    want = set(sys.argv[1:]) or {"A", "B", "C"}
    for e, fn in (("A", run_A), ("B", run_B), ("C", run_C)):
        if e in want:
            fn(np.random.default_rng(SEED + ord(e)))
