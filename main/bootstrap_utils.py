"""Paired, class-stratified spatial block bootstrap: resampling weights and weighted scores."""
import numpy as np


def block_weights(blocks, y, rng):
    """Within each class, resample the blocks that hold that class's test grids with replacement;
    each grid gets the multiplicity of its block in its own class's draw."""
    w = np.zeros(len(y))
    for c in np.unique(y):
        m = y == c
        ub, inv = np.unique(blocks[m], return_inverse=True)
        w[m] = np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub))[inv]
    return w


def summarise(rows, exp, cond, flav, name, point, reps):
    reps = np.asarray(reps, float)
    reps = reps[np.isfinite(reps)]
    rows.append(dict(experiment=exp, condition=cond, flavour=flav, quantity=name, estimate=point,
                     lo95=np.percentile(reps, 2.5), hi95=np.percentile(reps, 97.5),
                     share_positive=float((reps > 0).mean()), n_rep=len(reps)))


class AUCPlan:
    """Weighted one-vs-rest macro-AUC from precomputed score ranks."""

    def __init__(self, P, y, K):
        self.K, self.y = K, y
        self.inv, self.nu = [], []
        for c in range(K):
            u, inv = np.unique(P[:, c], return_inverse=True)
            self.inv.append(inv)
            self.nu.append(len(u))

    def macro(self, w):
        out = []
        for c in range(self.K):
            pw = w * (self.y == c)
            nw = w - pw
            Wp = np.bincount(self.inv[c], pw, self.nu[c])
            Wn = np.bincount(self.inv[c], nw, self.nu[c])
            den = Wp.sum() * Wn.sum()
            if den <= 0:
                continue
            below = np.cumsum(Wn) - Wn
            out.append(float(Wp @ (below + 0.5 * Wn)) / den)
        return float(np.mean(out)) if out else np.nan


def f1_weighted(y, yp, w, K, labels=None):
    """Weighted per-class F1. labels=None uses the classes present in truth or prediction (as sklearn)."""
    cm = np.bincount(y.astype(np.int64) * K + yp.astype(np.int64), w, K * K).reshape(K, K)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    if labels is None:
        pos = w > 0
        labels = np.union1d(y[pos], yp[pos])
    return f1, labels
