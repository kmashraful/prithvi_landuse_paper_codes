"""Classifiers and the penalty search for logistic regression.

The inverse penalty strength C is chosen from 15 values (1e-5 to 1e2, half-decade steps) by 3-fold
cross-validation inside the training data, grouped by spatial block, minimising validation log-loss.
Two logistic-regression set-ups are used:
  'ovr'       Experiments A and B: liblinear one-vs-rest.
  'balanced'  Experiment C: lbfgs multinomial with class weights; the validation log-loss is weighted
              by inverse class frequency.
Features are standardised on the training rows. Worker tasks read features from memory-mapped .npy files.
"""
import json
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
C_GRID = [float(10.0 ** e) for e in np.arange(-5.0, 2.01, 0.5)]
INNER_FOLDS = 3
_CACHE = {}


def make_lr(kind, C):
    if kind == "ovr":
        lr = LogisticRegression(solver="liblinear", C=C, max_iter=20000, random_state=SEED)
    elif kind == "balanced":
        lr = LogisticRegression(C=C, max_iter=4000, class_weight="balanced")
    else:
        raise ValueError(f"unknown linear-model kind {kind!r}")
    return Pipeline([("s", StandardScaler()), ("m", lr)])


def make_xgb():
    """Gradient-boosted trees, Experiments A and B."""
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.7, max_bin=128, tree_method="hist", device="cuda",
                             objective="multi:softprob", eval_metric="mlogloss",
                             random_state=SEED, verbosity=0)


def make_xgb_c(K, seed=SEED):
    """Gradient-boosted trees, Experiment C (same settings as Experiments A and B)."""
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.7, max_bin=128, tree_method="hist", device="cuda",
                             objective="multi:softprob", num_class=K, random_state=seed, verbosity=0)


def make_xgb_alternative(D, K, seed=SEED):
    """The alternative gradient-boosted configuration of Supplementary Table S7."""
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.06, subsample=0.85,
                             colsample_bytree=min(1.0, 60.0 / D + 0.25), reg_lambda=1.5,
                             objective="multi:softprob", num_class=K, tree_method="hist", device="cuda",
                             verbosity=0, random_state=seed)


def inner_folds(y, groups):
    """3-fold stratified, block-grouped split of a training set: [(train_pos, val_pos), ...]."""
    sk = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
    return [(a, b) for a, b in sk.split(np.zeros(len(y)), y, groups)]


def full_proba(model, X, n_classes):
    """predict_proba over the full class set (zero columns for classes absent from training)."""
    P = model.predict_proba(X)
    cls = np.asarray(model.classes_)
    if len(cls) == n_classes and np.array_equal(cls, np.arange(n_classes)):
        return P
    out = np.zeros((P.shape[0], n_classes), dtype=P.dtype)
    out[:, cls] = P
    return out


def log_loss_w(y, P, w=None):
    p = np.clip(P[np.arange(len(y)), y], 1e-15, 1.0)
    return float(np.average(-np.log(p), weights=w))


def _load(path):
    X = _CACHE.get(path)
    if X is None:
        X = np.load(path, mmap_mode="r")
        _CACHE[path] = X
    return X


def task_inner_cv(path, rows, y, folds, C, kind, n_classes):
    """Mean validation log-loss of one C over the inner folds of one training set."""
    X = np.asarray(_load(path)[rows])
    losses = []
    for a, b in folds:
        m = make_lr(kind, C).fit(X[a], y[a])
        P = full_proba(m, X[b], n_classes)
        w = None
        if kind == "balanced":
            cnt = np.bincount(y[b], minlength=n_classes).astype(float)
            w = 1.0 / cnt[y[b]]
        losses.append(log_loss_w(y[b], P, w))
    return float(np.mean(losses))


def task_fit_predict(path, rows, y, eval_rows_list, C, kind, n_classes):
    """Fit on rows; return full-class probabilities for each set of evaluation rows."""
    Xm = _load(path)
    m = make_lr(kind, C).fit(np.asarray(Xm[rows]), y)
    return [full_proba(m, np.asarray(Xm[r]), n_classes) for r in eval_rows_list]


def task_fold_loss_cached(cache_dir, key, path, rows, y, a, b, C, kind, n_classes):
    """Validation log-loss of one C on one inner fold; the result is cached on disk."""
    f = os.path.join(cache_dir, f"cv_{key}.json")
    if os.path.exists(f):
        return json.load(open(f))["loss"]
    X = np.asarray(_load(path)[rows])
    m = make_lr(kind, C).fit(X[a], y[a])
    P = full_proba(m, X[b], n_classes)
    w = None
    if kind == "balanced":
        cnt = np.bincount(y[b], minlength=n_classes).astype(float)
        w = 1.0 / cnt[y[b]]
    loss = log_loss_w(y[b], P, w)
    tmp = f + ".tmp"
    json.dump({"loss": loss}, open(tmp, "w"))
    os.replace(tmp, f)
    return loss


def task_fit_predict_cached(cache_dir, key, path, rows, y, eval_rows_list, C, kind, n_classes):
    f = os.path.join(cache_dir, f"fp_{key}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return [z[f"p{i}"] for i in range(len(eval_rows_list))]
    out = task_fit_predict(path, rows, y, eval_rows_list, C, kind, n_classes)
    tmp = f[:-4] + ".tmp.npz"
    np.savez(tmp, **{f"p{i}": p for i, p in enumerate(out)})
    os.replace(tmp, f)
    return out


def choose_C(loss_by_C):
    """Smallest validation log-loss; ties go to the smaller C (the stronger penalty)."""
    return min(C_GRID, key=lambda c: (round(loss_by_C[c], 12), c))


def expected_cost(n_rows, dim, C, n_fits):
    """Rough relative cost, used only to dispatch the slowest jobs first."""
    return n_rows * (2.0 if dim > 500 else 0.05) * (1.0 + 0.6 * (np.log10(C) + 3.0)) * n_fits
