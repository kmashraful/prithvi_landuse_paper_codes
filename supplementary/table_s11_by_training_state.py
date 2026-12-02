"""Supplementary Table S11: Experiment B by training state, with training-set sizes, test-set sizes and
pure-grid pools. Also reports the number of 20 km and 50 km blocks that hold labeled grids.

Retention is the ratio of mean macro-F1 over the ten draws of a training state.
Pools follow 09_experiment_b.py: pure grids (class fraction >= 0.70) with valid features in the training blocks.
Inputs   exp_b_metrics.csv, exp_b_predictions.npz (in config.OUT_DIR), config.DATASET, config.TILE,
         config.GRID_STATES
Outputs  table_s11_by_training_state.md (in config.OUT_DIR)
"""
import os
import numpy as np
import pandas as pd
from common import C, Report
import dataset as D

B_CLASSES = ["Natural Vegetation", "Agricultural", "Natural Landform", "Residential", "Water & Wetlands",
             "Industrial & Resource", "Recreation & Leisure", "Commercial & Retail"]
BLOCK_KM, TRAIN_BLOCK_FRAC, PURE, N_TRAIN = 20.0, 0.60, 0.70, 150
CLASSIFIER = {"logreg_tuned": "Logistic regression", "xgboost": "GBT"}
REPRESENTATION = {"emb": "Embedding", "desc24": "Statistics", "spec1024": "Tile"}


def main():
    say = Report("table_s11_by_training_state.md")
    m = pd.read_csv(os.path.join(C.OUT_DIR, "exp_b_metrics.csv"))
    m = m[(m.test == "state") & m.model.isin(list(CLASSIFIER))]
    say("## Table S11. Experiment B by training state (macro-F1 averaged over the ten draws)\n")
    rows = []
    for src in ("Oregon", "Idaho"):
        for model in CLASSIFIER:
            for space in REPRESENTATION:
                g = m[(m.src == src) & (m.model == model) & (m.space == space)]
                home = g[g.kind == "in_domain"].macro_f1.mean()
                away = g[g.kind == "out_domain"].macro_f1.mean()
                rows.append([src, CLASSIFIER[model], REPRESENTATION[space], f"{home:.3f}", f"{away:.3f}",
                             f"{away / home:.3f}"])
    say.table(["Training state", "Classifier", "Representation", "Training-state macro-F1",
               "Macro-F1 in the other state", "Retention"], rows)

    ns = D.load_all(verbose=False)
    fr, types = ns["lulc_fr"], ns["lulc_ty"]
    ok = (~np.isnan(ns["X_emb"]).any(axis=1)) & ns["spec_ok"]
    bx = np.floor(ns["cx"] / (BLOCK_KM * 1000)).astype(np.int64)
    by = np.floor(ns["cy"] / (BLOCK_KM * 1000)).astype(np.int64)
    ub, inv = np.unique(bx * 100000 + by, return_inverse=True)
    is_tr = np.zeros(len(ub), bool)
    is_tr[np.random.default_rng(D.SEED).choice(len(ub), int(TRAIN_BLOCK_FRAC * len(ub)), replace=False)] = True
    in_tr = is_tr[inv]
    st = D.grid_states()
    z = np.load(os.path.join(C.OUT_DIR, "exp_b_predictions.npz"))
    for S in ("Oregon", "Idaho"):
        pools = {c: int(((fr[:, types.index(c)] >= PURE) & ok & (st == S) & in_tr).sum()) for c in B_CLASSES}
        say(f"{S}: pure grids of the eight classes in training blocks {sum(pools.values()):,}; "
            f"training grids per draw {sum(min(N_TRAIN, p) for p in pools.values()):,}; "
            f"test grids in the training state {len(z[f'set_state_{S}_in_idx']):,}; "
            f"test grids when {S} is the other state {len(z[f'set_state_{S}_out_idx']):,}")
        say("    " + "; ".join(f"{c} {p:,}" for c, p in pools.items()))
    say()

    g = D.load_grid(verbose=False)
    for km in (20.0, 50.0):
        _, cnt = np.unique(D.spatial_blocks(g["cx"], g["cy"], km=km), return_counts=True)
        say(f"{km:.0f} km blocks holding labeled grids {cnt.size:,}; full block {(km * 1000 / D.CELL_M) ** 2:,.0f} "
            f"grids; labeled grids per block median {np.median(cnt):.0f} "
            f"(IQR {np.percentile(cnt, 25):.0f}-{np.percentile(cnt, 75):.0f}), max {cnt.max():,}")
    say.write()


if __name__ == "__main__":
    main()
