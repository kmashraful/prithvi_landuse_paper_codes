"""Supplementary Table S7: Experiment C with the shared and the alternative gradient-boosted configuration.

Both configurations use the same samples and folds (10_experiment_c.py). Intervals come from their own set of
2,000 paired, class-stratified spatial block-bootstrap replicates.
Inputs   exp_c_predictions.npz (in config.OUT_DIR)
Outputs  table_s7_gbt_configurations.csv, table_s7_gbt_configurations.md (in config.OUT_DIR)
"""
import os
import numpy as np
import pandas as pd
from common import C, Report
import dataset as D
from bootstrap_utils import block_weights, f1_weighted

FEATURES = ["emb", "spec1024", "desc24"]
NAMES = {"emb": "embedding", "desc24": "statistics", "spec1024": "tile"}
NB = 2000
SHARED, ALT, LIN = "shared configuration", "alternative configuration", "logistic regression, tuned"


def main():
    g = D.load_grid(verbose=False)
    K = len(D.CLASSES)
    blocks_all = D.spatial_blocks(g["cx"], g["cy"])
    z = np.load(os.path.join(C.OUT_DIR, "exp_c_predictions.npz"))
    models = list(z["models"])
    keep8 = [c for c, n in enumerate(D.CLASSES) if n not in D.UNRELIABLE]
    rng = np.random.default_rng(D.SEED)
    rows = []
    for samp in ("pure", "random"):
        y = z[f"{samp}_y"].astype(int)
        blocks = blocks_all[z[f"{samp}_idx"]]
        oof = z[f"{samp}_oof"]
        pred = {}
        for fi, f in enumerate(FEATURES):
            pred[(f, SHARED)] = oof[fi, models.index("xgb_gpu")].astype(int)
            pred[(f, ALT)] = z[f"{samp}_oof_gbt_alternative"][fi].astype(int)
            pred[(f, LIN)] = oof[fi, models.index("logreg_tuned")].astype(int)
        one = np.ones(len(y))
        score = lambda p, w: float(f1_weighted(y, p, w, K, labels=keep8)[0][keep8].mean())
        W = [block_weights(blocks, y, rng) for _ in range(NB)]

        def add(name, fn):
            reps = np.array([fn(w) for w in W])
            rows.append(dict(sampling=samp, quantity=name, estimate=fn(one), lo95=np.percentile(reps, 2.5),
                             hi95=np.percentile(reps, 97.5)))

        for f in FEATURES:
            for cfg in (ALT, SHARED):
                add(f"macro-F1 {NAMES[f]}, {cfg}", lambda w, f=f, cfg=cfg: score(pred[(f, cfg)], w))
            add(f"shared - alternative, {NAMES[f]}",
                lambda w, f=f: score(pred[(f, SHARED)], w) - score(pred[(f, ALT)], w))
        for cfg in (ALT, SHARED):
            add(f"embedding - statistics, {cfg}",
                lambda w, cfg=cfg: score(pred[("emb", cfg)], w) - score(pred[("desc24", cfg)], w))
            for f in FEATURES:
                add(f"linear-restriction cost {NAMES[f]}, {cfg}",
                    lambda w, f=f, cfg=cfg: score(pred[(f, cfg)], w) - score(pred[(f, LIN)], w))
        print(f"[{samp}] bootstrap done")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(C.OUT_DIR, "table_s7_gbt_configurations.csv"), index=False)

    say = Report("table_s7_gbt_configurations.md")
    say("## Table S7. Experiment C, shared and alternative gradient-boosted configurations (eight-class macro-F1)\n")
    fmt = lambda r, s=False: (f"{r.estimate:+.3f} [{r.lo95:+.3f}, {r.hi95:+.3f}]" if s else f"{r.estimate:.3f}")
    q = lambda samp, name: out[(out.sampling == samp) & (out.quantity == name)].iloc[0]
    rows = []
    for samp, sname in (("pure", "Balanced"), ("random", "Proportional")):
        for f in ("emb", "desc24", "spec1024"):
            n = NAMES[f]
            rows.append([sname, n, fmt(q(samp, f"macro-F1 {n}, {SHARED}")), fmt(q(samp, f"macro-F1 {n}, {ALT}")),
                         fmt(q(samp, f"shared - alternative, {n}"), True)])
    say.table(["Sample", "Representation", "Shared", "Alternative", "Shared - alternative"], rows)
    rows = []
    for samp, sname in (("pure", "Balanced"), ("random", "Proportional")):
        names = ["embedding - statistics"] + [f"linear-restriction cost {NAMES[f]}" for f in ("emb", "desc24", "spec1024")]
        for n in names:
            rows.append([sname, n, fmt(q(samp, f"{n}, {SHARED}"), True), fmt(q(samp, f"{n}, {ALT}"), True)])
    say.table(["Sample", "Quantity", "Shared configuration", "Alternative configuration"], rows)
    say.write()


if __name__ == "__main__":
    main()
