"""Supplementary Tables S1 to S5: classifier results of Experiments A, B and C.

S1  default versus tuned logistic-regression penalty (Experiments A, B and C)
S2  Experiment A, macro-AUC with 95 % intervals
S3  Experiment A, paired differences, labels needed to match the embedding, crossover budget
S4  Experiment A, macro-F1 and accuracy
S5  Experiment C, per-class F1
Inputs   exp_a_metrics.csv, exp_b_metrics.csv, exp_c_predictions.npz, exp_c_perclass_f1.csv,
         bootstrap_exp_a.csv, crossover_exp_a.csv, bootstrap_exp_b.csv, bootstrap_exp_c.csv (in config.OUT_DIR)
Outputs  tables_s1_to_s5.md (in config.OUT_DIR)
"""
import os
import numpy as np
import pandas as pd
from common import C, REP, SPACE, Report, ci, get, num, pct

say = Report("tables_s1_to_s5.md")
SAMPLES = [("balanced sample", "Balanced"), ("proportional sample", "Proportional")]


def read(name):
    return pd.read_csv(os.path.join(C.OUT_DIR, name))


def budgets(B):
    return sorted(B.condition.unique(), key=lambda c: int(c.split()[0]))


def table_s1(MA, MB, BB, BC, Z):
    say("## Table S1. Default (C = 1) versus tuned logistic-regression penalty\n")
    say("(a) Experiment A, mean macro-AUC over training draws and median selected C\n")
    rows = []
    for t in sorted(MA.total_labels.unique()):
        q = MA[MA.total_labels == t]
        m = lambda sp, mo: q[(q.space == sp) & (q.model == mo)].auc_ovr_macro.mean()
        rows.append([f"{t:,}"] + [num(m(SPACE[k], mo)) for k in REP for mo in ("logreg", "logreg_tuned")] +
                    [f"{q[(q.space == SPACE[k]) & (q.model == 'logreg_tuned')].C.median():.3g}" for k in REP])
    say.table(["Labels", "Emb. default", "Emb. tuned", "Stats default", "Stats tuned", "Tile default",
               "Tile tuned", "Median C emb.", "Median C stats", "Median C tile"], rows)

    cond = "Oregon-Idaho"
    say("(b) Experiment B, differences in macro-F1 of logistic regression in the training state\n")
    rows = []
    for flav, name in (("tuned C", "Tuned"), ("default C", "Default")):
        es, st, et = (get(BB, cond, flav, f"in-domain {q}") for q in ("emb - stats", "stats - tile", "emb - tile"))
        rows.append([name, ci(es, True), ci(st, True), f"{1 - es.estimate / et.estimate:.0%}"])
    say.table(["Penalty", "Embedding - statistics", "Statistics - tile", "Summary share"], rows)

    q = MB[(MB.test == "state") & (MB.model == "logreg_tuned") & (MB.kind == "in_domain")]
    say("Median selected C in Experiment B, both training states: " + "; ".join(
        f"{k} {cfmt(q[q.space == SPACE[k]].C.median())}" for k in REP))
    feats = list(Z["features"])
    for samp, sname in (("pure", "balanced"), ("random", "proportional")):
        say(f"Selected C in the five folds of Experiment C, {sname} sample: " + "; ".join(
            f"{k} " + ", ".join(cfmt(c) for c in Z[f"{samp}_Cstar"][feats.index(SPACE[k])]) for k in REP))
    say()

    say("(c) Experiment B, logistic regression with the default and tuned penalties\n")
    rows = []
    for k in REP:
        rows.append(["Training-state macro-F1", k] +
                    [num(get(BB, cond, flav, f"in-domain macro-F1 {k}").estimate) for flav in ("default C", "tuned C")])
    for k in REP:
        rows.append(["Retention", k] + [ci(get(BB, cond, flav, f"retention {k}")) for flav in ("default C", "tuned C")])
    for q_, lab in (("retention emb - stats", "embedding - statistics"), ("retention stats - tile", "statistics - tile")):
        rows.append(["Retention difference", lab] + [ci(get(BB, cond, flav, q_), True) for flav in ("default C", "tuned C")])
    say.table(["Quantity", "Representation", "Default penalty", "Tuned penalty"], rows)

    say("(d) Experiment C, eight-class macro-F1 of logistic regression with the default and tuned penalties\n")
    rows = []
    for samp, sname in SAMPLES:
        c = f"{samp}, 8 classes"
        for flav, name in (("default C", "Default"), ("tuned C", "Tuned")):
            rows.append([sname, name] + [ci(get(BC, c, flav, f"macro-F1 {k}, linear")) for k in REP] +
                        [ci(get(BC, c, flav, q_), True) for q_ in ("emb - stats, linear", "stats - tile, linear",
                                                                   "emb linear - stats GBT")])
    say.table(["Sample", "Penalty", "Embedding", "Statistics", "Tile", "Embedding - statistics",
               "Statistics - tile", "Embedding (LR) - statistics (GBT)"], rows)


def cfmt(c):
    return np.format_float_positional(float(f"{c:.2g}"), trim="-")


def labels_needed(curve, target, budgets_):
    """Label budget at which a mean curve reaches target, interpolated on a log label axis."""
    for i in range(len(budgets_) - 1):
        if curve[i] < target <= curve[i + 1]:
            f = (target - curve[i]) / (curve[i + 1] - curve[i])
            return 10 ** (np.log10(budgets_[i]) + f * (np.log10(budgets_[i + 1]) - np.log10(budgets_[i])))
    return np.nan if target > max(curve) else budgets_[0]


def tables_s2_s3(BA, XA):
    conds = budgets(BA)
    lab = [int(c.split()[0]) for c in conds]
    say("## Table S2. Experiment A, macro-AUC on the fixed test set (means over training draws)\n")
    rows = [[f"{n:,}"] + [ci(get(BA, c, "tuned C", f"macro-AUC {k}, linear")) for k in REP] +
            [ci(get(BA, c, "GBT", f"macro-AUC {k}, GBT")) for k in REP] for c, n in zip(conds, lab)]
    say.table(["Labels", "LR embedding", "LR statistics", "LR tile", "GBT embedding", "GBT statistics", "GBT tile"], rows)

    say("## Table S3. Experiment A, paired differences in macro-AUC and label requirements\n")
    say("(a) Paired differences (logistic regression with tuned penalty)\n")
    rows = [[f"{n:,}", ci(get(BA, c, "tuned C", "emb - stats, linear"), True),
             ci(get(BA, c, "tuned C", "stats - tile, linear"), True), ci(get(BA, c, "GBT", "emb - stats, GBT"), True),
             ci(get(BA, c, "tuned C", "emb linear - stats GBT"), True),
             ci(get(BA, c, "tuned C", "emb linear - tile GBT"), True)] for c, n in zip(conds, lab)]
    say.table(["Labels", "Emb. - stats, LR", "Stats - tile, LR", "Emb. - stats, GBT", "Emb. (LR) - stats (GBT)",
               "Emb. (LR) - tile (GBT)"], rows)

    say("(b) Labels needed by gradient-boosted trees to match logistic regression on the embedding\n")
    emb = [get(BA, c, "tuned C", "macro-AUC embedding, linear").estimate for c in conds]
    gbt = {k: [get(BA, c, "GBT", f"macro-AUC {k}, GBT").estimate for c in conds] for k in ("statistics", "tile")}
    rows = []
    for n, target in zip(lab, emb):
        row = [f"{n:,}", num(target)]
        for k in ("statistics", "tile"):
            need = labels_needed(gbt[k], target, lab)
            row += ["not reached", ""] if np.isnan(need) else [f"{need:,.0f}", f"{need / n:.1f}"]
        rows.append(row)
    say.table(["Labels (LR, embedding)", "Embedding macro-AUC", "Statistics: labels", "ratio", "Tile: labels", "ratio"],
              rows)
    say(f"Highest macro-AUC of gradient-boosted trees: statistics {max(gbt['statistics']):.3f}, "
        f"tile {max(gbt['tile']):.3f}\n")

    say("(c) Label budget at which gradient-boosted trees on the statistics exceed logistic regression on the "
        "embedding\n")
    lo, hi = int(XA.window_lo.iloc[0]), int(XA.window_hi.iloc[0])
    rows = []
    for flav, r in XA.iterrows():
        est = "none in range" if not np.isfinite(r.crossover_estimate) else f"{r.crossover_estimate:,.0f}"
        rows.append([flav, est, f"{r.lo95:,.0f} to {r.hi95:,.0f}", f"{r.share_in_window:.1%}",
                     f"{r.share_never_crosses:.0%}"])
    say.table(["Logistic regression", "Point estimate", "95 % interval", f"Crossing between {lo:,} and {hi:,}",
               "Never crossing in range"], rows)


def table_s4(MA):
    say("## Table S4. Experiment A, macro-F1 and accuracy (means over training draws)\n")
    for metric, name in (("macro_f1", "(a) Macro-F1"), ("accuracy", "(b) Overall accuracy")):
        say(name + "\n")
        rows = []
        for t in sorted(MA.total_labels.unique()):
            q = MA[MA.total_labels == t]
            rows.append([f"{t:,}"] + [num(q[(q.space == SPACE[k]) & (q.model == mo)][metric].mean())
                                      for mo in ("logreg_tuned", "xgboost") for k in REP])
        say.table(["Labels", "LR embedding", "LR statistics", "LR tile", "GBT embedding", "GBT statistics", "GBT tile"],
                  rows)


def table_s5(PC):
    say("## Table S5. Experiment C, per-class F1 of pooled out-of-fold predictions\n")
    for samp, name in (("pure", "(a) Balanced sample"), ("random", "(b) Proportional sample")):
        say(name + "\n")
        q = PC[PC.sampling == samp]
        rows = []
        for c in sorted(q.cls.unique(), key=lambda s: (s == "Snow & Ice", s)):
            rows.append([c] + [num(q[(q.cls == c) & (q.feature == SPACE[k]) & (q.model == mo)].f1.iloc[0])
                               for mo in ("logreg_tuned", "xgb_gpu") for k in REP])
        say.table(["Class", "LR embedding", "LR statistics", "LR tile", "GBT embedding", "GBT statistics", "GBT tile"],
                  rows)


def main():
    MA, MB, PC = read("exp_a_metrics.csv"), read("exp_b_metrics.csv"), read("exp_c_perclass_f1.csv")
    BA, BB, BC = read("bootstrap_exp_a.csv"), read("bootstrap_exp_b.csv"), read("bootstrap_exp_c.csv")
    XA = read("crossover_exp_a.csv").set_index("flavour")
    Z = np.load(os.path.join(C.OUT_DIR, "exp_c_predictions.npz"))
    table_s1(MA, MB, BB, BC, Z)
    tables_s2_s3(BA, XA)
    table_s4(MA)
    table_s5(PC)
    say.write()


if __name__ == "__main__":
    main()
