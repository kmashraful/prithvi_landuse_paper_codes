"""Tables 1, 3, 4 and 5 of the paper, written as one markdown file.

Values in brackets are 95 % intervals from the paired, class-stratified spatial block bootstrap.
Inputs   config.DATASET, bootstrap_exp_a.csv, crossover_exp_a.csv, bootstrap_exp_b.csv, bootstrap_exp_c.csv
Outputs  tables_main.md (in config.OUT_DIR)
"""
import os
import numpy as np
import pandas as pd
import config as C
import dataset as D

REP = ["embedding", "statistics", "tile"]
NINE = ["Natural Vegetation", "Agricultural", "Natural Landform", "Residential", "Water & Wetlands",
        "Industrial & Resource", "Recreation & Leisure", "Commercial & Retail", "Snow & Ice"]
SAMPLES = [("balanced sample", "Balanced"), ("proportional sample", "Proportional")]
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def num(v, signed=False):
    t = f"{v:+.3f}" if signed else f"{v:.3f}"
    return "0.000" if t in ("-0.000", "+0.000") else t


def ci(r, signed=False):
    return f"{num(r.estimate, signed)} [{num(r.lo95, signed)}, {num(r.hi95, signed)}]"


def pc(v):
    t = f"{v:.0%}"
    return "0%" if t == "-0%" else t


def pct(r):
    return f"{pc(r.estimate)} [{pc(r.lo95)}, {pc(r.hi95)}]"


def bound(v):
    """Three decimals, or four when three would round to zero."""
    return f"{v:.4f}" if f"{abs(v):.3f}" == "0.000" else f"{v:.3f}"


def get(B, cond, flav, q):
    s = B[(B.condition == cond) & (B.flavour == flav) & (B.quantity == q)]
    assert len(s) == 1, (cond, flav, q, len(s))
    return s.iloc[0]


def table1():
    g = D.load_grid(verbose=False)
    fr, types = g["lulc_fr"], g["lulc_types"]
    dom = fr.argmax(1)
    say("## Table 1. Land-use classes used in the experiments\n")
    say("| Class | Dominant grids | Pure grids (>= 70 %) |")
    say("|---|---:|---:|")
    for c in NINE:
        j = types.index(c)
        say(f"| {c} | {int((dom == j).sum()):,} | {int((fr[:, j] >= D.PURITY).sum()):,} |")
    other = [j for j, t in enumerate(types) if t not in NINE]
    say(f"| {len(other)} other classes | {int(np.isin(dom, other).sum()):,} | |")
    say(f"| All classes | {len(fr):,} | |\n")


def table3(BB):
    cond = "Oregon-Idaho"
    say("## Table 3. Transfer across the Oregon-Idaho boundary\n")
    say("| Model | Quantity | Embedding | Statistics | Tile |")
    say("|---|---|---|---|---|")
    for flav, name in (("tuned C", "Linear"), ("GBT", "GBT")):
        say(f"| {name} | home macro-F1 | " +
            " | ".join(num(get(BB, cond, flav, f"in-domain macro-F1 {k}").estimate) for k in REP) + " |")
    for flav, name in (("tuned C", "Linear"), ("GBT", "GBT")):
        say(f"| {name} | retention | " + " | ".join(ci(get(BB, cond, flav, f"retention {k}")) for k in REP) + " |")
    say("\n| Model | Retention, embedding - statistics | Retention, statistics - tile |")
    say("|---|---|---|")
    for flav, name in (("tuned C", "Linear"), ("GBT", "GBT")):
        say(f"| {name} | {ci(get(BB, cond, flav, 'retention emb - stats'), True)} | "
            f"{ci(get(BB, cond, flav, 'retention stats - tile'), True)} |")
    say()


def table4(BC):
    say("## Table 4. Eight-class macro-F1, pooled out-of-fold predictions (Experiment C)\n")
    say("| Sample | Classifier | Embedding | Statistics | Tile | Embedding - statistics |")
    say("|---|---|---|---|---|---|")
    for samp, sname in SAMPLES:
        cond = f"{samp}, 8 classes"
        for flav, mo, name in (("tuned C", "linear", "Linear"), ("GBT", "GBT", "GBT")):
            cells = [ci(get(BC, cond, flav, f"macro-F1 {k}, {mo}")) for k in REP]
            d = get(BC, cond, flav, f"emb - stats, {mo}")
            say(f"| {sname} | {name} | " + " | ".join(cells) +
                f" | {num(d.estimate)} [{bound(d.lo95)}, {bound(d.hi95)}] |")
    say()


def table5(BA, BB, BC):
    say("## Table 5. Linear-restriction cost and summary share (logistic regression with tuned penalty)\n")
    say("| Setting | Summary share | Cost, embedding | Cost, statistics | Cost, tile | Order held |")
    say("|---|---|---|---|---|---|")
    for c in sorted(BA.condition.unique(), key=lambda c: int(c.split()[0])):
        say(f"| A, {int(c.split()[0]):,} labels (macro-AUC) | {pct(get(BA, c, 'tuned C', 'summary share'))} | " +
            " | ".join(ci(get(BA, c, "tuned C", f"linear-restriction cost {k}"), True) for k in REP) +
            f" | {get(BA, c, 'tuned C', 'cost order emb < stats < tile').share_positive:.0%} |")
    cond = "Oregon-Idaho"
    es = get(BB, cond, "tuned C", "in-domain emb - stats").estimate
    et = get(BB, cond, "tuned C", "in-domain emb - tile").estimate
    cost = [get(BB, cond, "GBT", f"in-domain macro-F1 {k}").estimate -
            get(BB, cond, "tuned C", f"in-domain macro-F1 {k}").estimate for k in REP]
    say(f"| B, in-domain (macro-F1) | {1 - es / et:.0%} | " + " | ".join(num(v, True) for v in cost) + " | - |")
    for samp, sname in SAMPLES:
        c = f"{samp}, 8 classes"
        say(f"| C, {sname.lower()} sample (macro-F1) | {pct(get(BC, c, 'tuned C', 'summary share'))} | " +
            " | ".join(ci(get(BC, c, "tuned C", f"linear-restriction cost {k}"), True) for k in REP) +
            f" | {get(BC, c, 'tuned C', 'cost order emb < stats < tile').share_positive:.0%} |")
    say("\nOrder held: share of bootstrap replicates in which cost(embedding) < cost(statistics) < cost(tile).\n")


def crossover(XA):
    say("## Experiment A: label budget at which gradient-boosted trees on the statistics overtake "
        "logistic regression on the embedding (macro-AUC)\n")
    lo, hi = int(XA.window_lo.iloc[0]), int(XA.window_hi.iloc[0])
    say(f"| Logistic regression | Point estimate | 95 % interval | Replicates crossing between {lo:,} and {hi:,} | "
        "Replicates never crossing in range |")
    say("|---|---|---|---|---|")
    for flav, r in XA.iterrows():
        est = "none in range" if not np.isfinite(r.crossover_estimate) else f"{r.crossover_estimate:,.0f}"
        say(f"| {flav} | {est} | {r.lo95:,.0f} to {r.hi95:,.0f} | {r.share_in_window:.1%} | "
            f"{r.share_never_crosses:.0%} |")
    say()


def main():
    BA = pd.read_csv(os.path.join(C.OUT_DIR, "bootstrap_exp_a.csv"))
    XA = pd.read_csv(os.path.join(C.OUT_DIR, "crossover_exp_a.csv")).set_index("flavour")
    BB = pd.read_csv(os.path.join(C.OUT_DIR, "bootstrap_exp_b.csv"))
    BC = pd.read_csv(os.path.join(C.OUT_DIR, "bootstrap_exp_c.csv"))
    table1()
    table3(BB)
    table4(BC)
    table5(BA, BB, BC)
    crossover(XA)
    with open(os.path.join(C.OUT_DIR, "tables_main.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
