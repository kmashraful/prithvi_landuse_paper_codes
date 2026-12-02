"""Supplementary Figure S2: summary share and linear-restriction cost across Experiments A, B and C.

Summary share = 1 - (embedding - statistics) / (embedding - tile), with logistic regression.
Linear-restriction cost = gradient-boosted-tree score minus tuned logistic-regression score.
Experiment B values are point estimates on the training-state test sets (no interval).
Inputs   bootstrap_exp_a.csv, bootstrap_exp_b.csv, bootstrap_exp_c.csv (from main/11_bootstrap.py)
Outputs  figureS2_summary_share_cost.png (in config.FIG_DIR)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import C
from fig_style import INK, INK2, MUTE, SER, SURF, get, save, tidy


def read(name):
    return pd.read_csv(os.path.join(C.OUT_DIR, name))


def interval(r):
    return r.estimate, r.lo95, r.hi95


def main():
    BA, BB, BC = read("bootstrap_exp_a.csv"), read("bootstrap_exp_b.csv"), read("bootstrap_exp_c.csv")
    rows = []
    for n in sorted({int(c.split()[0]) for c in BA.condition.unique()}):
        c = f"{n} labels"
        cost = {k: interval(get(BA, c, "tuned C", f"linear-restriction cost {k}")) for k, *_ in SER}
        rows.append((f"A, {n:,} labels", interval(get(BA, c, "tuned C", "summary share")),
                     interval(get(BA, c, "default C", "summary share")), cost))
    cond = "Oregon-Idaho"
    share = {}
    for flav in ("tuned C", "default C"):
        es = get(BB, cond, flav, "in-domain emb - stats").estimate
        et = get(BB, cond, flav, "in-domain emb - tile").estimate
        share[flav] = (1 - es / et, np.nan, np.nan)
    cost = {k: (get(BB, cond, "GBT", f"in-domain macro-F1 {k}").estimate
                - get(BB, cond, "tuned C", f"in-domain macro-F1 {k}").estimate, np.nan, np.nan) for k, *_ in SER}
    rows.append(("B, Oregon–Idaho", share["tuned C"], share["default C"], cost))
    for samp, lab in (("balanced sample", "C, balanced"), ("proportional sample", "C, proportional")):
        c = f"{samp}, 8 classes"
        cost = {k: interval(get(BC, c, "tuned C", f"linear-restriction cost {k}")) for k, *_ in SER}
        rows.append((lab, interval(get(BC, c, "tuned C", "summary share")),
                     interval(get(BC, c, "default C", "summary share")), cost))

    y = np.arange(len(rows))[::-1].astype(float)
    y[:5] += 1.0
    y[5:7] += 0.5
    fig, axs = plt.subplots(1, 2, figsize=(7.48, 4.3), gridspec_kw=dict(wspace=0.20, width_ratios=[1, 1.25]),
                            sharey=True)
    fig.subplots_adjust(bottom=0.30, top=0.93)

    ax = axs[0]
    ax.axvline(0, color=MUTE, lw=0.6, zorder=1)
    for yy, (lab, t, d, _) in zip(y, rows):
        if not np.isnan(t[1]):
            ax.plot([100 * t[1], 100 * t[2]], [yy, yy], color=INK, lw=1.0, zorder=2)
        ax.plot(100 * d[0], yy, "o", ms=4.6, mfc=SURF, mec=INK2, mew=1.0, zorder=3)
        ax.plot(100 * t[0], yy, "o", ms=4.6, mfc=INK, mec=INK, zorder=4)
        ax.annotate(f"{100 * t[0]:.0f}%".replace("-", "−").replace("−0%", "0%"), (100 * t[0], yy), xytext=(0, 4.5),
                    textcoords="offset points", ha="center", fontsize=6, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Share of the embedding's advantage over the tile with logistic\n"
                  "regression that disappears when the pixels are summarized (%)")
    ax.set_title("(a) Summary share", loc="left", fontsize=8, color=INK, pad=6)
    tidy(ax, "x")

    ax = axs[1]
    ax.axvline(0, color=MUTE, lw=0.6, zorder=1)
    for yy, (_, _, _, cost) in zip(y, rows):
        for i, (key, _, _, col) in enumerate(SER):
            e, lo, hi = cost[key]
            yo = yy + (1 - i) * 0.22
            if not np.isnan(lo):
                ax.plot([lo, hi], [yo, yo], color=col, lw=1.0, zorder=2)
            ax.plot(e, yo, "o", ms=3.8, mfc=col, mec=SURF, mew=0.6, zorder=3)
    ax.set_xlabel("Linear-restriction cost\n(GBT minus tuned logistic-regression score)")
    ax.set_title("(b) Cost of a linear rule", loc="left", fontsize=8, color=INK, pad=6)
    tidy(ax, "x")
    ha = [plt.Line2D([], [], ls="", marker="o", ms=4.6, mfc=INK, mec=INK),
          plt.Line2D([], [], ls="", marker="o", ms=4.6, mfc=SURF, mec=INK2, mew=1.0)]
    axs[0].legend(ha, ["(a) tuned penalty, line = 95 % interval", "(a) default penalty"], loc="upper left",
                  bbox_to_anchor=(0.0, -0.25), ncol=1, frameon=False, fontsize=6.5, handletextpad=0.3, borderaxespad=0)
    hb = [plt.Line2D([], [], ls="", marker="o", ms=4, mfc=col, mec=col) for _, _, _, col in SER]
    axs[1].legend(hb, [f"(b) {n}" for _, _, n, _ in SER], loc="upper left", bbox_to_anchor=(0.0, -0.25), ncol=1,
                  frameon=False, fontsize=6.5, handletextpad=0.3, borderaxespad=0)
    for a in axs:
        a.tick_params(axis="y", length=0)
    save(fig, "figureS2_summary_share_cost.png")


if __name__ == "__main__":
    main()
