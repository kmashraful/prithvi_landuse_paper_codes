"""Supplementary Figure S1: Experiment C, eight-class macro-F1 with 95 % block-bootstrap intervals.

Inputs   bootstrap_exp_c.csv (from main/11_bootstrap.py, in config.OUT_DIR)
Outputs  figureS1_experiment_c_macro_f1.png (in config.FIG_DIR)
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from common import C
from fig_style import INK, INK2, SER, SURF, fmt, get, save, tidy

GROUPS = [("tuned C", "linear", "Logistic\nregression,\ntuned penalty"), ("GBT", "GBT", "Gradient-boosted\ntrees"),
          ("default C", "linear", "Logistic\nregression,\ndefault penalty")]
SAMPLES = [("balanced sample", "(a) Balanced sample"), ("proportional sample", "(b) Proportional sample")]


def main():
    B = pd.read_csv(os.path.join(C.OUT_DIR, "bootstrap_exp_c.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(7.48, 3.0), gridspec_kw=dict(wspace=0.16), sharey=True)
    for ax, (samp, title) in zip(axs, SAMPLES):
        cond = f"{samp}, 8 classes"
        for g, (flav, mo, _) in enumerate(GROUPS):
            for i, (key, _, _, col) in enumerate(SER):
                e = get(B, cond, flav, f"macro-F1 {key}, {mo}")
                x = g + (i - 1) * 0.24
                hollow = flav == "default C"
                ax.errorbar(x, e.estimate, yerr=[[e.estimate - e.lo95], [e.hi95 - e.estimate]], fmt="none",
                            ecolor=col, elinewidth=1.0, capsize=0, alpha=0.6 if hollow else 1.0, zorder=3)
                ax.plot(x, e.estimate, "o", ms=5, mfc=SURF if hollow else col, mec=col, mew=1.1, zorder=4)
                ax.annotate(f"{e.estimate:.3f}", (x, e.hi95), xytext=(0, 2.5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=5.6, color=INK, rotation=90)
        st = get(B, cond, "tuned C", "stats - tile, linear")
        ax.text(0.0, 1.02, f"statistics − tile, tuned logistic regression:\n"
                           f"{fmt(st.estimate, estimate=True)} [{fmt(st.lo95)}, {fmt(st.hi95)}]",
                transform=ax.transAxes, fontsize=6.5, color=INK2)
        ax.set_title(title, loc="left", fontsize=8, color=INK, pad=24)
        ax.set_xticks(range(3))
        ax.set_xticklabels([g[2] for g in GROUPS], fontsize=6.8)
        ax.set_xlim(-0.5, 2.5)
        tidy(ax, grid_axis="both")
    axs[0].set_ylabel("Eight-class macro-F1")
    axs[0].set_ylim(0.2, 0.8)
    hs = [plt.Line2D([], [], ls="", marker="o", ms=5, mfc=col, mec=col) for _, _, _, col in SER]
    hs.append(plt.Line2D([], [], ls="", marker="o", ms=5, mfc=SURF, mec=INK2, mew=1.1))
    fig.legend(hs, [n for _, _, n, _ in SER] + ["Default penalty (hollow markers)"], loc="upper center", ncol=4,
               frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.14), handlelength=1.2, columnspacing=1.4)
    save(fig, "figureS1_experiment_c_macro_f1.png")


if __name__ == "__main__":
    main()
