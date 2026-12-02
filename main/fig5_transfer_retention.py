"""Figure 5: Experiment B, retention across the Oregon-Idaho boundary.

Inputs   exp_b_metrics.csv (from 09_experiment_b.py), bootstrap_exp_b.csv (from 11_bootstrap.py)
Outputs  figure5_transfer_retention.png (in config.FIG_DIR)
"""
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

INK, INK2, GRID, SURF = "#1a1a19", "#52514e", "#e6e5e1", "#ffffff"
SER = [("embedding", "emb", "Prithvi embedding", "#6A93B9"),
       ("statistics", "desc24", "Distributional statistics (24)", "#C74078"),
       ("tile", "spec1024", "Brightness-sorted tile (1,024)", "#C5780F")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": "#bdbcb7",
                     "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "savefig.facecolor": SURF, "axes.facecolor": SURF})


def get(B, cond, flav, q):
    s = B[(B.condition == cond) & (B.flavour == flav) & (B.quantity == q)]
    assert len(s) == 1, (cond, flav, q, len(s))
    return s.iloc[0]


def fmt(v, signed=True, estimate=False):
    t = (f"{v:+.3f}" if signed else f"{v:.3f}").replace("-", "−")
    return "0.000" if estimate and t in ("−0.000", "+0.000") else t


def main():
    Mx = pd.read_csv(os.path.join(C.OUT_DIR, "exp_b_metrics.csv"))
    B = pd.read_csv(os.path.join(C.OUT_DIR, "bootstrap_exp_b.csv"))
    gname = "Oregon-Idaho"
    dirs = {"Oregon": ("o", "Oregon"), "Idaho": ("^", "Idaho")}
    models = [("logreg_tuned", "tuned C", "(a) Linear model with tuned penalty"),
              ("xgboost", "GBT", "(b) Gradient-boosted trees")]
    fig, axs = plt.subplots(1, 2, figsize=(7.48, 3.6), gridspec_kw=dict(wspace=0.16), sharey=True)
    fig.subplots_adjust(bottom=0.24, top=0.80)
    rng = np.random.default_rng(42)
    for c, (mkey, flav, mname) in enumerate(models):
        ax = axs[c]
        ax.axhline(1.0, color=INK, lw=1.1, ls=(0, (6, 4)), zorder=1)
        q = Mx[(Mx.test == "state") & (Mx.model == mkey)]
        p = q.pivot_table(index=["src", "rep"], columns=["kind", "space"], values="macro_f1")
        for i, (key, sp, name, col) in enumerate(SER):
            ret = p[("out_domain", sp)] / p[("in_domain", sp)]
            for src, (mk, _) in dirs.items():
                v = ret.xs(src, level=0).to_numpy()
                x = i + (-0.17 if mk == "o" else 0.17) + rng.uniform(-0.06, 0.06, len(v))
                ax.scatter(x, v, s=9, marker=mk, facecolor=col if mk == "o" else SURF, edgecolor=col,
                           linewidth=0.7, alpha=0.85, zorder=3)
            e = get(B, gname, flav, f"retention {key}")
            ax.errorbar(i, e.estimate, yerr=[[e.estimate - e.lo95], [e.hi95 - e.estimate]], fmt="none",
                        ecolor=INK, elinewidth=1.0, capsize=3, capthick=1.0, zorder=5)
            ax.plot([i - 0.28, i + 0.28], [e.estimate] * 2, color=INK, lw=1.6, zorder=6, solid_capstyle="butt")
            ax.annotate(fmt(e.estimate, False), (i + 0.30, e.estimate), xytext=(2, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=6.5, color=INK)
        d = get(B, gname, flav, "retention emb - stats")
        clear = d.lo95 > 0 or d.hi95 < 0
        ax.set_title(mname, loc="left", fontsize=8, color=INK, pad=14)
        ax.text(0.0, 1.015, f"embedding − statistics: {fmt(d.estimate, estimate=True)} [{fmt(d.lo95)}, {fmt(d.hi95)}]"
                + ("  clear" if clear else "  not clear"), transform=ax.transAxes, fontsize=6.5,
                color=INK if clear else INK2, fontweight="bold" if clear else "normal")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Embedding", "Statistics", "Tile"])
        ax.set_xlim(-0.55, 2.75)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(True, axis="both", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    hs = [plt.Line2D([], [], ls="", marker=mk, ms=4, mfc=INK2 if mk == "o" else SURF, mec=INK2, mew=0.7)
          for mk, _ in dirs.values()]
    axs[1].legend(hs, [lab for _, lab in dirs.values()], loc="upper right", frameon=False, fontsize=6.5,
                  handletextpad=0.3, ncol=2, columnspacing=1.2, bbox_to_anchor=(1.0, -0.13),
                  title="Trained in", title_fontsize=6.5, alignment="right")
    axs[0].set_ylim(0.5, 1.25)
    axs[0].set_ylabel("Retention (out-of-domain ÷ in-domain macro-F1)", fontsize=7.5, color=INK)
    hs = [plt.Line2D([], [], ls="", marker="s", ms=5, mfc=col, mec=col) for _, _, _, col in SER]
    hs.append(plt.Line2D([], [], color=INK, lw=1.6))
    fig.legend(hs, [n for _, _, n, _ in SER] + ["Bootstrap estimate and 95 % interval"], loc="upper center",
               ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.99), handlelength=1.6, columnspacing=1.4)
    os.makedirs(C.FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(C.FIG_DIR, "figure5_transfer_retention.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("wrote figure5_transfer_retention.png")


if __name__ == "__main__":
    main()
