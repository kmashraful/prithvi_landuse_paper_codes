"""Figure 3: Experiment A, macro-AUC against the number of training labels, and the linear-restriction cost.

Inputs   bootstrap_exp_a.csv (from 11_bootstrap.py)
Outputs  figure3_label_efficiency.png (in config.FIG_DIR)
"""
import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

INK, INK2, GRID, SURF = "#1a1a19", "#52514e", "#e6e5e1", "#ffffff"
SER = [("embedding", "Prithvi embedding", "#6A93B9"),
       ("statistics", "Distributional statistics (24)", "#C74078"),
       ("tile", "Brightness-sorted tile (1,024)", "#C5780F")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": "#bdbcb7",
                     "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "savefig.facecolor": SURF, "axes.facecolor": SURF})


def series(B, flavour, quantity):
    q = B[(B.flavour == flavour) & (B.quantity == quantity)].copy()
    q["labels"] = q.condition.str.extract(r"(\d+)").astype(int)
    return q.sort_values("labels")


def draw(ax, q, colour, z=3, dashed=False):
    x = q["labels"].to_numpy()
    ax.fill_between(x, q.lo95, q.hi95, color=colour, alpha=0.10, lw=0, zorder=z - 1)
    ax.plot(x, q.estimate, color=colour, lw=1.5 if not dashed else 1.1, ls=(0, (4, 2)) if dashed else "-",
            solid_capstyle="round", zorder=z)
    if not dashed:
        ax.plot(x, q.estimate, "o", ms=4.2, mfc=colour, mec=SURF, mew=1.0, zorder=z + 1)


def end_label(ax, x, y, text, dy=0.0):
    ax.annotate(text, (x, y), xytext=(5, dy), textcoords="offset points", va="center", ha="left",
                color=INK, fontsize=7)


def style(ax, title, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:,}" for t in ticks], fontsize=6.5)
    ax.minorticks_off()
    ax.grid(True, axis="both", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Training labels")
    ax.set_title(title, loc="left", fontsize=8, color=INK, pad=6)


def main():
    B = pd.read_csv(os.path.join(C.OUT_DIR, "bootstrap_exp_a.csv"))
    ticks = sorted(series(B, "tuned C", "macro-AUC embedding, linear")["labels"].tolist())
    W, H = 7.48, 5.70
    PW, PH, GAPX = 3.00, 1.90, 0.85
    LX = 0.55
    TOPY = H - 0.55 - PH
    BOTY = TOPY - 1.05 - PH
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes([LX / W, TOPY / H, PW / W, PH / H])
    ax_b = fig.add_axes([(LX + PW + GAPX) / W, TOPY / H, PW / W, PH / H])
    cx = (LX + (LX + 2 * PW + GAPX)) / 2
    ax_c = fig.add_axes([(cx - PW / 2) / W, BOTY / H, PW / W, PH / H])
    axs = [ax_a, ax_b, ax_c]

    ax = axs[0]
    ends = []
    for key, name, col in SER:
        q = series(B, "tuned C", f"macro-AUC {key}, linear")
        draw(ax, q, col)
        ends.append((q["labels"].iloc[-1], q.estimate.iloc[-1]))
    for (x, y) in ends:
        end_label(ax, x, y, f"{y:.3f}")
    style(ax, "(a) Linear model with tuned penalty", ticks)
    ax.set_ylabel("Macro one-vs-rest AUC")

    ax = axs[1]
    for key, name, col in SER:
        draw(ax, series(B, "GBT", f"macro-AUC {key}, GBT"), col)
    ref = series(B, "tuned C", "macro-AUC embedding, linear")
    draw(ax, ref, SER[0][2], z=2, dashed=True)
    e = series(B, "GBT", "macro-AUC embedding, GBT")
    end_label(ax, e["labels"].iloc[-1], e.estimate.iloc[-1], f"{e.estimate.iloc[-1]:.3f}", dy=3)
    style(ax, "(b) Gradient-boosted trees", ticks)
    ylo = min(axs[0].get_ylim()[0], ax.get_ylim()[0])
    yhi = max(axs[0].get_ylim()[1], ax.get_ylim()[1])
    for a in axs[:2]:
        a.set_ylim(ylo, yhi)

    ax = axs[2]
    ax.axhline(0, color=INK, lw=1.1, ls=(0, (6, 4)), zorder=1)
    ends = []
    for key, name, col in SER:
        q = series(B, "tuned C", f"linear-restriction cost {key}")
        draw(ax, q, col)
        ends.append((q["labels"].iloc[-1], q.estimate.iloc[-1]))
    ys = sorted(range(3), key=lambda i: ends[i][1])
    for rank, i in enumerate(ys):
        dy = 0
        if rank > 0 and abs(ends[i][1] - ends[ys[rank - 1]][1]) < 0.008:
            dy = 5
        end_label(ax, ends[i][0], ends[i][1], f"{ends[i][1]:+.3f}", dy=dy)
    style(ax, "(c) Cost of a linear rule", ticks)
    ax.set_ylabel("GBT minus linear macro-AUC")

    handles = [plt.Line2D([], [], color=c, lw=1.5, marker="o", ms=4.2, mfc=c, mec=SURF, mew=1.0) for _, _, c in SER]
    handles.append(plt.Line2D([], [], color=SER[0][2], lw=1.1, ls=(0, (4, 2))))
    fig.legend(handles, [n for _, n, _ in SER] + ["Embedding, linear model (panel b)"], loc="upper center",
               ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, (H - 0.12) / H), handlelength=2.2,
               columnspacing=1.6)
    os.makedirs(C.FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(C.FIG_DIR, "figure3_label_efficiency.png"), dpi=600, bbox_inches="tight")
    print("wrote figure3_label_efficiency.png")


if __name__ == "__main__":
    main()
