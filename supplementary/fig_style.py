"""Shared style and helpers for Supplementary Figures S1 and S2."""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import C

INK, INK2, GRID, SURF, MUTE = "#1a1a19", "#52514e", "#e6e5e1", "#ffffff", "#9b9a95"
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


def tidy(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def fmt(v, signed=True, estimate=False):
    """A point estimate that rounds to zero is printed unsigned; interval bounds keep their sign."""
    t = (f"{v:+.3f}" if signed else f"{v:.3f}").replace("-", "−")
    return "0.000" if estimate and t in ("−0.000", "+0.000") else t


def save(fig, name):
    os.makedirs(C.FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(C.FIG_DIR, name), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)
