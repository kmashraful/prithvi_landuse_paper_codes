"""Shared colours, rasterisation and layout helpers for the map figures."""
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import geopandas as gpd
import config as C

INK, INK2, SURF, LINE = "#1a1a19", "#52514e", "#ffffff", "#6f6e69"
CELL = 480.0
CLASS_PAL = {"Natural Vegetation": "#7fbc41", "Agricultural": "#f1d55a", "Natural Landform": "#6b4423",
             "Residential": "#e34948", "Water & Wetlands": "#1c5cab", "Military & Security": "#252525",
             "Industrial & Resource": "#3f007d", "Recreation & Leisure": "#f781bf",
             "Commercial & Retail": "#ae017e", "Snow & Ice": "#7fc8f8"}
EMB_C, STAT_C, RIGHT_C, WRONG_C = "#6A93B9", "#C74078", "#3C5A14", "#c8c7c2"
ERR = [("None", "#95d1bd"), ("1–3", "#fdb702"), ("4–7", "#d62828"), ("8–10", "#022e4b")]
SHARE = [("under 10 %", "#95d1bd"), ("10–25 %", "#fdb702"), ("25–50 %", "#f77f03"),
         ("50–75 %", "#d62828"), ("75 % or more", "#022e4b")]
LU_WINDOWS = [("Boise, Idaho", 43.60, -116.40, [("Boise", 43.615, -116.20), ("Nampa", 43.54, -116.56)]),
              ("Spokane, Washington", 47.66, -117.43, [("Spokane", 47.66, -117.43)]),
              ("Upper Klamath Lake, Oregon", 42.45, -121.95, [])]
LU_WIN_KM = (60, 45)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": "#bdbcb7",
                     "axes.linewidth": 0.6, "savefig.facecolor": SURF, "axes.facecolor": SURF})


def grid_geo(z):
    tr = z["transform"]
    return float(tr[2]), float(tr[5])


def raster(z, idx, values, bounds=None, pad=4):
    """Grid values -> masked image and its extent. z holds row, col and transform of all labeled grids."""
    ox, oy = grid_geo(z)
    r, c = z["row"][idx], z["col"][idx]
    if bounds is None:
        r0, r1, c0, c1 = r.min() - pad, r.max() + pad, c.min() - pad, c.max() + pad
    else:
        x0, y0, x1, y1 = bounds
        c0, c1 = int(np.floor((x0 - ox) / CELL)), int(np.ceil((x1 - ox) / CELL))
        r0, r1 = int(np.floor((oy - y1) / CELL)), int(np.ceil((oy - y0) / CELL))
    A = np.full((r1 - r0 + 1, c1 - c0 + 1), -1, np.int16)
    keep = (r >= r0) & (r <= r1) & (c >= c0) & (c <= c1)
    A[r[keep] - r0, c[keep] - c0] = values[keep]
    ext = [ox + c0 * CELL, ox + (c1 + 1) * CELL, oy - (r1 + 1) * CELL, oy - r0 * CELL]
    return np.ma.masked_less(A, 0), ext


def show(ax, A, ext, colours):
    cm = ListedColormap(colours)
    cm.set_bad(SURF)
    ax.imshow(A, extent=ext, cmap=cm, norm=BoundaryNorm(np.arange(-0.5, len(colours)), len(colours)),
              interpolation="nearest", origin="upper", zorder=1)


def frame(ax, ext, states, title, sub=None):
    if states is not None:
        states.boundary.plot(ax=ax, color=LINE, lw=0.45, zorder=3)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    nsub = sub.count("\n") + 1 if sub else 0
    ax.set_title(title, loc="left", fontsize=8, color=INK, pad=4 + 9 * nsub)
    if sub:
        ax.text(0.0, 1.012, sub, transform=ax.transAxes, fontsize=6.4, color=INK2, va="bottom", linespacing=1.25)


def patches(items):
    return [Patch(facecolor=c, edgecolor="#9b9a95", lw=0.3) for _, c in items]


def legend(where, items, ncol, title=None, anchor=(0.5, -0.03), loc="upper center"):
    return where.legend(patches(items), [n for n, _ in items], loc=loc, bbox_to_anchor=anchor, ncol=ncol,
                        frameon=False, fontsize=6.5, handlelength=1.1, handleheight=0.9, columnspacing=1.2,
                        handletextpad=0.4, title=title, title_fontsize=6.7)


def states_5070(epsg, names):
    g = gpd.read_file(C.STATE_BOUNDARIES).to_crs(epsg=epsg)
    return g[g.NAME.isin(names)]


def save(fig, name):
    os.makedirs(C.FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(C.FIG_DIR, name), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def shares(oc, s):
    return [float(np.mean(oc[s] == k)) for k in range(4)]


def transfer_arrays(z):
    """Both transfer directions joined: Idaho grids (models trained in Oregon), then Oregon grids."""
    keys = ("transfer_Oregon_to_Idaho", "transfer_Idaho_to_Oregon")
    get = lambda k, f: z[f"{k}_{f}"]
    idx = np.concatenate([get(k, "idx") for k in keys])
    y = np.concatenate([get(k, "y") for k in keys]).astype(np.int16)
    sc = np.concatenate([get(k, "scored") for k in keys])
    oc = np.concatenate([get(k, "outcome") for k in keys]).astype(np.int16)
    wrong_emb = np.concatenate([(get(k, "pred_emb") != get(k, "y")[None]).sum(0) for k in keys])
    wrong_stats = np.concatenate([(get(k, "pred_stats") != get(k, "y")[None]).sum(0) for k in keys])
    return idx, y, sc, oc, wrong_emb, wrong_stats, list(get(keys[0], "classes")), keys
