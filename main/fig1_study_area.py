"""Figure 1: the study area, the dominant class of every labeled grid and the four mapped windows.

Inputs   config.DATASET, config.STATE_BOUNDARIES, config.NEIGHBOUR_UNITS, maps_transfer_label_scarcity.npz
Outputs  figure1_study_area.png (in config.FIG_DIR)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Polygon as MplPolygon
import geopandas as gpd
from pyproj import Transformer
import config as C
import dataset as D
import map_style as fm

NINE = ["Natural Vegetation", "Agricultural", "Natural Landform", "Residential", "Water & Wetlands",
        "Industrial & Resource", "Recreation & Leisure", "Commercial & Retail", "Snow & Ice"]
OCEAN, LAND, LAND_EDGE, GHOST = "#d9e4ea", "#efeeea", "#d3d1cb", "#9e9c95"
FS_LEGEND, FS_LEGEND_TITLE, FS_STATE, FS_PLACE, FS_REGION, FS_CONTEXT = 10, 10.5, 12.5, 9.5, 9, 9
HALO = [pe.withStroke(linewidth=2.6, foreground="white")]
CITIES = [("Seattle", 47.61, -122.33, (5, 2)), ("Portland", 45.52, -122.68, (6, 9)),
          ("Salem", 44.94, -123.03, (-5, -6)), ("Spokane", 47.66, -117.43, None),
          ("Boise", 43.62, -116.20, None)]
REGIONS = [("Puget\nLowland", 46.95, -122.95), ("Coast\nRange", 43.4, -123.85), ("Willamette\nValley", 44.2, -122.5),
           ("Cascade\nRange", 43.05, -122.05), ("Columbia\nPlateau", 46.45, -119.25), ("Snake River Plain", 43.25, -114.35)]
STATE_LABELS = [("Washington", 47.35, -120.25), ("Oregon", 44.05, -119.75), ("Idaho", 44.75, -115.0)]
CONTEXT = [("BRITISH COLUMBIA", 49.35, -121.0, 0), ("ALBERTA", 49.35, -114.2, 0), ("MONTANA", 46.6, -112.0, 0),
           ("WYOMING", 43.2, -110.2, 0), ("CALIFORNIA", 41.65, -122.0, 0), ("NEVADA", 41.65, -117.0, 0),
           ("UTAH", 41.65, -112.6, 0), ("PACIFIC OCEAN", 45.0, -124.75, 90)]


def north_arrow(ax, x, y, size, to_proj):
    lon, lat = Transformer.from_crs(to_proj.target_crs, 4326, always_xy=True).transform(x, y)
    x2, y2 = to_proj.transform(lon, lat + 0.5)
    th = np.arctan2(y2 - y, x2 - x)
    u, v = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    tip, base = np.array([x, y]) + u * size * 0.55, np.array([x, y]) - u * size * 0.45
    half = size * 0.17
    left = MplPolygon([tip, base + v * half, np.array([x, y]) - u * size * 0.22], closed=True,
                      facecolor=fm.INK, edgecolor=fm.INK, lw=0.6, zorder=9)
    right = MplPolygon([tip, base - v * half, np.array([x, y]) - u * size * 0.22], closed=True,
                       facecolor="white", edgecolor=fm.INK, lw=0.6, zorder=9)
    ax.add_patch(left)
    ax.add_patch(right)
    n_at = np.array([x, y]) + u * size * 0.85
    ax.text(n_at[0], n_at[1], "N", ha="center", va="center", fontsize=11, fontweight="bold", color=fm.INK,
            rotation=np.degrees(th) - 90, rotation_mode="anchor", zorder=9)


def scale_bar(ax, x0, y0, km_total, h):
    step = km_total / 4
    for i in range(4):
        ax.add_patch(plt.Rectangle((x0 + i * step * 1000, y0), step * 1000, h,
                                   facecolor=fm.INK if i % 2 == 0 else "white", edgecolor=fm.INK, lw=0.6, zorder=9))
    for k in (0, km_total / 2, km_total):
        ax.text(x0 + k * 1000, y0 - h * 0.8, f"{int(k)}" + (" km" if k == km_total else ""), ha="center",
                va="top", fontsize=9, color=fm.INK, zorder=9)


def main():
    z = np.load(os.path.join(C.OUT_DIR, "maps_transfer_label_scarcity.npz"))
    g = D.load_grid(verbose=False)
    fr, types = g["lulc_fr"], list(g["lulc_types"])
    assert len(fr) == len(z["row"])
    dom = fr.argmax(1)
    code = np.full(len(fr), -1, np.int16)
    for k, c in enumerate(NINE):
        code[dom == types.index(c)] = k
    keep = code >= 0
    epsg = int(z["crs_epsg"])
    st = fm.states_5070(epsg, ["Oregon", "Washington", "Idaho"])
    ctx = gpd.read_file(C.NEIGHBOUR_UNITS).to_crs(epsg=epsg)
    to = Transformer.from_crs(4326, epsg, always_xy=True)

    bx0, by0, bx1, by1 = st.total_bounds
    W = bx1 - bx0
    ext = [bx0 - 0.045 * W, bx1 + 0.30 * W, by0 - 0.07 * W, by1 + 0.06 * W]
    fig_w = 7.48
    fig_h = fig_w * (ext[3] - ext[2]) / (ext[1] - ext[0])
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.995)
    ax.set_facecolor(OCEAN)

    ctx.buffer(1500).plot(ax=ax, color=LAND, edgecolor="none", zorder=0.5)
    ctx.boundary.plot(ax=ax, color=LAND_EDGE, lw=0.6, zorder=0.6)
    st.plot(ax=ax, color=fm.SURF, edgecolor="none", zorder=0.8)
    A, rext = fm.raster(z, np.where(keep)[0], code[keep])
    cm = ListedColormap([fm.CLASS_PAL[c] for c in NINE])
    cm.set_bad((1, 1, 1, 0))
    ax.imshow(A, extent=rext, cmap=cm, norm=BoundaryNorm(np.arange(-0.5, len(NINE)), len(NINE)),
              interpolation="nearest", origin="upper", zorder=1)
    st.boundary.plot(ax=ax, color=fm.INK2, lw=0.6, zorder=3)
    OR = st[st.NAME == "Oregon"].geometry.union_all()
    ID = st[st.NAME == "Idaho"].geometry.union_all()
    border = ID.boundary.intersection(OR.buffer(3000))
    gpd.GeoSeries([border], crs=st.crs).plot(ax=ax, color=fm.INK, lw=2.2, zorder=5)

    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_edgecolor("#8f8d87")
        s.set_linewidth(0.8)

    for name, la, lo, rot in CONTEXT:
        x, y = to.transform(lo, la)
        ax.text(x, y, name, ha="center", va="center", fontsize=FS_CONTEXT, color=GHOST, rotation=rot,
                fontstyle="italic" if name == "PACIFIC OCEAN" else "normal", zorder=2)
    for name, la, lo in STATE_LABELS:
        px, py = to.transform(lo, la)
        ax.text(px, py, name.upper(), ha="center", va="center", fontsize=FS_STATE, fontweight="bold",
                color=fm.INK, zorder=7, path_effects=HALO)
    for name, la, lo in REGIONS:
        x, y = to.transform(lo, la)
        ax.text(x, y, name, ha="center", va="center", fontsize=FS_REGION, color=fm.INK2, style="italic",
                zorder=6, linespacing=1.0, path_effects=HALO)
    for name, la, lo, off in CITIES:
        x, y = to.transform(lo, la)
        ax.plot(x, y, marker="o", ms=4.2, mfc=fm.SURF, mec=fm.INK, mew=1.0, zorder=8)
        if off is not None:
            ax.annotate(name, (x, y), xytext=off, textcoords="offset points", ha="left" if off[0] > 0 else "right",
                        va="bottom" if off[1] > 0 else "top", fontsize=FS_PLACE, color=fm.INK, zorder=8,
                        path_effects=HALO)

    wins = [("Portland–Salem", tuple(z["scarcity_window"]))]
    for name, la, lo, _ in fm.LU_WINDOWS:
        cx, cy = to.transform(lo, la)
        wins.append((name.split(",")[0], (cx - fm.LU_WIN_KM[0] * 500, cy - fm.LU_WIN_KM[1] * 500,
                                         cx + fm.LU_WIN_KM[0] * 500, cy + fm.LU_WIN_KM[1] * 500)))
    for name, (x0, y0, x1, y1) in wins:
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=fm.INK, lw=1.1, zorder=8))
    lab = {"Boise": ("left", "bottom", (3, 1), lambda b: (b[2], b[3])),
           "Spokane": ("left", "bottom", (3, 1), lambda b: (b[2], b[3])),
           "Upper Klamath Lake": ("left", "top", (0, -3), lambda b: (b[0], b[1]))}
    for name, b in wins:
        if name in lab:
            ha, va, off, anchor = lab[name]
            ax.annotate(name, anchor(b), xytext=off, textcoords="offset points", ha=ha, va=va,
                        fontsize=FS_PLACE, color=fm.INK, zorder=8, path_effects=HALO)

    items = [(c, fm.CLASS_PAL[c]) for c in NINE]
    lg = ax.legend(fm.patches(items), [n for n, _ in items], loc="upper right", bbox_to_anchor=(0.992, 0.985),
                   frameon=True, fontsize=FS_LEGEND, title="Land-use class", title_fontsize=FS_LEGEND_TITLE,
                   handlelength=1.4, handleheight=1.1, labelspacing=0.45, borderpad=0.7, handletextpad=0.6)
    lg.get_frame().set_facecolor("white")
    lg.get_frame().set_edgecolor("#bdbcb7")
    lg.get_frame().set_linewidth(0.6)
    lg.get_frame().set_alpha(0.95)
    lg._legend_box.align = "left"
    lg.get_title().set_fontweight("bold")
    lg.set_zorder(10)

    Wx, Hy = ext[1] - ext[0], ext[3] - ext[2]
    col_mid = ext[1] - 0.115 * Wx
    north_arrow(ax, col_mid, ext[2] + 0.30 * Hy, 0.085 * Hy, to)
    scale_bar(ax, col_mid - 100_000, ext[2] + 0.11 * Hy, 200, 0.014 * Hy)
    fm.save(fig, "figure1_study_area.png")


if __name__ == "__main__":
    main()
