"""Figure 2: the three representations of one agricultural grid (44.81 N, 122.72 W).

The tile is recomputed from the HLS pixels and checked against config.TILE.
Inputs   config.DATASET, config.TILE, config.HLS_RASTER
Outputs  figure2_representations.png (in config.FIG_DIR)
"""
import numpy as np
import rasterio
from rasterio.windows import Window
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import config as C
import dataset as D
import map_style as fm
import tasseled_cap as tc

DEMO = 116770
SUB = 16
COMPONENTS = ["Brightness", "Greenness", "Wetness", "Fourth"]
STAT_HEADS = ["Mean", "SD", "P10", "P50", "P90", "Range"]
TERRACE, MIST = "#688231", "#D6D6CC"
GOLD_LINE = "#B5861F"
EMB_RAMP = ["#688231", "#8d9542", "#b3a953", "#d8bc65", "#ffd077"]
COMP_COL = {"Brightness": GOLD_LINE, "Greenness": TERRACE, "Wetness": "#6A93B9", "Fourth": "#606060"}
LINEAR_FILL = MIST
INK, INK2, SURF = fm.INK, fm.INK2, fm.SURF
W_IN, H_IN = 7.48, 5.66
F_TITLE, F_BODY = 10, 8.5


def load():
    d = np.load(C.DATASET, allow_pickle=True)
    row, col = int(d["row"][DEMO]), int(d["col"][DEMO])
    emb = np.asarray(d["embeddings"][DEMO], np.float64)
    z = np.load(C.TILE, allow_pickle=True)
    assert int(z["cell_id"][DEMO]) == int(d["cell_id"][DEMO])
    stored = np.asarray(z["spectral_1024"][DEMO], np.float64)
    with rasterio.open(C.HLS_RASTER) as src:
        raw = src.read(window=Window(col * SUB, row * SUB, SUB, SUB)).astype(np.float32)
    comps = np.tensordot(np.asarray(tc.TC_COEFS[:4], np.float32), raw[tc.BAND_REORDER_IDX],
                         axes=([1], [0])).reshape(4, SUB * SUB)
    order = np.argsort(comps[0])[::-1]
    tile = comps[:, order].T.reshape(-1).astype(np.float64)
    assert np.allclose(tile, stored, atol=1e-5), f"recomputed tile differs from config.TILE by {np.abs(tile - stored).max():.2e}"
    stats = D.desc24_from_spec1024(tile[None, :].astype(np.float32))[0].reshape(4, 6)
    return raw, emb, tile.reshape(SUB * SUB, 4), stats


def fmt(v):
    s = f"{v:.2f}"
    if s == "-0.00":
        s = "0.00"
    return s.replace("-", "−")


def X(inch):
    return inch / W_IN


def Y(inch):
    return inch / H_IN


def panel_title(fig, x_in, y_in, title, sub):
    fig.text(X(x_in), Y(y_in), title, color=INK, fontsize=F_TITLE, ha="left", va="baseline")
    fig.text(X(x_in), Y(y_in - 0.20), sub, color=INK2, fontsize=F_BODY, ha="left", va="baseline")


def arrow(fig, ov, x0_in, x1_in, y_in, label):
    ov.annotate("", xy=(X(x1_in), Y(y_in)), xytext=(X(x0_in), Y(y_in)), xycoords="figure fraction",
                textcoords="figure fraction",
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=9))
    fig.text(X((x0_in + x1_in) / 2), Y(y_in + 0.07), label, color=INK2, fontsize=F_BODY, ha="center",
             va="bottom", style="italic", linespacing=1.15)


def main():
    raw, emb, T, stats = load()
    fig = plt.figure(figsize=(W_IN, H_IN))
    ov = fig.add_axes([0, 0, 1, 1])
    ov.axis("off")
    ov.set_zorder(0)
    LX, RR = 0.05, 7.43
    SIDE = (RR - 2.40) / 64 * 16
    TOP = H_IN - 0.20
    IMG_TOP = TOP - 0.36

    panel_title(fig, LX, TOP, "(a) One 480 m grid", "16 × 16 pixels of 30 m, true color")
    iy = IMG_TOP - SIDE
    ax = fig.add_axes([X(LX), Y(iy), X(SIDE), Y(SIDE)])
    rgb = np.moveaxis(raw[[0, 1, 2]], 0, -1)
    lo, hi = np.percentile(rgb, 1), np.percentile(rgb, 99)
    ax.imshow(np.clip((rgb - lo) / (hi - lo), 0, 1) ** 0.8, interpolation="nearest", extent=[0, SUB, SUB, 0])
    for k in range(1, SUB):
        ax.axhline(k, color=SURF, lw=0.25, alpha=0.45)
        ax.axvline(k, color=SURF, lw=0.25, alpha=0.45)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(INK2)
        s.set_linewidth(0.6)

    BX = 2.40
    panel_title(fig, BX, TOP, "(b) Prithvi-EO-2.0 embedding", "1,024 values in index order, 64 per row")
    SH = (RR - BX) / 64 * 16
    ax = fig.add_axes([X(BX), Y(IMG_TOP - SH), X(RR - BX), Y(SH)])
    cmap = LinearSegmentedColormap.from_list("green_yellow", EMB_RAMP)
    vlo, vhi = np.percentile(emb, 2), np.percentile(emb, 98)
    ax.imshow(emb.reshape(16, 64), cmap=cmap, vmin=vlo, vmax=vhi, aspect="auto", interpolation="nearest")
    for k in range(1, 16):
        ax.axhline(k - 0.5, color=SURF, lw=0.25, alpha=0.45)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(INK2)
        s.set_linewidth(0.6)
    cy = IMG_TOP - SH - 0.20
    BW = 0.60
    bx = RR - 1.10 - BW
    cax = fig.add_axes([X(bx), Y(cy - 0.06), X(BW), Y(0.12)])
    cax.imshow(np.linspace(0, 1, 64)[None, :], cmap=cmap, aspect="auto")
    cax.set_xticks([])
    cax.set_yticks([])
    for s in cax.spines.values():
        s.set_edgecolor(INK2)
        s.set_linewidth(0.5)
    fig.text(X(bx - 0.06), Y(cy), f"Smaller (≤ {fmt(vlo)})", color=INK2, fontsize=F_BODY, ha="right", va="center")
    fig.text(X(bx + BW + 0.06), Y(cy), f"Larger (≥ {fmt(vhi)})", color=INK2, fontsize=F_BODY, ha="left", va="center")
    fig.text(X(bx + BW / 2), Y(cy - 0.24), "(colors show value only)", color=INK2, fontsize=F_BODY,
             ha="center", va="baseline")

    arrow(fig, ov, LX + SIDE + 0.08, BX - 0.10, IMG_TOP - SIDE / 2, "frozen\nencoder")
    ax_x = LX + SIDE / 2
    a_top, a_bot = iy - 0.08, iy - 0.46
    ov.annotate("", xy=(X(ax_x), Y(a_bot)), xytext=(X(ax_x), Y(a_top)), xycoords="figure fraction",
                textcoords="figure fraction",
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=9))
    fig.text(X(ax_x + 0.10), Y((a_top + a_bot) / 2), "tasseled cap, brightness sort", color=INK2,
             fontsize=F_BODY, ha="left", va="center", style="italic")

    CX = LX + 0.92
    TW, GAP = 2.75, 0.45
    DX0 = CX + TW + GAP
    DW = RR - DX0
    CT = a_bot - 0.24
    panel_title(fig, LX, CT, "(c) Brightness-sorted tile", "1,024 values")
    panel_title(fig, DX0, CT, "(d) Distributional statistics", "24 values")
    RH, RG = 0.40, 0.12
    HEAD = CT - 0.48
    RTOP = HEAD - 0.10
    x = np.arange(1, SUB * SUB + 1)
    cw = DW / 6
    for j, h in enumerate(STAT_HEADS):
        fig.text(X(DX0 + (j + 0.5) * cw), Y(HEAD), h, color=INK2, fontsize=F_BODY, ha="center", va="baseline")
    linear = {(b, 0) for b in range(4)} | {(0, j) for j in (2, 3, 4, 5)}
    for b, name in enumerate(COMPONENTS):
        y0 = RTOP - RH - b * (RH + RG)
        ax = fig.add_axes([X(CX), Y(y0), X(TW), Y(RH)])
        v = T[:, b]
        ax.plot(x, v, color=COMP_COL[name], lw=0.9, solid_capstyle="round")
        pad = 0.12 * (v.max() - v.min())
        ax.set_ylim(v.min() - pad, v.max() + pad)
        ax.set_xlim(1, SUB * SUB)
        ax.set_yticks([])
        ax.set_xticks([1, 64, 128, 192, 256])
        last = b == 3
        ax.tick_params(axis="x", length=3 if last else 0, width=0.6, colors=INK2, labelsize=F_BODY,
                       labelbottom=last)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        fig.text(X(CX - 0.07), Y(y0 + RH / 2), name, color=INK, fontsize=F_BODY, ha="right", va="center")
        ov.plot([X(DX0 - 0.27), X(DX0 - 0.09)], [Y(y0 + RH / 2)] * 2, color=COMP_COL[name], lw=3.0,
                solid_capstyle="round", transform=fig.transFigure, zorder=2)
        for j in range(6):
            if (b, j) in linear:
                ov.add_patch(Rectangle((X(DX0 + j * cw + 0.03), Y(y0 + 0.03)), X(cw - 0.06), Y(RH - 0.06),
                                       transform=fig.transFigure, fc=LINEAR_FILL, ec="none", zorder=1))
            fig.text(X(DX0 + (j + 0.5) * cw), Y(y0 + RH / 2), fmt(stats[b, j]), color=INK, fontsize=F_BODY,
                     ha="center", va="center", zorder=3)
    ybot = RTOP - 4 * RH - 3 * RG
    fig.text(X(CX + TW / 2), Y(ybot - 0.42), "Pixel rank, brightest to darkest", color=INK2, fontsize=F_BODY,
             ha="center", va="baseline")
    ov.add_patch(Rectangle((X(DX0 + 0.03), Y(ybot - 0.45)), X(0.22), Y(0.15), transform=fig.transFigure,
                           fc=LINEAR_FILL, ec="none"))
    fig.text(X(DX0 + 0.31), Y(ybot - 0.42), "Weighted sum of tile values", color=INK2, fontsize=F_BODY,
             ha="left", va="baseline")
    fm.save(fig, "figure2_representations.png")


if __name__ == "__main__":
    main()
