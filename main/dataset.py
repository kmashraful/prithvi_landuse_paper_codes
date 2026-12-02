"""Labeled grids, their three representations, spatial blocks and the Experiment C samplers."""
import os
import numpy as np
import config as C

SEED = 42
PURITY = 0.70
CELL_M = 480.0
N_PER_CLASS = 1000
BLOCK_KM = 50.0
N_FOLDS = 5

# Experiment C classes; Snow & Ice is mapped but not scored
CLASSES = ["Natural Vegetation", "Agricultural", "Natural Landform", "Residential",
           "Water & Wetlands", "Industrial & Resource", "Recreation & Leisure",
           "Commercial & Retail", "Snow & Ice"]
UNRELIABLE = {"Snow & Ice"}

BANDS = ["B", "G", "W", "T4"]
STATS = ["mean", "std", "p10", "p50", "p90", "contrast"]
DESC24_NAMES = [f"{b}_{s}" for b in BANDS for s in STATS]


def load_all(need_spec=True, verbose=True):
    """Embedding, tile and class fractions of every labeled grid, with grid-centre coordinates."""
    d = np.load(C.DATASET, allow_pickle=True)
    lulc_fr = d["lulc_fractions"]
    lulc_ty = [str(s) for s in d["lulc_types"]]
    X_emb = np.ascontiguousarray(d["embeddings"], dtype=np.float32)
    cid = d["cell_id"]
    row = d["row"].astype(np.int64)
    col = d["col"].astype(np.int64)
    transform = np.asarray(d["transform"], dtype=np.float64).ravel()
    crs_epsg = int(d["crs_epsg"])
    ox, oy = float(transform[2]), float(transform[5])
    cx = ox + (col + 0.5) * CELL_M
    cy = oy - (row + 0.5) * CELL_M
    X_spec = None
    spec_ok = np.ones(len(cid), dtype=bool)
    if need_spec:
        tc = np.load(C.TILE, allow_pickle=True)
        assert np.array_equal(tc["cell_id"], cid)
        X_spec = np.ascontiguousarray(tc["spectral_1024"], dtype=np.float32)
        spec_ok = ~np.isnan(X_spec).any(axis=1)
    if verbose:
        print(f"grids={len(cid):,}  X_emb={X_emb.shape}"
              + (f"  X_spec={X_spec.shape}  valid tile={int(spec_ok.sum()):,}" if need_spec else ""))
    return dict(lulc_fr=lulc_fr, lulc_ty=lulc_ty, X_emb=X_emb, X_spec=X_spec, spec_ok=spec_ok,
                cid=cid, row=row, col=col, cx=cx, cy=cy, transform=transform, crs_epsg=crs_epsg)


def load_grid(verbose=True):
    """Class fractions and geometry of the labeled grids."""
    d = np.load(C.DATASET, allow_pickle=True)
    lulc_types = [str(s) for s in d["lulc_types"]]
    fr = d["lulc_fractions"].astype(np.float32)
    row, col = d["row"].astype(np.int64), d["col"].astype(np.int64)
    tr = d["transform"]
    ox, oy = float(tr[2]), float(tr[5])
    cell_m = float(d["cell_m"])
    cx = ox + (col + 0.5) * cell_m
    cy = oy - (row + 0.5) * cell_m
    out = dict(cell_id=d["cell_id"], row=row, col=col, cx=cx, cy=cy,
               lulc_fr=fr, lulc_types=lulc_types,
               grid_W=int(d["grid_W"]), grid_H=int(d["grid_H"]),
               transform=tr, crs_epsg=int(d["crs_epsg"]), cell_m=cell_m)
    if verbose:
        print(f"grid: {len(fr):,} labeled grids | EPSG:{out['crs_epsg']} | {cell_m:.0f} m")
    return out


def load_features(which, verbose=True):
    """which in {'emb', 'spec1024', 'desc24'} -> (N, D) float32 with missing values set to 0."""
    if which == "emb":
        X = np.load(C.DATASET, allow_pickle=True)["embeddings"]
    elif which == "spec1024":
        X = np.load(C.TILE, allow_pickle=True)["spectral_1024"]
    elif which == "desc24":
        X = np.load(C.STATISTICS)["desc24"]
    else:
        raise ValueError(f"unknown feature space {which!r}")
    X = np.asarray(X, dtype=np.float32)
    X = np.where(np.isfinite(X), X, 0.0).astype(np.float32, copy=False)
    if verbose:
        print(f"  features[{which}] = {X.shape}")
    return X


def desc24_from_spec1024(S):
    """The 24 distributional statistics of the tile (index = pixel rank * 4 + component)."""
    T = S.reshape(len(S), 256, 4)
    out = np.empty((len(S), 24), np.float32)
    for b in range(4):
        v = T[:, :, b]
        q = np.percentile(v, [10, 50, 90], axis=1)
        j = b * 6
        out[:, j + 0] = v.mean(1)
        out[:, j + 1] = v.std(1)
        out[:, j + 2] = q[0]
        out[:, j + 3] = q[1]
        out[:, j + 4] = q[2]
        out[:, j + 5] = q[2] - q[0]
    return out


def class_indices(lulc_types):
    return [lulc_types.index(c) for c in CLASSES]


def spatial_blocks(cx, cy, km=BLOCK_KM):
    bx = np.floor(cx / (km * 1000)).astype(np.int64)
    by = np.floor(cy / (km * 1000)).astype(np.int64)
    return bx * 1_000_000 + by


def balanced_pure_sample(fr, gidx, tau=PURITY, n_per_class=N_PER_CLASS, seed=SEED):
    """Up to n_per_class pure grids per class, drawn without replacement. Returns (idx, y)."""
    rng = np.random.default_rng(seed)
    idx, y = [], []
    for li, gi in enumerate(gidx):
        pool = np.where(fr[:, gi] >= tau)[0]
        if pool.size == 0:
            continue
        take = min(pool.size, n_per_class)
        idx.append(rng.choice(pool, take, replace=False))
        y.append(np.full(take, li, np.int32))
    return np.concatenate(idx), np.concatenate(y)


def random_argmax_sample(fr, gidx, n_total, seed=SEED):
    """Uniform draw over grids whose dominant class is in the class set. Returns (idx, y)."""
    rng = np.random.default_rng(seed)
    arg = fr.argmax(1)
    loc = -np.ones(fr.shape[1], np.int32)
    for li, gi in enumerate(gidx):
        loc[gi] = li
    pool = np.where(loc[arg] >= 0)[0]
    n = min(n_total, pool.size)
    pick = rng.choice(pool, n, replace=False)
    return pick, loc[arg[pick]].astype(np.int32)


def memmap_file(name, X):
    """Write X once as float32 .npy in the work folder, so parallel workers can memory-map it."""
    p = os.path.join(C.WORK_DIR, f"{name}.npy")
    if not (os.path.exists(p) and np.load(p, mmap_mode="r").shape == X.shape):
        np.save(p, np.ascontiguousarray(X, dtype=np.float32))
    return p


def grid_states():
    return np.load(C.GRID_STATES, allow_pickle=True)["state"].astype(str)
