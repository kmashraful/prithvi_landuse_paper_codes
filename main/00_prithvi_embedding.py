"""Embed the three 2024 seasonal HLS composites with the frozen Prithvi-EO-2.0 (300M) encoder.

The base 300M model is used, without the temporal and location encoders (coords_encoding is empty), so the
encoder sees only the pixels. Each non-overlapping 224 x 224-pixel window is one sample. The three seasonal
composites are its three frames, in time order (March to May, June to August, September to November). The
output keeps the summer-frame (June to August) token of every 16 x 16-pixel patch: one pixel per patch, 1,024
bands, on the grid of the composites coarsened 16 times. A patch whose summer pixels are all no data is NaN.

Preprocessing follows the model card: bands reordered to B2, B3, B4, B5, B6, B7, reflectance scaled by 10,000,
then standardised with the pretraining mean and std. No-data pixels (0 or NaN) are set to 0 after
standardisation, as in the model's reference inference script.

Needs a CUDA GPU. The weights are downloaded from Hugging Face (ibm-nasa-geospatial/Prithvi-EO-2.0-300M).
Input   config.HLS_SEASONAL_DIR: the tiles HLS_<season>_2024*.tif written by 00_hls_composites.js
Output  config.EMBEDDING_INPUT
"""
import glob
import json
import os
import sys
import time
import numpy as np
import rasterio
import torch
from affine import Affine
from huggingface_hub import snapshot_download
from osgeo import gdal
from rasterio.windows import Window
import config as C

gdal.UseExceptions()

REPO_ID = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M"
CHECKPOINT = "Prithvi_EO_V2_300M.pt"
SEASONS = ["maraprmay", "junjulaug", "septoctnov"]  # frame order; the summer frame is kept
KEEP_FRAME = SEASONS.index("junjulaug")
COMPOSITE_BANDS = ["B4", "B3", "B2", "B5", "B6", "B7"]  # band order of the exported composites
MODEL_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7"]  # band order of the model (B02 ... B07)
REFLECTANCE_SCALE = 10000.0  # GEE HLS bands are reflectance in [0, 1]; the model was trained on x 10,000
WINDOW = 224  # pixels per sample side
PATCH = 16  # pixels per token side
TOKENS = WINDOW // PATCH  # tokens per sample side (14)
WINDOWS_PER_BLOCK = 8  # samples per output block side; an output block is 112 x 112 tokens
BATCH_SIZE = 16
DEVICE = "cuda"


def seasonal_mosaics():
    """One VRT per season over its exported tiles; the three must share one pixel grid."""
    paths = []
    for season in SEASONS:
        tiles = sorted(glob.glob(os.path.join(C.HLS_SEASONAL_DIR, f"HLS_{season}_2024*.tif")))
        if not tiles:
            raise FileNotFoundError(f"no HLS_{season}_2024*.tif in {C.HLS_SEASONAL_DIR}")
        vrt = os.path.join(C.CACHE_DIR, f"hls_{season}_2024.vrt")
        gdal.BuildVRT(vrt, tiles)
        paths.append(vrt)
    grids = set()
    for p in paths:
        with rasterio.open(p) as src:
            assert src.count == len(COMPOSITE_BANDS), f"{p}: {src.count} bands"
            grids.add((src.crs.to_string(), tuple(src.transform)[:6], src.width, src.height))
    assert len(grids) == 1, f"the seasonal composites are on different grids: {grids}"
    return paths


def load_encoder():
    """Pretrained Prithvi-EO-2.0 300M encoder, frozen, in eval mode."""
    model_dir = snapshot_download(repo_id=REPO_ID)
    sys.path.insert(0, model_dir)
    from prithvi_mae import PrithviViT, get_3d_sincos_pos_embed
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)["pretrained_cfg"]
    assert not cfg["coords_encoding"], cfg["coords_encoding"]
    state = torch.load(os.path.join(model_dir, CHECKPOINT), map_location="cpu", weights_only=True)
    state = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    # The positional embedding is a fixed 3D sin-cos table, not a learned weight: check that the stored table
    # (four frames) is that table, then let the encoder build its own for three frames.
    grid = [cfg["num_frames"], cfg["img_size"] // cfg["patch_size"][1], cfg["img_size"] // cfg["patch_size"][2]]
    table = torch.from_numpy(get_3d_sincos_pos_embed(cfg["embed_dim"], grid, add_cls_token=True)).float()
    assert torch.allclose(state.pop("pos_embed")[0], table, atol=1e-5)
    encoder = PrithviViT(img_size=cfg["img_size"], patch_size=cfg["patch_size"], num_frames=len(SEASONS),
                         in_chans=cfg["in_chans"], embed_dim=cfg["embed_dim"], depth=cfg["depth"],
                         num_heads=cfg["num_heads"], mlp_ratio=cfg["mlp_ratio"], coords_encoding=[])
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    assert missing == ["pos_embed"] and not unexpected, (missing, unexpected)
    encoder = encoder.to(DEVICE).eval()
    for p in encoder.parameters():
        p.requires_grad = False
    order = [cfg["bands"].index("B0" + b[1]) for b in MODEL_BANDS]
    assert order == list(range(len(MODEL_BANDS))), cfg["bands"]
    mean = np.asarray(cfg["mean"], np.float32)[:, None, None, None]
    std = np.asarray(cfg["std"], np.float32)[:, None, None, None]
    return encoder, mean, std


def read_block(sources, row, col, size):
    """(bands, frames, size, size) reflectance for the block whose top-left pixel is (row, col); 0 outside."""
    band_idx = [COMPOSITE_BANDS.index(b) + 1 for b in MODEL_BANDS]
    win = Window(col, row, size, size)
    frames = [src.read(band_idx, window=win, boundless=True, fill_value=0, out_dtype="float32") for src in sources]
    return np.stack(frames, axis=1)


@torch.no_grad()
def embed(encoder, x):
    """x (B, 6, 3, 224, 224) standardised -> (B, 1024, 14, 14) summer-frame tokens."""
    tokens = encoder.forward_features(x)[-1][:, 1:, :]  # final normed tokens, cls dropped; ordered (t, h, w)
    tokens = tokens.reshape(x.shape[0], len(SEASONS), TOKENS, TOKENS, -1)[:, KEEP_FRAME]
    return tokens.permute(0, 3, 1, 2)


def embed_block(encoder, mean, std, block):
    """block (6, 3, S, S), S a multiple of 224 -> (1024, S/16, S/16) float32, NaN where summer is all no data."""
    nodata = ~np.isfinite(block) | (block == 0)
    x = np.where(nodata, 0.0, (block * REFLECTANCE_SCALE - mean) / std).astype(np.float32)
    summer_nodata = nodata[:, KEEP_FRAME].all(axis=0)
    n = block.shape[-1] // WINDOW
    out = np.full((encoder.embed_dim, n * TOKENS, n * TOKENS), np.nan, np.float32)
    windows = [(i, j) for i in range(n) for j in range(n)
               if not summer_nodata[i * WINDOW:(i + 1) * WINDOW, j * WINDOW:(j + 1) * WINDOW].all()]
    for k in range(0, len(windows), BATCH_SIZE):
        batch = windows[k:k + BATCH_SIZE]
        xb = np.stack([x[..., i * WINDOW:(i + 1) * WINDOW, j * WINDOW:(j + 1) * WINDOW] for i, j in batch])
        zb = embed(encoder, torch.from_numpy(xb).to(DEVICE)).cpu().numpy()
        for (i, j), z in zip(batch, zb):
            out[:, i * TOKENS:(i + 1) * TOKENS, j * TOKENS:(j + 1) * TOKENS] = z
    patch_nodata = summer_nodata.reshape(n * TOKENS, PATCH, n * TOKENS, PATCH).all(axis=(1, 3))
    out[:, patch_nodata] = np.nan
    return out


def main():
    t0 = time.time()
    encoder, mean, std = load_encoder()
    sources = [rasterio.open(p) for p in seasonal_mosaics()]
    ref = sources[0]
    out_w, out_h = -(-ref.width // PATCH), -(-ref.height // PATCH)
    block_px = WINDOWS_PER_BLOCK * WINDOW
    block_tok = WINDOWS_PER_BLOCK * TOKENS
    profile = dict(driver="GTiff", dtype="float32", count=encoder.embed_dim, width=out_w, height=out_h,
                   crs=ref.crs, transform=ref.transform * Affine.scale(PATCH), nodata=np.nan,
                   compress="zstd", predictor=3, tiled=True, blockxsize=block_tok, blockysize=block_tok,
                   interleave="pixel", BIGTIFF="YES", num_threads="ALL_CPUS")
    blocks = [(r, c) for r in range(0, out_h, block_tok) for c in range(0, out_w, block_tok)]
    with rasterio.open(C.EMBEDDING_INPUT, "w", **profile) as dst:
        for k, (r, c) in enumerate(blocks, 1):
            block = read_block(sources, r * PATCH, c * PATCH, block_px)
            z = embed_block(encoder, mean, std, block)
            h, w = min(block_tok, out_h - r), min(block_tok, out_w - c)
            dst.write(z[:, :h, :w], window=Window(c, r, w, h))
            if k % 50 == 0 or k == len(blocks):
                print(f"block {k}/{len(blocks)} ({time.time() - t0:.0f}s)")
    for src in sources:
        src.close()
    print(f"{out_w} x {out_h} patches, {encoder.embed_dim} bands, {ref.res[0] * PATCH:.6f} deg "
          f"({time.time() - t0:.0f}s) -> {C.EMBEDDING_INPUT}")


if __name__ == "__main__":
    main()
