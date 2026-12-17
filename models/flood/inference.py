"""Inference utilities matched to the existing Sen1Floods11 U-Net checkpoint."""
import numpy as np
import torch
import rasterio
from rasterio.windows import Window
from .unet import UNet


def load_model(checkpoint_path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("config", {})
    model = UNet(int(cfg.get("in_channels", 2)), int(cfg.get("base_channels", 16)))
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, ckpt, device


def robust_normalize(arr, lower=2, upper=98):
    arr = arr.astype(np.float32, copy=False)
    out = np.zeros_like(arr, dtype=np.float32)
    for i, band in enumerate(arr):
        valid = np.isfinite(band)
        if not valid.any():
            continue
        lo, hi = np.percentile(band[valid], [lower, upper])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(np.nanmin(band[valid])), float(np.nanmax(band[valid]))
        if hi <= lo:
            hi = lo + 1e-6
        out[i] = np.clip((band - lo) / (hi - lo), 0, 1)
        out[i][~valid] = 0
    return out


def _starts(length, tile, stride):
    if length <= tile:
        return [0]
    values = list(range(0, length - tile + 1, stride))
    if values[-1] != length - tile:
        values.append(length - tile)
    return values


@torch.no_grad()
def predict_geotiff(input_path, checkpoint_path, probability_path, mask_path,
                    threshold=0.5, tile_size=256, overlap=32, batch_size=4):
    """Run batched overlapping tile inference and retain CRS/affine metadata."""
    model, ckpt, device = load_model(checkpoint_path)
    cfg = ckpt.get("config", {})
    bands = cfg.get("band_indexes", [1, 2])
    channels = int(cfg.get("in_channels", 2))
    bands = list(bands)[:channels]
    if len(bands) != channels or overlap < 0 or overlap >= tile_size:
        raise ValueError("Invalid checkpoint band configuration or overlap.")
    with rasterio.open(input_path) as src:
        if src.count < max(bands):
            raise ValueError(f"Input has {src.count} bands; model requires bands {bands}.")
        hgt, wid = src.height, src.width
        acc = np.zeros((hgt, wid), np.float32)
        weights = np.zeros((hgt, wid), np.float32)
        valid_map = np.zeros((hgt, wid), bool)
        jobs = [(y, x) for y in _starts(hgt, tile_size, tile_size-overlap)
                       for x in _starts(wid, tile_size, tile_size-overlap)]
        batch, locations = [], []
        wy = np.maximum(np.hanning(tile_size + 2)[1:-1], 0.05).astype(np.float32)
        wx = np.maximum(np.hanning(tile_size + 2)[1:-1], 0.05).astype(np.float32)
        weight_full = np.outer(wy, wx)
        for j, (top, left) in enumerate(jobs):
            hh, ww = min(tile_size, hgt-top), min(tile_size, wid-left)
            data = src.read(indexes=bands, window=Window(left, top, tile_size, tile_size),
                            boundless=True, fill_value=np.nan)
            valid = np.isfinite(data).all(axis=0)
            batch.append(robust_normalize(data))
            locations.append((top, left, hh, ww, valid))
            if len(batch) == batch_size or j == len(jobs)-1:
                preds = torch.sigmoid(model(torch.from_numpy(np.stack(batch)).float().to(device)))
                preds = preds[:, 0].cpu().numpy()
                for pred, (y, x, h, w, v) in zip(preds, locations):
                    wt = weight_full[:h, :w] * v[:h, :w]
                    acc[y:y+h, x:x+w] += pred[:h, :w] * wt
                    weights[y:y+h, x:x+w] += wt
                    valid_map[y:y+h, x:x+w] |= v[:h, :w]
                batch, locations = [], []
        prob = np.divide(acc, weights, out=np.zeros_like(acc), where=weights > 0)
        prob[~valid_map] = np.nan
        profile = src.profile.copy()
        profile.update(count=1, dtype="float32", nodata=np.nan, compress="deflate")
        with rasterio.open(probability_path, "w", **profile) as dst:
            dst.write(prob, 1)
        profile.update(dtype="uint8", nodata=255)
        mask = np.full((hgt, wid), 255, np.uint8)
        mask[valid_map] = (prob[valid_map] >= float(threshold)).astype(np.uint8)
        with rasterio.open(mask_path, "w", **profile) as dst:
            dst.write(mask, 1)
    return {"probability_path": str(probability_path), "mask_path": str(mask_path),
            "threshold": float(threshold), "device": str(device), "width": wid,
            "height": hgt, "valid_pixels": int(valid_map.sum()),
            "flood_pixels": int((mask == 1).sum()),
            "checkpoint_epoch": ckpt.get("epoch"),
            "best_validation_iou": ckpt.get("best_val_iou")}
