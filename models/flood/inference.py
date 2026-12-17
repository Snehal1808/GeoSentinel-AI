"""Memory-bounded inference for the existing Sen1Floods11 U-Net checkpoint."""
from functools import lru_cache
from pathlib import Path
import os
import tempfile
import threading

import numpy as np
import torch
import rasterio
from rasterio.windows import Window
from .unet import UNet

# A single cached model and one inference at a time keep the 512 MB Render
# instance from loading duplicate checkpoints or overlapping activation tensors.
torch.set_num_threads(max(1, int(os.getenv("TORCH_NUM_THREADS", "1"))))
_INFERENCE_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load_model_cached(checkpoint_path, checkpoint_mtime, device_name):
    device = torch.device(device_name)
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("config", {})
    model = UNet(int(cfg.get("in_channels", 2)), int(cfg.get("base_channels", 16)))
    state_dict = ckpt.pop("model_state_dict")
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    model.to(device).eval()
    return model, ckpt, device


def load_model(checkpoint_path, device=None):
    path = str(Path(checkpoint_path).resolve())
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    device_name = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return _load_model_cached(path, Path(path).stat().st_mtime_ns, device_name)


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


@torch.inference_mode()
def predict_geotiff(input_path, checkpoint_path, probability_path, mask_path,
                    threshold=0.5, tile_size=256, overlap=32, batch_size=1):
    """Predict overlapping tiles using disk-backed accumulators and windowed output writes.

    batch_size is retained for API compatibility; memory-safe inference intentionally
    processes one tile at a time on small CPU instances.
    """
    if tile_size < 32 or tile_size % 16 or overlap < 0 or overlap >= tile_size:
        raise ValueError("tile_size must be >=32 and divisible by 16; overlap must be smaller.")
    with _INFERENCE_LOCK:
        model, ckpt, device = load_model(checkpoint_path)
        cfg = ckpt.get("config", {})
        bands = list(cfg.get("band_indexes", [1, 2]))[:int(cfg.get("in_channels", 2))]
        channels = int(cfg.get("in_channels", 2))
        if len(bands) != channels:
            raise ValueError("Checkpoint band configuration does not match its input channels.")

        with rasterio.open(input_path) as src:
            if src.count < max(bands):
                raise ValueError(f"Input has {src.count} bands; model requires bands {bands}.")
            height, width = src.height, src.width
            profile = src.profile.copy()
            profile.update(count=1, dtype="float32", nodata=np.nan, compress="deflate",
                           tiled=True, blockxsize=256, blockysize=256)
            mask_profile = profile.copy()
            mask_profile.update(dtype="uint8", nodata=255)

            # Disk-backed arrays avoid three full-scene NumPy allocations in RAM.
            with tempfile.TemporaryDirectory(prefix="geosentinel_acc_") as work:
                acc = np.memmap(Path(work) / "acc.dat", mode="w+", dtype="float32",
                                shape=(height, width))
                weights = np.memmap(Path(work) / "weights.dat", mode="w+", dtype="float32",
                                    shape=(height, width))
                valid_map = np.memmap(Path(work) / "valid.dat", mode="w+", dtype="uint8",
                                      shape=(height, width))
                acc[:] = 0
                weights[:] = 0
                valid_map[:] = 0

                stride = tile_size - overlap
                jobs = [(y, x) for y in _starts(height, tile_size, stride)
                               for x in _starts(width, tile_size, stride)]
                wy = np.maximum(np.hanning(tile_size + 2)[1:-1], 0.05).astype(np.float32)
                weight_full = np.outer(wy, wy)

                for top, left in jobs:
                    data = src.read(indexes=bands,
                                    window=Window(left, top, tile_size, tile_size),
                                    boundless=True, fill_value=np.nan)
                    valid = np.isfinite(data).all(axis=0)
                    normalized = robust_normalize(data)
                    tensor = torch.from_numpy(normalized[None]).to(device=device, dtype=torch.float32)
                    prediction = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
                    hh, ww = min(tile_size, height - top), min(tile_size, width - left)
                    valid_crop = valid[:hh, :ww]
                    wt = weight_full[:hh, :ww] * valid_crop
                    acc[top:top+hh, left:left+ww] += prediction[:hh, :ww] * wt
                    weights[top:top+hh, left:left+ww] += wt
                    valid_map[top:top+hh, left:left+ww] |= valid_crop.astype(np.uint8)
                    del data, normalized, tensor, prediction, valid, valid_crop, wt

                acc.flush(); weights.flush(); valid_map.flush()
                flood_pixels = 0
                valid_pixels = 0
                with rasterio.open(probability_path, "w", **profile) as prob_dst, \
                     rasterio.open(mask_path, "w", **mask_profile) as mask_dst:
                    rows_per_chunk = max(1, min(256, 1_000_000 // max(1, width)))
                    for row in range(0, height, rows_per_chunk):
                        end = min(height, row + rows_per_chunk)
                        v = np.asarray(valid_map[row:end], dtype=bool)
                        denominator = np.asarray(weights[row:end])
                        numerator = np.asarray(acc[row:end])
                        probability = np.divide(numerator, denominator,
                                                out=np.zeros_like(numerator),
                                                where=denominator > 0)
                        probability[~v] = np.nan
                        mask = np.full(v.shape, 255, dtype=np.uint8)
                        mask[v] = (probability[v] >= float(threshold)).astype(np.uint8)
                        flood_pixels += int((mask == 1).sum())
                        valid_pixels += int(v.sum())
                        window = Window(0, row, width, end-row)
                        prob_dst.write(probability.astype(np.float32, copy=False), 1, window=window)
                        mask_dst.write(mask, 1, window=window)
                        del v, denominator, numerator, probability, mask

                del acc, weights, valid_map

        return {"probability_path": str(probability_path), "mask_path": str(mask_path),
                "threshold": float(threshold), "device": str(device), "width": width,
                "height": height, "valid_pixels": valid_pixels, "flood_pixels": flood_pixels,
                "checkpoint_epoch": ckpt.get("epoch"),
                "best_validation_iou": ckpt.get("best_val_iou")}
