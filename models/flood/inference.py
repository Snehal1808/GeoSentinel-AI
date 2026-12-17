"""Memory-bounded, tiled inference for the existing Sen1Floods11 U-Net checkpoint."""
from functools import lru_cache
import os
import tempfile
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from .unet import UNet

try:
    torch.set_num_threads(max(1, int(os.getenv("TORCH_NUM_THREADS", "1"))))
except RuntimeError:
    pass


@lru_cache(maxsize=1)
def load_model(checkpoint_path, device=None):
    """Load once per process; discard duplicate checkpoint tensors after loading."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint.get("config", {})
    model = UNet(int(cfg.get("in_channels", 2)), int(cfg.get("base_channels", 16)))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    metadata = {
        "config": cfg,
        "epoch": checkpoint.get("epoch"),
        "best_val_iou": checkpoint.get("best_val_iou"),
    }
    del checkpoint
    return model, metadata, device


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
def predict_geotiff(
    input_path, checkpoint_path, probability_path, mask_path,
    threshold=0.5, tile_size=256, overlap=32, batch_size=1,
    output_chunk_rows=256,
):
    """Predict in small tiles using disk-backed accumulators, preserving GeoTIFF metadata."""
    if tile_size < 32 or overlap < 0 or overlap >= tile_size:
        raise ValueError("tile_size must be >= 32 and overlap must be in [0, tile_size).")
    if batch_size < 1 or output_chunk_rows < 1:
        raise ValueError("batch_size and output_chunk_rows must be positive.")
    if not 0.05 <= float(threshold) <= 0.95:
        raise ValueError("threshold must be between 0.05 and 0.95.")

    model, metadata, device = load_model(str(checkpoint_path))
    cfg = metadata.get("config", {})
    channels = int(cfg.get("in_channels", 2))
    bands = list(cfg.get("band_indexes", [1, 2]))[:channels]
    if len(bands) != channels or not bands or min(bands) < 1:
        raise ValueError("Invalid checkpoint band configuration.")

    probability_path, mask_path = Path(probability_path), Path(mask_path)
    probability_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as src:
        if src.count < max(bands):
            raise ValueError(f"Input has {src.count} bands; model requires bands {bands}.")
        height, width = src.height, src.width
        profile = src.profile.copy()
        profile.update(count=1, compress="deflate")
        stride = tile_size - overlap
        y_starts = _starts(height, tile_size, stride)
        x_starts = _starts(width, tile_size, stride)
        wy = np.maximum(np.hanning(tile_size + 2)[1:-1], 0.05).astype(np.float32)
        wx = np.maximum(np.hanning(tile_size + 2)[1:-1], 0.05).astype(np.float32)
        tile_weights = np.outer(wy, wx)

        with tempfile.TemporaryDirectory(prefix="geosentinel_acc_") as work_dir:
            work = Path(work_dir)
            acc = np.memmap(work / "acc.bin", dtype="float32", mode="w+", shape=(height, width))
            weights = np.memmap(work / "weights.bin", dtype="float32", mode="w+", shape=(height, width))
            valid_map = np.memmap(work / "valid.bin", dtype="uint8", mode="w+", shape=(height, width))
            acc[:] = 0
            weights[:] = 0
            valid_map[:] = 0
            tiles, locations = [], []

            def flush_batch():
                if not tiles:
                    return
                tensor = torch.from_numpy(np.stack(tiles)).float().to(device)
                predictions = torch.sigmoid(model(tensor))[:, 0].cpu().numpy()
                for prediction, (top, left, tile_h, tile_w, valid) in zip(predictions, locations):
                    valid_crop = valid[:tile_h, :tile_w]
                    weight = tile_weights[:tile_h, :tile_w] * valid_crop
                    region = (slice(top, top + tile_h), slice(left, left + tile_w))
                    acc[region] += prediction[:tile_h, :tile_w] * weight
                    weights[region] += weight
                    valid_map[region] |= valid_crop.astype(np.uint8)
                tiles.clear()
                locations.clear()

            for top in y_starts:
                for left in x_starts:
                    tile_h, tile_w = min(tile_size, height - top), min(tile_size, width - left)
                    data = src.read(
                        indexes=bands,
                        window=Window(left, top, tile_size, tile_size),
                        boundless=True,
                        fill_value=np.nan,
                    )
                    valid = np.isfinite(data).all(axis=0)
                    tiles.append(robust_normalize(data))
                    locations.append((top, left, tile_h, tile_w, valid))
                    if len(tiles) >= batch_size:
                        flush_batch()
            flush_batch()
            acc.flush()
            weights.flush()
            valid_map.flush()

            prob_profile = profile.copy()
            prob_profile.update(dtype="float32", nodata=np.nan, predictor=3)
            mask_profile = profile.copy()
            mask_profile.update(dtype="uint8", nodata=255)
            valid_pixels = flood_pixels = 0

            with rasterio.open(probability_path, "w", **prob_profile) as prob_dst, \
                 rasterio.open(mask_path, "w", **mask_profile) as mask_dst:
                for row in range(0, height, output_chunk_rows):
                    rows = min(output_chunk_rows, height - row)
                    region = (slice(row, row + rows), slice(0, width))
                    acc_chunk = np.asarray(acc[region])
                    weight_chunk = np.asarray(weights[region])
                    valid_chunk = np.asarray(valid_map[region], dtype=bool)
                    prob_chunk = np.divide(
                        acc_chunk, weight_chunk, out=np.zeros_like(acc_chunk),
                        where=weight_chunk > 0,
                    )
                    prob_chunk[~valid_chunk] = np.nan
                    mask_chunk = np.full((rows, width), 255, dtype=np.uint8)
                    mask_chunk[valid_chunk] = (
                        prob_chunk[valid_chunk] >= float(threshold)
                    ).astype(np.uint8)
                    window = Window(0, row, width, rows)
                    prob_dst.write(prob_chunk, 1, window=window)
                    mask_dst.write(mask_chunk, 1, window=window)
                    valid_pixels += int(valid_chunk.sum())
                    flood_pixels += int((mask_chunk == 1).sum())

            del acc, weights, valid_map

    return {
        "probability_path": str(probability_path),
        "mask_path": str(mask_path),
        "threshold": float(threshold),
        "device": str(device),
        "width": width,
        "height": height,
        "valid_pixels": valid_pixels,
        "flood_pixels": flood_pixels,
        "checkpoint_epoch": metadata.get("epoch"),
        "best_validation_iou": metadata.get("best_val_iou"),
    }
