from pathlib import Path
import numpy as np
import torch
import rasterio
from rasterio.windows import Window
from .unet import UNet

def load_model(checkpoint_path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("config", {})
    model = UNet(in_channels=int(cfg.get("in_channels", 2)),
                 base_channels=int(cfg.get("base_channels", 32)))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt, device

def robust_normalize(arr, lower=2, upper=98):
    arr = arr.astype(np.float32)
    out = np.zeros_like(arr, dtype=np.float32)
    for i in range(arr.shape[0]):
        band = arr[i]
        valid = np.isfinite(band)
        if not valid.any():
            continue
        lo, hi = np.percentile(band[valid], [lower, upper])
        if hi <= lo:
            hi = lo + 1e-6
        out[i] = np.clip((band - lo) / (hi - lo), 0, 1)
        out[i][~valid] = 0
    return out

@torch.no_grad()
def predict_geotiff(input_path, checkpoint_path, probability_path,
                    mask_path, threshold=0.5, tile_size=256, overlap=32):
    model, ckpt, device = load_model(checkpoint_path)
    expected_channels = int(ckpt.get("config", {}).get("in_channels", 2))
    stride = tile_size - overlap
    with rasterio.open(input_path) as src:
        if src.count < expected_channels:
            raise ValueError(f"Input has {src.count} bands; model requires {expected_channels}.")
        profile = src.profile.copy()
        profile.update(count=1, dtype="float32", nodata=None, compress="deflate")
        H, W = src.height, src.width
        accum = np.zeros((H, W), dtype=np.float32)
        weights = np.zeros((H, W), dtype=np.float32)
        for top in range(0, H, stride):
            for left in range(0, W, stride):
                h = min(tile_size, H - top)
                w = min(tile_size, W - left)
                if h < tile_size or w < tile_size:
                    # Read a boundless fixed-size tile; output is cropped to valid extent.
                    win = Window(left, top, tile_size, tile_size)
                    data = src.read(indexes=list(range(1, expected_channels + 1)),
                                    window=win, boundless=True, fill_value=0)
                else:
                    win = Window(left, top, tile_size, tile_size)
                    data = src.read(indexes=list(range(1, expected_channels + 1)), window=win)
                x = robust_normalize(data)
                xt = torch.from_numpy(x[None]).to(device)
                prob = torch.sigmoid(model(xt))[0, 0].cpu().numpy()
                accum[top:top+h, left:left+w] += prob[:h, :w]
                weights[top:top+h, left:left+w] += 1
        probs = accum / np.maximum(weights, 1)
        with rasterio.open(probability_path, "w", **profile) as dst:
            dst.write(probs.astype(np.float32), 1)
        mask_profile = profile.copy()
        mask_profile.update(dtype="uint8", nodata=0)
        with rasterio.open(mask_path, "w", **mask_profile) as dst:
            dst.write((probs >= threshold).astype(np.uint8), 1)
    return {"probability_path": str(probability_path), "mask_path": str(mask_path),
            "threshold": float(threshold), "device": device}
