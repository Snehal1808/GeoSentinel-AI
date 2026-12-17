from pathlib import Path
import numpy as np
import torch
from models.flood.unet import UNet
from models.flood.inference import load_model, robust_normalize


def test_unet_output_shape():
    model = UNet(in_channels=2, base_channels=16)
    assert model(torch.randn(1, 2, 64, 64)).shape == (1, 1, 64, 64)


def test_existing_checkpoint_loads_without_retraining():
    path = Path("artifacts/best_flood_unet.pth")
    assert path.exists()
    model, checkpoint, device = load_model(path, device="cpu")
    assert checkpoint["config"]["base_channels"] == 16
    assert checkpoint["epoch"] == 21
    assert next(model.parameters()).device.type == "cpu"


def test_normalization_handles_constant_and_nan():
    array = np.array([[[1, 1], [np.nan, 1]], [[2, 3], [4, 5]]], dtype=np.float32)
    normalized = robust_normalize(array)
    assert normalized.shape == array.shape
    assert np.isfinite(normalized).all()
    assert normalized[0, 1, 0] == 0
