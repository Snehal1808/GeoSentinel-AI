import torch
from models.flood.unet import UNet

def test_unet_output_shape():
    model = UNet(in_channels=2, base_channels=8)
    x = torch.randn(2, 2, 128, 128)
    y = model(x)
    assert y.shape == (2, 1, 128, 128)
