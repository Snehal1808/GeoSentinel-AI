import numpy as np
import rasterio

def read_raster(path, bands=None):
    with rasterio.open(path) as src:
        indexes = bands or list(range(1, src.count + 1))
        arr = src.read(indexes=indexes)
        return arr, src.profile.copy()

def write_single_band(reference_path, output_path, array, dtype=None):
    with rasterio.open(reference_path) as src:
        profile = src.profile.copy()
    profile.update(count=1, compress="deflate")
    if dtype:
        profile.update(dtype=dtype)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(array.astype(profile["dtype"]), 1)
