from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from geospatial.exposure import summarize_population_exposure


def test_people_per_pixel_population_estimate(tmp_path):
    mask_path = tmp_path / "mask.tif"
    population_path = tmp_path / "population.tif"
    transform = from_origin(500000, 2500500, 10, 10)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2, 2] = 1
    population = np.full((10, 10), 100, dtype=np.float32)

    with rasterio.open(
        mask_path, "w", driver="GTiff", height=10, width=10, count=1,
        dtype="uint8", crs="EPSG:32643", transform=transform, nodata=255,
    ) as dst:
        dst.write(mask, 1)
    with rasterio.open(
        population_path, "w", driver="GTiff", height=10, width=10, count=1,
        dtype="float32", crs="EPSG:32643", transform=transform, nodata=-9999,
    ) as dst:
        dst.write(population, 1)

    result = summarize_population_exposure(mask_path, population_path, "people_per_pixel")
    assert result["population_exposure_estimate"] == 100
    assert result["valid_population_cells_in_flood_mask"] == 1


def test_people_per_square_km_density_is_area_weighted(tmp_path):
    mask_path = tmp_path / "mask.tif"
    population_path = tmp_path / "density.tif"
    transform = from_origin(500000, 2500500, 10, 10)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2, 2] = 1
    density = np.full((10, 10), 1000, dtype=np.float32)

    with rasterio.open(
        mask_path, "w", driver="GTiff", height=10, width=10, count=1,
        dtype="uint8", crs="EPSG:32643", transform=transform, nodata=255,
    ) as dst:
        dst.write(mask, 1)
    with rasterio.open(
        population_path, "w", driver="GTiff", height=10, width=10, count=1,
        dtype="float32", crs="EPSG:32643", transform=transform, nodata=-9999,
    ) as dst:
        dst.write(density, 1)

    result = summarize_population_exposure(mask_path, population_path, "people_per_km2")
    assert result["population_exposure_estimate"] == 0.1
