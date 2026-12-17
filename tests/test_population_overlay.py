import numpy as np
import rasterio
from rasterio.transform import from_origin

from geospatial.population import estimate_population_in_predicted_water


def make_pair(tmp_path, crs="EPSG:32631"):
    mask_path = tmp_path / "mask.tif"
    population_path = tmp_path / "population.tif"
    transform = from_origin(500000, 1000, 100, 100)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[4:6, 4:6] = 1
    with rasterio.open(
        mask_path, "w", driver="GTiff", height=10, width=10, count=1,
        dtype="uint8", crs=crs, transform=transform, nodata=255,
    ) as dst:
        dst.write(mask, 1)
    population = np.full((10, 10), 10, dtype=np.float32)
    with rasterio.open(
        population_path, "w", driver="GTiff", height=10, width=10, count=1,
        dtype="float32", crs=crs, transform=transform, nodata=-9999,
    ) as dst:
        dst.write(population, 1)
    return mask_path, population_path


def test_population_count_cells_are_summed(tmp_path):
    mask, population = make_pair(tmp_path)
    result = estimate_population_in_predicted_water(mask, population, "people_per_pixel")
    assert result["estimated_population_in_predicted_water_cells"] == 40
    assert result["population_cells_counted"] == 4


def test_population_density_is_scaled_by_pixel_area(tmp_path):
    mask, population = make_pair(tmp_path)
    result = estimate_population_in_predicted_water(mask, population, "people_per_km2")
    # 100 m x 100 m = 0.01 km²; 4 cells x 10 people/km² x 0.01 km² = 0.4
    assert result["estimated_population_in_predicted_water_cells"] == 0.4
