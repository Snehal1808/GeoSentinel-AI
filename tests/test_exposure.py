import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

from geospatial.exposure import summarize_infrastructure_exposure


def make_test_data(tmp_path):
    mask_path = tmp_path / "flood_mask.tif"
    transform = from_origin(500000, 2500500, 10, 10)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2, 2] = 1
    with rasterio.open(
        mask_path, "w", driver="GTiff", height=10, width=10, count=1,
        dtype="uint8", crs="EPSG:32643", transform=transform, nodata=255,
    ) as dst:
        dst.write(mask, 1)

    assets = gpd.GeoDataFrame(
        {
            "name": ["Test building", "Test road", "Nearby clinic"],
            "building": ["yes", None, None],
            "highway": [None, "primary", None],
            "amenity": [None, None, "hospital"],
        },
        geometry=[
            box(500021, 2500021, 500029, 2500029),
            LineString([(499990, 2500025), (500060, 2500025)]),
            Point(500040, 2500025),
        ],
        crs="EPSG:32643",
    )
    geojson_path = tmp_path / "assets.geojson"
    assets.to_crs("EPSG:4326").to_file(geojson_path, driver="GeoJSON")
    return mask_path, geojson_path


def test_direct_exposure_proximity_and_road_metrics(tmp_path):
    mask_path, geojson_path = make_test_data(tmp_path)
    result = summarize_infrastructure_exposure(mask_path, geojson_path, proximity_m=25)

    assert result["asset_count"] == 3
    assert result["directly_exposed_assets"] == 2
    assert result["assets_within_proximity"] == 3
    assert result["road_network_length_km"] > 0
    assert result["road_length_intersecting_water_km"] > 0
    assert result["category_summary"]["Building"]["directly_exposed"] == 1
    assert result["category_summary"]["Primary"]["directly_exposed"] == 1
    assert result["category_summary"]["Hospital"]["within_proximity"] == 1


def test_zero_proximity_only_flags_direct_intersections(tmp_path):
    mask_path, geojson_path = make_test_data(tmp_path)
    result = summarize_infrastructure_exposure(mask_path, geojson_path, proximity_m=0)
    assert result["assets_within_proximity"] == result["directly_exposed_assets"]


def test_invalid_proximity_is_rejected(tmp_path):
    mask_path, geojson_path = make_test_data(tmp_path)
    try:
        summarize_infrastructure_exposure(mask_path, geojson_path, proximity_m=6000)
    except ValueError as exc:
        assert "between 0 and 5,000" in str(exc)
    else:
        raise AssertionError("Expected invalid proximity distance to be rejected")
