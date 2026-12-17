import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

from geospatial.impact import assess_infrastructure_impact


def make_mask(path):
    data = np.zeros((10, 10), dtype=np.uint8)
    data[4:6, 4:6] = 1
    profile = {
        "driver": "GTiff",
        "height": 10,
        "width": 10,
        "count": 1,
        "dtype": "uint8",
        "crs": "EPSG:4326",
        "transform": from_origin(0.0, 0.01, 0.001, 0.001),
        "nodata": 255,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)


def make_assets(path):
    frame = gpd.GeoDataFrame(
        {
            "name": ["Community Hospital", "Main Road", "Remote School"],
            "asset_type": ["hospital", "road", "school"],
        },
        geometry=[
            box(0.0042, 0.0042, 0.0058, 0.0058),
            LineString([(0.003, 0.005), (0.007, 0.005)]),
            Point(0.009, 0.009),
        ],
        crs="EPSG:4326",
    )
    frame.to_file(path, driver="GeoJSON")


def test_asset_intersection_priority_and_proximity(tmp_path):
    mask = tmp_path / "mask.tif"
    assets = tmp_path / "assets.geojson"
    make_mask(mask)
    make_assets(assets)

    result = assess_infrastructure_impact(mask, assets, asset_type_field="asset_type")

    assert result["asset_count"] == 3
    assert result["potentially_exposed_assets"] == 2
    assert result["potentially_exposed_critical_facilities"] == 1
    assert result["asset_type_breakdown"]["hospital"]["potentially_exposed"] == 1
    assert result["asset_type_breakdown"]["road"]["potentially_exposed"] == 1
    assert result["asset_type_breakdown"]["school"]["potentially_exposed"] == 0
    assert result["assets"][0]["exposure_percent"] > 99
    assert result["assets"][1]["exposure_percent"] > 0
    assert result["assets"][2]["distance_to_predicted_water_m"] > 0
    assert result["metric_crs"].startswith("EPSG:")


def test_empty_water_mask_is_rejected(tmp_path):
    mask = tmp_path / "mask.tif"
    assets = tmp_path / "assets.geojson"
    data = np.zeros((10, 10), dtype=np.uint8)
    with rasterio.open(
        mask, "w", driver="GTiff", height=10, width=10, count=1,
        dtype="uint8", crs="EPSG:4326",
        transform=from_origin(0.0, 0.01, 0.001, 0.001), nodata=255,
    ) as dst:
        dst.write(data, 1)
    make_assets(assets)

    import pytest
    with pytest.raises(ValueError, match="no pixels classified as water"):
        assess_infrastructure_impact(mask, assets, asset_type_field="asset_type")


def test_missing_asset_crs_is_not_guessed(tmp_path):
    mask = tmp_path / "mask.tif"
    assets = tmp_path / "assets.geojson"
    make_mask(mask)
    assets.write_text(
        '{"type":"FeatureCollection","features":[{"type":"Feature",'
        '"properties":{"asset_type":"hospital"},"geometry":{"type":"Point","coordinates":[0.005,0.005]}}]}',
        encoding="utf-8",
    )
    import pytest
    with pytest.raises(ValueError, match="no CRS"):
        assess_infrastructure_impact(mask, assets, asset_type_field="asset_type")
