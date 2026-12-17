"""Potential infrastructure exposure from a flood mask and GeoJSON assets."""
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape, mapping
from shapely.ops import unary_union


def flood_mask_to_gdf(mask_path):
    # GeoPandas is imported lazily to keep API startup RAM lower on small hosts.
    import geopandas as gpd

    with rasterio.open(mask_path) as src:
        if src.crs is None:
            raise ValueError("Flood mask has no CRS.")
        mask = src.read(1)
        geoms = [
            shape(geometry)
            for geometry, value in shapes(
                mask, mask=(mask == 1), transform=src.transform
            )
            if value == 1
        ]
        return gpd.GeoDataFrame(
            {"hazard": ["predicted_water"] * len(geoms)},
            geometry=geoms,
            crs=src.crs,
        )


def summarize_infrastructure_exposure(mask_path, geojson_path):
    import geopandas as gpd

    flood = flood_mask_to_gdf(mask_path)
    assets = gpd.read_file(geojson_path)
    if assets.crs is None:
        assets = assets.set_crs("EPSG:4326")
    assets = assets.to_crs(flood.crs)
    hazard = unary_union(flood.geometry.values) if not flood.empty else None
    assets["potentially_exposed"] = (
        assets.geometry.intersects(hazard) if hazard is not None else False
    )
    assets_wgs84 = assets.to_crs("EPSG:4326")
    records = []
    for _, row in assets_wgs84.iterrows():
        properties = {
            key: (value.item() if hasattr(value, "item") else value)
            for key, value in row.drop(labels="geometry").to_dict().items()
        }
        records.append({**properties, "geometry": mapping(row.geometry)})

    return {
        "asset_count": int(len(assets)),
        "potentially_exposed_assets": int(assets["potentially_exposed"].sum()),
        "assets": records,
        "note": (
            "Spatial intersection indicates potential exposure, not verified "
            "damage or inaccessibility."
        ),
    }
