"""Potential infrastructure exposure from a flood mask and GeoJSON assets."""
import geopandas as gpd
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape, mapping


def flood_mask_to_gdf(mask_path):
    with rasterio.open(mask_path) as src:
        if src.crs is None:
            raise ValueError("Flood mask has no CRS.")
        mask = src.read(1)
        geoms = [shape(g) for g, v in shapes(mask, mask=(mask == 1), transform=src.transform) if v == 1]
        return gpd.GeoDataFrame({"hazard": ["predicted_water"] * len(geoms)}, geometry=geoms, crs=src.crs)


def summarize_infrastructure_exposure(mask_path, geojson_path):
    flood = flood_mask_to_gdf(mask_path)
    assets = gpd.read_file(geojson_path)
    if assets.crs is None:
        assets = assets.set_crs("EPSG:4326")
    assets = assets.to_crs(flood.crs)
    hazard = flood.geometry.union_all() if not flood.empty else None
    assets["potentially_exposed"] = assets.geometry.intersects(hazard) if hazard is not None else False
    assets_wgs84 = assets.to_crs("EPSG:4326")
    records = []
    for _, row in assets_wgs84.iterrows():
        props = {k: (v.item() if hasattr(v, "item") else v)
                 for k, v in row.drop(labels="geometry").to_dict().items()}
        records.append({**props, "geometry": mapping(row.geometry)})
    return {"asset_count": int(len(assets)),
            "potentially_exposed_assets": int(assets["potentially_exposed"].sum()),
            "assets": records,
            "note": "Spatial intersection indicates potential exposure, not verified damage or inaccessibility."}
