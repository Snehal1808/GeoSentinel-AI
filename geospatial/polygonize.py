import rasterio
from rasterio.features import shapes
from shapely.geometry import shape, mapping
import json

def mask_to_geojson(mask_path, output_path, min_pixels=5):
    features = []
    with rasterio.open(mask_path) as src:
        mask = src.read(1)
        for geom, value in shapes(mask, mask=(mask == 1), transform=src.transform):
            if value != 1:
                continue
            geometry = shape(geom)
            if geometry.area < min_pixels * abs(src.transform.a * src.transform.e):
                continue
            features.append({"type": "Feature", "properties": {"class": "predicted_flood"},
                             "geometry": mapping(geometry)})
        collection = {"type": "FeatureCollection",
                      "name": "predicted_flood",
                      "crs": ({"type": "name", "properties": {"name": src.crs.to_string()}}
                              if src.crs else None),
                      "features": features}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(collection, f)
    return len(features)
