"""Windowed flood-mask polygon export in RFC 7946 (WGS84) GeoJSON."""
import json
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape, mapping
from shapely.ops import transform as geom_transform
from pyproj import Transformer


def mask_to_geojson(mask_path, output_path, min_pixels=5, window_size=512):
    features = []
    with rasterio.open(mask_path) as src:
        if src.crs is None:
            raise ValueError("Flood mask has no CRS; cannot safely export GeoJSON.")
        transformer = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True).transform
        pixel_area = abs(src.transform.a * src.transform.e - src.transform.b * src.transform.d)
        for row in range(0, src.height, window_size):
            height = min(window_size, src.height-row)
            for col in range(0, src.width, window_size):
                width = min(window_size, src.width-col)
                window = rasterio.windows.Window(col, row, width, height)
                mask = src.read(1, window=window)
                valid = mask == 1
                if not valid.any():
                    continue
                tile_transform = rasterio.windows.transform(window, src.transform)
                for geom, value in shapes(mask, mask=valid, transform=tile_transform):
                    if value != 1:
                        continue
                    polygon = shape(geom)
                    if polygon.area < min_pixels * pixel_area:
                        continue
                    polygon = geom_transform(transformer, polygon)
                    features.append({"type": "Feature",
                                     "properties": {"class": "predicted_water"},
                                     "geometry": mapping(polygon)})
                del mask, valid
        collection = {"type": "FeatureCollection", "name": "predicted_water",
                      "source_crs": src.crs.to_string(), "features": features}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(collection, f)
    return len(features)
