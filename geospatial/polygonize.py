"""Stream flood-mask polygons to RFC 7946 (WGS84) GeoJSON in bounded windows."""
import json

import rasterio
from rasterio.features import shapes
from shapely.geometry import mapping, shape
from shapely.ops import transform as geom_transform
from pyproj import Transformer


def mask_to_geojson(mask_path, output_path, min_pixels=5):
    feature_count = 0
    with rasterio.open(mask_path) as src:
        if src.crs is None:
            raise ValueError("Flood mask has no CRS; cannot safely export GeoJSON.")
        transformer = Transformer.from_crs(
            src.crs, "EPSG:4326", always_xy=True
        ).transform
        pixel_area = abs(
            src.transform.a * src.transform.e - src.transform.b * src.transform.d
        )

        # Stream the FeatureCollection: neither the raster nor all polygons are
        # retained in memory at once. Per-window polygons may be split at block edges.
        with open(output_path, "w", encoding="utf-8") as output:
            output.write(
                '{"type":"FeatureCollection","name":"predicted_water",'
                f'"source_crs":{json.dumps(src.crs.to_string())},"features":['
            )
            first = True
            for _, window in src.block_windows(1):
                mask = src.read(1, window=window)
                if not (mask == 1).any():
                    continue
                window_transform = src.window_transform(window)
                for geom, value in shapes(
                    mask,
                    mask=(mask == 1),
                    transform=window_transform,
                ):
                    if value != 1:
                        continue
                    polygon = shape(geom)
                    if polygon.area < min_pixels * pixel_area:
                        continue
                    polygon = geom_transform(transformer, polygon)
                    feature = {
                        "type": "Feature",
                        "properties": {"class": "predicted_water"},
                        "geometry": mapping(polygon),
                    }
                    if not first:
                        output.write(",")
                    json.dump(feature, output, separators=(",", ":"))
                    first = False
                    feature_count += 1
            output.write("]}")

    return feature_count
