"""Windowed before/after segmentation-mask comparison."""
import json
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape, mapping
from shapely.ops import transform as geom_transform
from pyproj import Transformer


def compare_masks(before_path, after_path, output_path=None, geojson_path=None,
                  window_rows=256, window_cols=512):
    features = []
    totals = {"valid_pixels": 0, "before_flood_pixels": 0, "after_flood_pixels": 0,
              "persistent_water_pixels": 0, "newly_inundated_pixels": 0,
              "receded_water_pixels": 0}
    with rasterio.open(before_path) as before, rasterio.open(after_path) as after:
        if (before.crs != after.crs or before.transform != after.transform or
                before.width != after.width or before.height != after.height):
            raise ValueError("Masks must have identical CRS, transform, width and height.")
        if geojson_path and before.crs is None:
            raise ValueError("Masks need a CRS to export GeoJSON.")
        transformer = (Transformer.from_crs(before.crs, "EPSG:4326", always_xy=True).transform
                       if geojson_path else None)
        profile = before.profile.copy()
        profile.update(count=1, dtype="uint8", nodata=255, compress="deflate")
        out_context = rasterio.open(output_path, "w", **profile) if output_path else None
        try:
            for row in range(0, before.height, window_rows):
                h = min(window_rows, before.height-row)
                for col in range(0, before.width, window_cols):
                    w = min(window_cols, before.width-col)
                    window = rasterio.windows.Window(col, row, w, h)
                    b, a = before.read(1, window=window), after.read(1, window=window)
                    bv = b != before.nodata if before.nodata is not None else np.ones(b.shape, bool)
                    av = a != after.nodata if after.nodata is not None else np.ones(a.shape, bool)
                    valid = bv & av
                    bf, af = (b == 1) & valid, (a == 1) & valid
                    persistent, newly, receded = bf & af, af & ~bf, bf & ~af
                    change = np.full(b.shape, 255, np.uint8)
                    change[valid] = 0
                    change[persistent] = 1
                    change[newly] = 2
                    change[receded] = 3
                    totals["valid_pixels"] += int(valid.sum())
                    totals["before_flood_pixels"] += int(bf.sum())
                    totals["after_flood_pixels"] += int(af.sum())
                    totals["persistent_water_pixels"] += int(persistent.sum())
                    totals["newly_inundated_pixels"] += int(newly.sum())
                    totals["receded_water_pixels"] += int(receded.sum())
                    if out_context:
                        out_context.write(change, 1, window=window)
                    if geojson_path:
                        tile_transform = rasterio.windows.transform(window, before.transform)
                        for geom, value in shapes(change, mask=valid & (change > 0),
                                                  transform=tile_transform):
                            features.append({"type": "Feature",
                                "properties": {"change_class": int(value)},
                                "geometry": mapping(geom_transform(transformer, shape(geom)))})
                    del b, a, bv, av, valid, bf, af, persistent, newly, receded, change
        finally:
            if out_context:
                out_context.close()
        if geojson_path:
            with open(geojson_path, "w", encoding="utf-8") as f:
                json.dump({"type": "FeatureCollection", "features": features}, f)
    totals["net_change_pixels"] = totals["after_flood_pixels"] - totals["before_flood_pixels"]
    totals["interpretation"] = ("Pixel-level water-mask change; confirm dates and acquisition "
                                "conditions before inferring cause.")
    return totals
