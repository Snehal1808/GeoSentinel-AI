"""Before/after segmentation-mask comparison."""
import json
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape, mapping
from shapely.ops import transform as geom_transform
from pyproj import Transformer


def compare_masks(before_path, after_path, output_path=None, geojson_path=None):
    with rasterio.open(before_path) as before, rasterio.open(after_path) as after:
        if (before.crs != after.crs or before.transform != after.transform or
                before.width != after.width or before.height != after.height):
            raise ValueError("Masks must have identical CRS, transform, width and height.")
        b, a = before.read(1), after.read(1)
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
        if output_path:
            profile = before.profile.copy()
            profile.update(count=1, dtype="uint8", nodata=255, compress="deflate")
            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(change, 1)
        if geojson_path:
            if before.crs is None:
                raise ValueError("Masks need a CRS to export GeoJSON.")
            transform = Transformer.from_crs(before.crs, "EPSG:4326", always_xy=True).transform
            features = []
            for geom, value in shapes(change, mask=valid & (change > 0), transform=before.transform):
                features.append({"type": "Feature", "properties": {"change_class": int(value)},
                                 "geometry": mapping(geom_transform(transform, shape(geom)))})
            with open(geojson_path, "w", encoding="utf-8") as f:
                json.dump({"type": "FeatureCollection", "features": features}, f)
        return {"valid_pixels": int(valid.sum()), "before_flood_pixels": int(bf.sum()),
                "after_flood_pixels": int(af.sum()), "persistent_water_pixels": int(persistent.sum()),
                "newly_inundated_pixels": int(newly.sum()), "receded_water_pixels": int(receded.sum()),
                "net_change_pixels": int(af.sum()-bf.sum()),
                "interpretation": "Pixel-level water-mask change; confirm dates and acquisition conditions before inferring cause."}
