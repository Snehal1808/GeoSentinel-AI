"""CRS-aware flood area statistics."""
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.crs import CRS


def calculate_flood_area(mask_path):
    with rasterio.open(mask_path) as src:
        mask = src.read(1)
        valid = mask != src.nodata if src.nodata is not None else np.ones(mask.shape, bool)
        flooded = (mask == 1) & valid
        count = int(flooded.sum())
        if src.crs is None:
            return {"flood_pixels": count, "area_km2": None,
                    "area_note": "Raster has no CRS; area cannot be estimated."}
        crs = CRS.from_user_input(src.crs)
        if crs.is_projected:
            px = abs(src.transform.a * src.transform.e - src.transform.b * src.transform.d)
            area_m2 = count * px
            method = f"Projected pixel area ({crs.to_string()})"
        else:
            lon = (src.bounds.left + src.bounds.right) / 2
            lat = (src.bounds.bottom + src.bounds.top) / 2
            zone = max(1, min(60, int((lon + 180) // 6) + 1))
            dst_crs = CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)
            transform, width, height = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds)
            projected = np.zeros((height, width), dtype=np.uint8)
            reproject(flooded.astype(np.uint8), projected, src_transform=src.transform,
                      src_crs=src.crs, dst_transform=transform, dst_crs=dst_crs,
                      resampling=Resampling.nearest)
            px = abs(transform.a * transform.e - transform.b * transform.d)
            area_m2 = int(projected.sum()) * px
            method = f"Reprojected to estimated local UTM ({dst_crs.to_string()})"
        return {"flood_pixels": count, "area_km2": float(area_m2 / 1_000_000),
                "area_method": method}
