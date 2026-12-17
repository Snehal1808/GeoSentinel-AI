"""CRS-aware flood area statistics using windowed raster reads."""
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform


def _count_flood_pixels(dataset):
    """Count flooded cells in bounded windows without loading the whole raster."""
    count = 0
    for _, window in dataset.block_windows(1):
        block = dataset.read(1, window=window)
        count += int(np.count_nonzero(block == 1))
    return count


def calculate_flood_area(mask_path):
    with rasterio.open(mask_path) as src:
        if src.crs is None:
            count = _count_flood_pixels(src)
            return {
                "flood_pixels": count,
                "area_km2": None,
                "area_note": "Raster has no CRS; area cannot be estimated.",
            }

        crs = CRS.from_user_input(src.crs)
        if crs.is_projected:
            count = _count_flood_pixels(src)
            pixel_area = abs(src.transform.a * src.transform.e - src.transform.b * src.transform.d)
            area_m2 = count * pixel_area
            method = f"Projected pixel area ({crs.to_string()})"
        else:
            lon = (src.bounds.left + src.bounds.right) / 2
            lat = (src.bounds.bottom + src.bounds.top) / 2
            zone = max(1, min(60, int((lon + 180) // 6) + 1))
            target_crs = CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)
            transform, width, height = calculate_default_transform(
                src.crs, target_crs, src.width, src.height, *src.bounds
            )
            vrt_options = {
                "crs": target_crs,
                "transform": transform,
                "width": width,
                "height": height,
                "resampling": Resampling.nearest,
                "nodata": src.nodata if src.nodata is not None else 255,
            }
            if src.nodata is not None:
                vrt_options["src_nodata"] = src.nodata
            with WarpedVRT(src, **vrt_options) as projected:
                count = _count_flood_pixels(projected)
            pixel_area = abs(transform.a * transform.e - transform.b * transform.d)
            area_m2 = count * pixel_area
            method = f"Windowed reprojection to estimated local UTM ({target_crs.to_string()})"

        return {
            "flood_pixels": count,
            "area_km2": float(area_m2 / 1_000_000),
            "area_method": method,
        }
