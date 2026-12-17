"""Memory-bounded CRS-aware flood area statistics."""
import numpy as np
import rasterio
from pyproj import CRS, Geod


def calculate_flood_area(mask_path, window_rows=512):
    with rasterio.open(mask_path) as src:
        count = 0
        row_counts = []
        for row in range(0, src.height, window_rows):
            window = rasterio.windows.Window(0, row, src.width, min(window_rows, src.height-row))
            mask = src.read(1, window=window)
            valid = mask != src.nodata if src.nodata is not None else np.ones(mask.shape, bool)
            flooded = (mask == 1) & valid
            count += int(flooded.sum())
            if src.crs and CRS.from_user_input(src.crs).is_geographic:
                row_counts.extend(flooded.sum(axis=1).tolist())

        if src.crs is None:
            return {"flood_pixels": count, "area_km2": None,
                    "area_note": "Raster has no CRS; area cannot be estimated."}

        crs = CRS.from_user_input(src.crs)
        if crs.is_projected:
            pixel_area = abs(src.transform.a * src.transform.e - src.transform.b * src.transform.d)
            area_m2 = count * pixel_area
            method = f"Projected pixel area ({crs.to_string()})"
        else:
            # Geodesic area of one pixel per row; multiply by flooded pixels in that row.
            geod = Geod(ellps="WGS84")
            area_m2 = 0.0
            for row, flooded_in_row in enumerate(row_counts):
                if not flooded_in_row:
                    continue
                x0, y0 = src.transform * (0, row)
                x1, y1 = src.transform * (1, row)
                x2, y2 = src.transform * (1, row + 1)
                x3, y3 = src.transform * (0, row + 1)
                pixel_area, _ = geod.polygon_area_perimeter(
                    [x0, x1, x2, x3], [y0, y1, y2, y3])
                area_m2 += flooded_in_row * abs(pixel_area)
            method = "Geodesic pixel area (WGS84)"
        return {"flood_pixels": count, "area_km2": float(area_m2 / 1_000_000),
                "area_method": method}
