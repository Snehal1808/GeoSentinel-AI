"""Before/after segmentation-mask comparison with safe grid alignment."""
import json

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import shapes
from rasterio.vrt import WarpedVRT
from shapely.geometry import mapping, shape
from shapely.ops import transform as geom_transform
from pyproj import Transformer


def compare_masks(before_path, after_path, output_path=None, geojson_path=None):
    """Compare masks on the before-scene grid.

    The after mask is warped to the before mask's CRS, transform and dimensions
    with nearest-neighbour resampling. This supports different resolutions and
    affine grids without creating fractional class labels.
    """
    with rasterio.open(before_path) as before, rasterio.open(after_path) as after:
        if before.crs is None or after.crs is None:
            raise ValueError(
                "Both masks need a valid CRS for spatial alignment. "
                "Use georeferenced Sentinel-1 GeoTIFFs."
            )

        vrt_options = {
            "crs": before.crs,
            "transform": before.transform,
            "width": before.width,
            "height": before.height,
            "resampling": Resampling.nearest,
            "nodata": 255,
            "init_dest_nodata": True,
        }
        source_nodata = after.nodata if after.nodata is not None else 255
        vrt_options["src_nodata"] = source_nodata

        with WarpedVRT(after, **vrt_options) as aligned_after:
            b = before.read(1)
            a = aligned_after.read(1)

            before_valid = b != 255
            if before.nodata is not None:
                before_valid &= b != before.nodata
            after_valid = a != 255
            if aligned_after.nodata is not None:
                after_valid &= a != aligned_after.nodata
            valid = before_valid & after_valid

            valid_count = int(valid.sum())
            if valid_count == 0:
                raise ValueError(
                    "The two scenes have no overlapping valid pixels after alignment. "
                    "Check that they cover the same area and have correct CRS metadata."
                )

            before_water = (b == 1) & valid
            after_water = (a == 1) & valid
            persistent = before_water & after_water
            newly = after_water & ~before_water
            receded = before_water & ~after_water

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
                transform = Transformer.from_crs(
                    before.crs, "EPSG:4326", always_xy=True
                ).transform
                features = []
                for geom, value in shapes(
                    change, mask=valid & (change > 0), transform=before.transform
                ):
                    features.append({
                        "type": "Feature",
                        "properties": {"change_class": int(value)},
                        "geometry": mapping(geom_transform(transform, shape(geom))),
                    })
                with open(geojson_path, "w", encoding="utf-8") as f:
                    json.dump({"type": "FeatureCollection", "features": features}, f)

            return {
                "valid_pixels": valid_count,
                "before_flood_pixels": int(before_water.sum()),
                "after_flood_pixels": int(after_water.sum()),
                "persistent_water_pixels": int(persistent.sum()),
                "newly_inundated_pixels": int(newly.sum()),
                "receded_water_pixels": int(receded.sum()),
                "net_change_pixels": int(after_water.sum() - before_water.sum()),
                "comparison_grid": "before-scene grid; after mask warped with nearest-neighbour",
                "interpretation": (
                    "Pixel-level water-mask change on the common grid. "
                    "Confirm acquisition dates, preprocessing and image co-registration "
                    "before attributing changes to flooding."
                ),
            }
