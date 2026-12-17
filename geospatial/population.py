"""Optional gridded-population overlay with explicit cell semantics.

Results are approximate population counts in raster cells assigned to predicted
water pixels. They are not verified counts of displaced or affected people.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from pyproj import CRS


def estimate_population_in_predicted_water(
    mask_path: str | Path,
    population_path: str | Path,
    value_mode: str = "people_per_pixel",
) -> dict:
    """Estimate gridded population in predicted-water cells.

    value_mode:
      - people_per_pixel: each source pixel stores a population count.
      - people_per_km2: each source pixel stores population density; source
        CRS must be projected in metres.
    """
    if value_mode not in {"people_per_pixel", "people_per_km2"}:
        raise ValueError("Choose people_per_pixel or people_per_km2.")

    with rasterio.open(mask_path) as mask_src, rasterio.open(population_path) as pop_src:
        if mask_src.crs is None or pop_src.crs is None:
            raise ValueError("Both flood mask and population raster must have a CRS.")
        if pop_src.count < 1 or mask_src.count < 1:
            raise ValueError("Both rasters must contain at least one band.")
        if value_mode == "people_per_km2":
            crs = CRS.from_user_input(pop_src.crs)
            if not crs.is_projected:
                raise ValueError(
                    "Population density mode requires a projected population raster in metre units."
                )
            axes = crs.axis_info
            if not axes or any(abs(axis.unit_conversion_factor - 1.0) > 1e-9 for axis in axes[:2]):
                raise ValueError("Population density mode requires metre-based projected coordinates.")
            pixel_area_km2 = abs(
                pop_src.transform.a * pop_src.transform.e
                - pop_src.transform.b * pop_src.transform.d
            ) / 1_000_000
        else:
            pixel_area_km2 = None

        mask_nodata = mask_src.nodata if mask_src.nodata is not None else 255
        with WarpedVRT(
            mask_src,
            crs=pop_src.crs,
            transform=pop_src.transform,
            width=pop_src.width,
            height=pop_src.height,
            resampling=Resampling.nearest,
            src_nodata=mask_nodata,
            nodata=255,
            init_dest_nodata=True,
        ) as aligned_mask:
            water_mask = aligned_mask.read(1) == 1
            population = pop_src.read(1).astype(np.float64)
            valid = np.isfinite(population) & (population >= 0)
            if pop_src.nodata is not None:
                valid &= population != pop_src.nodata
            valid &= water_mask
            valid_cells = int(np.count_nonzero(valid))
            if valid_cells == 0:
                raise ValueError(
                    "No valid population cells overlap predicted water. Check raster coverage and CRS."
                )
            if value_mode == "people_per_pixel":
                estimated_population = float(np.sum(population[valid], dtype=np.float64))
            else:
                estimated_population = float(
                    np.sum(population[valid], dtype=np.float64) * pixel_area_km2
                )
            valid_water = water_mask & np.isfinite(population) & (population >= 0)
            if pop_src.nodata is not None:
                valid_water &= population != pop_src.nodata
            valid_water_cells = int(np.count_nonzero(valid_water))
            return {
                "estimated_population_in_predicted_water_cells": round(estimated_population, 2),
                "population_cells_counted": valid_cells,
                "population_cells_overlapping_predicted_water": valid_water_cells,
                "population_value_mode": value_mode,
                "population_pixel_area_km2": pixel_area_km2,
                "population_raster_crs": pop_src.crs.to_string(),
                "method": (
                    "Flood mask was nearest-neighbour aligned to the population grid; "
                    "population values were summed for valid cells classified as water. "
                    "This is a grid-cell overlay estimate, sensitive to source resolution and alignment."
                ),
                "limitation": (
                    "This is not a verified count of people affected, displaced or at risk. "
                    "It does not account for building occupancy, time of day, vulnerability, "
                    "evacuation, flood depth, or partial population-cell inundation."
                ),
            }
