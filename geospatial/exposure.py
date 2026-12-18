"""Infrastructure exposure screening against a predicted flood-water mask.

The analysis distinguishes direct geometric overlap from configurable proximity.
It is a screening tool: it does not establish damage, service disruption, or
whether a road is passable.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import mapping, shape
from shapely.ops import unary_union


CATEGORY_FIELDS = (
    "asset_type", "amenity", "building", "highway", "railway",
    "power", "man_made", "public_transport", "landuse", "leisure",
)


def _clean_geometries(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Drop empty geometries and repair invalid features where possible."""
    frame = frame.loc[frame.geometry.notna() & ~frame.geometry.is_empty].copy()
    if frame.empty:
        return frame
    invalid = ~frame.geometry.is_valid
    if invalid.any():
        try:
            frame.loc[invalid, "geometry"] = frame.loc[invalid, "geometry"].make_valid()
        except AttributeError:
            frame.loc[invalid, "geometry"] = frame.loc[invalid, "geometry"].buffer(0)
    frame = frame.loc[frame.geometry.notna() & ~frame.geometry.is_empty].copy()
    return frame


def _asset_category(properties: dict[str, Any], geom_type: str) -> str:
    for field in CATEGORY_FIELDS:
        value = properties.get(field)
        if value is not None and str(value).strip() and str(value).lower() not in {"nan", "none"}:
            normalized = str(value).strip().replace("_", " ").title()
            # OSM building=yes is a presence flag, not a useful asset category.
            if field == "building" and str(value).strip().lower() == "yes":
                return "Building"
            return normalized
    if geom_type in {"LineString", "MultiLineString"}:
        return "Unclassified line"
    if geom_type in {"Point", "MultiPoint"}:
        return "Unclassified point"
    if geom_type in {"Polygon", "MultiPolygon"}:
        return "Unclassified area"
    return "Other"


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (str, int, float, bool)):
        return value
    try:
        if value != value:
            return None
    except Exception:
        pass
    return str(value)


def flood_mask_to_gdf(mask_path: str | Path) -> gpd.GeoDataFrame:
    """Convert class-1 pixels into a georeferenced flood polygon layer."""
    with rasterio.open(mask_path) as src:
        if src.crs is None:
            raise ValueError("Flood mask has no CRS; infrastructure overlay requires georeferencing.")
        mask = src.read(1)
        if src.nodata is not None:
            valid_water = (mask == 1) & (mask != src.nodata)
        else:
            valid_water = mask == 1
        geometries = [
            shape(geometry)
            for geometry, value in shapes(mask, mask=valid_water, transform=src.transform)
            if value == 1
        ]
        return gpd.GeoDataFrame(
            {"hazard": ["predicted_water"] * len(geometries)},
            geometry=geometries,
            crs=src.crs,
        )


def summarize_infrastructure_exposure(
    mask_path: str | Path,
    geojson_path: str | Path,
    proximity_m: float = 100.0,
) -> dict[str, Any]:
    """Summarize direct and near exposure of GeoJSON assets to predicted water.

    GeoJSON follows RFC 7946 and is interpreted as EPSG:4326 when a CRS is not
    embedded. Distances and lengths are calculated in a local UTM CRS.
    """
    if proximity_m < 0 or proximity_m > 5000:
        raise ValueError("Proximity distance must be between 0 and 5,000 metres.")

    flood = flood_mask_to_gdf(mask_path)
    assets = gpd.read_file(geojson_path)
    if assets.empty:
        raise ValueError("The uploaded GeoJSON contains no usable asset features.")
    if assets.crs is None:
        # RFC 7946 GeoJSON coordinates are WGS84 longitude/latitude.
        assets = assets.set_crs("EPSG:4326")
        crs_note = "Input GeoJSON had no explicit CRS; interpreted using the RFC 7946 WGS84 convention."
    else:
        crs_note = f"Input asset CRS: {assets.crs.to_string()}."

    assets = _clean_geometries(assets)
    if assets.empty:
        raise ValueError("The uploaded GeoJSON contains no valid geometries.")
    assets = assets.to_crs(flood.crs)
    from rasterio.warp import transform_bounds
    bounds_wgs84 = transform_bounds(
        flood.crs, "EPSG:4326", *flood.total_bounds, densify_pts=21
    )
    center_lon = (bounds_wgs84[0] + bounds_wgs84[2]) / 2
    center_lat = (bounds_wgs84[1] + bounds_wgs84[3]) / 2
    if not (-80 <= center_lat <= 84):
        raise ValueError(
            "Local UTM distance calculations are supported between 80°S and 84°N. "
            "Use a suitable polar projection for this study area."
        )
    zone = max(1, min(60, int((center_lon + 180) // 6) + 1))
    metric_crs = rasterio.crs.CRS.from_epsg(
        (32600 if center_lat >= 0 else 32700) + zone
    )

    assets_metric = assets.to_crs(metric_crs)
    flood_metric = flood.to_crs(metric_crs)
    hazard = unary_union(list(flood_metric.geometry)) if not flood_metric.empty else None
    if hazard is not None and not hazard.is_valid:
        hazard = hazard.buffer(0)

    direct_flags = []
    proximity_flags = []
    distances = []
    intersection_lengths = []
    length_fractions = []
    categories = []
    road_flags = []

    for _, row in assets_metric.iterrows():
        geom = row.geometry
        props = row.drop(labels=["geometry"]).to_dict()
        category = _asset_category(props, geom.geom_type)
        categories.append(category)
        road_flags.append(bool(props.get("highway")) and str(props.get("highway")).lower() not in {"nan", "none"} )
        if hazard is None or hazard.is_empty:
            direct = False
            distance = None
            near = False
            intersection_length = 0.0
            length_fraction = None
        else:
            direct = bool(geom.intersects(hazard))
            distance = float(geom.distance(hazard))
            near = bool(distance <= proximity_m)
            if geom.geom_type in {"LineString", "MultiLineString"}:
                total_length = float(geom.length)
                intersection_length = float(geom.intersection(hazard).length)
                length_fraction = (
                    intersection_length / total_length * 100.0 if total_length > 0 else None
                )
            else:
                intersection_length = 0.0
                length_fraction = None
        direct_flags.append(direct)
        proximity_flags.append(near)
        distances.append(distance)
        intersection_lengths.append(intersection_length)
        length_fractions.append(length_fraction)

    assets_metric["asset_category"] = categories
    assets_metric["is_road"] = road_flags
    assets_metric["directly_exposed"] = direct_flags
    assets_metric["within_proximity"] = proximity_flags
    assets_metric["distance_to_water_m"] = distances
    assets_metric["intersecting_road_length_m"] = intersection_lengths
    assets_metric["road_length_exposed_percent"] = length_fractions
    assets_metric["potentially_exposed"] = assets_metric["directly_exposed"]

    grouped: dict[str, dict[str, int]] = {}
    for category in sorted(set(categories)):
        subset = assets_metric.loc[assets_metric["asset_category"] == category]
        grouped[category] = {
            "total": int(len(subset)),
            "directly_exposed": int(subset["directly_exposed"].sum()),
            "within_proximity": int(subset["within_proximity"].sum()),
        }

    metric_assets = assets_metric.to_crs("EPSG:4326")
    records = []
    for _, row in metric_assets.iterrows():
        properties = {
            key: _json_safe(value)
            for key, value in row.drop(labels=["geometry"]).to_dict().items()
        }
        records.append({**properties, "geometry": mapping(row.geometry)})

    direct_count = int(sum(direct_flags))
    near_count = int(sum(proximity_flags))
    road_rows = assets_metric.loc[assets_metric["is_road"]]
    road_length = float(road_rows.geometry.length.sum()) if not road_rows.empty else 0.0
    exposed_road_length = float(road_rows["intersecting_road_length_m"].sum()) if not road_rows.empty else 0.0

    return {
        "asset_count": int(len(assets_metric)),
        "potentially_exposed_assets": direct_count,
        "directly_exposed_assets": direct_count,
        "assets_within_proximity": near_count,
        "proximity_distance_m": float(proximity_m),
        "category_summary": grouped,
        "road_network_length_km": road_length / 1000.0,
        "road_length_intersecting_water_km": exposed_road_length / 1000.0,
        "road_length_intersecting_water_percent": (
            exposed_road_length / road_length * 100.0 if road_length > 0 else None
        ),
        "metric_crs": metric_crs.to_string(),
        "input_crs_note": crs_note,
        "assets": records,
        "note": (
            "Direct exposure means geometric intersection with the predicted water mask. "
            "Proximity is distance to the predicted mask within the configured buffer. "
            "Road length is geometric overlap only; none of these metrics confirms damage, "
            "service disruption, passability, or real-world flood depth."
        ),
    }


def summarize_population_exposure(
    mask_path: str | Path,
    population_raster_path: str | Path,
    value_mode: str = "people_per_pixel",
) -> dict[str, Any]:
    """Estimate population represented by raster cells intersecting predicted water.

    The population raster must contain non-negative values and a valid CRS.
    For people_per_pixel, cell values are summed. For people_per_km2, density
    values are multiplied by projected cell area. Results are approximate and
    inherit the source population dataset's date, resolution and uncertainty.
    """
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import calculate_default_transform, transform_bounds

    if value_mode not in {"people_per_pixel", "people_per_km2"}:
        raise ValueError("Population value mode must be people_per_pixel or people_per_km2.")

    with rasterio.open(mask_path) as flood, rasterio.open(population_raster_path) as population:
        if flood.crs is None or population.crs is None:
            raise ValueError("Both flood mask and population raster must have valid CRS metadata.")
        if population.count < 1:
            raise ValueError("Population raster contains no data bands.")

        bounds = transform_bounds(
            population.crs, "EPSG:4326", *population.bounds, densify_pts=21
        )
        center_lon = (bounds[0] + bounds[2]) / 2
        center_lat = (bounds[1] + bounds[3]) / 2
        zone = max(1, min(60, int((center_lon + 180) // 6) + 1))
        target_crs = rasterio.crs.CRS.from_epsg(
            (32600 if center_lat >= 0 else 32700) + zone
        )
        transform, width, height = calculate_default_transform(
            population.crs, target_crs, population.width, population.height,
            *population.bounds,
        )
        if width <= 0 or height <= 0:
            raise ValueError("Could not create a projected population grid.")

        pop_resampling = (
            Resampling.bilinear if value_mode == "people_per_km2" else Resampling.nearest
        )
        pop_options = {
            "crs": target_crs, "transform": transform, "width": width, "height": height,
            "resampling": pop_resampling,
            "src_nodata": population.nodata,
            "nodata": -9999.0,
            "dtype": "float32",
            "init_dest_nodata": True,
        }
        mask_options = {
            "crs": target_crs, "transform": transform, "width": width, "height": height,
            "resampling": Resampling.nearest,
            "src_nodata": flood.nodata if flood.nodata is not None else 255,
            "nodata": 255,
            "init_dest_nodata": True,
        }
        with WarpedVRT(population, **pop_options) as pop_grid, WarpedVRT(
            flood, **mask_options
        ) as mask_grid:
            raw_sum = 0.0
            valid_cell_count = 0
            for _, window in pop_grid.block_windows(1):
                population_values = pop_grid.read(1, window=window).astype("float64")
                water_values = mask_grid.read(1, window=window)
                valid = (
                    (water_values == 1)
                    & np.isfinite(population_values)
                    & (population_values >= 0)
                )
                if pop_grid.nodata is not None:
                    valid &= population_values != pop_grid.nodata
                if valid.any():
                    raw_sum += float(population_values[valid].sum())
                    valid_cell_count += int(valid.sum())
            if valid_cell_count == 0:
                raise ValueError(
                    "No valid population-raster cells overlap the predicted flood mask. "
                    "Check that both datasets cover the same location."
                )
            pixel_area_m2 = abs(
                pop_grid.transform.a * pop_grid.transform.e
                - pop_grid.transform.b * pop_grid.transform.d
            )
            estimate = (
                raw_sum * pixel_area_m2 / 1_000_000
                if value_mode == "people_per_km2" else raw_sum
            )
            return {
                "population_exposure_estimate": estimate,
                "population_value_mode": value_mode,
                "valid_population_cells_in_flood_mask": valid_cell_count,
                "population_raster_crs": population.crs.to_string(),
                "analysis_crs": target_crs.to_string(),
                "population_pixel_area_m2": float(pixel_area_m2),
                "note": (
                    "Approximate population represented by raster cells intersecting predicted water. "
                    "This is not a count of confirmed affected people, does not account for building "
                    "occupancy or flood depth, and depends on population raster date, resolution and quality."
                ),
            }
