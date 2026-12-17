"""Infrastructure exposure screening against a predicted flood mask.

This is geometric exposure screening only. It does not infer structural damage,
service disruption, road passability, or people affected.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import CRS
from rasterio.features import shapes
from rasterio.warp import transform_bounds
from shapely.geometry import mapping, shape
from shapely.ops import unary_union


CRITICAL_TERMS = {
    "hospital", "medical", "clinic", "health", "ambulance",
    "fire", "police", "emergency", "shelter", "evacuation",
}
IMPORTANT_TERMS = {
    "school", "power", "electric", "substation", "water",
    "wastewater", "bridge", "airport", "rail", "transport",
}


def _metric_crs(mask_path: str | Path) -> CRS:
    with rasterio.open(mask_path) as src:
        if src.crs is None:
            raise ValueError("Flood mask has no CRS; cannot calculate spatial exposure.")
        bounds = transform_bounds(
            src.crs, "EPSG:4326", *src.bounds, densify_pts=21
        )
    lon = (bounds[0] + bounds[2]) / 2
    lat = (bounds[1] + bounds[3]) / 2
    if not (-80 <= lat <= 84):
        raise ValueError("AOI is outside the UTM latitude range; use a suitable projected CRS.")
    zone = max(1, min(60, int((lon + 180) // 6) + 1))
    epsg = (32600 if lat >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


def _flood_geometry(mask_path: str | Path):
    with rasterio.open(mask_path) as src:
        if src.crs is None:
            raise ValueError("Flood mask has no CRS.")
        if src.count < 1:
            raise ValueError("Flood mask contains no raster bands.")
        band = src.read(1)
        valid_water = band == 1
        if not np.any(valid_water):
            return None, src.crs
        parts = [
            shape(geom)
            for geom, value in shapes(
                band, mask=valid_water, transform=src.transform
            )
            if int(value) == 1
        ]
        return unary_union(parts), src.crs


def _priority(asset_type: str) -> str:
    value = asset_type.casefold().replace("_", " ").replace("-", " ")
    if any(term in value for term in CRITICAL_TERMS):
        return "Critical facility"
    if any(term in value for term in IMPORTANT_TERMS):
        return "Important infrastructure"
    return "General asset"


def _safe_value(value: Any):
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def assess_infrastructure_impact(
    mask_path: str | Path,
    assets_path: str | Path,
    asset_type_field: str | None = None,
) -> dict[str, Any]:
    """Measure asset intersection and distance to predicted water in metres.

    Polygon exposure percentage is intersection area / asset area.
    Line exposure percentage is intersection length / asset length.
    Points are 100% exposed when they intersect, otherwise 0%.
    """
    flood_geom, flood_crs = _flood_geometry(mask_path)
    if flood_geom is None:
        raise ValueError("The flood mask contains no pixels classified as water.")

    assets = gpd.read_file(assets_path)
    if assets.empty:
        raise ValueError("The infrastructure GeoJSON contains no features.")
    if assets.crs is None:
        raise ValueError(
            "Infrastructure GeoJSON has no CRS. Add a valid CRS before uploading; "
            "the application will not guess its coordinate system."
        )
    if asset_type_field and asset_type_field not in assets.columns:
        raise ValueError(f"Asset type field '{asset_type_field}' was not found.")

    assets = assets.loc[assets.geometry.notna() & ~assets.geometry.is_empty].copy()
    if assets.empty:
        raise ValueError("No valid geometries were found in the infrastructure layer.")

    metric_crs = _metric_crs(mask_path)
    flood_metric = gpd.GeoSeries([flood_geom], crs=flood_crs).to_crs(metric_crs).iloc[0]
    assets_metric = assets.to_crs(metric_crs)
    flood_metric = flood_metric.buffer(0) if not flood_metric.is_valid else flood_metric
    if flood_metric.is_empty:
        raise ValueError("Flood geometry could not be repaired.")

    records = []
    counts_by_type: dict[str, dict[str, int]] = {}
    exposed_by_priority: dict[str, int] = {}
    exposed_count = 0
    critical_exposed = 0
    within_100m = 0
    within_500m = 0
    distance_values = []

    for index, (_, row) in enumerate(assets_metric.iterrows()):
        geom = row.geometry
        if not geom.is_valid:
            from shapely import make_valid
            geom = make_valid(geom)
        if geom.is_empty:
            continue

        intersection = geom.intersection(flood_metric)
        is_exposed = bool(geom.intersects(flood_metric))
        distance_m = 0.0 if is_exposed else float(geom.distance(flood_metric))
        if math.isfinite(distance_m):
            distance_values.append(distance_m)
            within_100m += int(distance_m <= 100)
            within_500m += int(distance_m <= 500)

        if geom.geom_type in {"Polygon", "MultiPolygon"}:
            denominator = float(geom.area)
            numerator = float(intersection.area)
        elif geom.geom_type in {"LineString", "MultiLineString", "LinearRing"}:
            denominator = float(geom.length)
            numerator = float(intersection.length)
        elif geom.geom_type in {"Point", "MultiPoint"}:
            denominator = 1.0
            numerator = 1.0 if is_exposed else 0.0
        else:
            denominator = float(geom.area or geom.length)
            numerator = float(intersection.area or intersection.length)

        exposure_pct = (
            min(100.0, max(0.0, numerator / denominator * 100.0))
            if denominator > 0 else (100.0 if is_exposed else 0.0)
        )
        raw_type = row[asset_type_field] if asset_type_field else None
        asset_type = str(raw_type) if raw_type is not None else "Unclassified"
        if asset_type.casefold() in {"", "nan", "none"}:
            asset_type = "Unclassified"
        priority = _priority(asset_type)
        counts_by_type.setdefault(asset_type, {"total": 0, "potentially_exposed": 0})
        counts_by_type[asset_type]["total"] += 1
        exposed_by_priority.setdefault(priority, 0)
        if is_exposed:
            exposed_count += 1
            critical_exposed += int(priority == "Critical facility")
            counts_by_type[asset_type]["potentially_exposed"] += 1
            exposed_by_priority[priority] += 1

        props = {key: _safe_value(value) for key, value in row.drop(labels=["geometry"]).to_dict().items()}
        props.update({
            "asset_type": asset_type,
            "priority_group": priority,
            "potentially_exposed": is_exposed,
            "exposure_percent": round(exposure_pct, 3),
            "distance_to_predicted_water_m": round(distance_m, 2),
        })
        records.append({
            **props,
            "geometry": mapping(gpd.GeoSeries([row.geometry], crs=metric_crs).to_crs("EPSG:4326").iloc[0]),
        })

    if not records:
        raise ValueError("No usable geometries remained after validation.")

    nearest = min(distance_values) if distance_values else None
    return {
        "asset_count": len(records),
        "potentially_exposed_assets": exposed_count,
        "not_intersecting_assets": len(records) - exposed_count,
        "potentially_exposed_critical_facilities": critical_exposed,
        "assets_within_100m_of_predicted_water": within_100m,
        "assets_within_500m_of_predicted_water": within_500m,
        "asset_type_breakdown": counts_by_type,
        "priority_breakdown": exposed_by_priority,
        "nearest_asset_distance_to_water_m": round(nearest, 2) if nearest is not None else None,
        "metric_crs": metric_crs.to_string(),
        "assets": records,
        "note": (
            "Potential exposure is based on geometric intersection with the predicted water mask. "
            "It does not establish building damage, road passability, service disruption, or people affected. "
            "Distance is measured to the predicted water geometry in the selected local UTM CRS."
        ),
    }
