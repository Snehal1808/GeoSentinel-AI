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
            return str(value).strip().replace("_", " ").title()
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
    metric_crs = assets.estimate_utm_crs()
    if metric_crs is None:
        raise ValueError("Could not determine a suitable local metric CRS for distance calculations.")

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

    for _, row in assets_metric.iterrows():
        geom = row.geometry
        props = row.drop(labels=["geometry"]).to_dict()
        category = _asset_category(props, geom.geom_type)
        categories.append(category)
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
    road_rows = assets_metric.loc[
        assets_metric.geometry.geom_type.isin(["LineString", "MultiLineString"])
    ]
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
