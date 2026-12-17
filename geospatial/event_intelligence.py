"""Transparent, rule-based flood-event screening summaries.

These labels are prioritization aids for human review, not official hazard
classifications, forecasts, or estimates of people affected.
"""
from __future__ import annotations

from typing import Any


def build_event_intelligence(
    comparison: dict[str, Any],
    localized_area_km2: float = 0.1,
    elevated_area_km2: float = 1.0,
    extensive_area_km2: float = 5.0,
) -> dict[str, Any]:
    """Turn comparison metrics into a transparent event-screening brief.

    The screening tier is based only on newly detected water area. Thresholds
    are explicit parameters so users can adapt them to their study area.
    """
    thresholds = (localized_area_km2, elevated_area_km2, extensive_area_km2)
    if any(value < 0 for value in thresholds):
        raise ValueError("Area thresholds must be non-negative.")
    if not (localized_area_km2 <= elevated_area_km2 <= extensive_area_km2):
        raise ValueError("Area thresholds must be ordered from localized to extensive.")

    area_available = bool(comparison.get("area_available"))
    newly_area = comparison.get("newly_inundated_km2") if area_available else None
    receded_area = comparison.get("receded_water_km2") if area_available else None
    persistent_area = comparison.get("persistent_water_km2") if area_available else None
    valid_area = comparison.get("valid_area_km2") if area_available else None

    if newly_area is None:
        tier = "Unrated"
        tier_description = "Area statistics unavailable; review pixel-level results and georeferencing."
    elif newly_area < localized_area_km2:
        tier = "Low screening priority"
        tier_description = "A relatively small newly detected water area was measured."
    elif newly_area < elevated_area_km2:
        tier = "Localized screening priority"
        tier_description = "Newly detected water exceeds the localized-area threshold."
    elif newly_area < extensive_area_km2:
        tier = "Elevated screening priority"
        tier_description = "A larger newly detected water area warrants closer spatial review."
    else:
        tier = "Extensive screening priority"
        tier_description = "A substantial newly detected water area warrants prompt validation."

    newly_share = (
        (newly_area / valid_area) * 100
        if newly_area is not None and valid_area and valid_area > 0
        else None
    )
    before_pixels = int(comparison.get("before_flood_pixels", 0) or 0)
    after_pixels = int(comparison.get("after_flood_pixels", 0) or 0)
    newly_pixels = int(comparison.get("newly_inundated_pixels", 0) or 0)
    receded_pixels = int(comparison.get("receded_water_pixels", 0) or 0)
    net_pixels = after_pixels - before_pixels
    if net_pixels > 0:
        trend = "Net increase in detected water pixels"
    elif net_pixels < 0:
        trend = "Net decrease in detected water pixels"
    else:
        trend = "No net change in detected water pixels"

    date_interval = comparison.get("date_interval_days")
    date_status = (
        f"{date_interval} days between supplied acquisitions"
        if date_interval is not None
        else "Acquisition interval not supplied"
    )

    verification_actions = [
        "Verify acquisition dates, Sentinel-1 relative orbit and polarization.",
        "Confirm radiometric calibration, terrain correction and preprocessing match.",
        "Check image co-registration and inspect the change polygons against the source imagery.",
        "Separate permanent or seasonal water from newly inundated land using reference data.",
        "Validate priority locations with authoritative local observations before operational use.",
    ]
    if not area_available:
        verification_actions.insert(
            0, "Repair or confirm the input CRS/georeferencing before interpreting area estimates."
        )

    return {
        "screening_tier": tier,
        "tier_description": tier_description,
        "newly_inundated_area_km2": newly_area,
        "receded_water_area_km2": receded_area,
        "persistent_water_area_km2": persistent_area,
        "newly_inundated_share_of_valid_area_percent": newly_share,
        "newly_inundated_pixels": newly_pixels,
        "receded_water_pixels": receded_pixels,
        "net_water_pixel_change": net_pixels,
        "water_extent_trend": trend,
        "acquisition_interval": date_status,
        "before_acquisition_date": comparison.get("before_acquisition_date"),
        "after_acquisition_date": comparison.get("after_acquisition_date"),
        "thresholds_km2": {
            "localized": localized_area_km2,
            "elevated": elevated_area_km2,
            "extensive": extensive_area_km2,
        },
        "verification_actions": verification_actions,
        "methodology": (
            "Rule-based screening tier determined solely from newly detected water area. "
            "This is not an official flood-severity scale and does not estimate casualties, "
            "population affected, building damage, or road accessibility."
        ),
    }


def event_brief_text(event: dict[str, Any]) -> str:
    """Render a portable plain-text event brief."""
    lines = [
        "GEOSENTINEL AI — FLOOD EVENT SCREENING BRIEF",
        "=" * 48,
        f"Screening tier: {event['screening_tier']}",
        event["tier_description"],
        "",
        f"Newly detected water area: {event['newly_inundated_area_km2'] if event['newly_inundated_area_km2'] is not None else 'Unavailable'} km²",
        f"Receded water area: {event['receded_water_area_km2'] if event['receded_water_area_km2'] is not None else 'Unavailable'} km²",
        f"Persistent water area: {event['persistent_water_area_km2'] if event['persistent_water_area_km2'] is not None else 'Unavailable'} km²",
        f"Newly detected share of valid area: {event['newly_inundated_share_of_valid_area_percent'] if event['newly_inundated_share_of_valid_area_percent'] is not None else 'Unavailable'}%",
        f"Water extent trend: {event['water_extent_trend']}",
        f"Acquisition interval: {event['acquisition_interval']}",
        "",
        "RECOMMENDED VALIDATION",
    ]
    lines.extend(f"- {action}" for action in event["verification_actions"])
    lines.extend(["", "LIMITATIONS", event["methodology"]])
    return "\n".join(lines) + "\n"
