import pytest

from geospatial.event_intelligence import build_event_intelligence, event_brief_text


def base_comparison(**overrides):
    data = {
        "area_available": True,
        "newly_inundated_km2": 0.75,
        "receded_water_km2": 0.20,
        "persistent_water_km2": 1.5,
        "valid_area_km2": 10.0,
        "before_flood_pixels": 1000,
        "after_flood_pixels": 1500,
        "newly_inundated_pixels": 700,
        "receded_water_pixels": 200,
        "date_interval_days": 6,
        "before_acquisition_date": "2026-06-01",
        "after_acquisition_date": "2026-06-07",
    }
    data.update(overrides)
    return data


def test_localized_screening_tier_and_share():
    event = build_event_intelligence(base_comparison())
    assert event["screening_tier"] == "Localized screening priority"
    assert event["newly_inundated_share_of_valid_area_percent"] == pytest.approx(7.5)
    assert event["water_extent_trend"] == "Net increase in detected water pixels"


def test_extensive_screening_tier():
    event = build_event_intelligence(base_comparison(newly_inundated_km2=6.2))
    assert event["screening_tier"] == "Extensive screening priority"


def test_missing_area_is_unrated():
    event = build_event_intelligence(base_comparison(area_available=False))
    assert event["screening_tier"] == "Unrated"
    assert event["newly_inundated_area_km2"] is None
    assert any("CRS" in item for item in event["verification_actions"])


def test_threshold_order_is_validated():
    with pytest.raises(ValueError, match="ordered"):
        build_event_intelligence(
            base_comparison(),
            localized_area_km2=1.0,
            elevated_area_km2=0.5,
            extensive_area_km2=5.0,
        )


def test_event_brief_contains_limitations_and_actions():
    brief = event_brief_text(build_event_intelligence(base_comparison()))
    assert "RECOMMENDED VALIDATION" in brief
    assert "not an official flood-severity scale" in brief
