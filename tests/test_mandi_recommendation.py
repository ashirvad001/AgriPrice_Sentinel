"""
Unit Tests for Best Mandi Recommendation Engine
================================================
Tests cover:
  1. Net-price ranking superiority over gross modal price
  2. Missing, zero, and NaN price exclusions
  3. Stale observation filtering (> max_stale_days)
  4. Synthetic/interpolated record exclusions
  5. Invalid/negative transport cost handling
  6. Missing coordinates handling (no fabrication of distances)
  7. Missing transport cost safeguard (never assumes free transport)
  8. Insufficient alternatives safeguard (< min_eligible_mandis)
  9. Reference mandi price delta calculations
  10. Forecast integration separation and direction conflict warnings
  11. Config file loading and parameter overrides
"""

import pytest
import math
from app.ml.mandi_recommender import (
    MandiObservation,
    MandiRecommendationRequest,
    MandiRecommender,
    MandiRecommendationResponse,
)


@pytest.fixture
def recommender():
    return MandiRecommender()


@pytest.fixture
def sample_candidates():
    return [
        MandiObservation(
            market="LocalMandi",
            state="Punjab",
            commodity="Wheat",
            modal_price=2200.0,
            observation_date="2023-01-15",
            is_interpolated=0,
            transport_cost_per_quintal=0.0,
        ),
        MandiObservation(
            market="HighGrossDistantMandi",
            state="Punjab",
            commodity="Wheat",
            modal_price=2400.0,
            observation_date="2023-01-15",
            is_interpolated=0,
            transport_cost_per_quintal=350.0,  # Net = 2050 (worse than Local)
        ),
        MandiObservation(
            market="ModerateGrossNearMandi",
            state="Punjab",
            commodity="Wheat",
            modal_price=2350.0,
            observation_date="2023-01-15",
            is_interpolated=0,
            transport_cost_per_quintal=50.0,  # Net = 2300 (best)
        ),
    ]


def test_net_price_ranking_over_gross_price(recommender, sample_candidates):
    """
    Ensure the engine ranks by net price realization, not gross price.
    ModerateGrossNearMandi (Gross 2350, Net 2300) should beat
    HighGrossDistantMandi (Gross 2400, Net 2050) and LocalMandi (Gross 2200, Net 2200).
    """
    req = MandiRecommendationRequest(
        commodity="Wheat",
        reference_mandi="LocalMandi",
        candidates=sample_candidates,
        as_of_date="2023-01-15",
    )
    res = recommender.recommend(req)

    assert res.status == "SUCCESS"
    assert len(res.ranked_mandis) == 3
    assert res.ranked_mandis[0].market == "ModerateGrossNearMandi"
    assert res.ranked_mandis[0].net_price == 2300.0
    assert res.ranked_mandis[0].net_diff_vs_reference == 100.0

    assert res.ranked_mandis[1].market == "LocalMandi"
    assert res.ranked_mandis[1].net_price == 2200.0

    assert res.ranked_mandis[2].market == "HighGrossDistantMandi"
    assert res.ranked_mandis[2].net_price == 2050.0
    assert res.ranked_mandis[2].net_diff_vs_reference == -150.0


def test_missing_and_invalid_prices(recommender):
    """Zero, negative, and NaN prices must be excluded."""
    candidates = [
        MandiObservation("M1", "Punjab", "Wheat", 0.0, "2023-01-15"),
        MandiObservation("M2", "Punjab", "Wheat", -100.0, "2023-01-15"),
        MandiObservation("M3", "Punjab", "Wheat", float("nan"), "2023-01-15"),
        MandiObservation("M4", "Punjab", "Wheat", 2100.0, "2023-01-15", transport_cost_per_quintal=0.0),
    ]
    req = MandiRecommendationRequest(
        commodity="Wheat",
        reference_mandi="M4",
        candidates=candidates,
        as_of_date="2023-01-15",
    )
    res = recommender.recommend(req)

    assert len(res.excluded_mandis) == 3
    reasons = [e.exclusion_reason for e in res.excluded_mandis]
    assert all("Invalid or non-positive price" in r for r in reasons)
    assert res.eligible_count == 1
    assert res.status == "INSUFFICIENT_ALTERNATIVES"


def test_stale_observations_filtered(recommender):
    """Observations older than max_stale_days (14) must be excluded."""
    candidates = [
        MandiObservation("FreshMandi", "Punjab", "Wheat", 2200.0, "2023-01-14", transport_cost_per_quintal=0.0),
        MandiObservation("StaleMandi", "Punjab", "Wheat", 2500.0, "2022-12-01", transport_cost_per_quintal=50.0),  # 44 days old
    ]
    req = MandiRecommendationRequest(
        commodity="Wheat",
        reference_mandi="FreshMandi",
        candidates=candidates,
        as_of_date="2023-01-15",
    )
    res = recommender.recommend(req)

    assert res.eligible_count == 1
    assert any("stale" in e.exclusion_reason.lower() for e in res.excluded_mandis)
    assert res.ranked_mandis[0].market == "FreshMandi"


def test_interpolated_observations_excluded(recommender):
    """Synthetic/interpolated records (is_interpolated != 0) must be rejected."""
    candidates = [
        MandiObservation("GenuineMandi", "Punjab", "Wheat", 2200.0, "2023-01-15", is_interpolated=0, transport_cost_per_quintal=0.0),
        MandiObservation("SynthMandi", "Punjab", "Wheat", 2400.0, "2023-01-15", is_interpolated=1, transport_cost_per_quintal=50.0),
    ]
    req = MandiRecommendationRequest(
        commodity="Wheat",
        reference_mandi="GenuineMandi",
        candidates=candidates,
        as_of_date="2023-01-15",
    )
    res = recommender.recommend(req)

    assert res.eligible_count == 1
    assert any("interpolated" in e.exclusion_reason.lower() for e in res.excluded_mandis)


def test_missing_transport_cost_safeguard(recommender):
    """
    CRITICAL: External mandis without transport cost or distance must NEVER be
    assumed free (₹0). They must be excluded with an explicit notice.
    """
    candidates = [
        MandiObservation("HomeMandi", "Haryana", "Mustard", 5000.0, "2023-01-15"),
        MandiObservation("ExternalMandiNoTransport", "Haryana", "Mustard", 5400.0, "2023-01-15"),
    ]
    req = MandiRecommendationRequest(
        commodity="Mustard",
        reference_mandi="HomeMandi",
        candidates=candidates,
        as_of_date="2023-01-15",
    )
    res = recommender.recommend(req)

    # Home mandi has implicit ₹0 transit; external has none and is excluded
    assert res.eligible_count == 1
    assert res.ranked_mandis[0].market == "HomeMandi"
    assert any("Missing transport cost" in e.exclusion_reason for e in res.excluded_mandis)


def test_distance_based_transport_cost(recommender):
    """Support distance * user rate per km per quintal."""
    candidates = [
        MandiObservation("HomeMandi", "UP", "Potato", 1200.0, "2023-01-15"),
        MandiObservation("FarMandi", "UP", "Potato", 1500.0, "2023-01-15", distance_km=50.0),
    ]
    req = MandiRecommendationRequest(
        commodity="Potato",
        reference_mandi="HomeMandi",
        candidates=candidates,
        user_cost_per_km_quintal=2.0,  # 50km * 2 = ₹100/q
        as_of_date="2023-01-15",
    )
    res = recommender.recommend(req)

    assert res.status == "SUCCESS"
    far = next(m for m in res.ranked_mandis if m.market == "FarMandi")
    assert far.transport_cost_per_quintal == 100.0
    assert far.net_price == 1400.0
    assert far.net_diff_vs_reference == 200.0


def test_missing_coordinates_handled_transparently(recommender):
    """Missing coordinates or distances must not be invented; distance stays None."""
    candidates = [
        MandiObservation("M1", "Rajasthan", "Bajra", 2100.0, "2023-01-15", transport_cost_per_quintal=0.0),
        MandiObservation("M2", "Rajasthan", "Bajra", 2250.0, "2023-01-15", transport_cost_per_quintal=60.0),
    ]
    req = MandiRecommendationRequest(
        commodity="Bajra",
        reference_mandi="M1",
        candidates=candidates,
        as_of_date="2023-01-15",
    )
    res = recommender.recommend(req)

    assert res.status == "SUCCESS"
    assert any("Not available in historical dataset" in note for note in res.missing_data_notes)
    m2 = next(m for m in res.ranked_mandis if m.market == "M2")
    assert m2.distance_km is None


def test_insufficient_alternatives_status(recommender):
    """If only 1 eligible mandi exists, report INSUFFICIENT_ALTERNATIVES status."""
    candidates = [
        MandiObservation("OnlyOneMandi", "MP", "Soyabean", 4500.0, "2023-01-15", transport_cost_per_quintal=0.0),
    ]
    req = MandiRecommendationRequest(
        commodity="Soyabean",
        reference_mandi="OnlyOneMandi",
        candidates=candidates,
        as_of_date="2023-01-15",
    )
    res = recommender.recommend(req)

    assert res.status == "INSUFFICIENT_ALTERNATIVES"
    assert res.eligible_count == 1
    assert "minimum 2 required" in res.summary_explanation


def test_forecast_integration_and_signal_conflict(recommender):
    """
    Ensure forecast metrics are displayed without corrupting net price,
    and direction decline signals trigger a clear warning.
    """
    candidates = [
        MandiObservation("Home", "Punjab", "Wheat", 2200.0, "2023-01-15", transport_cost_per_quintal=0.0),
        MandiObservation(
            "HighNetDecliningMandi",
            "Punjab",
            "Wheat",
            2500.0,
            "2023-01-15",
            transport_cost_per_quintal=100.0,  # Net 2400
            forecast_30d={"P10": 2100.0, "P50": 2300.0, "P90": 2500.0},
            direction_probs_30d={"decrease": 0.60, "stable": 0.20, "increase": 0.20},
        ),
    ]
    req = MandiRecommendationRequest(
        commodity="Wheat",
        reference_mandi="Home",
        candidates=candidates,
        as_of_date="2023-01-15",
    )
    res = recommender.recommend(req)

    top = res.ranked_mandis[0]
    assert top.market == "HighNetDecliningMandi"
    assert top.net_price == 2400.0  # Ranked purely on net price
    assert top.forecast_30d is not None
    assert top.forecast_30d["P50"] == 2300.0
    assert top.direction_signal == "DECREASE"
    assert any("declining prices" in w for w in top.warnings)


def test_config_overrides():
    """Verify custom config modifies thresholds."""
    custom_cfg = {
        "thresholds": {
            "max_stale_days": 3,
            "min_eligible_mandis": 3,
        }
    }
    custom_engine = MandiRecommender(custom_cfg)
    candidates = [
        MandiObservation("M1", "Punjab", "Wheat", 2200.0, "2023-01-15", transport_cost_per_quintal=0.0),
        MandiObservation("M2", "Punjab", "Wheat", 2300.0, "2023-01-10", transport_cost_per_quintal=50.0),  # 5 days old > 3
    ]
    req = MandiRecommendationRequest(
        commodity="Wheat",
        reference_mandi="M1",
        candidates=candidates,
        as_of_date="2023-01-15",
    )
    res = custom_engine.recommend(req)

    assert res.eligible_count == 1
    assert res.status == "INSUFFICIENT_ALTERNATIVES"


def test_mandi_recommendation_api_endpoint():
    """Verify POST /api/v1/mandi/recommend endpoint behaves identically."""
    from fastapi.testclient import TestClient
    from app.app import app

    client = TestClient(app)
    payload = {
        "commodity": "Wheat",
        "reference_mandi": "M1",
        "reference_state": "Punjab",
        "candidates": [
            {
                "market": "M1",
                "state": "Punjab",
                "commodity": "Wheat",
                "modal_price": 2200.0,
                "observation_date": "2023-01-15",
                "transport_cost_per_quintal": 0.0,
            },
            {
                "market": "M2",
                "state": "Punjab",
                "commodity": "Wheat",
                "modal_price": 2400.0,
                "observation_date": "2023-01-15",
                "transport_cost_per_quintal": 100.0,
            },
        ],
        "user_quantity_quintals": 10.0,
        "as_of_date": "2023-01-15",
    }
    response = client.post("/api/v1/mandi/recommend", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "SUCCESS"
    assert len(data["ranked_mandis"]) == 2
    assert data["ranked_mandis"][0]["market"] == "M2"
    assert data["ranked_mandis"][0]["net_price"] == 2300.0
    assert data["ranked_mandis"][0]["total_net_realization_for_quantity"] == 23000.0
