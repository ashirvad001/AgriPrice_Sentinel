"""
tests/test_routes_mandi.py
─────────────────────────
API smoke and integration tests for the /api/v1/mandi/recommend endpoint.
"""

from fastapi.testclient import TestClient
from app.app import app

client = TestClient(app)


def test_mandi_recommend_endpoint_success():
    payload = {
        "commodity": "Wheat",
        "reference_mandi": "Khanna",
        "reference_state": "Punjab",
        "candidates": [
            {
                "market": "Khanna",
                "state": "Punjab",
                "commodity": "Wheat",
                "modal_price": 2200.0,
                "observation_date": "2026-04-15",
                "transport_cost_per_quintal": 0.0,
            },
            {
                "market": "Rajpura",
                "state": "Punjab",
                "commodity": "Wheat",
                "modal_price": 2350.0,
                "observation_date": "2026-04-15",
                "transport_cost_per_quintal": 50.0,
            },
        ],
        "user_quantity_quintals": 10.0,
        "as_of_date": "2026-04-16",
    }
    response = client.post("/api/v1/mandi/recommend", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "SUCCESS"
    assert len(data["ranked_mandis"]) == 2
    assert data["ranked_mandis"][0]["market"] == "Rajpura"
    assert data["ranked_mandis"][0]["net_price"] == 2300.0
    assert data["ranked_mandis"][0]["net_diff_vs_reference"] == 100.0


def test_mandi_recommend_endpoint_validation_error():
    # Negative modal price
    payload = {
        "commodity": "Wheat",
        "reference_mandi": "Khanna",
        "candidates": [
            {
                "market": "Khanna",
                "state": "Punjab",
                "commodity": "Wheat",
                "modal_price": -500.0,
                "observation_date": "2026-04-15",
            }
        ],
    }
    response = client.post("/api/v1/mandi/recommend", json=payload)
    assert response.status_code == 422  # Pydantic validation error


def test_mandi_recommend_endpoint_insufficient_alternatives():
    payload = {
        "commodity": "Wheat",
        "reference_mandi": "Khanna",
        "reference_state": "Punjab",
        "candidates": [
            {
                "market": "Khanna",
                "state": "Punjab",
                "commodity": "Wheat",
                "modal_price": 2200.0,
                "observation_date": "2026-04-15",
                "transport_cost_per_quintal": 0.0,
            }
        ],
        "as_of_date": "2026-04-16",
    }
    response = client.post("/api/v1/mandi/recommend", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "INSUFFICIENT_ALTERNATIVES"
