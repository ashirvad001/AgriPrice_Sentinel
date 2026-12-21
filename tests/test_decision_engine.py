"""
Unit Tests for AgriPrice Sentinel Risk-Aware Decision Engine
============================================================
Tests cover:
  1. Rising prices -> HOLD recommendation
  2. Falling prices -> SELL recommendation
  3. High forecast uncertainty (normalized interval width > threshold) -> WAIT
  4. Conflicting signals (regression up, classifier down) -> WAIT
  5. Conflicting signals (regression down, classifier up) -> WAIT
  6. Missing MSP (crop without government MSP, e.g. Tomato) -> No invention, processes cleanly
  7. Price below MSP -> Warning flagged, procurement caveat
  8. Stale market data (> max_stale_days) -> WAIT with stale data reason
  9. Invalid inputs (negative, zero, or NaN price) -> WAIT with validation failure
 10. Missing or incomplete forecasts -> WAIT with missing forecast reason
 11. Excessive worst-case downside (P10 breach) -> Defensive WAIT
"""

import pytest
import math
from app.ml.decision_engine import DecisionEngine, DecisionInput


@pytest.fixture
def engine():
    return DecisionEngine()


def test_rising_prices_recommends_hold(engine):
    """Scenario 1: Clear price rise with consistent directional confidence -> HOLD."""
    inp = DecisionInput(
        commodity="Wheat",
        market="Azadpur",
        current_price=2200.0,
        forecast_30d={"P10": 2150.0, "P50": 2450.0, "P90": 2650.0},  # +11.4% gain
        direction_probs_30d={"decrease": 0.15, "stable": 0.25, "increase": 0.60},
        forecast_60d={"P10": 2200.0, "P50": 2550.0, "P90": 2800.0},
        msp=2275.0,
        data_age_days=1
    )
    out = engine.evaluate(inp)

    assert out.recommendation == "HOLD"
    assert out.confidence in ["MEDIUM", "HIGH"]
    assert out.expected_change["pct_change"] > 5.0
    assert "Expected 30-Day Appreciation" in out.key_factors[0]
    assert out.msp_status["status"] == "BELOW_MSP"  # 2200 < 2275


def test_falling_prices_recommends_sell(engine):
    """Scenario 2: Clear price drop with consistent decrease probability -> SELL."""
    inp = DecisionInput(
        commodity="Gram",
        market="Bhopal",
        current_price=6000.0,
        forecast_30d={"P10": 4800.0, "P50": 5300.0, "P90": 5700.0},  # -11.7% drop
        direction_probs_30d={"decrease": 0.65, "stable": 0.20, "increase": 0.15},
        forecast_60d={"P10": 4600.0, "P50": 5100.0, "P90": 5500.0},
        msp=5440.0,
        data_age_days=2
    )
    out = engine.evaluate(inp)

    assert out.recommendation == "SELL"
    assert out.confidence in ["MEDIUM", "HIGH"]
    assert out.expected_change["pct_change"] < -5.0
    assert "Expected 30-Day Decline" in out.key_factors[0]


def test_high_uncertainty_recommends_wait(engine):
    """Scenario 3: Interval width is excessively wide (normalized width > 0.85) -> WAIT."""
    inp = DecisionInput(
        commodity="Tomato",
        market="Kolar",
        current_price=1000.0,
        forecast_30d={"P10": 400.0, "P50": 1200.0, "P90": 2600.0},  # width = 2200 / 1200 = 1.83 > 0.85
        direction_probs_30d={"decrease": 0.20, "stable": 0.20, "increase": 0.60},
        data_age_days=1
    )
    out = engine.evaluate(inp)

    assert out.recommendation == "WAIT"
    assert out.confidence == "LOW"
    assert out.risk_level == "HIGH"
    assert any("uncertainty" in r.lower() for r in out.reasons)
    assert any("uncertainty" in f.lower() for f in out.key_factors)


def test_conflicting_signals_regression_up_classifier_down(engine):
    """Scenario 4: Regression projects +15% gain, but Classifier sees 45% decrease risk -> WAIT."""
    inp = DecisionInput(
        commodity="Soyabean",
        market="Indore",
        current_price=4500.0,
        forecast_30d={"P10": 4200.0, "P50": 5200.0, "P90": 5700.0},  # +15.5% rise
        direction_probs_30d={"decrease": 0.45, "stable": 0.20, "increase": 0.35},  # conflict!
        msp=4600.0,
        data_age_days=1
    )
    out = engine.evaluate(inp)

    assert out.recommendation == "WAIT"
    assert out.confidence == "LOW"
    assert any("conflicting" in r.lower() for r in out.reasons)


def test_conflicting_signals_regression_down_classifier_up(engine):
    """Scenario 5: Regression projects -12% drop, but Classifier sees 48% increase risk -> WAIT."""
    inp = DecisionInput(
        commodity="Mustard",
        market="Alwar",
        current_price=5800.0,
        forecast_30d={"P10": 4700.0, "P50": 5100.0, "P90": 5500.0},  # -12% drop
        direction_probs_30d={"decrease": 0.25, "stable": 0.27, "increase": 0.48},  # conflict!
        msp=5650.0,
        data_age_days=1
    )
    out = engine.evaluate(inp)

    assert out.recommendation == "WAIT"
    assert out.confidence == "LOW"
    assert any("conflicting" in r.lower() for r in out.reasons)


def test_missing_msp_crop_without_msp(engine):
    """Scenario 6: Perishable crop (Tomato, Potato, Onion) has no MSP -> does NOT invent values."""
    inp = DecisionInput(
        commodity="Tomato",
        market="Nashik",
        current_price=1200.0,
        forecast_30d={"P10": 1150.0, "P50": 1380.0, "P90": 1550.0},  # +15% rise
        direction_probs_30d={"decrease": 0.15, "stable": 0.25, "increase": 0.60},
        msp=None,  # No MSP
        data_age_days=1
    )
    out = engine.evaluate(inp)

    assert out.recommendation == "HOLD"
    assert out.msp_status["status"] == "NOT_APPLICABLE"
    assert out.msp_status["msp_value"] is None
    assert out.missing_data["msp_missing"] is True


def test_price_below_msp_warning(engine):
    """Scenario 7: Price below MSP generates explicit warning without claiming guarantee."""
    inp = DecisionInput(
        commodity="Paddy",
        market="Karnal",
        current_price=1900.0,  # Below MSP 2183
        forecast_30d={"P10": 1750.0, "P50": 1820.0, "P90": 1950.0},  # -4.2% drop
        direction_probs_30d={"decrease": 0.45, "stable": 0.35, "increase": 0.20},
        msp=2183.0,
        data_age_days=1
    )
    out = engine.evaluate(inp)

    assert out.msp_status["status"] == "BELOW_MSP"
    assert out.msp_status["msp_value"] == 2183.0
    assert any("below official msp" in w.lower() for w in out.warnings)
    assert "not legally obligated" in out.msp_status["disclaimer"].lower()


def test_stale_data_recommends_wait(engine):
    """Scenario 8: Observation age > 14 days -> WAIT."""
    inp = DecisionInput(
        commodity="Wheat",
        market="Delhi",
        current_price=2300.0,
        forecast_30d={"P10": 2350.0, "P50": 2600.0, "P90": 2750.0},
        direction_probs_30d={"decrease": 0.10, "stable": 0.20, "increase": 0.70},
        msp=2275.0,
        data_age_days=25  # > 14 days stale!
    )
    out = engine.evaluate(inp)

    assert out.recommendation == "WAIT"
    assert out.confidence == "LOW"
    assert any("stale" in r.lower() for r in out.reasons)
    assert out.missing_data.get("data_stale") is True


def test_invalid_price_input(engine):
    """Scenario 9: Negative, Zero, or NaN price -> WAIT with input validation failure."""
    for invalid_p in [-100.0, 0.0, float("nan")]:
        inp = DecisionInput(
            commodity="Wheat",
            market="Delhi",
            current_price=invalid_p,
            forecast_30d={"P10": 2000.0, "P50": 2200.0, "P90": 2400.0},
            direction_probs_30d={"decrease": 0.2, "stable": 0.3, "increase": 0.5},
        )
        out = engine.evaluate(inp)
        assert out.recommendation == "WAIT"
        assert out.confidence == "LOW"
        assert "Invalid Price Data" in out.key_factors


def test_missing_or_incomplete_forecast(engine):
    """Scenario 10: Missing or NaN forecast values -> WAIT."""
    inp = DecisionInput(
        commodity="Wheat",
        market="Delhi",
        current_price=2200.0,
        forecast_30d={"P10": 2000.0, "P50": float("nan"), "P90": 2400.0},  # NaN P50!
        direction_probs_30d={"decrease": 0.2, "stable": 0.3, "increase": 0.5},
    )
    out = engine.evaluate(inp)
    assert out.recommendation == "WAIT"
    assert "Missing Primary Forecast" in out.key_factors


def test_excessive_worst_case_p10_downside(engine):
    """Scenario 11: Expected price rises, but P10 downside breaches tolerance (>10% drop) -> WAIT."""
    inp = DecisionInput(
        commodity="Maize",
        market="Davangere",
        current_price=2000.0,
        forecast_30d={"P10": 1700.0, "P50": 2150.0, "P90": 2400.0},  # P50 is +7.5%, but P10 is -15% (> 10% risk)
        direction_probs_30d={"decrease": 0.20, "stable": 0.35, "increase": 0.45},
        msp=2090.0,
        data_age_days=1
    )
    out = engine.evaluate(inp)

    assert out.recommendation == "WAIT"
    assert any("downside" in r.lower() for r in out.reasons)
