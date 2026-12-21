"""
Risk-Aware SELL / HOLD / WAIT Decision Engine
=============================================
AgriPrice Sentinel — Decision Engine Module

Produces deterministic, explainable, and risk-aware trade recommendations
combining:
  1. Current genuine modal price and applicable Government MSP
  2. Multi-horizon probabilistic forecasts (P10, P50, P90 for 30d, 60d, 90d)
  3. Multi-class direction probabilities (Decrease, Stable, Increase)
  4. Forecast interval width and normalized uncertainty metrics
  5. Stale-data and missing-input safeguards

Rules adhere to conservative agricultural market risk principles:
  - If uncertainty is high or signals conflict -> WAIT
  - If data is stale (> max_stale_days) or invalid -> WAIT
  - Distinguishes missing MSP from below-MSP; never invents MSP values
  - Never assumes transaction or storage costs unless explicitly supplied
  - Clear explanations, key factors, warnings, and missing data indicators
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import math
import json
import os


@dataclass
class DecisionInput:
    commodity: str
    market: str
    current_price: float
    forecast_30d: Dict[str, float]  # {"P10": float, "P50": float, "P90": float}
    direction_probs_30d: Dict[str, float]  # {"decrease": float, "stable": float, "increase": float}
    forecast_60d: Optional[Dict[str, float]] = None
    forecast_90d: Optional[Dict[str, float]] = None
    direction_probs_60d: Optional[Dict[str, float]] = None
    direction_probs_90d: Optional[Dict[str, float]] = None
    msp: Optional[float] = None
    data_age_days: int = 0
    storage_cost_monthly_pct: Optional[float] = None
    storage_loss_risk: Optional[str] = None  # "LOW", "MEDIUM", "HIGH"


@dataclass
class DecisionOutput:
    recommendation: str  # "SELL", "HOLD", "WAIT"
    confidence: str      # "HIGH", "MEDIUM", "LOW"
    risk_level: str      # "LOW", "MEDIUM", "HIGH"
    commodity: str
    market: str
    current_price: float
    horizon_used: str
    expected_change: Dict[str, Any]
    forecast_interval: Dict[str, Any]
    direction_probabilities: Dict[str, float]
    msp_status: Dict[str, Any]
    key_factors: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    missing_data: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recommendation": self.recommendation,
            "confidence": self.confidence,
            "risk_level": self.risk_level,
            "commodity": self.commodity,
            "market": self.market,
            "current_price": self.current_price,
            "horizon_used": self.horizon_used,
            "expected_change": self.expected_change,
            "forecast_interval": self.forecast_interval,
            "direction_probabilities": self.direction_probabilities,
            "msp_status": self.msp_status,
            "key_factors": self.key_factors,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "missing_data": self.missing_data,
        }


class DecisionEngine:
    """
    Deterministic rule engine translating multi-model ML outputs into
    actionable, risk-adjusted farmer decisions.
    """

    DEFAULT_CONFIG = {
        "min_hold_gain_pct": 5.0,
        "strong_hold_gain_pct": 10.0,
        "min_sell_loss_pct": 5.0,
        "strong_sell_loss_pct": 10.0,
        "min_direction_prob": 0.38,
        "strong_direction_prob": 0.50,
        "max_downside_tolerance_pct": 10.0,
        "max_normalized_width": 0.85,
        "signal_conflict_prob_threshold": 0.40,
        "max_stale_days": 14,
        "default_storage_cost_monthly_pct": 0.0,
    }

    MSP_DISCLAIMER = (
        "Minimum Support Price (MSP) is a Government of India benchmark procurement rate. "
        "Open mandi buyers are not legally obligated to purchase at MSP; procurement depends "
        "on government purchase centers and Fair Average Quality (FAQ) grading standards."
    )

    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        self.config = {**self.DEFAULT_CONFIG}
        if config_dict:
            self.config.update(config_dict.get("thresholds", config_dict))

    @classmethod
    def from_config_file(cls, path: str = "config/decision_engine/config.json") -> "DecisionEngine":
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            return cls(cfg)
        return cls()

    def evaluate(self, inp: DecisionInput) -> DecisionOutput:
        """Evaluate input and produce a structured, explainable decision."""
        reasons = []
        key_factors = []
        warnings = []
        missing = {
            "msp_missing": inp.msp is None,
            "forecast_60d_missing": inp.forecast_60d is None,
            "forecast_90d_missing": inp.forecast_90d is None,
            "direction_probs_60d_missing": inp.direction_probs_60d is None,
            "direction_probs_90d_missing": inp.direction_probs_90d is None,
            "storage_cost_missing": inp.storage_cost_monthly_pct is None,
        }

        # ── 1. Input Validation & Freshness Guardrails ───────────────────
        if inp.current_price is None or math.isnan(inp.current_price) or inp.current_price <= 0:
            return DecisionOutput(
                recommendation="WAIT",
                confidence="LOW",
                risk_level="HIGH",
                commodity=inp.commodity,
                market=inp.market,
                current_price=inp.current_price if inp.current_price is not None else 0.0,
                horizon_used="none",
                expected_change={"pct_change": 0.0, "abs_change": 0.0, "P50_forecast": 0.0},
                forecast_interval={"P10": 0.0, "P90": 0.0, "width": 0.0, "normalized_width": 0.0, "uncertainty": "INVALID"},
                direction_probabilities={},
                msp_status={"status": "UNKNOWN", "msp_value": None, "disclaimer": self.MSP_DISCLAIMER},
                key_factors=["Invalid Price Data"],
                reasons=["Current genuine modal price is invalid, non-positive, or missing."],
                warnings=["Cannot evaluate trading decision without a valid positive current price."],
                missing_data={"current_price_invalid": True, **missing}
            )

        # Check 30d forecast validity
        f30 = inp.forecast_30d
        if not f30 or not all(k in f30 for k in ["P10", "P50", "P90"]) or any(math.isnan(f30[k]) for k in ["P10", "P50", "P90"]):
            return DecisionOutput(
                recommendation="WAIT",
                confidence="LOW",
                risk_level="HIGH",
                commodity=inp.commodity,
                market=inp.market,
                current_price=inp.current_price,
                horizon_used="30d",
                expected_change={"pct_change": 0.0, "abs_change": 0.0, "P50_forecast": 0.0},
                forecast_interval={"P10": 0.0, "P90": 0.0, "width": 0.0, "normalized_width": 0.0, "uncertainty": "MISSING"},
                direction_probabilities={},
                msp_status={"status": "UNKNOWN", "msp_value": inp.msp, "disclaimer": self.MSP_DISCLAIMER},
                key_factors=["Missing Primary Forecast"],
                reasons=["Primary 30-day probabilistic forecast (P10/P50/P90) is missing or contains NaN."],
                warnings=["Forecast pipeline failed to produce valid 30-day quantile predictions."],
                missing_data={"forecast_30d_missing": True, **missing}
            )

        # Check data staleness
        max_stale = self.config["max_stale_days"]
        if inp.data_age_days > max_stale:
            return DecisionOutput(
                recommendation="WAIT",
                confidence="LOW",
                risk_level="HIGH",
                commodity=inp.commodity,
                market=inp.market,
                current_price=inp.current_price,
                horizon_used="30d",
                expected_change={"pct_change": 0.0, "abs_change": 0.0, "P50_forecast": f30["P50"]},
                forecast_interval={"P10": f30["P10"], "P90": f30["P90"], "width": round(f30["P90"] - f30["P10"], 2), "normalized_width": 0.0, "uncertainty": "STALE"},
                direction_probabilities=inp.direction_probs_30d or {},
                msp_status={"status": "STALE", "msp_value": inp.msp, "disclaimer": self.MSP_DISCLAIMER},
                key_factors=["Stale Market Observation"],
                reasons=[f"Latest arrival data is {inp.data_age_days} days old, exceeding staleness threshold of {max_stale} days."],
                warnings=["Market conditions may have shifted significantly since last recorded trade. Fresh arrivals required before advising."],
                missing_data={"data_stale": True, **missing}
            )

        # Direction probabilities validity
        d30 = inp.direction_probs_30d
        if not d30 or not all(k in d30 for k in ["decrease", "stable", "increase"]):
            d30 = {"decrease": 0.3333, "stable": 0.3334, "increase": 0.3333}
            warnings.append("30-day direction probabilities were missing; defaulted to uniform distribution.")
            missing["direction_probs_30d_missing"] = True

        # ── 2. Forecast Metrics & Uncertainty Computation ────────────────
        p_curr = float(inp.current_price)
        p10_30 = float(f30["P10"])
        p50_30 = float(f30["P50"])
        p90_30 = float(f30["P90"])

        abs_change_30 = p50_30 - p_curr
        pct_change_30 = (abs_change_30 / p_curr) * 100.0

        int_width_30 = p90_30 - p10_30
        norm_width_30 = (int_width_30 / p50_30) if p50_30 > 0 else 0.0

        uncertainty_level = "LOW" if norm_width_30 < 0.45 else ("MEDIUM" if norm_width_30 <= self.config["max_normalized_width"] else "HIGH")

        expected_change = {
            "abs_change": round(abs_change_30, 2),
            "pct_change": round(pct_change_30, 2),
            "P50_forecast": round(p50_30, 2),
        }

        forecast_interval = {
            "P10": round(p10_30, 2),
            "P90": round(p90_30, 2),
            "width": round(int_width_30, 2),
            "normalized_width": round(norm_width_30, 4),
            "uncertainty_level": uncertainty_level,
        }

        # ── 3. MSP Floor Evaluation ──────────────────────────────────────
        if inp.msp is not None and inp.msp > 0:
            msp_val = float(inp.msp)
            if p_curr < msp_val:
                msp_status_str = "BELOW_MSP"
                diff_msp = msp_val - p_curr
                diff_pct = (diff_msp / msp_val) * 100.0
                warnings.append(
                    f"Current price ₹{p_curr:.0f}/q is {diff_pct:.1f}% below official MSP (₹{msp_val:.0f}/q). "
                    "Inquire with local agricultural authorities or PACS about MSP procurement centers."
                )
            else:
                msp_status_str = "ABOVE_MSP"
            msp_status = {
                "status": msp_status_str,
                "msp_value": msp_val,
                "disclaimer": self.MSP_DISCLAIMER
            }
        else:
            msp_status = {
                "status": "NOT_APPLICABLE",
                "msp_value": None,
                "disclaimer": "No official Minimum Support Price notified for this commodity."
            }

        # ── 4. Cost Documentation ────────────────────────────────────────
        storage_cost = inp.storage_cost_monthly_pct if inp.storage_cost_monthly_pct is not None else self.config["default_storage_cost_monthly_pct"]
        if inp.storage_cost_monthly_pct is None:
            warnings.append("Holding and storage costs are assumed to be 0.0% unless explicitly supplied.")
        else:
            key_factors.append(f"Storage cost budgeted at {storage_cost:.1f}%/month.")

        # ── 5. Conservative Guardrail Checks ─────────────────────────────
        # Guardrail A: High Uncertainty
        if norm_width_30 > self.config["max_normalized_width"]:
            reasons.append(
                f"High forecast uncertainty: Normalized forecast interval width ({norm_width_30:.1%}) exceeds conservative threshold of "
                f"{self.config['max_normalized_width']:.1%}. Price volatility band [₹{p10_30:.0f}, ₹{p90_30:.0f}] is too wide."
            )
            key_factors.append("High Forecast Uncertainty")
            warnings.append("Wide prediction intervals signal market instability. Taking aggressive positions is not advised.")
            return DecisionOutput(
                recommendation="WAIT",
                confidence="LOW",
                risk_level="HIGH",
                commodity=inp.commodity,
                market=inp.market,
                current_price=p_curr,
                horizon_used="30d",
                expected_change=expected_change,
                forecast_interval=forecast_interval,
                direction_probabilities=d30,
                msp_status=msp_status,
                key_factors=key_factors,
                reasons=reasons,
                warnings=warnings,
                missing_data=missing
            )

        # Guardrail B: Signal Conflict
        # Case 1: Regression predicts gain >= min_hold, but classifier sees substantial drop risk
        conflict_thresh = self.config["signal_conflict_prob_threshold"]
        if pct_change_30 >= self.config["min_hold_gain_pct"] and d30.get("decrease", 0) >= conflict_thresh:
            reasons.append(
                f"Conflicting signals: Regression ensemble projects {pct_change_30:+.1f}% appreciation, but direction "
                f"classifier assigns {d30.get('decrease', 0):.1%} probability to price decrease."
            )
            key_factors.append("Conflicting Model Signals")
            warnings.append("Divergence between point regression and direction classification indicates heightened downside hazard.")
            return DecisionOutput(
                recommendation="WAIT",
                confidence="LOW",
                risk_level="HIGH",
                commodity=inp.commodity,
                market=inp.market,
                current_price=p_curr,
                horizon_used="30d",
                expected_change=expected_change,
                forecast_interval=forecast_interval,
                direction_probabilities=d30,
                msp_status=msp_status,
                key_factors=key_factors,
                reasons=reasons,
                warnings=warnings,
                missing_data=missing
            )

        # Case 2: Regression predicts drop <= -min_sell, but classifier sees substantial rise potential
        if pct_change_30 <= -self.config["min_sell_loss_pct"] and d30.get("increase", 0) >= conflict_thresh:
            reasons.append(
                f"Conflicting signals: Regression ensemble projects {pct_change_30:+.1f}% decline, but direction "
                f"classifier assigns {d30.get('increase', 0):.1%} probability to price increase."
            )
            key_factors.append("Conflicting Model Signals")
            warnings.append("Divergence between regression decline and classifier increase probability suggests uncertain turning point.")
            return DecisionOutput(
                recommendation="WAIT",
                confidence="LOW",
                risk_level="HIGH",
                commodity=inp.commodity,
                market=inp.market,
                current_price=p_curr,
                horizon_used="30d",
                expected_change=expected_change,
                forecast_interval=forecast_interval,
                direction_probabilities=d30,
                msp_status=msp_status,
                key_factors=key_factors,
                reasons=reasons,
                warnings=warnings,
                missing_data=missing
            )

        # ── 6. Deterministic Recommendation Rules ────────────────────────
        # Check Multi-horizon confirmation
        longer_term_up = False
        longer_term_down = False
        if inp.forecast_60d and "P50" in inp.forecast_60d:
            p50_60 = float(inp.forecast_60d["P50"])
            if p50_60 > p50_30:
                longer_term_up = True
            elif p50_60 < p50_30:
                longer_term_down = True

        p_inc = d30.get("increase", 0)
        p_dec = d30.get("decrease", 0)
        p_sta = d30.get("stable", 0)

        # Rule 1: HOLD (Rising Price Expectation)
        min_gain = self.config["min_hold_gain_pct"]
        min_dir_prob = self.config["min_direction_prob"]
        downside_pct = ((p10_30 - p_curr) / p_curr) * 100.0

        if pct_change_30 >= min_gain and p_inc >= min_dir_prob:
            # Check downside limit
            if downside_pct < -self.config["max_downside_tolerance_pct"]:
                recommendation = "WAIT"
                confidence = "LOW"
                risk_level = "MEDIUM"
                key_factors.append("Excessive Worst-Case P10 Downside")
                reasons.append(
                    f"Expected 30d gain is {pct_change_30:+.1f}%, but worst-case P10 forecast (₹{p10_30:.0f}/q) "
                    f"implies a potential downside of {downside_pct:.1f}% (exceeding {self.config['max_downside_tolerance_pct']}%), triggering a defensive WAIT."
                )
            else:
                recommendation = "HOLD"
                # Determine confidence
                if pct_change_30 >= self.config["strong_hold_gain_pct"] and p_inc >= self.config["strong_direction_prob"] and longer_term_up:
                    confidence = "HIGH"
                elif pct_change_30 >= min_gain and p_inc >= min_dir_prob:
                    confidence = "MEDIUM"
                else:
                    confidence = "LOW"

                # Determine risk level
                if p10_30 >= p_curr:
                    risk_level = "LOW"
                elif downside_pct >= -5.0:
                    risk_level = "MEDIUM"
                else:
                    risk_level = "HIGH"

                key_factors.append(f"Expected 30-Day Appreciation: {pct_change_30:+.1f}%")
                key_factors.append(f"Direction Classifier Increase Probability: {p_inc:.1%}")
                reasons.append(
                    f"Forecast indicates modal price rising from ₹{p_curr:.0f} to ₹{p50_30:.0f} (+{pct_change_30:.1f}%) "
                    f"over 30 days with {p_inc:.1%} directional confidence. Forecast interval [₹{p10_30:.0f}, ₹{p90_30:.0f}]."
                )
                if longer_term_up:
                    key_factors.append("60-Day Forecast Confirms Upward Trajectory")
                    reasons.append(f"60-day P50 projection (₹{inp.forecast_60d['P50']:.0f}) reinforces sustained upward trend.")

            return DecisionOutput(
                recommendation=recommendation,
                confidence=confidence,
                risk_level=risk_level,
                commodity=inp.commodity,
                market=inp.market,
                current_price=p_curr,
                horizon_used="30d",
                expected_change=expected_change,
                forecast_interval=forecast_interval,
                direction_probabilities=d30,
                msp_status=msp_status,
                key_factors=key_factors,
                reasons=reasons,
                warnings=warnings,
                missing_data=missing
            )

        # Rule 2: SELL (Falling Price Expectation)
        min_loss = self.config["min_sell_loss_pct"]
        if pct_change_30 <= -min_loss and p_dec >= min_dir_prob:
            recommendation = "SELL"
            if pct_change_30 <= -self.config["strong_sell_loss_pct"] and p_dec >= self.config["strong_direction_prob"] and longer_term_down:
                confidence = "HIGH"
            elif pct_change_30 <= -min_loss and p_dec >= min_dir_prob:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"

            risk_level = "HIGH" if msp_status.get("status") == "BELOW_MSP" else "MEDIUM"

            key_factors.append(f"Expected 30-Day Decline: {pct_change_30:+.1f}%")
            key_factors.append(f"Direction Classifier Decrease Probability: {p_dec:.1%}")
            reasons.append(
                f"Forecast indicates modal price falling from ₹{p_curr:.0f} to ₹{p50_30:.0f} ({pct_change_30:.1f}%) "
                f"over 30 days with {p_dec:.1%} decrease probability. Immediate liquidation protects against projected decline."
            )
            if longer_term_down:
                key_factors.append("60-Day Forecast Confirms Continuing Decline")
                reasons.append(f"60-day P50 projection (₹{inp.forecast_60d['P50']:.0f}) indicates prolonged price softness.")

            return DecisionOutput(
                recommendation=recommendation,
                confidence=confidence,
                risk_level=risk_level,
                commodity=inp.commodity,
                market=inp.market,
                current_price=p_curr,
                horizon_used="30d",
                expected_change=expected_change,
                forecast_interval=forecast_interval,
                direction_probabilities=d30,
                msp_status=msp_status,
                key_factors=key_factors,
                reasons=reasons,
                warnings=warnings,
                missing_data=missing
            )

        # Rule 3: Stable Market (Neither strong rise nor drop)
        recommendation = "WAIT"
        confidence = "MEDIUM"
        risk_level = "LOW"
        key_factors.append(f"Price Projected Stable Within Band ({pct_change_30:+.1f}%)")
        key_factors.append(f"Stable Direction Probability: {p_sta:.1%}")
        reasons.append(
            f"Expected 30-day price movement ({pct_change_30:+.1f}%) lies within the ±5% stability band. "
            f"Without a decisive directional trend and considering unbudgeted holding friction, waiting for clearer signals is recommended."
        )

        return DecisionOutput(
            recommendation=recommendation,
            confidence=confidence,
            risk_level=risk_level,
            commodity=inp.commodity,
            market=inp.market,
            current_price=p_curr,
            horizon_used="30d",
            expected_change=expected_change,
            forecast_interval=forecast_interval,
            direction_probabilities=d30,
            msp_status=msp_status,
            key_factors=key_factors,
            reasons=reasons,
            warnings=warnings,
            missing_data=missing
        )
