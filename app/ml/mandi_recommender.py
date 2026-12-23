"""
Best Mandi Recommendation Engine
=================================
AgriPrice Sentinel — Decision & Recommendation Module

Ranks eligible agricultural markets (mandis) for a farmer's commodity based on
estimated net price realization:
    Net Realization = Modal Price - Transport Cost/q - Other User Costs/q

Key Safeguards & Principles:
  1. Never assumes transport is free (0) for external mandis without explicit farmer input.
  2. Never invents mandi coordinates, physical distances, or transit costs.
  3. Filters stale observations (> max_stale_days), invalid prices (<= 0, NaN),
     and synthetic/interpolated data (is_interpolated != 0).
  4. Requires at least `min_eligible_mandis` alternatives before confirming recommendations.
  5. Strictly isolates 30-day forward forecasts from current net-price rankings while
     surfacing future trend projections and signal conflicts.
  6. Provides transparent explanations for recommendations and exclusions.
"""

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional, Dict, Any, List
import math
import json
import os
from app.market_data import canonical, today, HISTORY, LIVE
from app.ml.scenarios import Comparison, Observation, RankedMarket, Ranking, Reason, sale


@dataclass
class MandiObservation:
    """Represents a market price observation for a specific commodity."""
    market: str
    state: str
    commodity: str
    modal_price: float
    observation_date: str  # YYYY-MM-DD or ISO format
    district: Optional[str] = None
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    is_interpolated: int = 0
    distance_km: Optional[float] = None
    transport_cost_per_quintal: Optional[float] = None
    other_costs_per_quintal: Optional[float] = None
    forecast_30d: Optional[Dict[str, float]] = None  # {"P10": float, "P50": float, "P90": float}
    direction_probs_30d: Optional[Dict[str, float]] = None  # {"decrease": float, "stable": float, "increase": float}
    variety: str = ""
    grade: str = ""


@dataclass
class MandiRecommendationRequest:
    """Farmer request specifying commodity, reference mandi, and cost assumptions."""
    commodity: str
    reference_mandi: str
    candidates: List[MandiObservation]
    reference_state: Optional[str] = None
    user_quantity_quintals: float = 1.0
    user_default_transport_cost_per_q: Optional[float] = None
    user_cost_per_km_quintal: Optional[float] = None
    user_other_costs_per_q: float = 0.0
    as_of_date: Optional[str] = None  # Explicit historical evaluation or today's date in IST


@dataclass
class RankedMandi:
    """Ranked eligible mandi candidate with full financial and forecast breakdown."""
    rank: int
    market: str
    state: str
    district: Optional[str]
    modal_price: float
    transport_cost_per_quintal: float
    other_costs_per_quintal: float
    net_price: float
    observation_date: str
    data_age_days: int
    distance_km: Optional[float]
    gross_diff_vs_reference: Optional[float]
    net_diff_vs_reference: Optional[float]
    total_net_realization_for_quantity: float
    is_reference_mandi: bool
    forecast_30d: Optional[Dict[str, Any]] = None
    direction_signal: Optional[str] = None
    recommendation_reason: str = ""
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "market": self.market,
            "state": self.state,
            "district": self.district,
            "modal_price": self.modal_price,
            "transport_cost_per_quintal": self.transport_cost_per_quintal,
            "other_costs_per_quintal": self.other_costs_per_quintal,
            "net_price": self.net_price,
            "observation_date": self.observation_date,
            "data_age_days": self.data_age_days,
            "distance_km": self.distance_km,
            "gross_diff_vs_reference": self.gross_diff_vs_reference,
            "net_diff_vs_reference": self.net_diff_vs_reference,
            "total_net_realization_for_quantity": self.total_net_realization_for_quantity,
            "is_reference_mandi": self.is_reference_mandi,
            "forecast_30d": self.forecast_30d,
            "direction_signal": self.direction_signal,
            "recommendation_reason": self.recommendation_reason,
            "warnings": self.warnings,
        }


@dataclass
class ExcludedMandi:
    """Details on why a mandi candidate could not be considered."""
    market: str
    state: str
    exclusion_reason: str
    raw_price: Optional[float] = None
    observation_date: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "market": self.market,
            "state": self.state,
            "exclusion_reason": self.exclusion_reason,
            "raw_price": self.raw_price,
            "observation_date": self.observation_date,
        }


@dataclass
class MandiRecommendationResponse:
    """Overall recommendation response containing ranked mandis, exclusions, and explanations."""
    commodity: str
    reference_mandi: str
    status: str  # "SUCCESS", "INSUFFICIENT_ALTERNATIVES", "NO_VALID_DATA", "INVALID_INPUT"
    ranked_mandis: List[RankedMandi]
    excluded_mandis: List[ExcludedMandi]
    total_candidates_evaluated: int
    eligible_count: int
    summary_explanation: str
    reference_mandi_summary: Optional[Dict[str, Any]] = None
    missing_data_notes: List[str] = field(default_factory=list)
    disclaimers: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "commodity": self.commodity,
            "reference_mandi": self.reference_mandi,
            "status": self.status,
            "total_candidates_evaluated": self.total_candidates_evaluated,
            "eligible_count": self.eligible_count,
            "summary_explanation": self.summary_explanation,
            "reference_mandi_summary": self.reference_mandi_summary,
            "ranked_mandis": [m.to_dict() for m in self.ranked_mandis],
            "excluded_mandis": [m.to_dict() for m in self.excluded_mandis],
            "missing_data_notes": self.missing_data_notes,
            "disclaimers": self.disclaimers,
        }


class MandiRecommender:
    """
    Deterministic mandi recommendation engine evaluating net price realization
    across regional markets.
    """

    DEFAULT_CONFIG = {
        "max_stale_days": 14,
        "min_eligible_mandis": 2,
        "top_k": 5,
        "min_valid_price": 10.0,
        "default_other_costs_per_quintal": 0.0,
        "max_reasonable_transport_cost_per_quintal": 5000.0,
    }

    DISCLAIMERS = [
        "Rankings are based on official APMC modal price records and estimated transit friction. AgriPrice Sentinel cannot guarantee trade execution at recorded modal prices due to lot-specific quality variations, Fair Average Quality (FAQ) grading, weighing charges, commission rules, and intraday market fluctuations.",
        "Transit costs depend on vehicle type, road infrastructure, return cargo viability, and fuel rates. Farmers must verify quotes with local transporters before dispatching produce.",
        "Geographic coordinates and physical road distance matrices are not available in the Agmarknet historical dataset and are never artificially synthesized. Reported distances are user-provided.",
        "Forecast metrics represent statistical projections with uncertainty intervals (P10–P90) and do not constitute guaranteed prices.",
    ]

    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        self.config = {**self.DEFAULT_CONFIG}
        if config_dict:
            thresholds = config_dict.get("thresholds", config_dict)
            self.config.update(thresholds)

    @classmethod
    def from_config_file(cls, path: str = "config/mandi_recommendation/config.json") -> "MandiRecommender":
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            return cls(cfg)
        return cls()

    @staticmethod
    def _parse_date(date_str: str) -> Optional[date]:
        if not date_str:
            return None
        s = str(date_str).strip()
        # Handle 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'
        if "T" in s:
            s = s.split("T")[0]
        elif " " in s:
            s = s.split(" ")[0]
        try:
            return datetime.strptime(s, "%Y-%m-%d").date()
        except ValueError:
            return None

    def compare(self, req: Comparison, reference: Observation, alternatives: list[Observation]) -> Ranking:
        """Rank complete lot costs on an exact observation date. Unquoted markets stay visible."""
        live = req.mode == "live"
        if reference.series_id != req.series_id or (not live and reference.date != req.origin):
            raise ValueError("Reference identity mismatch")
        if live and (reference.source != LIVE or not 0 <= (today()-reference.date).days <= self.config["max_stale_days"]):
            return Ranking(mode=req.mode, status="data_stale", rows=[],
                           message="No recent verified reference observation. Live ranking is disabled.")
        def product(m):
            return tuple(map(canonical, (m.crop, m.variety, m.grade)))
        def location(m):
            return tuple(map(canonical, (m.state, m.district, m.mandi)))
        costs = {q.series_id:q.costs for q in req.quotes}
        rows, seen = [], set()
        for market in [reference, *alternatives]:
            if (market.source != (LIVE if live else HISTORY) or market.date != reference.date
                    or product(market) != product(reference) or location(market) in seen):
                continue
            seen.add(location(market))
            schedule = costs.get(market.series_id)
            rows.append(RankedMarket(
                market=market, reference=market.series_id == req.series_id,
                sale=sale(market.modal_price, req.quantity_q, schedule) if schedule else None,
                reason=Reason(code="missing_costs", text="Enter this market’s expenses to include it.")
                if not schedule else Reason(code="pending", text="Waiting for another complete quote.")))
        if set(costs) - {r.market.series_id for r in rows}:
            raise ValueError("An expense schedule belongs to a different comparison")
        if len(rows) < 2:
            return Ranking(mode=req.mode, status="no_comparable_markets", rows=rows,
                           message="No other market reports the same commodity, variety and grade on this date.")
        ref = rows[0].sale
        complete = [r for r in rows if r.sale]
        if not ref or len(complete) < 2:
            return Ranking(mode=req.mode, status="missing_costs", rows=rows,
                           message="Enter expenses for the reference and another market. Enter zero for no charge.")
        complete.sort(key=lambda r: (-r.sale.net_inr, r.market.series_id))
        last, rank = None, 0
        for index, row in enumerate(complete, 1):
            value = row.sale.net_inr
            if value != last:
                rank, last = index, value
            row.rank = rank
            row.difference_inr = value - ref.net_inr
            text = f"Rank {rank} by net proceeds. ₹{row.sale.gross_inr:,.2f} gross less ₹{row.sale.expenses_inr:,.2f} expenses."
            if (row.sale.gross_inr > ref.gross_inr and row.difference_inr <= 0
                    and row.sale.costs.transport_inr > ref.costs.transport_inr):
                row.reason = Reason(code="transport_offsets_premium", text=text+" Higher transport contributes to losing the price advantage.")
            else:
                row.reason = Reason(code="net_rank", text=text)
        return Ranking(mode=req.mode, status="ranked", rows=complete+[r for r in rows if not r.sale],
                       message=f"Ranked {len(complete)} of {len(rows)} displayed markets by net proceeds. Equal amounts share a rank.")

    def recommend(self, req: MandiRecommendationRequest) -> MandiRecommendationResponse:
        """Evaluate candidates and rank eligible mandis by estimated net realization."""
        missing_data_notes = []
        disclaimers = list(self.DISCLAIMERS)

        # ── 1. Validate Basic Request ─────────────────────────────────────────
        if not req.commodity or not req.commodity.strip():
            return MandiRecommendationResponse(
                commodity="",
                reference_mandi=req.reference_mandi or "",
                status="INVALID_INPUT",
                ranked_mandis=[],
                excluded_mandis=[],
                total_candidates_evaluated=0,
                eligible_count=0,
                summary_explanation="Commodity name is required and cannot be empty.",
                missing_data_notes=["Commodity name was missing."],
                disclaimers=disclaimers,
            )

        if not req.candidates:
            return MandiRecommendationResponse(
                commodity=req.commodity,
                reference_mandi=req.reference_mandi or "",
                status="NO_VALID_DATA",
                ranked_mandis=[],
                excluded_mandis=[],
                total_candidates_evaluated=0,
                eligible_count=0,
                summary_explanation="No market candidates provided for evaluation.",
                missing_data_notes=["Candidate market list was empty."],
                disclaimers=disclaimers,
            )

        # A missing historical anchor must never turn the newest old record into a fresh quote.
        quantity = req.user_quantity_quintals

        # Determine reference anchor date
        anchor_date = self._parse_date(req.as_of_date) if req.as_of_date else today()
        if (not anchor_date or anchor_date > today() or not quantity or not math.isfinite(quantity) or quantity < 0):
            return MandiRecommendationResponse(req.commodity, req.reference_mandi, "INVALID_INPUT", [], [],
                len(req.candidates), 0, "A valid evaluation date and positive quantity are required.")

        max_stale_days = int(self.config["max_stale_days"])
        min_valid_price = float(self.config["min_valid_price"])
        max_transport_cost = float(self.config["max_reasonable_transport_cost_per_quintal"])

        ref_mandi_clean = canonical(req.reference_mandi)
        ref_state_clean = canonical(req.reference_state)
        refs = [c for c in req.candidates if canonical(c.market) == ref_mandi_clean
                and canonical(c.commodity) == canonical(req.commodity)
                and (not ref_state_clean or canonical(c.state) == ref_state_clean)]
        if len(refs) != 1:
            return MandiRecommendationResponse(req.commodity, req.reference_mandi, "INVALID_INPUT", [], [],
                len(req.candidates), 0, "One unambiguous reference market is required.")
        ref_day = self._parse_date(refs[0].observation_date)
        if ref_day and not 0 <= (anchor_date - ref_day).days <= max_stale_days:
            ref_day = None
        seen = set()

        eligible_candidates: List[RankedMandi] = []
        excluded_candidates: List[ExcludedMandi] = []
        has_distance_data = False

        # ── 2. Candidate Filtering & Cost Resolution ──────────────────────────
        for cand in req.candidates:
            m_name = (cand.market or "Unknown").strip()
            s_name = (cand.state or "Unknown").strip()
            raw_p = cand.modal_price
            if (canonical(req.commodity) != canonical(cand.commodity)
                    or canonical(cand.variety) != canonical(refs[0].variety)
                    or canonical(cand.grade) != canonical(refs[0].grade)):
                excluded_candidates.append(ExcludedMandi(m_name, s_name, "Different commodity, variety or grade."))
                continue

            # (A) Check price validity
            if raw_p is None or not math.isfinite(raw_p) or raw_p < min_valid_price:
                excluded_candidates.append(
                    ExcludedMandi(
                        market=m_name,
                        state=s_name,
                        exclusion_reason=f"Invalid or non-positive price (₹{raw_p}). Must be >= ₹{min_valid_price}/q.",
                        raw_price=raw_p,
                        observation_date=cand.observation_date,
                    )
                )
                continue

            # (B) Check interpolation guardrail
            if cand.is_interpolated != 0:
                excluded_candidates.append(
                    ExcludedMandi(
                        market=m_name,
                        state=s_name,
                        exclusion_reason="Synthetic/interpolated price record. Only genuine market transactions are eligible.",
                        raw_price=raw_p,
                        observation_date=cand.observation_date,
                    )
                )
                continue

            # (C) Check date freshness
            obs_d = self._parse_date(cand.observation_date)
            if not obs_d:
                excluded_candidates.append(
                    ExcludedMandi(
                        market=m_name,
                        state=s_name,
                        exclusion_reason="Invalid or unparseable observation date.",
                        raw_price=raw_p,
                        observation_date=cand.observation_date,
                    )
                )
                continue

            age_days = (anchor_date - obs_d).days
            if age_days < 0:
                # Observation is from the future relative to as_of_date (prevent leakage)
                excluded_candidates.append(
                    ExcludedMandi(
                        market=m_name,
                        state=s_name,
                        exclusion_reason=f"Observation date {obs_d} is after evaluation anchor date {anchor_date} (future date).",
                        raw_price=raw_p,
                        observation_date=cand.observation_date,
                    )
                )
                continue

            if age_days > max_stale_days:
                excluded_candidates.append(
                    ExcludedMandi(
                        market=m_name,
                        state=s_name,
                        exclusion_reason=f"Observation is stale ({age_days} days old > threshold {max_stale_days} days).",
                        raw_price=raw_p,
                        observation_date=cand.observation_date,
                    )
                )
                continue

            # (D) Determine if this candidate is the farmer's reference mandi
            is_ref = cand is refs[0]
            key = tuple(map(canonical, (cand.state, cand.district, cand.market)))
            if (ref_day and obs_d != ref_day) or key in seen or not key[0] or not key[2]:
                excluded_candidates.append(ExcludedMandi(m_name, s_name, "Incompatible date or market identity."))
                continue
            seen.add(key)

            # (E) Resolve transport cost
            transport_cost_per_q: Optional[float] = None
            cand_distance = cand.distance_km

            if cand_distance is not None:
                has_distance_data = True

            if is_ref:
                # Farmer is already at the reference mandi: zero transit friction unless user specified explicit local cost
                if cand.transport_cost_per_quintal is not None and cand.transport_cost_per_quintal >= 0:
                    transport_cost_per_q = float(cand.transport_cost_per_quintal)
                else:
                    transport_cost_per_q = 0.0
                    missing_data_notes.append("Legacy home-market scenario assumes sale on site. Local transit cost was omitted.")
            else:
                # For non-reference mandis:
                # 1. Candidate-specific explicit transport cost
                if cand.transport_cost_per_quintal is not None:
                    if cand.transport_cost_per_quintal < 0:
                        excluded_candidates.append(
                            ExcludedMandi(
                                market=m_name,
                                state=s_name,
                                exclusion_reason=f"Negative transport cost (₹{cand.transport_cost_per_quintal}) is invalid.",
                                raw_price=raw_p,
                                observation_date=cand.observation_date,
                            )
                        )
                        continue
                    transport_cost_per_q = float(cand.transport_cost_per_quintal)

                # 2. Distance-based calculation if distance and rate are provided
                elif cand_distance is not None and req.user_cost_per_km_quintal is not None:
                    if cand_distance < 0 or req.user_cost_per_km_quintal < 0:
                        excluded_candidates.append(
                            ExcludedMandi(
                                market=m_name,
                                state=s_name,
                                exclusion_reason="Negative distance or negative cost-per-km rate is invalid.",
                                raw_price=raw_p,
                                observation_date=cand.observation_date,
                            )
                        )
                        continue
                    transport_cost_per_q = round(float(cand_distance) * float(req.user_cost_per_km_quintal), 2)

                # 3. Request-level default transport cost
                elif req.user_default_transport_cost_per_q is not None:
                    if req.user_default_transport_cost_per_q < 0:
                        excluded_candidates.append(
                            ExcludedMandi(
                                market=m_name,
                                state=s_name,
                                exclusion_reason="Negative user default transport cost is invalid.",
                                raw_price=raw_p,
                                observation_date=cand.observation_date,
                            )
                        )
                        continue
                    transport_cost_per_q = float(req.user_default_transport_cost_per_q)

                else:
                    # CRITICAL SAFEGUARD: Never assume transport is free!
                    excluded_candidates.append(
                        ExcludedMandi(
                            market=m_name,
                            state=s_name,
                            exclusion_reason=(
                                "Missing transport cost. Transit to external markets cannot be assumed free (₹0). "
                                "Provide transport cost per quintal, distance with km rate, or a default transport estimate."
                            ),
                            raw_price=raw_p,
                            observation_date=cand.observation_date,
                        )
                    )
                    continue

            # Verify reasonable transport cost
            if transport_cost_per_q > max_transport_cost:
                excluded_candidates.append(
                    ExcludedMandi(
                        market=m_name,
                        state=s_name,
                        exclusion_reason=f"Transport cost ₹{transport_cost_per_q}/q exceeds safety threshold ₹{max_transport_cost}/q.",
                        raw_price=raw_p,
                        observation_date=cand.observation_date,
                    )
                )
                continue

            # (F) Resolve other user costs (handling, cess, loading)
            other_costs_per_q = 0.0
            if cand.other_costs_per_quintal is not None:
                if cand.other_costs_per_quintal < 0:
                    excluded_candidates.append(
                        ExcludedMandi(
                            market=m_name,
                            state=s_name,
                            exclusion_reason="Negative other-costs value is invalid.",
                            raw_price=raw_p,
                            observation_date=cand.observation_date,
                        )
                    )
                    continue
                other_costs_per_q = float(cand.other_costs_per_quintal)
            elif req.user_other_costs_per_q is not None:
                if req.user_other_costs_per_q < 0:
                    excluded_candidates.append(
                        ExcludedMandi(
                            market=m_name,
                            state=s_name,
                            exclusion_reason="Negative user other costs value is invalid.",
                            raw_price=raw_p,
                            observation_date=cand.observation_date,
                        )
                    )
                    continue
                other_costs_per_q = float(req.user_other_costs_per_q)

            # (G) Calculate Net Realization
            net_realization = round(float(raw_p) - transport_cost_per_q - other_costs_per_q, 2)
            total_net_realization = round(net_realization * quantity, 2)

            # (H) Optional Forecast Processing (strictly isolated from net price)
            formatted_forecast = None
            direction_signal = None
            cand_warnings = []

            if cand.forecast_30d:
                f30 = cand.forecast_30d
                p10 = f30.get("P10")
                p50 = f30.get("P50")
                p90 = f30.get("P90")
                if p10 is not None and p50 is not None and p90 is not None:
                    width = round(p90 - p10, 2)
                    norm_w = round(width / p50, 4) if p50 > 0 else 0.0
                    uncertainty = "LOW" if norm_w < 0.45 else ("MEDIUM" if norm_w <= 0.85 else "HIGH")
                    formatted_forecast = {
                        "horizon": "30d",
                        "P10": round(p10, 2),
                        "P50": round(p50, 2),
                        "P90": round(p90, 2),
                        "interval_width": width,
                        "normalized_width": norm_w,
                        "uncertainty": uncertainty,
                        "note": "Forward 30-day statistical projection; does not affect current net-price ranking.",
                    }

            if cand.direction_probs_30d:
                dp = cand.direction_probs_30d
                dec_p = dp.get("decrease", 0.0)
                sta_p = dp.get("stable", 0.0)
                inc_p = dp.get("increase", 0.0)
                max_dir = max([("decrease", dec_p), ("stable", sta_p), ("increase", inc_p)], key=lambda x: x[1])
                direction_signal = max_dir[0].upper()

                # Flag conflicting signals
                if direction_signal == "DECREASE" and dec_p >= 0.45:
                    cand_warnings.append("Forecast warning: 30-day direction model projects declining prices in this mandi.")

            ranked_item = RankedMandi(
                rank=0,  # Assigned after sorting
                market=m_name,
                state=s_name,
                district=cand.district,
                modal_price=round(float(raw_p), 2),
                transport_cost_per_quintal=round(transport_cost_per_q, 2),
                other_costs_per_quintal=round(other_costs_per_q, 2),
                net_price=net_realization,
                observation_date=obs_d.isoformat(),
                data_age_days=age_days,
                distance_km=cand_distance,
                gross_diff_vs_reference=None,  # Assigned after reference mandi identification
                net_diff_vs_reference=None,
                total_net_realization_for_quantity=total_net_realization,
                is_reference_mandi=is_ref,
                forecast_30d=formatted_forecast,
                direction_signal=direction_signal,
                recommendation_reason="",
                warnings=cand_warnings,
            )
            eligible_candidates.append(ranked_item)

        # ── 3. Ranking & Reference Comparison ─────────────────────────────────
        if not has_distance_data:
            missing_data_notes.append(
                "Mandi distance / coordinates: Not available in historical dataset. Distances shown are None/Unspecified."
            )

        total_evaluated = len(req.candidates)
        if eligible_candidates and not any(m.is_reference_mandi for m in eligible_candidates):
            # If the home quote was excluded, never compare alternative prices across dates.
            latest = max(m.observation_date for m in eligible_candidates)
            for m in eligible_candidates:
                if m.observation_date != latest:
                    excluded_candidates.append(ExcludedMandi(m.market, m.state, "Incompatible comparison date."))
            eligible_candidates = [m for m in eligible_candidates if m.observation_date == latest]
        eligible_count = len(eligible_candidates)

        if eligible_count == 0:
            return MandiRecommendationResponse(
                commodity=req.commodity,
                reference_mandi=req.reference_mandi or "",
                status="NO_VALID_DATA",
                ranked_mandis=[],
                excluded_mandis=excluded_candidates,
                total_candidates_evaluated=total_evaluated,
                eligible_count=0,
                summary_explanation="No market candidates satisfied all validity, freshness, and transport-cost criteria.",
                missing_data_notes=missing_data_notes,
                disclaimers=disclaimers,
            )

        # Sort eligible mandis by net_price descending, then modal_price descending
        eligible_candidates.sort(key=lambda x: (x.net_price, x.modal_price), reverse=True)

        # Identify reference mandi in eligible set
        ref_cand = next((m for m in eligible_candidates if m.is_reference_mandi), None)
        ref_mandi_summary = None

        if ref_cand:
            ref_mandi_summary = {
                "market": ref_cand.market,
                "state": ref_cand.state,
                "modal_price": ref_cand.modal_price,
                "net_price": ref_cand.net_price,
                "observation_date": ref_cand.observation_date,
                "status": "ELIGIBLE",
            }
        else:
            # Check if reference mandi was among the excluded candidates
            ref_excluded = next((e for e in excluded_candidates if e.market.lower() == ref_mandi_clean), None)
            if ref_excluded:
                ref_mandi_summary = {
                    "market": ref_excluded.market,
                    "state": ref_excluded.state,
                    "status": "EXCLUDED",
                    "reason": ref_excluded.exclusion_reason,
                    "raw_price": ref_excluded.raw_price,
                }
                missing_data_notes.append(
                    f"Reference mandi '{req.reference_mandi}' was excluded ({ref_excluded.exclusion_reason}). Comparisons reflect eligible markets."
                )
            else:
                ref_mandi_summary = {
                    "market": req.reference_mandi or "Unspecified",
                    "status": "NOT_PROVIDED_IN_CANDIDATES",
                }
                missing_data_notes.append(
                    f"Reference mandi '{req.reference_mandi}' was not found in the candidate list."
                )

        # Compute price differences vs reference mandi
        for item in eligible_candidates:
            if ref_cand:
                item.gross_diff_vs_reference = round(item.modal_price - ref_cand.modal_price, 2)
                item.net_diff_vs_reference = round(item.net_price - ref_cand.net_price, 2)
            else:
                item.gross_diff_vs_reference = None
                item.net_diff_vs_reference = None

        # Assign ranks and formulate explanations
        top_k = int(self.config["top_k"])
        ranked_top = eligible_candidates[:top_k]

        for i, item in enumerate(ranked_top):
            item.rank = i + 1
            if item.rank == 1:
                if item.is_reference_mandi:
                    item.recommendation_reason = (
                        f"Rank #1 (Home Mandi): Delivers highest net realization (₹{item.net_price:.0f}/q) "
                        "because external market price premia are insufficient to offset transit costs."
                    )
                else:
                    gain_str = f"+₹{item.net_diff_vs_reference:.0f}/q" if item.net_diff_vs_reference is not None else f"₹{item.net_price:.0f}/q"
                    item.recommendation_reason = (
                        f"Rank #1: Top recommended market with estimated net realization of ₹{item.net_price:.0f}/q "
                        f"({gain_str} net gain vs reference mandi after ₹{item.transport_cost_per_quintal:.0f}/q transport)."
                    )
            else:
                if item.is_reference_mandi:
                    item.recommendation_reason = (
                        f"Rank #{item.rank} (Home Mandi): Net realization of ₹{item.net_price:.0f}/q."
                    )
                else:
                    diff_str = (
                        f"{'+' if item.net_diff_vs_reference >= 0 else ''}₹{item.net_diff_vs_reference:.0f}/q vs reference"
                        if item.net_diff_vs_reference is not None else ""
                    )
                    item.recommendation_reason = (
                        f"Rank #{item.rank}: Net realization ₹{item.net_price:.0f}/q "
                        f"(Gross ₹{item.modal_price:.0f}/q minus ₹{item.transport_cost_per_quintal:.0f}/q transport; {diff_str})."
                    )

        # ── 4. Determine Status & Summary Explanation ─────────────────────────
        min_eligible = int(self.config["min_eligible_mandis"])
        if not ref_cand:
            status = "INSUFFICIENT_ALTERNATIVES"
            ranked_top = []
            summary_explanation = "Reference observation unavailable. No relative ranking is supported."
        elif eligible_count < min_eligible:
            status = "INSUFFICIENT_ALTERNATIVES"
            summary_explanation = (
                f"Only {eligible_count} eligible market found for {req.commodity} (minimum {min_eligible} required for reliable regional ranking). "
                "Recommendation confidence is limited; consider expanding search radius or updating transit estimates."
            )
        else:
            status = "SUCCESS"
            best = ranked_top[0]
            if best.is_reference_mandi:
                summary_explanation = (
                    f"Local reference mandi '{best.market}' ({best.state}) is the most financially attractive option for {req.commodity} "
                    f"with a net realization of ₹{best.net_price:.0f}/q. External market price premia do not overcome transit friction."
                )
            else:
                ref_gain_text = (
                    f"yielding a net premium of ₹{best.net_diff_vs_reference:.0f}/q over your local mandi '{ref_cand.market}'"
                    if ref_cand and best.net_diff_vs_reference is not None
                    else "offering the highest net realization across evaluated markets"
                )
                summary_explanation = (
                    f"Scenario comparison for '{best.market}' ({best.state}), {ref_gain_text} after deducting ₹{best.transport_cost_per_quintal:.0f}/q "
                    f"estimated transport cost (Net: ₹{best.net_price:.0f}/q vs Gross: ₹{best.modal_price:.0f}/q)."
                )

        return MandiRecommendationResponse(
            commodity=req.commodity,
            reference_mandi=req.reference_mandi or "",
            status=status,
            ranked_mandis=ranked_top,
            excluded_mandis=excluded_candidates,
            total_candidates_evaluated=total_evaluated,
            eligible_count=eligible_count,
            summary_explanation=summary_explanation,
            reference_mandi_summary=ref_mandi_summary,
            missing_data_notes=missing_data_notes,
            disclaimers=disclaimers,
        )
