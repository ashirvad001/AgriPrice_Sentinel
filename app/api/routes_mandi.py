"""
api/routes_mandi.py
───────────────────
Best Mandi Recommendation API endpoint for AgriPrice Sentinel.
Ranks eligible regional markets by net price realization:
    Net Price = Modal Price - Transport Cost/q - Other User Costs/q
"""

from typing import Optional, List, Dict, Any
from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from app.market_data import canonical

from app.ml.mandi_recommender import (
    MandiObservation,
    MandiRecommendationRequest,
    MandiRecommender,
    MandiRecommendationResponse,
)

router = APIRouter(prefix="/api/v1", tags=["Mandi Recommendation"])

# Recommender instance initialized from config
recommender = MandiRecommender.from_config_file("config/mandi_recommendation/config.json")


class MandiCandidateDTO(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    variety: str = ""
    grade: str = ""
    market: str = Field(..., description="Mandi market name")
    state: str = Field(..., description="State name")
    commodity: str = Field(..., description="Commodity name")
    modal_price: float = Field(..., gt=0, description="Gross modal price in ₹/quintal")
    observation_date: str = Field(..., description="Observation date (YYYY-MM-DD)")
    district: Optional[str] = Field(None, description="District name")
    min_price: Optional[float] = Field(None, ge=0)
    max_price: Optional[float] = Field(None, ge=0)
    is_interpolated: int = Field(0, description="0 for genuine, 1 for interpolated")
    distance_km: Optional[float] = Field(None, ge=0, description="Farmer-supplied road distance in km")
    transport_cost_per_quintal: Optional[float] = Field(None, ge=0, description="Explicit transit cost ₹/q")
    other_costs_per_quintal: Optional[float] = Field(None, ge=0, description="Handling/cess ₹/q")
    forecast_30d: Optional[Dict[str, float]] = Field(None, description="Quantile forecast {P10, P50, P90}")
    direction_probs_30d: Optional[Dict[str, float]] = Field(None, description="Direction probabilities")


class RecommendationRequestDTO(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    commodity: str = Field(..., min_length=1, description="Commodity name (e.g. Wheat, Potato)")
    reference_mandi: str = Field(..., min_length=1, description="Farmer local reference mandi")
    reference_state: Optional[str] = Field(None, description="Reference mandi state")
    candidates: List[MandiCandidateDTO] = Field(..., min_length=1, description="List of regional market candidates")
    user_quantity_quintals: float = Field(1.0, gt=0, description="Produce quantity in quintals")
    user_default_transport_cost_per_q: Optional[float] = Field(
        None, ge=0, description="Fallback transport cost ₹/q for external mandis without explicit quotes"
    )
    user_cost_per_km_quintal: Optional[float] = Field(
        None, ge=0, description="Transit cost rate in ₹ per km per quintal"
    )
    user_other_costs_per_q: float = Field(0.0, ge=0, description="Mandi handling/cess/loading charges in ₹/q")
    as_of_date: Optional[str] = Field(None, description="Evaluation anchor date (YYYY-MM-DD)")


@router.post(
    "/mandi/recommend",
    summary="Recommend best mandi markets by net price realization",
    description="Legacy user-entered scenario only. Use /api/v1/markets/compare for database observations.",
)
async def recommend_mandi(request: RecommendationRequestDTO) -> Dict[str, Any]:
    """Execute deterministic mandi ranking based on farmer inputs."""
    for item in request.candidates:
        if (canonical(item.market) == canonical(request.reference_mandi)
                and canonical(item.commodity) == canonical(request.commodity)
                and (not request.reference_state or canonical(item.state) == canonical(request.reference_state))
                and item.transport_cost_per_quintal is None):
            raise HTTPException(422, "Specify reference transport explicitly, including zero for no charge.")
    # Convert DTOs to domain objects
    domain_candidates = [
        MandiObservation(
            market=c.market,
            state=c.state,
            district=c.district,
            variety=c.variety,
            grade=c.grade,
            commodity=c.commodity,
            modal_price=c.modal_price,
            observation_date=c.observation_date,
            min_price=c.min_price,
            max_price=c.max_price,
            is_interpolated=c.is_interpolated,
            distance_km=c.distance_km,
            transport_cost_per_quintal=c.transport_cost_per_quintal,
            other_costs_per_quintal=c.other_costs_per_quintal,
        )
        for c in request.candidates
    ]

    domain_request = MandiRecommendationRequest(
        commodity=request.commodity,
        reference_mandi=request.reference_mandi,
        reference_state=request.reference_state,
        candidates=domain_candidates,
        user_quantity_quintals=request.user_quantity_quintals,
        user_default_transport_cost_per_q=request.user_default_transport_cost_per_q,
        user_cost_per_km_quintal=request.user_cost_per_km_quintal,
        user_other_costs_per_q=request.user_other_costs_per_q,
        as_of_date=request.as_of_date,
    )

    response = recommender.recommend(domain_request)
    result = response.to_dict()
    result.update(source="user_supplied", inference_mode="hypothetical", active_advice=False,
                  disclaimers=["User-supplied comparison only. No provider verification or model inference."])
    return result
