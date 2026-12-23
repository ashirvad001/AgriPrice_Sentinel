"""
api/routes_forecast.py
----------------------
Forecast endpoint using Clean Architecture (Service-Repository pattern).
Delegates all business logic and data access to ForecastService.
"""

from datetime import date
from typing import Annotated, Literal
from app.config import get_settings
from app.services import xgb_forecast
from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db
from app.api.schemas import CropPath, MandiPath, ForecastResponse
from app.services.forecast_service import ForecastService

router = APIRouter(prefix="/api/v1", tags=["Forecast"])


@router.get("/forecast/replays", response_model=list[xgb_forecast.ReplayWindow])
async def replay_windows(db: AsyncSession = Depends(get_db)):
    """Discover up to 100 prepared historical origins, newest first."""
    if get_settings().FORECAST_PROVIDER != "xgboost":
        return []
    return await xgb_forecast.prepared_windows(db)


@router.get(
    "/forecast/{crop}/{mandi}",
    response_model=ForecastResponse | xgb_forecast.XGBForecast,
    summary="Get multi-step crop price forecast",
    description="XGBoost returns discrete calendar horizons and nominal 80% P10–P90 intervals. Replay requires an explicit historical origin.",
)
async def get_forecast(
    crop: CropPath,
    mandi: MandiPath,
    horizon: int = Query(30, ge=1, le=90, description="Forecast horizon in days"),
    mode: Literal["live", "replay"] = "live",
    origin: date | None = None,
    db: AsyncSession = Depends(get_db),
    series_id: Annotated[str | None, Query(pattern=r"^[a-f0-9]{64}$")] = None,
):
    """Forecast crop prices for a given mandi using fresh model inference."""
    settings = get_settings()
    if settings.FORECAST_PROVIDER == "xgboost":
        result = await xgb_forecast.forecast(db, settings, crop, mandi, series_id, horizon, mode, origin)
        return JSONResponse(content=result.model_dump(mode="json"),
                            headers={"X-Forecast-Source": "model", "Cache-Control": "no-store"})
    if mode != "live" or origin is not None:
        xgb_forecast.fail(422, "provider", "Historical Replay requires the XGBoost provider.")
    service = ForecastService(db, series_id)
    response, source = await service.get_forecast(crop, mandi, horizon, force_refresh=True)

    resp = JSONResponse(content=response.model_dump(mode="json"))
    resp.headers["X-Forecast-Source"] = source
    return resp
