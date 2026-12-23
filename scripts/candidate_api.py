"""In-process replay harness. Deliberately absent from the production router."""
from datetime import date, timedelta
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from sqlalchemy import select

from app.database import RawPrice
from app.market_data import HISTORY, UNIT, today, FIELDS, make_series
from app.services.point_candidate import (
    LOOKBACK, HORIZONS, OBJECTIVES, PointBundle, FeatureError, BundleError, from_history,
)


async def history_features(db, series_id, origin):
    rows = (await db.scalars(select(RawPrice).where(
        RawPrice.source == HISTORY, RawPrice.series_id == series_id,
        RawPrice.fetch_date.between(origin-timedelta(days=LOOKBACK), origin)
    ).order_by(RawPrice.fetch_date))).all()
    if any(make_series(getattr(r, k) for k in FIELDS) != series_id for r in rows):
        raise FeatureError("Series identity mismatch")
    return from_history([dict(series_id=r.series_id, fetch_date=r.fetch_date,
                              raw_data=r.raw_data, modal_price=r.modal_price) for r in rows], origin)


def create_app(folder, manifest_sha256, sessions):
    package = PointBundle(folder, manifest_sha256)
    bounds = package.manifest["boundaries"]["retrospective"]
    start, end = (date.fromisoformat(bounds[k]) for k in ("start", "exclusive_end"))
    api = FastAPI(openapi_url=None)

    @api.get("/research/replay")
    async def replay(series_id: Annotated[str, Query(pattern=r"^[0-9a-f]{64}$")], origin: date):
        if not start <= origin < min(today(), end) or origin + timedelta(days=max(HORIZONS)) >= min(today(), end):
            raise HTTPException(422, "Only completed retrospective windows are available")
        try:
            async with sessions() as db:
                x = await history_features(db, series_id, origin)
            forecasts = [dict(days=h, target_date=origin+timedelta(days=h),
                         **{k:float(package.predict(x, h, k)[0]) for k in OBJECTIVES}) for h in HORIZONS]
        except FeatureError:
            raise HTTPException(422, "Unusable historical observations") from None
        except BundleError:
            raise HTTPException(503, "Invalid candidate prediction") from None
        return dict(version=package.manifest["version"], series_id=series_id, origin=origin,
                    unit=UNIT, mode="historical_research", live=False, forecasts=forecasts)

    return api
