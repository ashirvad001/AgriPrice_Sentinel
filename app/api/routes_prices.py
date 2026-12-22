"""History is always one identified, observed price series in INR per quintal."""
from datetime import date, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db
from app.api.schemas import CropPath, MandiPath, PriceHistoryResponse, PriceRecord, MarketSeries
from app.market_data import today, freshness, UNIT
from app.repositories.market_repository import RawPrice, display, matched, resolve_series, AmbiguousMarket

router = APIRouter(prefix="/api/v1", tags=["Historical Prices"])
SeriesID = Annotated[str | None, Query(pattern=r"^[a-f0-9]{64}$")]


def metadata(row):
    return MarketSeries(
        series_id=row.series_id, crop=display(row, "crop"), mandi=display(row, "market"),
        state=display(row, "state"), district=display(row, "district"), variety=display(row, "variety"),
        grade=display(row, "grade"), last_observation_date=row.fetch_date, source=row.source,
        freshness=freshness(row.fetch_date), unit=UNIT,
    )


@router.get("/markets", response_model=list[MarketSeries])
async def markets(db: Annotated[AsyncSession, Depends(get_db)], crop: str | None = None,
                  state: str | None = None, district: str | None = None, mandi: str | None = None,
                  limit: Annotated[int, Query(ge=1, le=500)] = 250,
                  offset: Annotated[int, Query(ge=0)] = 0):
    latest = (select(RawPrice.series_id, func.max(RawPrice.fetch_date).label("day"))
              .where(*matched(crop, mandi, state=state, district=district))
              .group_by(RawPrice.series_id).subquery())
    stmt = (select(RawPrice).join(latest, (RawPrice.series_id == latest.c.series_id)
                                 & (RawPrice.fetch_date == latest.c.day))
            .order_by(RawPrice.crop, RawPrice.state, RawPrice.district, RawPrice.market, RawPrice.series_id)
            .offset(offset).limit(limit))
    return [metadata(row) for row in (await db.scalars(stmt)).all()]


@router.get("/prices/{crop}/{mandi}", response_model=PriceHistoryResponse)
async def get_prices(
    crop: CropPath, mandi: MandiPath, db: Annotated[AsyncSession, Depends(get_db)],
    days: Annotated[int, Query(ge=1, le=3650)] = 365,
    state: str | None = None, district: str | None = None,
    variety: str | None = None, grade: str | None = None, series_id: SeriesID = None,
    start_date: date | None = None, end_date: date | None = None,
    limit: Annotated[int, Query(ge=1, le=3650)] = 365,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    end = end_date or today()
    if end < date(1900, 1, 1):
        raise HTTPException(422, "Invalid end date")
    start = start_date or end - timedelta(days=days - 1)
    if start > end:
        raise HTTPException(422, "start_date cannot follow end_date")
    try:
        key = await resolve_series(db, crop, mandi, state=state, district=district,
                                   variety=variety, grade=grade, series_id=series_id)
    except AmbiguousMarket as exc:
        raise HTTPException(409, str(exc)) from None
    info = dict(crop=crop, mandi=mandi, days_requested=(end - start).days + 1, offset=offset)
    if not key:
        return PriceHistoryResponse(**info, total_records=0, prices=[])
    scope = [RawPrice.series_id == key, RawPrice.fetch_date <= today()]
    last = await db.scalar(select(RawPrice).where(*scope).order_by(RawPrice.fetch_date.desc()).limit(1))
    info.update(metadata(last).model_dump(exclude={"crop", "mandi"}))
    scope.append(RawPrice.fetch_date.between(start, end))
    total = await db.scalar(select(func.count()).select_from(RawPrice).where(*scope))
    rows = (await db.scalars(select(RawPrice).where(*scope)
                             .order_by(RawPrice.fetch_date).limit(limit).offset(offset))).all()
    records = [PriceRecord(date=r.fetch_date, min_price=r.min_price, max_price=r.max_price,
                           modal_price=r.modal_price, mandi=display(r, "market"), source=r.source) for r in rows]
    return PriceHistoryResponse(**info, total_records=total, prices=records, has_more=offset + len(rows) < total)
