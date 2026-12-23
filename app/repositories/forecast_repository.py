"""
app/repositories/forecast_repository.py
───────────────────────────────────────
Data access layer for forecast data.
Abstracts all SQLAlchemy calls and Redis caching related to forecasting.
"""

from datetime import date, timedelta
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.market_data import today
from app.repositories.market_repository import exclude_manual, resolve_series

from app.database import RawPrice
from app.api.deps import cache_get, cache_set
from app.logger import get_logger

logger = get_logger(__name__)


class ForecastRepository:
    def __init__(self, db: AsyncSession, series_id: str | None = None):
        self.series_id = series_id
        self.db = db

    async def get_cached_forecast(self, cache_key: str) -> Optional[dict]:
        """Retrieve a forecast from Redis cache."""
        return await cache_get(cache_key)

    async def set_cached_forecast(self, cache_key: str, data: dict, ttl: int = 3600) -> None:
        """Store a forecast in Redis cache."""
        await cache_set(cache_key, data, ttl=ttl)

    async def fetch_historical_prices(self, crop: str, mandi: str, days: int = 365) -> list[dict]:
        """
        Return a chronological list of {date, modal_price, min_price, max_price, …}
        dicts from the raw_prices table.
        """
        key = await resolve_series(self.db, crop, mandi, series_id=self.series_id, include_manual=False)
        if key is None:
            return []
        stmt = (select(RawPrice).where(RawPrice.series_id == key, exclude_manual(RawPrice),
                RawPrice.fetch_date.between(today() - timedelta(days=days - 1), today()))
                .order_by(RawPrice.fetch_date))
        records = []
        for row in (await self.db.scalars(stmt)).all():
            raw = row.raw_data if isinstance(row.raw_data, dict) else {}
            records.append({
                "date": row.fetch_date, "modal_price": row.modal_price, "min_price": row.min_price,
                "max_price": row.max_price, "arrivals_tonnes": raw.get("arrivals_tonnes"),
                "rainfall_mm": raw.get("rainfall_mm"), "max_temp": raw.get("max_temp"),
                "min_temp": raw.get("min_temp"), "freight_index": raw.get("freight_index"),
                "futures_price": raw.get("futures_price"), "msp": raw.get("msp"),
            })
        return records
