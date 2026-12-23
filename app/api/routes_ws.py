"""Observed prices only. Resolve an exact series independently for each subscription."""
import asyncio
import logging
import re
from datetime import datetime, timezone

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select

from app.database import RawPrice, AsyncSessionLocal
from app.market_data import today, freshness
from app.repositories.market_repository import resolve_series, AmbiguousMarket, exclude_manual

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ws", tags=["WebSockets"])


@router.websocket("/prices/{crop}/{mandi}")
async def websocket_endpoint(websocket: WebSocket, crop: str, mandi: str, series_id: str | None = None):
    if (not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9 ().,\-]{0,49}", crop) or
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 ().,\-]{0,99}", mandi) or
            (series_id is not None and not re.fullmatch("[a-f0-9]{64}", series_id))):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    previous = None
    try:
        while True:
            async with AsyncSessionLocal() as db:
                key = await resolve_series(db, crop, mandi, series_id=series_id, include_manual=False)
                if not key:
                    await websocket.close(code=1008, reason="Market unavailable")
                    return
                row = await db.scalar(select(RawPrice).where(RawPrice.series_id == key, exclude_manual(RawPrice),
                    RawPrice.fetch_date <= today()).order_by(RawPrice.fetch_date.desc()).limit(1))
                if row and (row.fetch_date, row.modal_price) != previous:
                    await websocket.send_json({
                        "crop": crop, "mandi": mandi, "series_id": key, "source": row.source,
                        "observation_date": row.fetch_date.isoformat(), "freshness": freshness(row.fetch_date),
                        "modal_price": row.modal_price, "timestamp": datetime.now(timezone.utc).isoformat(),
                        "change_pct": (row.modal_price / previous[1] - 1) * 100 if previous else None,
                    })
                    previous = row.fetch_date, row.modal_price
            try:
                if (await asyncio.wait_for(websocket.receive(), timeout=60))["type"] == "websocket.disconnect":
                    return
            except asyncio.TimeoutError:
                continue
    except AmbiguousMarket:
        await websocket.close(code=1008, reason="Select an exact market series")
    except WebSocketDisconnect:
        return
