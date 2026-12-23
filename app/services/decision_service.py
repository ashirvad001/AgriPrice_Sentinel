"""Database-backed, read-only decisions. Only a historical origin can reach the research package."""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from functools import lru_cache
import math

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.database import RawPrice
from app.market_data import FIELDS, HISTORY, LIVE, UNIT, make_series, today, freshness
from app.ml.decision_engine import DecisionEngine
from app.ml.mandi_recommender import MandiRecommender
from app.ml.scenarios import (
    Observation, Window, WindowPage, Scenario, Simulation, Hypothesis, Outcome, Comparison, Ranking, sale, money,
)
from app.repositories.market_repository import display
from app.services.point_candidate import PointBundle, HORIZONS, LOOKBACK, FeatureError, BundleError, from_history

# Trust the reviewed package, never a hash supplied by an HTTP caller or the model folder.
REPLAY_PIN = "c85e5affff8c4a807d8e0a784e5ebfb359c982ee1e051b46a0d303a0601fdc12"
FIRST, END = date(2023, 4, 26), date(2025, 10, 1)
NOTICE = "Historical simulation — not current selling advice."
ranker = MandiRecommender.from_config_file()


def valid_day(day: date) -> bool:
    return FIRST <= day and day + timedelta(days=max(HORIZONS)) < min(today(), END)


def verified_row(row: RawPrice) -> bool:
    return (row.source in (HISTORY, LIVE) and row.fetch_date <= today()
            and make_series(getattr(row, k) for k in FIELDS) == row.series_id
            and isinstance(row.raw_data, dict) and row.raw_data.get("unit") == UNIT
            and row.raw_data.get("source") == row.source
            and 0 < row.min_price <= row.modal_price <= row.max_price and math.isfinite(row.max_price))


def describe(row: RawPrice) -> Observation:
    if not verified_row(row):
        raise ValueError("Invalid market identity, unit or source")
    return Observation(series_id=row.series_id, crop=display(row, "crop"), state=display(row, "state"),
        district=display(row, "district"), mandi=display(row, "market"), variety=display(row, "variety"),
        grade=display(row, "grade"), date=row.fetch_date, modal_price=Decimal(str(row.modal_price)),
        freshness=freshness(row.fetch_date), source=row.source)


async def get_market_price(db: AsyncSession, series_id: str, day: date | None,
                           sources: tuple[str, ...] = (HISTORY,)) -> RawPrice | None:
    stmt = select(RawPrice).where(RawPrice.series_id == series_id, RawPrice.source.in_(sources),
                                  RawPrice.fetch_date <= today())
    if day is not None:
        stmt = stmt.where(RawPrice.fetch_date == day)
    return await db.scalar(stmt.order_by(RawPrice.fetch_date.desc()).limit(1))


async def get_price_history(db: AsyncSession, series_id: str, origin: date) -> list[RawPrice]:
    return list((await db.scalars(select(RawPrice).where(
        RawPrice.source == HISTORY, RawPrice.series_id == series_id,
        RawPrice.fetch_date.between(origin-timedelta(days=LOOKBACK), origin)
    ).order_by(RawPrice.fetch_date))).all())


async def history_features(db: AsyncSession, series_id: str, origin: date):
    rows = await get_price_history(db, series_id, origin)
    if any(not verified_row(row) for row in rows):
        raise FeatureError("Series identity, units or source mismatch")
    return from_history([dict(series_id=r.series_id, fetch_date=r.fetch_date,
                              raw_data=r.raw_data, modal_price=r.modal_price) for r in rows], origin)


async def replay_windows(db: AsyncSession, offset: int = 0) -> WindowPage:
    """Bound catalogue reads to 30 series at a time. Never require future target availability."""
    cutoff = min(END, today()) - timedelta(days=max(HORIZONS))
    lo = FIRST - timedelta(days=LOOKBACK)
    scope = (RawPrice.source == HISTORY, RawPrice.fetch_date >= lo, RawPrice.fetch_date < cutoff)
    keys = (select(RawPrice.series_id).where(*scope).group_by(RawPrice.series_id)
            .having(func.count() >= 3, func.max(RawPrice.fetch_date) >= FIRST)
            .order_by(RawPrice.series_id).offset(offset).limit(31))
    ids = (await db.scalars(keys)).all()
    data = await db.scalars(select(RawPrice).where(*scope, RawPrice.series_id.in_(ids[:30]))
                            .order_by(RawPrice.series_id, RawPrice.fetch_date))
    history = defaultdict(list)
    for row in data:
        history[row.series_id].append(row)
    windows = []
    for rows in history.values():
        days, start = [], 0
        valid = [verified_row(r) for r in rows]
        for i, r in enumerate(rows):
            origin = r.fetch_date
            while (origin-rows[start].fetch_date).days > LOOKBACK:
                start += 1
            if (not valid_day(origin) or (origin-rows[start].fetch_date).days < 90
                    or (origin-rows[i-1].fetch_date).days >= 30 or not all(valid[start:i+1])):
                continue
            try:
                codes = {float(v.raw_data["commodity_code"]) for v in rows[start:i+1]}
            except (ValueError, KeyError, TypeError, OverflowError):
                continue
            code = next(iter(codes))
            if len(codes) == 1 and code.is_integer() and 0 < code <= 2**24:
                days.append(r)
        if days:
            windows.append(Window(market=describe(days[-1]), origins=[r.fetch_date for r in reversed(days)]))
    windows.sort(key=lambda w: (w.market.crop, w.market.mandi, w.market.series_id))
    return WindowPage(windows=windows, has_more=len(ids)>30)


@lru_cache(maxsize=1)
def _package(folder: str) -> PointBundle:
    return PointBundle(folder, REPLAY_PIN)


async def get_price_forecast(db: AsyncSession, series_id: str, origin: date, horizon: int,
                             folder: str | None) -> tuple[Decimal, str]:
    if not valid_day(origin) or horizon not in HORIZONS:
        raise FeatureError("Outside completed retrospective windows")
    if not folder:
        raise BundleError("No replay package")
    x = await history_features(db, series_id, origin)

    def infer():
        bundle = _package(folder)
        price = money(Decimal(str(bundle.predict(x, horizon, "relative")[0])))
        if price <= 0:
            raise BundleError("Invalid point estimate")
        return price, bundle.manifest["version"] + "/relative"

    return await run_in_threadpool(infer)


async def simulate_selling_options(db: AsyncSession, inp: Scenario, folder: str | None = None) -> Simulation:
    manual = isinstance(inp, Hypothesis)
    if inp.origin > today() or (not manual and inp.origin >= today()):
        raise ValueError("Choose a completed historical observation")
    row = await get_market_price(db, inp.series_id, inp.origin, (HISTORY, LIVE) if manual else (HISTORY,))
    if not row:
        raise LookupError("No eligible observation for this exact series and date")
    market = describe(row)
    target = inp.origin + timedelta(days=inp.horizon_days)
    base = dict(market=market, assumptions=inp, target_date=target, billing_months=inp.horizon_days//30)
    if manual:
        if market.source == LIVE and market.freshness == "stale":
            return Simulation(**base, status="data_stale", inference_mode="unavailable",
                              message="Live data is stale. Select an archival observation for simulation.")
        return Simulation(**base, status="hypothetical", inference_mode="hypothetical",
            message="User-entered future price. No model prediction or selling advice.",
            estimate=DecisionEngine.compare(inp, market.modal_price, inp.hypothetical_price))
    try:
        price, version = await get_price_forecast(db, inp.series_id, inp.origin, inp.horizon_days, folder)
    except FeatureError:
        return Simulation(**base, status="insufficient_history", inference_mode="unavailable",
                          message="A complete, compatible historical window is unavailable.")
    except (BundleError, ImportError):
        return Simulation(**base, status="forecast_unavailable", inference_mode="unavailable",
                          message="Historical forecast unavailable. The pinned research package could not be loaded.")
    estimate = DecisionEngine.compare(inp, market.modal_price, price)
    # The model and preference have already been evaluated before looking up the exact target.
    actual = await get_market_price(db, inp.series_id, target)
    subsequent = None
    if (actual and verified_row(actual) and
            str(actual.raw_data.get("commodity_code")) == str(row.raw_data.get("commodity_code"))):
        observed = describe(actual)
        realized = sale(observed.modal_price, estimate.future.quantity_q, inp.future, estimate.future.storage_inr)
        subsequent = Outcome(observed=observed, sale=realized, difference_inr=realized.net_inr-estimate.now.net_inr)
    return Simulation(**base, status="historical_only", inference_mode="historical_research",
                      model_version=version, message=NOTICE, estimate=estimate, subsequent=subsequent)


async def compare_mandis(db: AsyncSession, req: Comparison) -> Ranking:
    live = req.mode == "live"
    if not live and req.origin >= today():
        raise ValueError("Historical comparison requires a past date")
    ref = await get_market_price(db, req.series_id, req.origin, (LIVE,) if live else (HISTORY,))
    if not ref:
        return Ranking(mode=req.mode, status="unavailable", rows=[],
                       message="No verified reference quote is available in this mode.")
    market = describe(ref)
    if live and market.freshness == "stale":
        return ranker.compare(req, market, [])
    rows = (await db.scalars(select(RawPrice).where(
        RawPrice.series_id != req.series_id, RawPrice.source == ref.source,
        RawPrice.fetch_date == ref.fetch_date, RawPrice.crop == ref.crop,
        RawPrice.variety == ref.variety, RawPrice.grade == ref.grade,
    ).order_by((RawPrice.state == ref.state).desc(), RawPrice.state, RawPrice.market,
               RawPrice.district, RawPrice.series_id).offset(req.offset).limit(50))).all()
    peers = [describe(r) for r in rows[:49] if verified_row(r)]
    result = ranker.compare(req, market, peers)
    result.has_more = len(rows) > 49
    return result
