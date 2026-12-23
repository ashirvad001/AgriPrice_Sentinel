"""Database-backed as-of prediction and strictly subsequent replay scoring."""
from datetime import date, datetime, timedelta, timezone
from statistics import median
from typing import Literal

from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool
import pandas as pd
from pydantic import ConfigDict, BaseModel, PositiveFloat, model_validator
from sqlalchemy import or_, select

from app.api.schemas import MarketSeries
from app.market_data import HISTORY, LIVE, UNIT, freshness, today
from app.repositories.market_repository import RawPrice, display, matched
from app.services.xgb import (BundleError, FeatureError, HORIZONS, SCHEMA,
                              base_row, features, fingerprint, registry)


class Point(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    horizon: Literal[30, 60, 90]
    date: date
    predicted_price: PositiveFloat
    lower_bound: PositiveFloat
    p50: PositiveFloat
    upper_bound: PositiveFloat
    change_pct: float
    direction_probability: dict[Literal["decrease", "stable", "increase"], float]
    quantiles_reordered: bool
    actual_price: PositiveFloat | None = None

    @model_validator(mode="after")
    def check_outputs(self):
        probs = self.direction_probability.values()
        if len(probs) != 3 or min(probs) < 0 or max(probs) > 1 or abs(sum(probs)-1) > 1e-5:
            raise ValueError("Invalid probabilities")
        if not self.lower_bound <= self.p50 <= self.upper_bound:
            raise ValueError("Invalid quantiles")
        return self


class XGBForecast(MarketSeries):
    model_config = ConfigDict(allow_inf_nan=False)
    current_price: PositiveFloat
    forecast_origin: date
    generated_at: datetime
    inference_mode: Literal["replay", "live"]
    model_name: Literal["XGBoost"] = "XGBoost"
    model_version: str
    forecast_source: Literal["model"] = "model"
    interval: Literal["P10-P90"] = "P10-P90"
    horizon_days: Literal[30, 60, 90]
    forecast: list[Point]

    @model_validator(mode="after")
    def validate_dates(self):
        if self.forecast_origin != self.last_observation_date or (
            [p.horizon for p in self.forecast] != [h for h in HORIZONS if h <= self.horizon_days]
        ):
            raise ValueError("Invalid origin or horizon sequence")
        for point in self.forecast:
            if point.date != self.forecast_origin + timedelta(days=point.horizon):
                raise ValueError("Incorrect target date")
            if self.inference_mode == "live" and point.actual_price is not None:
                raise ValueError("Actuals only available in replay")
        return self


class ReplayWindow(BaseModel):
    series_id: str
    crop: str
    mandi: str
    forecast_origin: date


async def prepared_windows(db):
    """Discovery only. Each request still verifies the fingerprint from the current database."""
    stmt = (select(RawPrice).where(
        RawPrice.source == HISTORY, RawPrice.fetch_date < today(),
        RawPrice.fetch_date >= date.fromisoformat(SCHEMA["reference_cutoff"]),
        RawPrice.raw_data["xgb_verified"].as_string().is_not(None),
    ).order_by(RawPrice.fetch_date.desc(), RawPrice.crop, RawPrice.market, RawPrice.series_id).limit(100))
    return [ReplayWindow(series_id=r.series_id, crop=display(r, "crop"),
                         mandi=display(r, "market"), forecast_origin=r.fetch_date)
            for r in (await db.scalars(stmt)).all()]


def fail(status, code, message):
    raise HTTPException(status, detail={"code": code, "message": message})


def infer(root, row, horizon):
    model = registry(root)
    if any(row[key] not in model.references[key] for key in ("Commodity", "Market")):
        raise FeatureError("Market or crop absent from training references")
    frame = features(pd.DataFrame([row]), model.references)
    points = []
    for h in HORIZONS:
        if h > horizon:
            continue
        output = model.predict(frame, h)
        price = float(output["regression"][0])
        raw = [float(output[k][0]) for k in ("P10", "P50", "P90")]
        low, mid, high = sorted(raw)
        if min(price, low) <= 0:
            raise BundleError("Nonpositive forecast")
        points.append(Point(
            horizon=h, date=row["Arrival_Date"] + timedelta(days=h), predicted_price=price,
            lower_bound=low, p50=mid, upper_bound=high, quantiles_reordered=raw != sorted(raw),
            change_pct=100 * (price / float(row["Modal_Price"]) - 1),
            direction_probability=dict(zip(("decrease", "stable", "increase"), output["direction"][0])),
        ))
    return points


async def forecast(db, settings, crop, mandi, series_id, horizon, mode, origin):
    if horizon not in HORIZONS:
        fail(422, "horizon", "Select a 30, 60 or 90 day horizon.")
    if (mode == "replay") != (origin is not None):
        fail(422, "mode", "Only historical replay requires and accepts an origin.")
    if origin and not date.fromisoformat(SCHEMA["reference_cutoff"]) <= origin < today():
        fail(422, "origin", "Select a historical date after the training period.")
    scope = [*matched(crop, mandi, series_id=series_id), RawPrice.fetch_date <= (origin or today()),
             RawPrice.source.in_((HISTORY, LIVE))]
    matches = (await db.scalars(select(RawPrice.series_id).where(*scope).distinct().limit(2))).all()
    if not matches:
        fail(404, "market", "No observed series matches this market and date.")
    if len(matches) > 1:
        fail(409, "ambiguous", "Select one district, variety and grade using the market selector.")
    scope.append(RawPrice.series_id == matches[0])
    last = await db.scalar(select(RawPrice).where(*scope).order_by(RawPrice.fetch_date.desc()).limit(1))
    day = last.fetch_date
    if origin and day != origin:
        fail(422, "unobserved", "No genuine price on the selected date. Choose a reported day.")
    if mode == "live":
        if freshness(day) == "stale":
            fail(503, "stale", "Forecast model unavailable. Market data is stale. Select Historical Replay.")
        if not SCHEMA["live_approved"]:
            fail(503, "unapproved", "This model is limited to historical replay pending retraining.")
    rows = (await db.scalars(select(RawPrice).where(
        *scope, RawPrice.fetch_date >= day - timedelta(days=120)))).all()
    code = last.raw_data.get("commodity_code") if isinstance(last.raw_data, dict) else None
    if not code or any(not isinstance(r.raw_data, dict) or
                       str(r.raw_data.get("commodity_code")) != str(code) for r in rows):
        fail(422, "commodity_code", "Missing or inconsistent commodity code in the observed series.")
    peers = (await db.scalars(select(RawPrice).where(
        RawPrice.fetch_date == day, RawPrice.source.in_((HISTORY, LIVE)),
        or_(RawPrice.crop == last.crop, RawPrice.market == last.market)))).all()
    crop_prices = [r.modal_price for r in peers if r.crop == last.crop]
    market_prices = [r.modal_price for r in peers if r.market == last.market]
    if min(len(crop_prices), len(market_prices)) < 2:
        fail(422, "peers", "Missing same-day crop or market peer observations.")
    try:
        row = base_row({r.fetch_date: r.modal_price for r in rows}, day, code,
                       display(last, "crop"), display(last, "market"),
                       median(crop_prices), median(market_prices))
        if mode == "replay" and fingerprint(row) != last.raw_data.get("xgb_verified"):
            raise FeatureError("This window has no matching verified offline features. Choose a prepared origin.")
        points = await run_in_threadpool(infer, settings.XGBOOST_BUNDLE, row, horizon)
    except FeatureError as exc:
        fail(422, "features", str(exc))
    except Exception:
        fail(503, "model", "Forecast model unavailable or returned invalid outputs.")

    # Only after successful inference. Never feed actuals or replay results to alerts.
    if mode == "replay":
        actuals = dict((await db.execute(select(RawPrice.fetch_date, RawPrice.modal_price).where(
            RawPrice.series_id == last.series_id, RawPrice.source.in_((HISTORY, LIVE)),
            RawPrice.fetch_date.in_([p.date for p in points]), RawPrice.fetch_date <= today()
        ))).all())
        for p in points:
            p.actual_price = actuals.get(p.date)
    return XGBForecast(
        series_id=last.series_id, crop=crop, mandi=mandi, current_price=last.modal_price,
        **{key: display(last, key) for key in ("state", "district", "variety", "grade")},
        last_observation_date=day, forecast_origin=day, freshness=freshness(day),
        source=last.source, unit=UNIT, inference_mode=mode, model_version=SCHEMA["version"],
        generated_at=datetime.now(timezone.utc), horizon_days=horizon, forecast=points,
    )
