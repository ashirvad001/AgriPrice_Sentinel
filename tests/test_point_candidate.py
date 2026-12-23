"""Small deterministic fixtures. Real archive and artifact verification lives in verify_candidate."""
from datetime import date, timedelta
import json

import httpx
import numpy as np
import pandas as pd
import pytest
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

from app.market_data import HISTORY, observation
from app.services.point_candidate import (
    CONTRACT, FEATURES, HORIZONS, OBJECTIVES, PointBundle, FeatureError, BundleError,
    checked_matrix, features, from_history, digest,
)
from scripts import pilot_data
from scripts.causal_training import development_bounds
from scripts.pilot_evaluate import errors, groups, select
from scripts.pilot_train import fit, load_frame

DAY = date(2025, 4, 1)


def quote(day, price=2000):
    return dict(commodity="Wheat", state="UP", market="Agra", district="Agra", variety="Dara",
                grade="FAQ", commodity_code=1, arrival_date=day, min_price=1, max_price=5000, modal_price=price)


def history(day=DAY):
    return [observation(quote(day-timedelta(days=i), 2000-i), HISTORY) for i in (0, 2, 3, 7, 30, 91)]


def test_calendar_features_and_identity():
    rows = history()
    x = from_history(rows[::-1], DAY)
    assert tuple(x) == FEATURES and (x.dtypes == np.float32).all()
    assert np.isnan(x.lag_1[0]) and np.isnan(x.lag_90[0]) and np.isnan(x.momentum_90[0])
    assert x.count_7[0] == 3 and x.count_30[0] == 4 and x.lag_7[0] == 1993
    assert x.momentum_30[0] == 30 and x.return_7[0] == pytest.approx(2000/1993-1)
    assert x.mean_7[0] == pytest.approx(np.mean([2000,1998,1997]))
    assert x.std_7[0] == pytest.approx(np.std([2000,1998,1997], ddof=1))
    assert x.cv_7[0] == pytest.approx(x.std_7[0]/x.mean_7[0])
    assert x.iso_week[0] == DAY.isocalendar().week and x.month[0] == 4
    assert x.doy_sin[0] == pytest.approx(np.sin(2*np.pi*91/365.25))
    assert not any(k.startswith(("hist_", "comm_day", "market_day", "target")) for k in x)
    for bad in [rows[1:], rows[:-1], rows+[rows[0]], rows+[observation(quote(DAY+timedelta(days=1)), HISTORY)],
                [dict(rows[0], series_id="bad"), *rows[1:]],
                [dict(rows[0], raw_data={"commodity_code":2}), *rows[1:]]]:
        with pytest.raises(FeatureError):
            from_history(bad, DAY)


def test_feature_rejection():
    x = from_history(history(), DAY)
    for bad in (x.astype(float), x[x.columns[::-1]], x.assign(price=np.float32(0)),
                x.assign(price=np.float32(np.nan)), x.assign(commodity_code=np.float32(1.5)),
                x.assign(lag_7=np.float32(np.inf))):
        with pytest.raises(FeatureError):
            checked_matrix(bad)


def test_dump_and_load_without_lookahead(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot_data, "RAW", tmp_path)
    origin = date(2020,8,21)  # +60 falls exactly on excluded October 20
    rows = [quote(origin+timedelta(days=i), 2000+i) for i in (-91,-30,-2,0,31,60,90)]
    goal = origin+timedelta(days=30)
    pd.DataFrame([quote(goal.replace(year=2019), 1800)]).to_parquet(tmp_path/"2019.parquet")

    def read(extra, name):
        pd.DataFrame(rows+extra).to_parquet(tmp_path/"2020.parquet")
        archive = pilot_data.Archive(tmp_path/name)
        try:
            return next(archive.frames("train", dates=[origin]))
        finally:
            archive.close()
    a = read([], "one")
    b = read([quote(goal, 3000)], "two")
    contradictory = read([quote(goal, 3000), quote(goal, 3001)], "three")
    assert pd.isna(a.target_30d[0]) and pd.isna(contradictory.target_30d[0])
    assert b.target_30d[0] == 3000 and b.seasonal_30d[0] == 1800
    assert pd.isna(b.target_60d[0]) and pd.isna(b.target_90d[0])
    expected = from_history([observation(r, HISTORY) for r in rows[:4]], origin)
    for frame in (a, b, contradictory):
        pd.testing.assert_frame_equal(frame[list(FEATURES)], expected, check_exact=True)
    with pytest.raises(ValueError):
        development_bounds(origin, "2023-04-27")
    (tmp_path/"train").mkdir()
    path = tmp_path/"train"/"0.parquet"
    b.to_parquet(path)
    assert len(load_frame(tmp_path, "train")) == 1
    b["target_date_30d"] += pd.Timedelta(days=1)
    b.to_parquet(path)
    with pytest.raises(ValueError, match="leaking"):
        load_frame(tmp_path, "train")


def partition(start):
    n = 160
    days = pd.date_range(start, periods=n)
    x = features(np.arange(121)[None,:]+np.arange(n)[:,None]+1800, days, np.ones(n))
    x["Arrival_Date"] = days
    for h in HORIZONS:
        x[f"target_{h}d"] = x.price+h
        x[f"target_date_{h}d"] = days+pd.Timedelta(days=h)
    return x


@pytest.fixture
def package(tmp_path):
    tr, val = partition("2019-01-01"), partition("2021-01-01")
    m = dict(contract=CONTRACT, features=list(FEATURES), dtype="float32", version="test", live_approved=False,
             unit="INR/quintal", models={}, boundaries={"retrospective":dict(start="2023-04-26", exclusive_end="2025-10-01")})
    for h in HORIZONS:
        for kind in OBJECTIVES:
            model, stats = fit(tr, val, h, kind, rounds=4)
            path = tmp_path/f"{kind}-{h}.json"
            model.save_model(path)
            m["models"][path.name] = dict(sha256=digest(path), rounds=stats["rounds"])
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps(m))
    return tmp_path, digest(path)


def test_repeatable_and_pinned(package):
    root, pin = package
    models = PointBundle(root, pin)
    x = from_history(history(), DAY)
    assert models.predict(x, 30, "relative")[0] > 0
    tr = partition("2019-01-01")
    repeat, _ = fit(tr, partition("2021-01-01"), 30, "relative", rounds=4)
    assert repeat.save_raw(raw_format="json") == (root/"relative-30.json").read_bytes()
    with pytest.raises(ValueError, match="cross"):
        fit(tr, tr, 30, "relative", rounds=4)
    with pytest.raises(BundleError):
        PointBundle(root, "0"*64)
    (root/"relative-30.json").write_bytes(b"{}")
    with pytest.raises(BundleError):
        PointBundle(root, pin)


async def test_only_historical_inference(package, monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "test"*12)
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    from app.database import RawPrice
    from scripts.candidate_api import create_app
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    sessions = async_sessionmaker(engine)
    rows = history()
    try:
        async with engine.begin() as conn:
            await conn.run_sync(RawPrice.__table__.create)
            await conn.execute(RawPrice.__table__.insert(), rows)
        api = create_app(*package, sessions)
        params = dict(series_id=rows[0]["series_id"], origin=DAY.isoformat())
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://pilot") as client:
            first = await client.get("/research/replay", params=params)
            assert first.status_code == 200 and first.json()["live"] is False
            assert [x["days"] for x in first.json()["forecasts"]] == list(HORIZONS)
            async with engine.begin() as conn:
                await conn.execute(RawPrice.__table__.insert(), [observation(quote(DAY+timedelta(days=30), 5000), HISTORY)])
            assert (await client.get("/research/replay", params=params)).json() == first.json()
            for bad in ({}, {"origin":"2020-01-01"}, {"origin":"2026-01-01"}, {"series_id":"0"*64}):
                assert (await client.get("/research/replay", params=(params | bad) if bad else {})).status_code == 422
            assert (await client.get("/api/v1/forecast")).status_code == 404
    finally:
        await engine.dispose()


def test_selection_and_ties():
    df = pd.DataFrame(dict(price=[10.,10.,10.], actual=[9.,10.,12.], estimate=[9.,11.,13.], key="same"))
    result = groups(errors(df,"estimate"), ["key"]).iloc[0]
    assert result.mae == pytest.approx(2/3) and result.direction_pct == pytest.approx(200/3)
    assert result.mae_gain_pct == pytest.approx(100/3)
    base = dict(model="persistence", nonpositive=0, mae=10., rmse=12.)
    assert select([base, dict(base, model="direct", mae=8., nonpositive=1),
                   dict(base, model="relative", mae=9., rmse=13.)]) == "persistence"
