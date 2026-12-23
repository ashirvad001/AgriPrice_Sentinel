"""Small deterministic contract tests. External model checks are in test_xgb_parity."""
from datetime import date, timedelta
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from app.services import xgb
from scripts.build_targets import HORIZONS, PARTITIONS, examples, eligible
from scripts import causal_training
from scripts.run_final_evaluation_and_freeze import metrics

DAY = date(2022, 5, 1)
REF = {"Market": {"M": [90, 5]}, "Commodity": {"C": [110, 3]}}


def series():
    return {DAY - timedelta(days=k): 100+k for k in (0, 1, 6, 7, 29, 30, 90)}


def example(history=None):
    return xgb.base_row(history or series(), DAY, 1, "C", "M", 102, 105)


@pytest.mark.parametrize("split", PARTITIONS)
@pytest.mark.parametrize("h", HORIZONS)
def test_calendar_embargoes(split, h):
    _, boundary = PARTITIONS[split]
    dates = pd.to_datetime([boundary - timedelta(days=h+d) for d in (1, 0, -1, 3)])
    target = dates + timedelta(days=h)
    df = pd.DataFrame({"Arrival_Date": dates, f"target_date_{h}d": target, f"target_{h}d": 100})
    df.loc[3, f"target_date_{h}d"] += timedelta(days=1)
    assert eligible(df, split, h).tolist() == [True, False, False, False]


def test_sql_calendar_and_training_loader(tmp_path, monkeypatch):
    with duckdb.connect() as con:
        con.execute("""CREATE TABLE obs AS SELECT 'A' AS State, 'D' AS District, 'M' AS Market,
           'C' AS Commodity, 'V' AS Variety, 'G' AS Grade, 1 AS Commodity_Code,
           DATE '2022-05-01' + i::int AS day, 100+i::int AS price
           FROM unnest([-90,-7,-3,0,29,31,60,90]) AS t(i)""")
        con.execute("INSERT INTO obs VALUES ('A','D','M','C','other','G',1,'2022-05-31',200)")
        result = examples(con, DAY, DAY+timedelta(days=1), DAY+timedelta(days=90))
        df = result.df()
        assert len(df) == 1
        assert df.target_30d.isna().all() and df.target_90d.isna().all()
        assert df.target_60d.item() == 160
        assert df.modal_price_lag_1.isna().all() and df.modal_price_lag_3.item() == 97
        assert df.modal_price_roll_mean_7.item() == 98.5
        result.write_parquet(str(tmp_path/"validation-001.parquet"))
        monkeypatch.setenv("XGB_DEVELOPMENT_DATA", str(tmp_path))
        monkeypatch.setattr(causal_training, "training_references", lambda: REF)
        data = causal_training.query_data(con, "2022-01-01", "2023-04-26", "target_60d", 20)
        assert data.target_60d.tolist() == [160]
        assert "target_90d" not in data and data.hist_market_median.item() == 90
        with pytest.raises(ValueError):
            causal_training.query_data(con, "2022-01-01", "2023-04-27", "target_60d", 20)
        with pytest.raises(ValueError):
            causal_training.query_data(con, "2022-01-01", "2022-06-30", "target_60d", 20)


def test_feature_contract():
    row = example()
    assert np.isnan(row["modal_price_lag_3"])
    df = xgb.features(pd.DataFrame([row]), REF)
    assert df.modal_price_change_7.item() == -7
    for c, count in zip("CDE", (39, 33, 64)):
        a = xgb.ordered(df, c)
        assert a.shape == (1, count) and a.to_numpy().dtype == np.float32
        assert list(a) == xgb.SCHEMA["features"][c]
        assert not set(a).intersection({"msp", "weather", "target_30d", "arrivals_tonnes"})
    assert xgb.fingerprint(row) != xgb.fingerprint({**row, "comm_day": 300})
    for invalid in (df.drop(columns="week"), df.assign(month=np.inf), df.assign(hist_comm_std=np.nan)):
        with pytest.raises(xgb.FeatureError):
            xgb.ordered(invalid, "E")


@pytest.mark.parametrize("history", [
    {DAY: 110}, {**series(), DAY: np.inf}, {**series(), DAY: np.nan},
    {**series(), DAY: -100}, {**series(), DAY+timedelta(days=1): 50},
])
def test_invalid_or_insufficient_history(history):
    with pytest.raises(xgb.FeatureError):
        example(history)


def test_hash_and_schema(tmp_path):
    assert len(xgb.SCHEMA["files"]) == 41
    with pytest.raises(xgb.BundleError):
        xgb.registry(tmp_path)
    size = xgb.SCHEMA["files"]["references.json"]["size_bytes"]
    (tmp_path / "references.json").write_bytes(b"0"*size)
    with pytest.raises(xgb.BundleError):
        xgb.verified(tmp_path, "references.json")
    with pytest.raises(xgb.BundleError):
        xgb.validate_schema(SimpleNamespace(feature_names=["wrong"]), "C", "regression")


def test_metrics_keep_even_failures():
    frame = pd.DataFrame(dict(actual=[120., 80.], pred=[110., 90.], Modal_Price=100.,
        Commodity="C", State="S", Market="M", District="D", Arrival_Date=DAY, low=90., high=120.,
        direction=[2, 0], invalid=[False, True], crossed=[False, False]))
    result = metrics(frame)
    assert result["xgb_mae"] == result["xgb_rmse"] == 10.
    assert result["mae_gain_pct"] == result["coverage_pct"] == 50.
    assert result["xgb_direction_pct"] == 100 and result["invalid"] == 1


def test_quantile_rearrangement_and_price_rejection(monkeypatch):
    from app.services import xgb_forecast as service
    outputs = dict(regression=[105], P10=[95], P50=[115], P90=[110], direction=[[.3,.4,.3]])
    model = SimpleNamespace(references=REF, predict=lambda *_: outputs)
    monkeypatch.setattr(service, "registry", lambda _: model)
    point, = service.infer(".", example(), 30)
    assert point.quantiles_reordered and (point.lower_bound, point.p50, point.upper_bound) == (95,110,115)
    with pytest.raises(ValueError):
        service.Point(**{**point.model_dump(), "lower_bound": 150})
    outputs["P10"] = [-1]
    with pytest.raises(xgb.BundleError):
        service.infer(".", example(), 30)


@pytest.mark.asyncio
async def test_api_refuses_wrong_markets_stale_data_and_mode_confusion(monkeypatch, tmp_path):
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from app.api import routes_forecast as api
    from app.market_data import observation, HISTORY
    from app.services.xgb_forecast import RawPrice

    app = FastAPI()
    app.include_router(api.router)
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(RawPrice.__table__.create)
    async with async_sessionmaker(engine)() as db:
        for district in ("D", "E"):
            item = observation(dict(commodity="C", state="S", market="M", district=district,
                min_price=10, modal_price=20, max_price=30, arrival_date=DAY), HISTORY)
            db.add(RawPrice(**item))
        await db.commit()
        app.dependency_overrides[api.get_db] = lambda: db
        monkeypatch.setattr(api, "get_settings", lambda: SimpleNamespace(
            FORECAST_PROVIDER="xgboost", XGBOOST_BUNDLE=str(tmp_path)))
        url = "/api/v1/forecast/C/M"
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get(url)).status_code == 409
            sid = "?series_id=" + item["series_id"]
            assert (await client.get(url + "extra" + sid)).status_code == 404
            assert (await client.get(url.replace("/C/", "/Wrong/")+sid)).status_code == 404
            stale = await client.get(url+sid)
            assert stale.status_code == 503 and stale.json()["detail"]["code"] == "stale"
            for query in ("mode=replay", "origin=2022-05-01", "horizon=45",
                          "mode=replay&origin=2022-05-02", "mode=replay&origin=2022-05-01"):
                assert (await client.get(url+sid+"&"+query)).status_code == 422
    await engine.dispose()
