"""Deterministic lot calculations and API boundaries. No forecasting substitutes."""
from datetime import date, timedelta
from decimal import Decimal as D
from dataclasses import replace

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.market_data import observation, HISTORY, LIVE, today
from app.ml.decision_engine import DecisionEngine, DecisionInput
from app.ml.mandi_recommender import MandiObservation, MandiRecommendationRequest, MandiRecommender
from app.ml.scenarios import (
    Costs, Scenario, Hypothesis, calculate_break_even_price, sale, money,
)

DAY = date(2025, 4, 1)
COSTS = dict(transport_inr=0, loading_inr=0, unloading_inr=0, commission_pct=0)


def sample(**kwargs):
    data = dict(series_id="a"*64, origin=DAY.isoformat(), quantity_q="20", horizon_days=30,
                storage_inr_per_q_month="50", storage_loss_pct=0, now=COSTS,
                future=dict(COSTS, transport_inr=500))
    return {**data, **kwargs}


def test_reference_scenario():
    s = Hypothesis(**sample(hypothetical_price=2600))
    e = DecisionEngine.compare(s, D(2400), D(2600))
    assert e.now.gross_inr == e.now.net_inr == 48000
    assert e.future.gross_inr == 52000
    assert e.future.storage_inr == 1000 and e.future.expenses_inr == 1500
    assert e.future.net_inr == 50500 and e.difference_inr == 2500
    assert e.break_even_per_q == 2475 and e.change_pct == D("5.21")
    assert e.higher_net == "future"
    assert len(e.sensitivity) == 9 and e.sensitivity[4].net_inr == e.future.net_inr


def test_rising_price_storage_and_loss():
    e = DecisionEngine.compare(Scenario(**sample(storage_inr_per_q_month=250)), D(2400), D(2600))
    assert e.higher_net == "now" and e.difference_inr == -1500
    assert "storage_exceeds_gain" in [r.code for r in e.reasons]
    e = DecisionEngine.compare(Scenario(**sample(storage_loss_pct=10,horizon_days=60)), D(2400), D(2600))
    assert e.future.quantity_q == 18 and e.future.storage_inr == 2000 and e.future.net_inr == 44300
    assert e.higher_net == "now"


def test_legacy_decision_deducts_storage_and_fails_closed():
    e = DecisionEngine()
    inp = DecisionInput("Wheat", "A", 2400, dict(P10=2300,P50=2600,P90=2800),
                        dict(decrease=.1,stable=.2,increase=.7), storage_cost_monthly_pct=10)
    assert e.evaluate(inp).recommendation == "WAIT"
    assert "storage" in e.evaluate(inp).reasons[0]
    assert e.evaluate(replace(inp, data_age_days=-1)).recommendation == "WAIT"
    missing = e.evaluate(replace(inp, storage_cost_monthly_pct=0, direction_probs_30d={}))
    assert missing.recommendation == "WAIT" and missing.direction_probabilities == {}


def test_commission_total_costs_and_tie():
    c = dict(transport_inr=250, loading_inr=125, unloading_inr=125, commission_pct="2.5", other_inr=50)
    s = Scenario(**sample(now=c, future=c, storage_inr_per_q_month=0))
    e = DecisionEngine.compare(s, D(2400), D(2400))
    assert e.now.commission_inr == 1200 and e.now.expenses_inr == 1750
    assert e.now.net_inr == 46250 and e.difference_inr == 0
    assert e.break_even_per_q == 2400 and e.higher_net == "no_preference"
    e = DecisionEngine.compare(Scenario(**sample(tolerance_inr=10)), D(2400), D("2475.45"))
    assert e.difference_inr == 9 and e.higher_net == "no_preference"


def test_zero_basis_and_paise_rounding():
    assert money(D("1.005")) == D("1.01")
    c = Costs(**dict(COSTS,commission_pct="50"))
    assert sale(D(".05"), D(1), c).commission_inr == D(".03")
    for n in [48000, 55000]:
        v = DecisionEngine.compare(Scenario(**sample(now=dict(COSTS,transport_inr=n))), D(2400), D(2600))
        assert v.change_pct is None and v.now.net_inr <= 0
    assert v.break_even_per_q == 0
    for qty in (D(".007"),D("0.75"),D("12.009")):
        p = calculate_break_even_price(D("140.33"),qty,c,D("3.78"))
        assert sale(p,qty,c,D("3.78")).net_inr >= D("140.33")
        assert sale(p-D(".01"),qty,c,D("3.78")).net_inr < D("140.33")


@pytest.mark.parametrize("bad",[
    dict(quantity_q=0),dict(quantity_q=-2),dict(quantity_q=True),dict(quantity_q="NaN"),
    dict(quantity_q=".0001"),dict(storage_loss_pct=100),dict(storage_loss_pct=-1),
    dict(storage_inr_per_q_month="inf"),dict(storage_inr_per_q_month=-1),
    dict(now={}),dict(future=dict(COSTS,transport_inr=None)),dict(now=dict(COSTS,loading_inr=-1)),
    dict(now=dict(COSTS,commission_pct=100)),dict(horizon_days=45),dict(unit="INR/kg"),
    dict(current_price=2100),dict(model_version="claimed"),dict(hypothetical_price=2400),
])
def test_invalid_scenario(bad):
    with pytest.raises(ValidationError):
        Scenario(**sample(**bad))


def test_legacy_market_identity_and_freshness():
    base = MandiObservation("Home","State","Wheat",2100,DAY.isoformat(),district="North",
                            transport_cost_per_quintal=0,variety="Dara",grade="FAQ")
    req = MandiRecommendationRequest("Wheat","Home",[
        base, replace(base,market="Other",commodity="Rice",modal_price=4500),
        replace(base,market="A",grade="Bad"),replace(base,market="B",variety="Other"),
        replace(base,market="C",observation_date="2025-03-31")], as_of_date=DAY.isoformat())
    engine = MandiRecommender()
    result = engine.recommend(req)
    assert [r.market for r in result.ranked_mandis] == ["Home"]
    assert engine.recommend(replace(req,as_of_date=None)).eligible_count == 0
    assert engine.recommend(replace(req,candidates=[base,replace(base,district="South")])).status == "INVALID_INPUT"


def record(name, price=2400, day=DAY, source=HISTORY, **changes):
    raw = dict(commodity="Wheat",market=name,state="UP",district="D",variety="Dara",grade="FAQ",commodity_code=1,
               arrival_date=day,min_price=1000,modal_price=price,max_price=9000)
    return observation({**raw,**changes}, source)


@pytest.fixture
async def http(monkeypatch):
    monkeypatch.setenv("SECRET_KEY","testing"*8)
    monkeypatch.setenv("DATABASE_URL","sqlite+aiosqlite:///:memory:")
    from app.api.routes_decisions import router, get_db, get_settings
    from app.database import RawPrice
    db = create_async_engine("sqlite+aiosqlite:///:memory:")
    sessions = async_sessionmaker(db)
    async def session():
        async with sessions() as s:
            yield s
    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_db] = session
    monkeypatch.setattr(get_settings(),"DECISION_REPLAY_BUNDLE",None)
    rows = [record("A"), record("B",2600),record("A",2500,district="Other"),
            record("Rice",commodity="Rice"),record("W",variety="Other"),record("X",grade="Other"),
            record("Y",day=DAY-timedelta(days=1)),record("Z",source="manual-unverified:data.gov.in"),
            record("A",3000,day=DAY+timedelta(days=30)),
            record("Stale",day=today()-timedelta(days=15),source=LIVE),
            record("Today",day=today(),source=LIVE),record("TodayB",day=today(),source=LIVE),
            record("Yesterday",day=today()-timedelta(days=1),source=LIVE)]
    try:
        async with db.begin() as conn:
            await conn.run_sync(RawPrice.__table__.create)
            await conn.execute(RawPrice.__table__.insert(), rows)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api),base_url="http://pilot/api/v1/") as client:
            yield client, [r["series_id"] for r in rows]
    finally:
        await db.dispose()


async def test_forecast_absence_and_hypotheses(http,monkeypatch):
    from app.api.routes_decisions import get_settings
    client, ids = http
    inp = sample(series_id=ids[0])
    res = await client.post("decisions/simulate",json=inp)
    assert res.status_code == 200 and "no-store" in res.headers["cache-control"]
    data = res.json()
    assert data["status"]=="forecast_unavailable" and data["estimate"] is None and not data["active_advice"]
    assert data["subsequent"] is None
    monkeypatch.setattr(get_settings(),"DECISION_REPLAY_BUNDLE","missing")
    missing = (await client.post("decisions/simulate",json=inp)).json()
    assert missing["status"]=="insufficient_history" and missing["estimate"] is None
    hyp = dict(inp,hypothetical_price=2600)
    data = (await client.post("decisions/what-if",json=hyp)).json()
    assert data["inference_mode"]=="hypothetical" and data["model_version"] is None
    assert not data["active_advice"] and data["estimate"]["difference_inr"] == "2500.00"
    assert data["subsequent"] is None and data["market"]["source"]==HISTORY and "confidence" not in data
    assert (await client.post("decisions/simulate",json=hyp)).status_code == 422
    for bad in (dict(hypothetical_price=0),dict(hypothetical_price="NaN"),dict(source=LIVE),
                dict(market="B"),dict(origin="2099-01-01"),dict(horizon_days=31)):
        assert (await client.post("decisions/what-if",json=hyp|bad)).status_code == 422
    for sid in ["f"*64,ids[7]]:
        assert (await client.post("decisions/what-if",json=dict(hyp,series_id=sid))).status_code == 404


async def test_costed_comparison_and_exclusions(http):
    client, ids = http
    query = dict(series_id=ids[0],quantity_q=20,origin=DAY.isoformat(),mode="historical")
    raw = (await client.get("markets/compare",params=query)).json()
    assert raw["status"]=="missing_costs" and len(raw["rows"]) == 3
    assert {r["market"]["series_id"] for r in raw["rows"]} == set(ids[:3])
    assert all(r["rank"] is None and r["sale"] is None for r in raw["rows"])
    quotes = [dict(series_id=s,costs=dict(COSTS)) for s in ids[:2]]
    async def compare():
        return (await client.post("markets/compare",json=dict(query,quotes=quotes))).json()
    ranked = await compare()
    assert ranked["status"] == "ranked" and ranked["rows"][0]["market"]["mandi"] == "B"
    assert D(ranked["rows"][0]["difference_inr"]) == 4000
    quotes[1]["costs"]["transport_inr"] = 5000
    ranked = await compare()
    assert ranked["rows"][0]["reference"] and ranked["rows"][1]["reason"]["code"]=="transport_offsets_premium"
    assert ranked["rows"][2]["rank"] is None and ranked["active_advice"] is False
    quotes[1]["costs"].update(transport_inr=0,commission_pct=10)
    assert (await compare())["rows"][0]["reference"]
    for sid in [ids[0],ids[3],ids[4],"c"*64]:
        quotes[1]["series_id"] = sid
        assert (await client.post("markets/compare",json=dict(query,quotes=quotes))).status_code==422


async def test_live_never_ranks_stale_or_mixed_days(http):
    client, ids = http
    query = dict(mode="live",quantity_q="1")
    async def live(sid):
        return (await client.get("markets/compare",params=dict(query,series_id=sid))).json()
    assert (await live(ids[0]))["status"]=="unavailable"
    stale = await live(ids[9])
    assert stale["status"]=="data_stale" and stale["rows"]==[]
    assert {r["market"]["mandi"] for r in (await live(ids[10]))["rows"]}=={"Today","TodayB"}
    assert (await live(ids[12]))["status"]=="no_comparable_markets"
    assert (await client.get("markets/compare",params=dict(query,series_id=ids[10],origin=DAY.isoformat()))).status_code==422


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e400"])
async def test_numeric_errors_are_safe_json(http,number):
    client, _ = http
    response = await client.post("decisions/what-if", content='{"quantity_q":'+number+'}',
                                 headers={"content-type":"application/json"})
    assert response.status_code == 422
    assert all("input" not in error for error in response.json()["detail"])


async def test_duplicate_costs_and_malformed_get_quote(http):
    client, ids = http
    data = dict(mode="historical",origin=DAY.isoformat(),series_id=ids[0],quantity_q="20")
    assert (await client.get("markets/compare",params=data|dict(quote="broken"))).status_code == 422
    assert (await client.get("decisions/origins")).json()=={"windows":[],"has_more":False}
    assert (await client.get("decisions/origins?offset=-1")).status_code==422
    docs = await client.get("http://pilot/openapi.json")
    assert docs.status_code == 200
    assert {"get","post"} <= set(docs.json()["paths"]["/api/v1/markets/compare"])
