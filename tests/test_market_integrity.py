"""Run against isolated SQLite and optionally a temporary PG server (new schemas only)."""
from datetime import date
from pathlib import Path
import json
import os
import uuid
from unittest.mock import AsyncMock

from alembic import command
from alembic.config import Config
import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import text, select, func
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from app.market_data import observation, LIVE, HISTORY, today, freshness
from app.market_preflight import inspect_prices
from scripts.market_preflight import sqlite_check

ROOT = Path(__file__).resolve().parents[1]
PG = os.getenv("TEST_POSTGRES_URL")
TARGETS = ["sqlite", "postgres"] if PG else ["sqlite"]


def row(market="Market Alpha", modal=1100, **fields):
    return dict({"commodity": "Wheat", "state": "Punjab", "district": "Central",
                 "market": market, "variety": None, "grade": None, "min_price": 1000,
                 "max_price": 1400, "modal_price": modal, "arrival_date": "2025-09-30"}, **fields)


def migrate(connection, revision="head"):
    config = Config(str(ROOT / "infra/alembic.ini"))
    config.attributes["connection"] = connection
    command.upgrade(config, revision)


@pytest.fixture(params=TARGETS)
async def target(request, tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "test" * 12)
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    url = f"sqlite+aiosqlite:///{tmp_path / 'market.db'}"
    if request.param == "postgres":
        schema = "market_test_" + uuid.uuid4().hex
        admin = create_async_engine(PG, poolclass=NullPool)
        async with admin.begin() as conn:
            await conn.execute(text("CREATE SCHEMA " + schema))
        engine = create_async_engine(PG, poolclass=NullPool,
                                     connect_args={"server_settings": {"search_path": schema}})
    else:
        engine = create_async_engine(url, poolclass=NullPool)
    try:
        yield engine
    finally:
        await engine.dispose()
        if request.param == "postgres":
            async with admin.begin() as conn:
                await conn.execute(text("DROP SCHEMA " + schema + " CASCADE"))
            await admin.dispose()


async def upgrade(engine, revision="head"):
    async with engine.connect() as conn:
        await conn.run_sync(migrate, revision)
        await conn.commit()


async def insert_old(engine, rows):
    async with engine.begin() as conn:
        for i, data in enumerate(rows, 1):
            await conn.execute(text("""INSERT INTO raw_prices (id,crop,state,fetch_date,created_at,raw_data)
                VALUES (:i,'Wheat','Punjab','2025-09-30','2025-09-30 10:00:00',:payload)"""),
                dict(i=i, payload=json.dumps(data)))


@pytest.mark.parametrize("old", ["a1b2c3d4e5f6", "b2c3d4e5f6a7", "f8f11554d376"])
async def test_safe_upgrade(target, old):
    await upgrade(target, old)
    before = old == "a1b2c3d4e5f6"
    await insert_old(target, [row(), row("Market Beta", 1200)] if before else [row()])
    if not before:
        # Reproduce a database which already has the old constraint without running its old DELETE.
        async with target.connect() as conn:
            def apply_legacy_constraint(sync):
                from alembic.migration import MigrationContext
                from alembic.operations import Operations
                ops = Operations(MigrationContext.configure(sync))
                with ops.batch_alter_table("raw_prices") as b:
                    b.create_unique_constraint("uq_rawprice_crop_state_date", ["crop", "state", "fetch_date"])
            await conn.run_sync(apply_legacy_constraint)
            await conn.commit()
    await upgrade(target)
    async with target.begin() as conn:
        assert (await conn.run_sync(inspect_prices))["schema"] == "current"
        rows = (await conn.execute(text("SELECT id,market,modal_price FROM raw_prices ORDER BY id"))).all()
        assert rows == ([(1, "market alpha", 1100), (2, "market beta", 1200)] if before else [(1, "market alpha", 1100)])
        if not before:
            await conn.execute(text("""INSERT INTO raw_prices
                (id,crop,state,district,market,series_id,fetch_date,created_at,raw_data,min_price,modal_price,max_price,source)
                SELECT 2,crop,state,district,'market beta','beta',fetch_date,created_at,raw_data,1000,1200,1400,source
                FROM raw_prices WHERE id=1"""))


async def test_migration_conflicts_rollback_without_loss(target, tmp_path):
    await upgrade(target, "a1b2c3d4e5f6")
    await insert_old(target, [row(), row("  MARKET  Alpha ", 1200, grade=""), row(district=None)])
    if target.dialect.name == "sqlite":
        copy = tmp_path / "backup.db"
        assert sqlite_check(tmp_path / "market.db", copy)["conflicts"] == 2
        assert sqlite_check(copy)["rows"] == 3
    with pytest.raises(RuntimeError, match="Market migration stopped"):
        await upgrade(target)
    async with target.connect() as conn:
        assert (await conn.run_sync(inspect_prices))["conflicts"] == 2
        assert await conn.scalar(text("SELECT count(*) FROM raw_prices")) == 3
        assert await conn.scalar(text("SELECT version_num FROM alembic_version")) == "a1b2c3d4e5f6"


@pytest.mark.parametrize("bad", [
    {"market": " "}, {"state": None}, {"commodity": ""}, {"district": None},
    {"min_price": 0}, {"max_price": 999}, {"modal_price": "nan"}, {"modal_price": float("inf")},
    {"arrival_date": "31/02/2026"}, {"arrival_date": "2999-01-01"}, {"is_interpolated": True},
    {"is_imputed": 1}, {"is_synthetic": True}, {"unit": "INR/kg"}, {"market_name": "Other"},
])
def test_invalid_observation(bad):
    with pytest.raises(ValueError):
        observation(row(**bad), HISTORY)


async def test_observation_identity_api_and_forecast_reader(target):
    from app.api.routes_prices import router, get_db
    from app.database import RawPrice
    from app.repositories.market_repository import save_batch, AmbiguousMarket
    from app.repositories.forecast_repository import ForecastRepository
    from fastapi import FastAPI
    await upgrade(target)
    app = FastAPI()
    app.include_router(router)

    async def session():
        async with AsyncSession(target) as db:
            yield db
    app.dependency_overrides[get_db] = session
    async with AsyncSession(target) as db:
        records = [observation(r, LIVE) for r in [row(), row("Market Beta", 1200)]]
        assert (await save_batch(db, records))["inserted"] == 2
        assert (await save_batch(db, records))["skipped"] == 2
        assert (await save_batch(db, [observation(row("  MARKET  ALPHA ", 1150, grade=""), LIVE)]))["updated"] == 1
        assert (await db.execute(select(RawPrice.market, RawPrice.modal_price).order_by(RawPrice.market))).all() == [
            ("market alpha", 1150), ("market beta", 1200)]
        extra = [row(district="Other"), row(commodity="Rice"), row(variety="Dara"),
                 row(grade="FAQ"), row(arrival_date="2025-09-29")]
        assert (await save_batch(db, [observation(r, LIVE) for r in extra]))["inserted"] == 5
        await db.commit()
        assert await db.scalar(select(func.count()).select_from(RawPrice)) == 7
        with pytest.raises(AmbiguousMarket):
            await ForecastRepository(db).fetch_historical_prices("Wheat", "market alpha", days=3650)
        assert [r["modal_price"] for r in await ForecastRepository(db).fetch_historical_prices(
            "wheat", "Market Beta", days=3650)] == [1200]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
        path = "/api/v1/prices/Wheat/Market Alpha"
        for suffix in ("", "?state=Punjab", "?district=Central"):
            assert (await api.get(path + suffix)).status_code == 409
        for invalid in ("/api/v1/prices/Wheat/Market", path + "?state=Kerala", path + "?district=Missing"):
            assert (await api.get(invalid)).json()["prices"] == []
        assert (await api.get(path + "?start_date=2026-01-02&end_date=2026-01-01")).status_code == 422
        options = "?state=punjab&district=Central&variety=&grade=&start_date=2025-09-29&end_date=2025-09-30"
        payload = (await api.get(path + options + "&limit=1")).json()
        assert payload["total_records"] == 2 and payload["has_more"]
        assert payload["prices"][0]["date"] == "2025-09-29"
        assert payload["freshness"] == "stale" and payload["source"] == LIVE
        assert (await api.get(path + options + "&offset=1")).json()["prices"][0]["modal_price"] == 1150
        assert (await api.get("/api/v1/prices/wheat/Market Beta?days=3650")).json()["prices"][0]["modal_price"] == 1200
        assert len((await api.get("/api/v1/markets?crop=Rice")).json()) == 1
        assert (await api.get("/api/v1/prices/Rice/Market Alpha?series_id=" + payload["series_id"])).json()["prices"] == []
    assert freshness(today()) == "today"


async def test_history_resumes_and_excludes_imputed(target, tmp_path):
    from app.database import RawPrice
    from scripts.import_market_history import import_history
    await upgrade(target)
    data = [dict(row(m, **extra), is_interpolated=flag) for m, extra, flag in [
        ("Market Alpha", {}, False), ("Market Beta", {}, False), ("Market Alpha", {}, False),
        ("Market Gamma", {}, True), ("Market Delta", {"modal_price": -4}, False)]]
    pq.write_table(pa.Table.from_pylist([{k.title(): v for k, v in r.items()} for r in data]), tmp_path / "2025.parquet")
    args = (tmp_path, date(2025, 9, 1), date(2025, 9, 30))
    cp = tmp_path / "progress.json"
    async with AsyncSession(target) as db:
        dry = await import_history(db, *args, dry_run=True, batch_size=2)
        assert (dry["inserted"], dry["skipped"], dry["rejected"]) == (2, 1, 2)
        assert await db.scalar(select(func.count()).select_from(RawPrice)) == 0
        assert not (await import_history(db, *args, max_batches=1, checkpoint=cp, batch_size=1))["complete"]
        resumed = await import_history(db, *args, checkpoint=cp)
        assert resumed["inserted"] == 1 and resumed["skipped"] == 1 and resumed["rejected"] == 2
        assert (await import_history(db, *args))["inserted"] == 0
        assert await db.scalar(select(func.count()).select_from(RawPrice)) == 2


async def test_feed_limit_pagination_and_rollback(target, monkeypatch):
    from scripts.scraper import ingest, FeedUnavailable
    from app.database import RawPrice
    await upgrade(target)
    monkeypatch.setattr("scripts.scraper.asyncio.sleep", AsyncMock())
    calls = []

    def serve(request):
        calls.append(request.url.params["offset"])
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(200, json={"total": "2", "records": [
            row("Market " + calls[-1], arrival_date="30/09/2025")]})

    async with AsyncSession(target) as db, httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        report = await ingest(client, db, "fixture", limit=1)
        assert calls == ["0", "0", "1"] and report["inserted"] == 2 and report["complete"]
        assert (await ingest(client, db, "fixture", limit=1, since=date(2025, 10, 1)))["skipped"] == 2
    def broken(request):
        if request.url.params["offset"] == "0":
            return httpx.Response(200, json={"records": [row("Market X")]})
        return httpx.Response(503)
    async with AsyncSession(target) as db, httpx.AsyncClient(transport=httpx.MockTransport(broken)) as client:
        with pytest.raises(FeedUnavailable, match="^HTTP 503$"):
            await ingest(client, db, "private-fixture", limit=1, retries=0)
    async with AsyncSession(target) as db:
        assert await db.scalar(select(func.count()).select_from(RawPrice)) == 2


async def test_raw_constraint_and_archive_conflicts(target):
    from sqlalchemy.exc import IntegrityError
    from app.database import RawPrice
    from app.repositories.market_repository import save_batch
    await upgrade(target)
    async with AsyncSession(target) as db:
        stored = observation(row(), HISTORY, filename="2025.parquet")
        await save_batch(db, [stored])
        await db.commit()
        with pytest.raises(IntegrityError):
            await db.execute(RawPrice.__table__.insert(), observation(row(grade="", variety=" "), LIVE))
        await db.rollback()
        assert (await save_batch(db, [observation(row(modal=1300), HISTORY)]))["rejected"] == 1
        assert await db.scalar(select(RawPrice.modal_price)) == 1100
        assert (await save_batch(db, [observation(row(modal=1200), LIVE)]))["updated"] == 1
        assert (await save_batch(db, [stored]))["skipped"] == 1
        assert await db.scalar(select(RawPrice.modal_price)) == 1200


@pytest.mark.parametrize("failure", ["timeout", "malformed", "authentication", "long-backoff"])
async def test_bounded_feed_failure_never_echoes_credentials(failure, monkeypatch):
    from scripts.scraper import page, FeedUnavailable
    calls = []
    monkeypatch.setattr("scripts.scraper.asyncio.sleep", AsyncMock())

    def serve(request):
        calls.append(1)
        if failure == "timeout":
            raise httpx.ReadTimeout(str(request.url), request=request)
        if failure == "malformed":
            return httpx.Response(200, json={"records": "fixture-private"})
        if failure == "authentication":
            return httpx.Response(403, text="fixture-private")
        return httpx.Response(429, headers={"retry-after": "3600"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        with pytest.raises(FeedUnavailable) as exc:
            await page(client, {"api-key": "fixture-private"}, retries=2)
    assert "fixture-private" not in str(exc.value)
    assert len(calls) == (3 if failure == "timeout" else 1)


async def test_manual_csv_and_parquet(target, tmp_path):
    from app.database import RawPrice
    from app.repositories.market_repository import save_batch, resolve_series
    from scripts.import_official import import_file
    from app.repositories.forecast_repository import ForecastRepository
    await upgrade(target)
    source = "agmarknet.gov.in"
    csv = tmp_path/"export.csv"
    csv.write_text("Commodity,State,District,Market,Arrival Date,Min Price,Modal Price,Max Price\n"
                   "Wheat,Punjab,Central,Market Alpha,30/09/2025,1000,1100,1400\n")
    pqfile = tmp_path/"export.parquet"
    async with AsyncSession(target, expire_on_commit=False) as db:
        with pytest.raises(ValueError, match="unit"):
            await import_file(db, csv, source, apply=True)
        preview = await import_file(db, csv, source, unit="INR/quintal")
        assert preview["dry_run"] and preview["inserted"] == 1
        async with db.begin():
            assert not await db.scalar(select(func.count()).select_from(RawPrice))
        await import_file(db, csv, source, unit="INR/quintal", apply=True)
        pq.write_table(pa.Table.from_pylist([row(unit="INR/quintal"), row("Market Beta", unit="Rs/Quintal")]), pqfile)
        result = await import_file(db, pqfile, source, apply=True)
        assert result["inserted"] == result["skipped"] == 1
        assert (await import_file(db, pqfile, source, apply=True))["skipped"] == 2
        async with db.begin():
            a = await db.scalar(select(RawPrice).where(RawPrice.market=="market alpha"))
            assert a.source == "manual-unverified:agmarknet.gov.in"
            assert a.raw_data["verification"] == "manual_unverified"
            assert a.raw_data["file_sha256"] == preview["sha256"]
            assert await resolve_series(db,"Wheat","Market Alpha") == a.series_id
            assert await ForecastRepository(db).fetch_historical_prices("Wheat","Market Alpha",3650) == []
            assert (await save_batch(db,[observation(row(modal=1200), LIVE)]))["updated"] == 1
        assert (await import_file(db, csv, source, unit="INR/quintal", apply=True))["skipped"] == 1
        async with db.begin():
            assert await db.scalar(select(RawPrice.modal_price).where(RawPrice.source==LIVE)) == 1200
        rows = [row("New "+str(i),unit="INR/quintal") for i in range(250)]
        pq.write_table(pa.Table.from_pylist(rows+[row("Market Beta",modal=1300,unit="INR/quintal")]), pqfile)
        with pytest.raises(ValueError, match="conflicting"):
            await import_file(db, pqfile, source, apply=True)
        assert await db.scalar(select(func.count()).select_from(RawPrice)) == 2


def test_manual_import_rejects_inconsistent_metadata(monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "test"*12)
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    from scripts.import_official import validate, headers
    with pytest.raises(ValueError):
        headers(["arrival_date", "Arrival Date"])
    with pytest.raises(ValueError):
        validate(row(), "", "INR/quintal", {})
    for wrong in ({"source":"unverified"}, {"arrival_date":"2099-01-01"}, {"synthetic":"true"},
                  {"market":""}, {"state":""}, {"arrival_date":None}, {"commodity_code":1.5},
                  {"date":"2023-01-01"}, {"unit":"INR/kg"}, {"price_unit":"USD/lb"}):
        with pytest.raises(ValueError):
            validate(row(**wrong), "data.gov.in", "INR/quintal", {})
