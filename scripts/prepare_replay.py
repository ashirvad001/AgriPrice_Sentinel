"""Extend a NEW SQLite copy of a migrated pilot with genuine replay observations."""
import argparse
import asyncio
from collections import Counter
from datetime import date, timedelta
from statistics import median

import numpy as np
from app.services.xgb import base_row, FeatureError, fingerprint
from scripts.package_xgboost import ARCHIVE
import os
from pathlib import Path
import sqlite3

import duckdb
from app.market_data import observation, HISTORY

ANNUAL = Path(__file__).resolve().parents[1] / "data/raw/2025.parquet"
MARKETS = ("Agra", "Achalda", "Ajuha")
ORIGIN = "2025-04-01"


def records(origin=ORIGIN, markets=MARKETS, crop="Wheat"):
    day = date.fromisoformat(origin)
    first, last = day-timedelta(days=120), day+timedelta(days=90)
    files = [ANNUAL.with_name(f"{y}.parquet").as_posix() for y in range(first.year, last.year+1)]
    with duckdb.connect() as con:
        data = con.execute("""
            SELECT * FROM read_parquet(?, union_by_name=true) WHERE
                (Commodity=? AND Market IN ? AND Arrival_Date::DATE BETWEEN ? AND ?)
                OR (Arrival_Date::DATE=? AND (Commodity=? OR Market IN ?))
        """, [files, crop, list(markets), first, last, day, crop, list(markets)])
        names = [c[0] for c in data.description]
        seen, conflicts = {}, set()
        for values in data.fetchall():
            try:
                item = observation(dict(zip(names, values)), HISTORY, filename=str(values[names.index("Arrival_Date")])[:4]+".parquet")
            except ValueError:
                continue
            key = item["series_id"], item["fetch_date"]
            if key in seen and item != seen[key]:
                conflicts.add(key)
            seen[key] = item
        return [v for k, v in seen.items() if k not in conflicts]


def check_windows(items, origin, markets, crop):
    day = date.fromisoformat(origin)
    peers = [r for r in items if r["fetch_date"] == day]
    with duckdb.connect(config={"threads": 2}) as con:
        frozen = con.execute("""
            SELECT * FROM read_parquet(?) WHERE Commodity=? AND Market IN ?
            AND Arrival_Date=? AND is_interpolated=0
        """, [str(ARCHIVE), crop, list(markets), day]).df()
    verified = []
    for item in peers:
        raw = item["raw_data"]
        name = raw["market"]
        if raw["crop"] != crop or name not in markets:
            continue
        previous = {r["fetch_date"]: r["modal_price"] for r in items
                    if r["series_id"] == item["series_id"] and r["fetch_date"] <= day}
        same_crop = [r["modal_price"] for r in peers if r["crop"] == item["crop"]]
        same_market = [r["modal_price"] for r in peers if r["market"] == item["market"]]
        if min(len(same_crop), len(same_market)) < 2:
            continue
        try:
            row = base_row(previous, day, raw["commodity_code"], crop, name,
                           median(same_crop), median(same_market))
        except FeatureError:
            continue
        match = frozen
        for field in ("State", "District", "Market", "Variety", "Grade"):
            match = match[match[field].fillna("") == raw[field.lower()]]
        cols = [k for k in row if k.startswith("modal_price_")] + ["Modal_Price", "Commodity_Code"]
        if len(match) == 1 and np.allclose([row[k] for k in cols], match[cols].to_numpy(float)[0],
                                          atol=1e-4, rtol=2e-6, equal_nan=True):
            raw["xgb_verified"] = fingerprint(row)
            verified.append(name)
    return verified


async def prepare(source, output, origin, markets, crop):
    output.touch(exist_ok=False)
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as src, sqlite3.connect(output) as dst:
        src.backup(dst)
    os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///" + output.as_posix()
    from app.database import AsyncSessionLocal, engine, init_db
    from app.repositories.market_repository import save_batch
    if Path(engine.url.database).resolve() != output:
        raise ValueError("Only the new pilot may be changed")
    await init_db()
    items = records(origin, markets, crop)
    print("Verified windows", check_windows(items, origin, markets, crop))
    counts = Counter()
    async with AsyncSessionLocal.begin() as db:
        for i in range(0, len(items), 400):
            counts.update(await save_batch(db, items[i:i+400]))
        if counts["rejected"]:
            raise ValueError("Pilot contains conflicting history")
    print(dict(counts))
    await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--origin", default=ORIGIN)
    parser.add_argument("--crop", default="Wheat")
    parser.add_argument("--markets", nargs="+", default=MARKETS)
    args = parser.parse_args()
    asyncio.run(prepare(args.source.resolve(strict=True), args.output.resolve(), args.origin, args.markets, args.crop))
