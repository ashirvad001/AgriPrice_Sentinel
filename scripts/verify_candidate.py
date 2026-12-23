"""Compare training extraction with SQL history and an in-process HTTP route, without production writes."""
import argparse
import asyncio
from datetime import date, timedelta
import json
from pathlib import Path
import time

import httpx
import numpy as np
import pandas as pd
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
import xgboost as xgb

from app.services.point_candidate import FEATURES, HORIZONS, OBJECTIVES
from app.market_data import FIELDS
from scripts.candidate_api import create_app, history_features
from scripts.pilot_data import Archive, PRIORITY
from scripts.pilot_train import peak_mb


def cohort(scratch, day):
    archive = Archive(scratch)
    try:
        f = next(archive.frames("retrospective", dates=[day], cap=100_000))
        wheat = f[(f.crop == "wheat") & f.market.isin(["agra","achalda","ajuha"])
                  & (f.variety == "dara") & (f.grade == "faq")]
        extras = f[f.crop.isin(PRIORITY[1:]) & f.count_90.between(30, 70)]
        extras = extras.sort_values("series_id").groupby("crop").head(1)
        if len(wheat) != 3 or len(extras) != 4:
            raise ValueError("Replay series unavailable or ambiguous")
        return pd.concat([wheat, extras], ignore_index=True)
    finally:
        archive.close()


async def prepare(folder):
    """Build a new, isolated replay fixture from raw data, without the app database."""
    from app.database import RawPrice
    from scripts.import_market_history import import_history, ROOT

    day = date(2025, 4, 1)
    folder.mkdir(parents=True, exist_ok=False)
    rows = cohort(folder/"scratch", day)
    rows.to_parquet(folder/"parity.parquet", index=False)
    path = (folder/"candidate.db").resolve()
    path.touch(exist_ok=False)
    engine = create_async_engine("sqlite+aiosqlite:///"+path.as_posix())
    try:
        async with engine.begin() as conn:
            await conn.run_sync(RawPrice.__table__.create)
        async with async_sessionmaker(engine)() as db:
            stats = await import_history(db, ROOT/"data/raw", day-timedelta(days=120),
                                         day+timedelta(days=90), series=rows[list(FIELDS)].values.tolist())
            if stats["rejected"] or not stats["complete"]:
                raise ValueError("Incomplete or conflicting history")
            print(stats)
    finally:
        await engine.dispose()


async def verify(bundle, pin, database, frame, output):
    if not database.is_file() or database.suffix != ".db" or output.exists():
        raise ValueError("Use an existing SQLite replay copy and a new report path")
    engine = create_async_engine("sqlite+aiosqlite:///file:"+database.resolve().as_posix()+"?mode=ro&uri=true")
    sessions = async_sessionmaker(engine)
    try:
        before = peak_mb()
        start = time.perf_counter()
        api = create_app(bundle, pin, sessions)
        report = dict(pin=pin, load_ms=(time.perf_counter()-start)*1000, previous_peak_mb=before,
                      loaded_peak_mb=peak_mb(), cases=[], warm_requests=70)
        rows = pd.read_parquet(frame)
        if len(rows) != 7 or rows.series_id.nunique() != 7:
            raise ValueError("Expected seven distinct replay series")
        queries = [dict(series_id=r.series_id, origin=r.Arrival_Date.date().isoformat())
                   for r in rows.itertuples()]
        timings = []
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://replay") as client:
            responses = []
            for i in range(11):
                for idx, params in enumerate(queries):
                    t = time.perf_counter()
                    r = await client.get("/research/replay", params=params)
                    elapsed = (time.perf_counter()-t)*1000
                    r.raise_for_status()
                    if not i:
                        if idx == 0:
                            report["first_request_ms"] = elapsed
                        responses.append(r.json())
                    else:
                        timings.append(elapsed)
                        if r.json() != responses[idx]:
                            raise ValueError("Unstable prediction")
        report.update(request_peak_mb=peak_mb(), p50_ms=float(np.median(timings)),
                      p95_ms=float(np.percentile(timings,95)))
        matrix = xgb.DMatrix(rows[list(FEATURES)], nthread=1)
        expected = {}
        for h in HORIZONS:
            for kind in OBJECTIVES:
                model = xgb.Booster(model_file=bundle/f"{kind}-{h}.json")
                model.set_param({"nthread":1, "device":"cpu"})
                raw = model.predict(matrix).astype(float)
                expected[h,kind] = raw if kind == "direct" else rows.price.to_numpy(float)*np.exp(raw)
        async with sessions() as db:
            for idx, reply in enumerate(responses):
                row = rows.iloc[idx]
                day = row.Arrival_Date.date()
                served = await history_features(db, row.series_id, day)
                offline = rows.iloc[[idx]][list(FEATURES)].reset_index(drop=True)
                pd.testing.assert_frame_equal(offline, served, check_exact=True)
                if (reply["series_id"] != row.series_id or reply["origin"] != day.isoformat() or reply["live"]
                        or tuple(f["days"] for f in reply["forecasts"]) != HORIZONS):
                    raise ValueError("Wrong response identity, mode or horizons")
                case = dict(market=row.market, crop=row.crop, origin=reply["origin"], features=len(FEATURES),
                            missing=int(offline.isna().sum().sum()), count90=int(row.count_90),
                            origin_price=float(row.price), max_delta=0., forecasts=reply["forecasts"])
                for item in case["forecasts"]:
                    h = item["days"]
                    if item["target_date"] != (day+timedelta(days=h)).isoformat():
                        raise ValueError("Unexpected target date")
                    actual = row[f"target_{h}d"]
                    item["actual"] = None if pd.isna(actual) else float(actual)
                    for kind in OBJECTIVES:
                        offline_price = expected[h,kind][idx]
                        np.testing.assert_allclose(item[kind], offline_price, rtol=0, atol=.01)
                        case["max_delta"] = max(case["max_delta"], float(abs(item[kind]-offline_price)))
                report["cases"].append(case)
        with output.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print({k:v for k,v in report.items() if k != "cases"})
        print([(c["market"], c["max_delta"], c["missing"]) for c in report["cases"]])
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("pin")
    parser.add_argument("database", type=Path)
    parser.add_argument("frame", type=Path)
    parser.add_argument("output", type=Path)
    asyncio.run(verify(**vars(parser.parse_args())))
