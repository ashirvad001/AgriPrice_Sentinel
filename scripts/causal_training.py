"""Shared development loader for XGBoost selection and candidate fits."""
import json
from datetime import date
from functools import lru_cache
import os
from pathlib import Path

import duckdb

from app.services.xgb import HORIZONS, features, ordered
from scripts.build_targets import TEST, VALID
from scripts.package_xgboost import ARCHIVE, references

# A fixed warm-up ensures that even the earliest fit row has no future entity statistics.
WARMUP_END = "2010-01-01"


@lru_cache(maxsize=1)
def training_references():
    with duckdb.connect(config={"memory_limit": "1GB"}) as con:
        return json.loads(references(con, ARCHIVE, WARMUP_END))


CHECKS = []


def development_bounds(start, end):
    """Shared date fence for both frozen-contract and calendar-only fits."""
    start, end = date.fromisoformat(str(start)[:10]), date.fromisoformat(str(end)[:10])
    start = max(start, date.fromisoformat(WARMUP_END))
    if not start < end <= TEST:
        raise ValueError("Selection can only access development periods")
    return start, end


def query_data(con, start, end, target, max_rows):
    h = {f"target_{n}d": n for n in HORIZONS}[target]
    start, end = development_bounds(start, end)
    folder = Path(os.environ["XGB_DEVELOPMENT_DATA"])
    files = sorted(folder.glob("train-*.parquet"))
    if end > VALID:
        files += sorted(folder.glob("validation-*.parquet"))
    refs = training_references()
    con.read_parquet([str(p) for p in files]).create_view("development", replace=True)
    df = con.execute(f"""
        SELECT * EXCLUDE (target_30d, target_60d, target_90d,
                          target_date_30d, target_date_60d, target_date_90d), {target}, target_date_{h}d
        FROM development WHERE Arrival_Date >= ? AND Arrival_Date < ?
          AND target_date_{h}d = Arrival_Date + {h} AND target_date_{h}d < ?
          AND {target}>0 AND Commodity IN ? AND Market IN ?
        ORDER BY hash(Commodity, Market, State, District, Variety, Grade, Arrival_Date, 42),
                 Commodity, Market, State, District, Variety, Grade, Arrival_Date
        LIMIT ?
    """, [start, end, end, list(refs["Commodity"]), list(refs["Market"]), max_rows]).df()
    if df.empty:
        raise ValueError("No eligible development examples")
    dates = df.pop(f"target_date_{h}d")
    valid = (dates < str(end)) & ((dates - df.Arrival_Date).dt.days == h)
    CHECKS.append(dict(check=f"{h}d target dates in [{start}, {end})", passed=bool(valid.all()),
                       n=len(df), last_target=str(dates.max())))
    if not valid.all():
        raise ValueError("Target split violation")
    result = features(df.drop(columns=target), refs)
    ordered(result, "E")
    result[target] = df[target]
    return result


def candidate_dir(kind):
    path = Path("data/models/candidates") / kind
    path.mkdir(parents=True, exist_ok=False)
    (path / "references.json").write_text(json.dumps(training_references(), sort_keys=True))
    return str(path)
