"""Build causal examples from genuine daily data, scoped to the full Phase 3 identity.

Use python -m scripts.build_targets OUTPUT. Existing data is never overwritten.
By default only development dates are materialized. Holdout evaluation is separate.
"""
import argparse
from datetime import date, timedelta
from pathlib import Path

import duckdb

from app.services.xgb import HORIZONS, LAGS

RAW = Path(__file__).resolve().parents[1] / "data/raw"
KEY = "State, District, Commodity, Market, Variety, Grade"
TRAIN, VALID, TEST, END = map(date.fromisoformat,
    ("2005-01-01", "2020-10-20", "2023-04-26", "2026-04-21"))  # exclusive end
PARTITIONS = {"train": (TRAIN, VALID), "validation": (VALID, TEST), "retrospective": (TEST, END)}


def observed(con, files, start, end):
    # Conflicting duplicates cannot be resolved by averaging different quotes.
    con.read_parquet([str(f) for f in files], union_by_name=True).create_view("archive", replace=True)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE obs AS
        WITH valid AS (
            SELECT State, District, Commodity, Market, coalesce(Variety,'') Variety,
                   coalesce(Grade,'') Grade, try_cast(Arrival_Date AS DATE) AS day,
                   Commodity_Code, Modal_Price, Min_Price, Max_Price
            FROM archive
            WHERE day >= ? AND day < ? AND Min_Price > 0
              AND Modal_Price BETWEEN Min_Price AND Max_Price AND isfinite(Max_Price)
              AND Commodity_Code > 0 AND Commodity <> '' AND Market <> ''
              AND State <> '' AND District <> ''
        )
        SELECT {KEY}, day, min(Commodity_Code) Commodity_Code, min(Modal_Price) price
        FROM valid GROUP BY {KEY}, day
        HAVING min(Modal_Price)=max(Modal_Price) AND min(Commodity_Code)=max(Commodity_Code)
             AND min(Min_Price)=max(Min_Price) AND min(Max_Price)=max(Max_Price)
    """, [start, end])


def examples(con, start, end, boundary, stride=1):
    """Origin sampling is independent of future availability. Boundary is exclusive."""
    if not start < end <= boundary or stride < 1:
        raise ValueError("Invalid split")
    joins = " AND ".join(f"o.{k}=b.{k}" for k in KEY.split(", "))
    columns = [f"max(b.price) FILTER (o.day-b.day={k})::FLOAT AS modal_price_lag_{k}" for k in LAGS]
    for w in (7, 30):
        for name, fn in (("mean", "avg"), ("std", "stddev_samp"), ("min", "min"), ("max", "max")):
            columns.append(f"{fn}(b.price) FILTER (o.day-b.day BETWEEN 0 AND {w-1})::FLOAT "
                           f"AS modal_price_roll_{name}_{w}")
    for h in HORIZONS:
        # Exact date match. An absent trading day has no label.
        at = f"b.day=o.day+{h} AND b.day<DATE '{boundary}'"
        columns.extend([f"max(b.price) FILTER ({at}) AS target_{h}d",
                        f"max(b.day) FILTER ({at}) AS target_date_{h}d"])
    return con.sql(f"""
        WITH origins AS (
            SELECT *, median(price) OVER (PARTITION BY Commodity, day) AS comm_day,
                      median(price) OVER (PARTITION BY Market, day) AS market_day
            FROM obs WHERE day>=DATE '{start}' AND day<DATE '{end}'
              AND (day-DATE '2005-01-01') % {int(stride)} = 0
        )
        SELECT o.* EXCLUDE (day, price), o.day AS Arrival_Date, o.price::FLOAT AS Modal_Price,
               {', '.join(columns)}
        FROM origins o JOIN obs b ON {joins} AND o.Commodity_Code=b.Commodity_Code
          AND b.day BETWEEN o.day-120 AND o.day+90
        GROUP BY ALL
        HAVING min(b.day)<=o.day-90
           AND count(*) FILTER (o.day-b.day BETWEEN 0 AND 29)>=2
    """)


def batches(con, split, stride=17):
    start, boundary = PARTITIONS[split]
    while start < boundary:
        end = min(start + timedelta(days=92), boundary)
        first = start - timedelta(days=120)
        last = min(end + timedelta(days=90), boundary)
        files = [RAW / f"{year}.parquet" for year in range(first.year, last.year+1)]
        observed(con, files, first, last)
        yield examples(con, start, end, boundary, stride)
        start = end


def eligible(frame, split, h):
    if h not in HORIZONS:
        raise ValueError("Unknown horizon")
    lo, hi = PARTITIONS[split]
    origin = frame.Arrival_Date
    target = frame[f"target_date_{h}d"]
    return ((origin >= str(lo)) & (origin < str(hi)) & (target < str(hi))
            & (target == origin + timedelta(days=h)) & (frame[f"target_{h}d"] > 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=17)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with duckdb.connect(config={"threads": 3, "memory_limit": "2GB"}) as connection:
        for split in ("train", "validation"):
            for i, batch in enumerate(batches(connection, split, args.stride)):
                batch.write_parquet(str(args.output / f"{split}-{i:03}.parquet"))
