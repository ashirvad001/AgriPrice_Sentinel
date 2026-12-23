"""Validate an operator-supplied official CSV/Parquet export. Default to a read-only dry run."""
import argparse
import asyncio
from collections import Counter
from contextlib import closing
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

import pyarrow.parquet as pq

from app.database import AsyncSessionLocal, init_db
from app.market_data import UNIT, observation, parse_day
from app.repositories.market_repository import MANUAL_PREFIX, save_batch

SOURCES = ("data.gov.in", "agmarknet.gov.in", "enam.gov.in")
LIMIT = 100_000


def headers(names):
    keys = ["_".join(n.strip().casefold().split()) for n in names]
    if not all(keys) or len(set(keys)) != len(keys) or len(keys) > 80:
        raise ValueError("Invalid or duplicate columns")
    return keys


def records(path):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, strict=True)
            keys = headers(next(reader, []))
            for values in reader:
                if values:
                    yield dict(zip(keys, values, strict=True))
    elif path.suffix.lower() == ".parquet":
        with pq.ParquetFile(path) as f:
            names = f.schema_arrow.names
            keys = headers(names)
            for batch in f.iter_batches(batch_size=250, use_threads=False):
                for row in batch.to_pylist():
                    yield {k:row[n] for k,n in zip(keys,names)}
    else:
        raise ValueError("Expected .csv or .parquet")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(raw, source, unit, provenance):
    if source not in SOURCES or unit not in (None, UNIT):
        raise ValueError("Supply an official origin and supported unit")
    if "source" in raw and str(raw["source"]).strip().casefold() != source:
        raise ValueError("Conflicting source")
    units = [raw[k] for k in ("unit", "price_unit", "units") if k in raw]
    if (not units and not unit) or any(v not in (UNIT,"Rs./quintal","Rs/Quintal") for v in units):
        raise ValueError("Missing or unsupported price unit")
    if "arrival_date" in raw and "date" in raw and parse_day(raw["date"]) != parse_day(raw["arrival_date"]):
        raise ValueError("Conflicting dates")
    item = observation(raw, MANUAL_PREFIX+source)
    code = raw.get("commodity_code")
    if code not in (None, ""):
        try:
            value = float(code)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Invalid commodity code") from None
        if isinstance(code, bool) or not value.is_integer() or not 0 < value <= 2**24:
            raise ValueError("Invalid commodity code")
        item["raw_data"]["commodity_code"] = int(value)
    else:
        item["raw_data"]["commodity_code"] = None
    item["raw_data"].update(provenance, declared_source=source, verification="manual_unverified")
    return item


async def import_file(db, path, source, *, unit=None, apply=False):
    """Require a clean session. Commit only after every row and the file fingerprint pass."""
    if path.stat().st_size > 64*1024**2:
        raise ValueError("Split exports larger than 64 MiB")
    metadata = dict(file_sha256=sha256(path), imported_utc=datetime.now(timezone.utc).isoformat(),
                    file_format=path.suffix.lower().lstrip("."))
    stats = Counter(scanned=0, inserted=0, skipped=0, rejected=0, updated=0)
    with closing(sqlite3.connect("")) as temp:
        temp.execute("CREATE TABLE seen(series TEXT,day TEXT,source TEXT,lo REAL,modal REAL,hi REAL,PRIMARY KEY(series,day))")
        async with db.begin():
            batch = []
            for i, raw in enumerate(records(path), 1):
                if i > LIMIT:
                    raise ValueError("Split exports above 100000 rows")
                try:
                    item = validate(raw, source, unit, metadata)
                except ValueError as exc:
                    raise ValueError(f"Observation {i}: {exc}") from None
                stats["scanned"] += 1
                batch.append(item)
                if len(batch) == 250:
                    stats.update(await save_batch(db, batch, dry_run=not apply, seen=temp))
                    batch.clear()
            stats.update(await save_batch(db, batch, dry_run=not apply, seen=temp))
            if not stats["scanned"] or stats["rejected"] or stats["updated"]:
                raise ValueError("Empty export or conflicting historical prices")
            if sha256(path) != metadata["file_sha256"]:
                raise ValueError("File changed during import")
    return dict(stats, source=MANUAL_PREFIX+source, sha256=metadata["file_sha256"], dry_run=not apply)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--unit", choices=[UNIT], help="Explicit declaration for a file without a unit column")
    parser.add_argument("--apply", action="store_true", help="Commit this validated export to DATABASE_URL")
    args = parser.parse_args()
    await init_db()
    async with AsyncSessionLocal() as db:
        print(json.dumps(await import_file(db, **vars(args))))


if __name__ == "__main__":
    asyncio.run(main())
