"""Stream the original annual Agmarknet files. Never train or fill missing days."""
import argparse
import asyncio
from collections import Counter
from contextlib import closing
from datetime import date
import hashlib
import json
from pathlib import Path
import sqlite3

import duckdb

from app.database import AsyncSessionLocal, init_db
from app.market_data import canonical, observation, HISTORY
from app.repositories.market_repository import save_batch

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ("Commodity", "State", "District", "Market", "Variety", "Grade")


def stream(path, start, end, *, crops, states, mandis, series, after, batch_size):
    """One physical file in row order, predicate pushdown and bounded Arrow batches."""
    with duckdb.connect(config={"threads": 1, "memory_limit": "384MB",
                                "preserve_insertion_order": True}) as con:
        names = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]).fetchall()
        fields = {r[0].lower() for r in names}
        if not {"commodity", "state", "district", "market", "arrival_date",
                "min_price", "max_price", "modal_price"}.issubset(fields):
            raise ValueError("Missing required observation columns")
        conditions = ["file_row_number > ?", "(day BETWEEN ? AND ? OR day IS NULL)"]
        params = [str(path), after, start, end]

        def key(col):
            if col.lower() not in fields:
                return "''"
            return f"lower(trim(regexp_replace(coalesce({col}, ''), '\\s+', ' ', 'g')))"

        for col, values in zip(("Commodity", "State", "Market"), (crops, states, mandis)):
            if values:
                conditions.append(key(col) + " IN (SELECT unnest(?))")
                params.append([canonical(v) for v in values])
        if series:
            clauses = []
            for values in series:
                if len(values) != 6:
                    raise ValueError("Expected crop, state, district, market, variety and grade")
                clauses.append("(" + " AND ".join(key(c) + " = ?" for c in COLUMNS) + ")")
                params.extend(canonical(v) for v in values)
            conditions.append("(" + " OR ".join(clauses) + ")")
        query = """WITH raw AS (
            SELECT *, try_cast(Arrival_Date AS DATE) AS day
            FROM read_parquet(?, file_row_number=true)
        ) SELECT * EXCLUDE(day) FROM raw WHERE """ + " AND ".join(conditions)
        reader = con.execute(query, params).to_arrow_reader(batch_size)
        for chunk in reader:
            rows = chunk.to_pylist()
            if rows:
                yield rows


async def import_history(db, folder, start, end, *, crops=(), states=(), mandis=(), series=(),
                         batch_size=250, checkpoint=None, dry_run=False, max_batches=None):
    if not 1 <= batch_size <= 500 or start > end:
        raise ValueError("Invalid batch size or date range")
    # Annual files overlap at year boundaries. Never select on filename alone.
    paths = sorted(Path(folder).glob("[0-9][0-9][0-9][0-9].parquet"))
    if not paths:
        raise ValueError("No original annual Parquet files found")
    fingerprint = hashlib.sha256(json.dumps([
        db.get_bind().url.render_as_string(hide_password=True), start, end, crops, states, mandis, series,
        [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    ], default=str).encode()).hexdigest()
    offsets = {}
    if checkpoint and checkpoint.exists() and not dry_run:
        saved = json.loads(checkpoint.read_text())
        if saved["signature"] != fingerprint:
            raise ValueError("Source, target or filters changed. Use a new checkpoint.")
        offsets = saved["offsets"]
    stats = Counter(inserted=0, updated=0, rejected=0, skipped=0, scanned=0, batches=0)
    # A disk-backed temporary index gives the dry run the same duplicate accounting
    # as a real import without any writes, sequence increments or DDL on the target.
    with closing(sqlite3.connect("")) as temp:
        temp.execute("CREATE TABLE seen(series TEXT,day TEXT,source TEXT,lo REAL,modal REAL,hi REAL,PRIMARY KEY(series,day))")
        for path in paths:
            cursor = offsets.get(path.name, -1)
            if cursor is None:
                continue
            for rows in stream(path, start, end, crops=crops, states=states, mandis=mandis,
                               series=series, after=cursor, batch_size=batch_size):
                accepted = []
                for raw in rows:
                    if raw["file_row_number"] <= cursor:
                        raise RuntimeError("Parquet scan returned unordered rows")
                    cursor = raw.pop("file_row_number")
                    stats["scanned"] += 1
                    try:
                        record = observation(raw, HISTORY, filename=path.name)
                    except ValueError:
                        stats["rejected"] += 1
                        continue
                    if start <= record["fetch_date"] <= end:
                        accepted.append(record)
                    else:
                        stats["skipped"] += 1
                stats.update(await save_batch(db, accepted, dry_run=dry_run, seen=temp if dry_run else None))
                if not dry_run:
                    await db.commit()
                stats["batches"] += 1
                offsets[path.name] = cursor
                if checkpoint and not dry_run:
                    # Commit before checkpoint. A crash between these steps replays idempotently.
                    write_checkpoint(checkpoint, fingerprint, offsets)
                if max_batches and stats["batches"] >= max_batches:
                    return dict(stats, complete=False, dry_run=dry_run)
            offsets[path.name] = None
            if checkpoint and not dry_run:
                write_checkpoint(checkpoint, fingerprint, offsets)
    return dict(stats, complete=True, dry_run=dry_run)


def write_checkpoint(path, signature, offsets):
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_text(json.dumps({"signature": signature, "offsets": offsets}))
    pending.replace(path)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--pilot", action="store_true")
    for name in ("crop", "state", "mandi"):
        parser.add_argument("--" + name, action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    pilot = json.loads((ROOT / "config/market_pilot.json").read_text()) if args.pilot else {}
    if not pilot and not (args.start and args.end):
        parser.error("Specify --pilot or an explicit --start and --end")
    await init_db()
    async with AsyncSessionLocal() as db:
        result = await import_history(db, args.folder,
            args.start or date.fromisoformat(pilot["start"]), args.end or date.fromisoformat(pilot["end"]),
            crops=args.crop, states=args.state, mandis=args.mandi, series=pilot.get("series", []),
            batch_size=args.batch_size, checkpoint=args.checkpoint, dry_run=args.dry_run,
            max_batches=args.max_batches)
    print(json.dumps(result))


if __name__ == "__main__":
    asyncio.run(main())
