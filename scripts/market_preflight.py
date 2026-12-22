"""Run with python -m scripts.market_preflight [--backup NEW_PATH]."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sqlite3
from contextlib import closing

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import get_settings
from app.market_preflight import inspect_prices


def sqlite_check(path, backup=None):
    path = Path(path).resolve(strict=True)
    uri = path.as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as source:
        if backup:
            backup = Path(backup)
            with backup.open("xb"):
                pass
            with closing(sqlite3.connect(backup)) as target:
                source.backup(target)
                if target.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                    raise RuntimeError("Backup integrity check failed")
            with backup.open("rb") as file:
                print("Verified SQLite snapshot SHA256", hashlib.file_digest(file, "sha256").hexdigest())
        engine = sa.create_engine("sqlite://", creator=lambda: source)
        with engine.connect() as conn:
            conn.exec_driver_sql("BEGIN")
            return inspect_prices(conn)


async def check(args):
    url = sa.engine.make_url(get_settings().DATABASE_URL)
    if url.get_backend_name() == "sqlite":
        return sqlite_check(url.database, args.backup)
    if args.backup:
        raise SystemExit("Use pg_dump and verify a separate restore for PostgreSQL.")
    engine = create_async_engine(url)
    try:
        async with engine.connect() as conn:
            await conn.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            return await conn.run_sync(inspect_prices)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup")
    report = asyncio.run(check(parser.parse_args()))
    print(json.dumps(report))
    raise SystemExit(2 if report["conflicts"] else 0)
