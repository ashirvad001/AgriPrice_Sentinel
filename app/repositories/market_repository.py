"""Shared market reads and atomic SQLite/PostgreSQL writes."""
from collections import Counter

from sqlalchemy import select, tuple_, or_
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.database import RawPrice
from app.market_data import IDENTITY, PRICES, LIVE, canonical, today

MANUAL_PREFIX = "manual-unverified:"


def exclude_manual(model):
    return ~model.source.startswith(MANUAL_PREFIX)


class AmbiguousMarket(ValueError):
    pass


def matched(crop=None, market=None, *, state=None, district=None, variety=None, grade=None,
            series_id=None, include_manual=True):
    filters = [RawPrice.fetch_date <= today()]
    if not include_manual:
        filters.append(exclude_manual(RawPrice))
    for key, value in (("crop", crop), ("market", market), ("state", state), ("district", district),
                       ("variety", variety), ("grade", grade)):
        if value is not None:
            filters.append(getattr(RawPrice, key) == canonical(value))
    if series_id is not None:
        filters.append(RawPrice.series_id == series_id)
    return filters


async def resolve_series(db, crop, market, **scope):
    stmt = select(RawPrice.series_id).where(*matched(crop, market, **scope)).distinct().limit(2)
    choices = (await db.execute(stmt)).scalars().all()
    if len(choices) > 1:
        raise AmbiguousMarket("Multiple locations or varieties match. Select a series from /api/v1/markets.")
    return choices[0] if choices else None


def display(row, key):
    raw = row.raw_data
    if isinstance(raw, dict):
        aliases = {"crop": ("commodity", "crop"), "market": ("market", "market_name", "mandi")}
        for alias in aliases.get(key, (key,)):
            val = raw.get(alias)
            if isinstance(val, str) and canonical(val) == getattr(row, key):
                return val.strip()
    return getattr(row, key)


async def save_batch(db, records, *, dry_run=False, seen=None):
    """One writer per import for exact accounting. SQL constraints protect concurrent writers."""
    stats = Counter()
    if not records:
        return stats
    if len(records) > 500:
        raise ValueError("Batch size must be at most 500")
    def prices(r):
        return tuple(r[k] for k in PRICES)

    keys = [(r["series_id"], r["fetch_date"]) for r in records]
    current = {}
    for start in range(0, len(keys), 400):
        rows = (await db.execute(select(RawPrice).where(
            tuple_(RawPrice.series_id, RawPrice.fetch_date).in_(keys[start:start + 400])
        ).execution_options(populate_existing=True))).scalars()
        for row in rows:
            current[row.series_id, row.fetch_date] = (row.source, tuple(getattr(row, k) for k in PRICES))
    pending = {}
    for key, item in zip(keys, records):
        if seen is not None:
            prev = seen.execute("SELECT source, lo, modal, hi FROM seen WHERE series=? AND day=?",
                                (key[0], str(key[1]))).fetchone()
            if prev:
                current[key] = (prev[0], prev[1:])
        prior = current.get(key)
        if prior:
            if prior[1] == prices(item) and (prior[0] == item["source"] or item["source"] != LIVE):
                stats["skipped"] += 1
                continue
            if item["source"] != LIVE:
                # Never overwrite a live correction or silently merge contradictory archives.
                stats["skipped" if prior[0] == LIVE else "rejected"] += 1
                continue
            stats["updated"] += 1
        else:
            stats["inserted"] += 1
        current[key] = item["source"], prices(item)
        pending[key] = item
        if seen is not None:
            seen.execute("INSERT OR REPLACE INTO seen VALUES (?,?,?,?,?,?)",
                         (key[0], str(key[1]), item["source"], *prices(item)))
    if dry_run or not pending:
        return stats
    dialect = db.get_bind().dialect.name
    insert = {"sqlite": sqlite_insert, "postgresql": pg_insert}[dialect](RawPrice.__table__)
    changed = {k: getattr(insert.excluded, k) for k in (*PRICES, "source", "raw_data")}
    stmt = insert.on_conflict_do_update(
        index_elements=list(IDENTITY), set_=changed,
        where=(insert.excluded.source == LIVE) & or_(*[
            getattr(RawPrice, k) != getattr(insert.excluded, k) for k in (*PRICES, "source")
        ]))
    await db.execute(stmt, list(pending.values()))
    return stats
