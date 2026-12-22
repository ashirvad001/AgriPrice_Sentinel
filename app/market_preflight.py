"""Read-only checks shared by the preflight CLI and the online Alembic upgrade."""
from collections import Counter
import sqlite3
import tempfile
from pathlib import Path

import sqlalchemy as sa

from app.market_data import legacy_row, IDENTITY


def batches(conn):
    last = None
    while True:
        sql = "SELECT id, crop, state, fetch_date, raw_data FROM raw_prices"
        if last is not None:
            sql += " WHERE id > :last"
        rows = conn.execute(sa.text(sql + " ORDER BY id LIMIT 500"), {"last": last}).mappings().all()
        if not rows:
            return
        yield rows
        last = rows[-1]["id"]


def inspect_prices(conn):
    schema = sa.inspect(conn)
    if not schema.has_table("raw_prices"):
        return {"schema": "new", "conflicts": 0}
    if "series_id" in {c["name"] for c in schema.get_columns("raw_prices")}:
        ok = any(tuple(u["column_names"]) == IDENTITY for u in schema.get_unique_constraints("raw_prices"))
        return {"schema": "current" if ok else "partial", "conflicts": int(not ok)}
    problems, samples, count = Counter(), [], 0
    # Bound memory even for large upgrades. No writes to the source DB.
    with tempfile.TemporaryDirectory() as tmp:
        seen = sqlite3.connect(Path(tmp) / "keys.sqlite")
        try:
            seen.execute("CREATE TABLE seen (k TEXT PRIMARY KEY, row_id INTEGER)")
            for batch in batches(conn):
                for row in batch:
                    count += 1
                    try:
                        data = legacy_row(row)
                        key = data["series_id"] + data["fetch_date"].isoformat()
                        seen.execute("INSERT INTO seen VALUES (?,?)", (key, row["id"]))
                        continue
                    except sqlite3.IntegrityError:
                        reason = "duplicate identity"
                        first = seen.execute("SELECT row_id FROM seen WHERE k=?", (key,)).fetchone()[0]
                    except (ValueError, TypeError, OverflowError):
                        reason, first = "invalid or conflicting fields", None
                    problems[reason] += 1
                    if len(samples) < 20:
                        samples.append({"id": row["id"], "reason": reason, "other_id": first})
        finally:
            seen.close()
    return {"schema": "legacy", "rows": count, "conflicts": sum(problems.values()),
            "counts": dict(problems), "samples": samples}
