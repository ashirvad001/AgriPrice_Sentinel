"""Bounded data.gov.in ingestion. An async service for manual or future worker use."""
import argparse
import asyncio
from collections import Counter
from datetime import date
from email.utils import parsedate_to_datetime
import json
import time

import httpx

from app.database import AsyncSessionLocal, init_db
from app.market_data import canonical, freshness, observation, LIVE
from app.repositories.market_repository import save_batch

URL = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"


class FeedUnavailable(Exception):
    """Only sanitized status information may cross this boundary."""


def delay(header, attempt):
    try:
        seconds = float(header)
    except (TypeError, ValueError):
        try:
            seconds = parsedate_to_datetime(header).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            seconds = 2 ** attempt
    if seconds > 15:
        raise FeedUnavailable("HTTP 429 or service backoff exceeds the 15-second retry budget")
    return max(1, seconds)


async def page(client, params, retries=2):
    for attempt in range(retries + 1):
        wait = 2 ** attempt
        try:
            response = await client.get(URL, params=params, follow_redirects=False, timeout=httpx.Timeout(15, connect=5))
        except httpx.RequestError as exc:
            failure = type(exc).__name__
            if isinstance(exc, httpx.ConnectError):
                failure += " (DNS, TLS or connection failure)"
        else:
            status = response.status_code
            if status == 200:
                try:
                    payload = response.json()
                except ValueError:
                    raise FeedUnavailable("HTTP 200 with non-JSON response") from None
                if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
                    raise FeedUnavailable("HTTP 200 without records array")
                if payload.get("status") and str(payload["status"]).lower() not in ("ok", "success", "200"):
                    raise FeedUnavailable("HTTP 200 with service error")
                return payload
            failure = f"HTTP {status}"
            if status not in (408, 429, 500, 502, 503, 504):
                raise FeedUnavailable(failure)
            if "retry-after" in response.headers and attempt < retries:
                wait = delay(response.headers["retry-after"], attempt)
        if attempt == retries:
            raise FeedUnavailable(failure)
        await asyncio.sleep(wait)


async def ingest(client, db, key, *, crop=None, state=None, mandi=None, since=None,
                 limit=100, max_pages=3, offset=0, retries=2):
    if not key or not key.strip():
        raise FeedUnavailable("DATAGOV_API_KEY unavailable")
    if not (1 <= limit <= 1000 and 1 <= max_pages <= 50 and offset >= 0 and 0 <= retries <= 3):
        raise ValueError("Invalid retrieval bounds")
    params = {"api-key": key.strip(), "format": "json", "limit": limit}
    filters = {"commodity": crop, "state": state, "market": mandi}
    params.update({f"filters[{k}]": v for k, v in filters.items() if v})
    stats = Counter(inserted=0, updated=0, rejected=0, skipped=0, retrieved=0, pages=0)
    latest = None
    previous = None
    complete = False
    for _ in range(max_pages):
        payload = await page(client, dict(params, offset=offset), retries)
        rows = payload["records"]
        if len(rows) > limit:
            raise FeedUnavailable("Response exceeded requested page size")
        if previous is not None and rows and rows == previous:
            raise FeedUnavailable("Feed repeated an entire page at a new offset")
        previous = rows
        stats["pages"] += 1
        stats["retrieved"] += len(rows)
        accepted = []
        for raw in rows:
            try:
                record = observation(raw, LIVE)
            except ValueError:
                stats["rejected"] += 1
                continue
            if any(v and record[k] != canonical(v) for k, v in
                   (("crop", crop), ("state", state), ("market", mandi))):
                stats["rejected"] += 1
                continue
            if since and record["fetch_date"] < since:
                stats["skipped"] += 1
                continue
            accepted.append(record)
            latest = max(latest or record["fetch_date"], record["fetch_date"])
        for i in range(0, len(accepted), 500):
            stats.update(await save_batch(db, accepted[i:i + 500]))
        offset += len(rows)
        total = str(payload.get("total", ""))
        if not rows or (offset >= int(total) if total.isdigit() else len(rows) < limit):
            complete = True
            break
    # A network failure on any page leaves the transaction uncommitted.
    await db.commit()
    return dict(stats, complete=complete, next_offset=None if complete else offset,
                last_observation=latest, freshness=freshness(latest))


async def run_scraper(**options):
    from app.config import get_settings
    import logging
    # httpx INFO logs the full request URL, including the provider's query credential.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    await init_db()
    async with AsyncSessionLocal() as db, httpx.AsyncClient() as client:
        return await ingest(client, db, get_settings().DATAGOV_API_KEY, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("crop", "state", "mandi"):
        parser.add_argument("--" + field)
    parser.add_argument("--since", type=date.fromisoformat)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-pages", type=int, default=3)
    parser.add_argument("--retries", type=int, default=2)
    try:
        print(json.dumps(asyncio.run(run_scraper(**vars(parser.parse_args()))), default=str))
    except FeedUnavailable as exc:
        raise SystemExit(f"Market feed unavailable: {exc}") from None


if __name__ == "__main__":
    main()
