"""Optional bounded CSV export. Use scripts.scraper for transactional DB ingestion."""
import argparse
import asyncio
import csv
import logging
from pathlib import Path

import httpx

from app.config import get_settings
from app.market_data import LIVE, observation
from scripts.scraper import FeedUnavailable, page


async def export(output, max_pages):
    key = get_settings().DATAGOV_API_KEY
    if not key:
        raise FeedUnavailable("DATAGOV_API_KEY unavailable")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    fields = ["date", "state", "district", "mandi", "commodity", "variety", "grade",
              "min_price", "max_price", "modal_price", "arrival_quantity"]
    results = {}
    async with httpx.AsyncClient() as client:
        for n in range(max_pages):
            payload = await page(client, {"api-key": key, "format": "json", "limit": 100, "offset": n * 100})
            for raw in payload["records"]:
                try:
                    row = observation(raw, LIVE)
                except ValueError:
                    continue
                results[row["series_id"], row["fetch_date"]] = {
                    **row["raw_data"], "date": row["fetch_date"],
                    "arrival_quantity": raw.get("arrival_quantity", raw.get("arrivals")),
                }
            if len(payload["records"]) < 100:
                break
    if not results:
        raise FeedUnavailable("No validated observations")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results.values())
    print(f"Exported {len(results)} observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/mandi_prices.csv"))
    parser.add_argument("--max-pages", type=int, choices=range(1, 51), default=3)
    args = parser.parse_args()
    try:
        asyncio.run(export(args.output, args.max_pages))
    except FeedUnavailable as exc:
        raise SystemExit(str(exc)) from None
