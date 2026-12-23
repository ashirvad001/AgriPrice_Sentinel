"""Canonical Agmarknet observations. No DB, credentials or model dependencies."""
import hashlib
import json
import math
from datetime import date, datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))
FIELDS = ("crop", "state", "district", "market", "variety", "grade")
IDENTITY = (*FIELDS, "fetch_date")
PRICES = ("min_price", "modal_price", "max_price")
HISTORY = "agmarknet-parquet"
LIVE = "data.gov.in"
UNIT = "INR/quintal"


def today():
    return datetime.now(IST).date()


def freshness(last, as_of=None):
    if last is None:
        return "unavailable"
    age = ((as_of or today()) - last).days
    if age < 0:
        return "invalid"
    return "today" if age == 0 else "recent" if age <= 14 else "stale"


def label(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("invalid identifier")
    return " ".join(value.split())


def canonical(value):
    # Preserve punctuation and APMC/mandi suffixes. They can distinguish markets.
    return label(value).casefold()


def parse_day(value):
    if isinstance(value, datetime):
        value = value.date()
    if not isinstance(value, date):
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
            try:
                value = datetime.strptime(str(value).strip(), fmt).date()
                break
            except ValueError:
                continue
        else:
            raise ValueError("invalid date")
    if value < date(1900, 1, 1) or value > today():
        raise ValueError("out-of-range date")
    return value


def make_series(values):
    return hashlib.sha256(json.dumps(list(values), ensure_ascii=False).encode()).hexdigest()


def observation_names(raw):
    """Apply identical six-part identity rules to ingestion and archive dictionaries."""
    names = {}
    for key in FIELDS:
        aliases = {"crop": ("commodity", "crop"), "market": ("market", "market_name", "mandi")}.get(key, (key,))
        values = [label(raw.get(k)) for k in aliases if raw.get(k) is not None]
        values = [v for v in values if v]
        if len({canonical(v) for v in values}) > 1:
            raise ValueError("conflicting " + key)
        value = values[0] if values else ""
        if canonical(value) in ("", "null", "n/a", "na", "unknown", "none", "nan", "-"):
            if key not in ("variety", "grade"):
                raise ValueError("missing " + key)
            value = ""
        if len(canonical(value)) > (100 if key in ("crop", "state") else 200) or "\x00" in value:
            raise ValueError("invalid " + key)
        names[key] = value
    return names


def observation(record, source, *, filename=None):
    if not isinstance(record, dict):
        raise ValueError("invalid record")
    raw = {str(k).strip().lower(): v for k, v in record.items()}
    for flag in ("is_interpolated", "interpolated", "synthetic", "is_synthetic", "is_imputed", "imputed"):
        if flag in raw and str(raw[flag]).lower() not in ("false", "0", "0.0"):
            raise ValueError("unobserved price")
    if any(word in str(raw.get("source", "")).lower() for word in ("synthetic", "demo", "imputed", "interpolated")):
        raise ValueError("unobserved price")
    if raw.get("unit", UNIT) not in (UNIT, "Rs./quintal", "Rs/Quintal"):
        raise ValueError("unexpected units")
    names = observation_names(raw)
    day = parse_day(raw.get("arrival_date", raw.get("date")))
    try:
        prices = {k: float(raw[k]) for k in PRICES if not isinstance(raw.get(k), bool)}
        if not all(math.isfinite(p) for p in prices.values()) or not (
            0 < prices["min_price"] <= prices["modal_price"] <= prices["max_price"]
        ):
            raise ValueError
    except (KeyError, ValueError, TypeError, OverflowError):
        raise ValueError("invalid prices") from None
    keys = {k: canonical(v) for k, v in names.items()}
    payload = {**names, **prices, "commodity": names["crop"], "market_name": names["market"],
               "mandi": names["market"], "arrival_date": day.isoformat(), "unit": UNIT,
               "commodity_code": raw.get("commodity_code"), "source": source}
    if filename:
        payload["source_file"] = filename
    for key in ("arrivals_tonnes", "rainfall_mm", "max_temp", "min_temp", "freight_index", "futures_price", "msp"):
        if raw.get(key) is not None:
            try:
                value = float(raw[key])
                if math.isfinite(value):
                    payload[key] = value
            except (ValueError, TypeError):
                pass
    return {**keys, **prices, "fetch_date": day, "series_id": make_series(keys.values()),
            "source": source, "raw_data": payload}


def legacy_row(row):
    raw = row["raw_data"]
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError("invalid legacy JSON")
    data = {str(k).lower(): v for k, v in raw.items()}
    for name in ("crop", "state"):
        if name in data and canonical(data[name]) != canonical(row[name]):
            raise ValueError("legacy identity mismatch")
        data[name] = row[name]
    data.setdefault("arrival_date", data.get("date", row["fetch_date"]))
    result = observation(data, "legacy")
    if result["fetch_date"] != parse_day(row["fetch_date"]):
        raise ValueError("legacy date mismatch")
    # Keep the original payload byte-for-byte where the DB representation permits it.
    result.pop("raw_data")
    return result
