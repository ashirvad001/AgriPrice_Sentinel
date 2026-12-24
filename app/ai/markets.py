"""Resolve canonical series without fuzzy matches or model-supplied identifiers."""
import re
from datetime import timedelta
from decimal import Decimal

from sqlalchemy import func, select

from app.database import RawPrice
from app.market_data import HISTORY, LIVE, today
from app.ml.scenarios import money
from app.repositories.market_repository import matched
from app.services import decision_service as service
from app.services.point_candidate import LOOKBACK
from .grounding import CROPS, CURRENT, MARKETS, mentioned, normal, tr
from .schemas import Card, Datum, Point, Selection

NAMES = ("crop", "mandi", "state", "district", "variety", "grade")


class Need(Exception):
    def __init__(self, reason, card=None):
        self.reason, self.card = reason, card


def identity(m):
    return " · ".join(v for v in (m.crop, m.mandi, m.district, m.state, m.variety, m.grade) if v)


def field(label, value):
    return Datum(label=label, value=str(value))


def rupees(value):
    return f"₹{value:,.2f}"


def price(value):
    return rupees(value) + "/q"


def card(kind, title, m, **kwargs):
    return Card(kind=kind, title=title, identity=identity(m), crop=m.crop, mandi=m.mandi, observed=m.date, source=m.source,
                freshness=m.freshness, inference_mode=kwargs.pop("inference_mode",
                "live" if m.source == LIVE else "historical"), **kwargs)


async def catalog(db, filters, source, origin, lang):
    scope = [*matched(**filters), RawPrice.source == source]
    if origin:
        scope.append(RawPrice.fetch_date == origin)
    keys = (await db.execute(select(RawPrice.series_id, func.max(RawPrice.fetch_date))
            .where(*scope).group_by(RawPrice.series_id)
            .order_by(func.count().desc(), RawPrice.series_id).limit(13))).all()
    if not keys:
        raise Need("live_missing" if source == LIVE else "missing")
    rows = []
    for key, day in keys[:12]:
        row = await service.get_market_price(db, key, day, (source,))
        if row and service.verified_row(row):
            m = service.describe(row)
            rows.append(field(identity(m), f"{day} · {m.freshness}"))
    if not rows:
        raise Need("missing")
    title = tr(lang, "Matching markets", "मिलती मंडियाँ", "Matching mandis")
    return keys, Card(kind="catalog", title=title, source=source, identity=source,
                      inference_mode="live" if source == LIVE else "historical",
                      fields=[field(tr(lang, "Shown", "दिखाए गए", "Dikhaye"), str(len(rows)) +
                                    ("+" if len(keys) > 12 else ""))], rows=rows)


async def resolve(db, ctx, args, text, is_catalog):
    sel = ctx.selection
    previous = ctx.identity
    if sel and not previous:
        row = await service.get_market_price(db, sel.series_id, sel.origin, (LIVE if sel.mode == "live" else HISTORY,))
        if not row:
            raise Need("live_missing" if sel.mode == "live" else "missing")
        m = service.describe(row)
        previous.update({n: getattr(m, n) for n in NAMES})
    scope = {}
    for name in NAMES:
        value = getattr(args, name)
        if value:
            if not mentioned(value, text):
                if normal(previous.get(name, "")) != normal(value):
                    raise Need("invalid")
                # A copied field cannot narrow a new market to the old grade or district.
                continue
            scope[name] = normal(value)
    # Never narrow an ambiguous query using a model-invented district or series.
    crops = [crop for crop in CROPS if mentioned(crop, text)]
    if len(crops) > 1:
        raise Need("ambiguous")
    if len(crops) == 1:
        if args.crop and normal(args.crop) != crops[0]:
            raise Need("invalid")
        scope["crop"] = crops[0]
    if not is_catalog:
        # Recognize aliases even when the model incorrectly repeats a previous market.
        named = {k for k in MARKETS if mentioned(k, text)}
        peer = getattr(args, "other_mandi", None)
        if peer:
            named.discard(normal(peer))
        if named and (len(named) > 1 or (args.mandi and normal(args.mandi) not in named)):
            raise Need("invalid")
        if named:
            scope["mandi"] = named.pop()
        # A new location may be outside the alias table or even the archive.
        # If the tool omitted it or copied the old one, ask instead of silently
        # quoting the last market. Prices and language requests are not locations.
        if previous and not {"mandi", "state", "district"}.intersection(scope) and not peer:
            location = re.search(
                r"\b(?:in|at|(?:market|mandi)\s+to)\s+([^\W\d_]+)", text, re.I)
            if location and location[1].casefold() not in {
                    "english", "hindi", "hinglish", "inr", "rupees", "quintals", "q",
                    "the", "this", "that", "my", "same",
            }:
                raise Need("market")
        if previous and re.search(r"\b(?:switch to|change (?:the )?(?:crop|market|mandi) to)\b", text, re.I):
            if not any(k in scope for k in ("crop", "mandi")):
                raise Need("market")
    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
    requested = [v.isoformat() for v in (args.origin, getattr(args, "start", None)) if v]
    if dates and set(dates) != set(requested) and not (
            not requested and sel and set(dates) == {str(sel.origin)} and not is_catalog):
        raise Need("date")
    if args.origin and args.origin.isoformat() not in text and (not sel or args.origin != sel.origin):
        raise Need("date")
    if getattr(args, "start", None) and args.start.isoformat() not in text:
        raise Need("date")
    horizons = set()
    if hasattr(args, "horizon_days"):
        horizons = {int(v) for v in re.findall(r"(?<![\d.-])(\d+)[ -]?(?:days?\b|दिन|din\b)", text, re.I)}
        old_horizon = sel.horizon_days if sel else None
        if horizons and horizons != {args.horizon_days or old_horizon}:
            raise Need("horizon")
        if args.horizon_days and not horizons and args.horizon_days != old_horizon:
            raise Need("horizon")
    live = bool(CURRENT.search(text))
    historical = bool(dates or re.search(r"\b(?:historical|archive|purana|purane)\b|पुरान", text, re.I))
    if (live and historical) or (historical and args.mode == "live"):
        raise Need("live_missing" if live else "invalid")
    if sel and sel.mode == "live" and args.mode == "historical" and not historical:
        raise Need("invalid")
    mode = "live" if live else args.mode or (sel.mode if sel else "historical")
    if historical:
        mode = "historical"
    if live and (args.origin or args.mode == "historical"):
        raise Need("live_missing")
    if mode == "live" and (args.origin or (not live and args.mode == "live" and not (sel and sel.mode == "live"))):
        raise Need("date")
    if not sel and previous and all(n not in previous or normal(previous[n]) == v for n, v in scope.items()):
        scope = {**previous, **scope}
    changed = any(normal(previous.get(n, "")) != v for n, v in scope.items())
    if (changed and previous) or (sel and args.origin and args.origin != sel.origin):
        if args.origin and not dates:
            raise Need("date")
        if getattr(args, "horizon_days", None) and not horizons:
            raise Need("horizon")
    if changed or (sel and mode != sel.mode):
        if "crop" not in scope and previous.get("crop"):
            scope["crop"] = normal(previous["crop"])
        if not changed and previous:
            scope.update({k: normal(v) for k, v in previous.items()})
        ctx.reset()
        sel = None
    if args.origin and sel and sel.origin != args.origin:
        sel = ctx.selection = Selection(series_id=sel.series_id, origin=args.origin, replay=sel.replay)
    source = LIVE if mode == "live" else HISTORY
    day = today() if mode == "live" else args.origin or (sel.origin if sel and not is_catalog else None)
    if day and mode == "historical" and day >= today():
        raise Need("date")
    if not sel or is_catalog:
        if not scope and not is_catalog:
            raise Need("market")
        filters = {("market" if k == "mandi" else k): v for k, v in scope.items()}
        keys, options = await catalog(db, filters, source, day, ctx.language)
        if not sel:
            # Carry only filters that matched the database across clarification turns.
            ctx.identity = scope
        if is_catalog:
            return options
        if len(keys) != 1:
            raise Need("ambiguous", options)
        sel = Selection(series_id=keys[0][0], mode=mode)
    row = await service.get_market_price(db, sel.series_id, day, (source,))
    if not row:
        raise Need("live_missing" if mode == "live" else "missing")
    m = service.describe(row)
    if mode == "historical" and m.date >= today():
        raise Need("date")
    ctx.identity = {n: getattr(m, n) for n in NAMES}
    ctx.selection = sel
    sel.origin = m.date if mode == "historical" else None
    if getattr(args, "horizon_days", None):
        sel.horizon_days = args.horizon_days
    return m


async def history(db, m, start, t):
    if start and not m.date - timedelta(days=LOOKBACK) <= start <= m.date:
        raise Need("date")
    rows = await service.get_price_history(db, m.series_id, m.date)
    observations = [service.describe(row) for row in rows if not start or row.fetch_date >= start]
    if not observations:
        raise Need("missing")
    values = [o.modal_price for o in observations]
    return card("history", t("Historical observations", "पुराने भाव", "Purane bhav"), m,
                fields=[field(t("Latest in range", "अवधि का अंतिम", "Aakhri bhav"), price(values[-1])),
                        field(t("First date", "पहली तारीख", "Pehli date"), observations[0].date),
                        field(t("Observations", "रिकॉर्ड", "Records"), len(values)),
                        field(t("Low – high", "न्यूनतम – अधिकतम", "Kam – zyada"),
                              f"{price(min(values))} – {price(max(values))}"),
                        field(t("Mean", "औसत", "Ausat"), price(money(sum(values) / len(values))))],
                points=[Point(date=o.date, price=float(o.modal_price)) for o in observations])


async def forecast(db, m, sel, settings, t):
    h = sel.horizon_days
    if not h:
        raise Need("horizon")
    target = m.date + timedelta(days=h)
    actual = None
    if sel.replay:
        if settings.FORECAST_PROVIDER != "xgboost":
            raise Need("window")
        from app.services.xgb_forecast import forecast as frozen
        replay = await frozen(db, settings, m.crop, m.mandi, m.series_id, h, "replay", m.date)
        point = replay.forecast[-1]
        value, version = Decimal(str(point.predicted_price)), replay.model_version
        actual = point.actual_price
        title = t("Historical XGBoost replay", "ऐतिहासिक XGBoost रिप्ले", "Purana XGBoost replay")
    else:
        value, version = await service.get_price_forecast(db, m.series_id, m.date, h, settings.DECISION_REPLAY_BUNDLE)
        title = t("Historical research estimate", "ऐतिहासिक शोध अनुमान", "Purana research estimate")
    fields = [field(t("Estimate", "अनुमान", "Anumaan"), price(value)),
              field(t("Days", "दिन", "Din"), h), field(t("Origin", "मूल भाव", "Pehla bhav"), price(m.modal_price)),
              field(t("Change", "बदलाव", "Badlav"), price(value - m.modal_price))]
    if actual is not None:
        fields.append(field(t("Later observed", "बाद का वास्तविक भाव", "Baad ka actual"), price(actual)))
    return card("forecast", title, m, inference_mode="replay" if sel.replay else "historical_research",
                model_version=version, fields=fields, target=target)
