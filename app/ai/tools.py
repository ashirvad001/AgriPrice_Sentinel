"""Closed function registry. Provider names and arguments are never dispatched dynamically."""
from functools import partial

from fastapi import HTTPException

from app.services.point_candidate import FeatureError, BundleError
from .calculations import calculate, compare
from .grounding import CURRENT, tr
from .markets import Need, card, field, forecast, history, price, resolve
from .schemas import Calculate, Compare, Forecast, History, Lookup, Result, Simulate

REGISTRY = {
    "lookup_catalog": (Lookup, "Discover exact crop, district, market, variety, grade and latest dates. Omit filters for all."),
    "get_market_price": (Lookup, "One reported modal price. Use live for today and historical for archive or a date."),
    "get_price_history": (History, "Historical observations and statistics for one series, up to 120 days before origin."),
    "get_price_forecast": (Forecast, "Historical research estimate or selected frozen dashboard replay only."),
    "compare_mandis": (Compare, "Same-day compatible markets and net proceeds for user quantity. Use other_mandi for a pair."),
    "simulate_selling_options": (Simulate, "Historical selling scenario or user hypothetical with explicit costs."),
    "calculate_break_even_price": (Calculate, "Future quote needed to match historical net after user expenses and loss."),
}


def definition(name, schema, description):
    parameters = schema.model_json_schema()
    # Portable JSON types. Precise Decimal limits and validation remain server-side.
    for key, prop in parameters["properties"].items():
        if key.endswith(("_inr", "_pct", "_month", "_q", "_price")):
            parameters["properties"][key] = {"type": "number", "description": "Explicit user assumption only"}
        else:
            prop.pop("default", None)
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


DEFINITIONS = [definition(name, *entry) for name, entry in REGISTRY.items()]


async def execute(db, settings, ctx, name, args, message) -> Result:
    t = partial(tr, ctx.language)
    try:
        if (isinstance(args, (History, Forecast)) and
                (CURRENT.search(message) or (ctx.selection and ctx.selection.mode == "live" and not args.origin))):
            raise Need("live_missing")
        m = await resolve(db, ctx, args, message, name == "lookup_catalog")
        if name == "lookup_catalog":
            result = m
        elif name == "get_market_price":
            title = (t("Verified today", "आज का प्रमाणित भाव", "Aaj ka verified bhav")
                     if ctx.selection.mode == "live" else t("Historical price", "पुराना भाव", "Purana bhav"))
            result = card("price", title, m,
                          fields=[field(t("Modal price", "मॉडल भाव", "Mandi bhav"), price(m.modal_price))])
        elif name == "get_price_history":
            result = await history(db, m, args.start, t)
        elif name == "get_price_forecast":
            result = await forecast(db, m, ctx.selection, settings, t)
        elif name == "compare_mandis":
            result = await compare(db, m, ctx.selection, args, message, t)
        elif name in ("simulate_selling_options", "calculate_break_even_price"):
            result = await calculate(db, m, ctx.selection, args, message, settings, t,
                                     name == "calculate_break_even_price")
        else:
            raise Need("invalid")
        ctx.inference_mode = result.inference_mode
        return Result(tool=name, status="ok", card=result)
    except Need as reason:
        return Result(tool=name, status=reason.reason, card=reason.card)
    except (FeatureError, BundleError, ImportError, HTTPException):
        return Result(tool=name, status="window")
    except (ValueError, LookupError, ArithmeticError):
        return Result(tool=name, status="invalid")
