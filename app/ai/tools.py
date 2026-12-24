"""Closed function registry. Provider names and arguments are never dispatched dynamically."""
from decimal import Decimal
from functools import partial
import json
import re

from fastapi import HTTPException

from app.services.point_candidate import FeatureError, BundleError
from .calculations import calculate, compare
from .grounding import CROPS, CURRENT, MARKETS, mentioned, tr
from .markets import Need, card, field, forecast, history, price, resolve
from .schemas import Calculate, Compare, Forecast, History, Lookup, Result, Simulate

REGISTRY = {
    "lookup_catalog": (Lookup, "Discover exact crop, district, market, variety, grade and latest dates. Omit filters for all."),
    "get_market_price": (Lookup, "One quote, including a historical price on a specific date. Set origin to that date. Use live for today."),
    "get_price_history": (History, "Multiple observations for price history, trends or a range of up to 120 days. For a quote on one date use get_market_price."),
    "get_price_forecast": (Forecast, "Historical research estimate or selected frozen dashboard replay only."),
    "compare_mandis": (Compare, "Same-day compatible markets and net proceeds for user quantity. Use other_mandi for a pair."),
    "simulate_selling_options": (Simulate, "Calculate historical or hypothetical proceeds. Use this for expense details and cost changes too."),
    "calculate_break_even_price": (Calculate, "Future quote needed to match historical net after user expenses and loss."),
}

AMOUNT_DESCRIPTIONS = {
    "commission_pct": "Explicit commission percentage on both sales",
    "quantity_q": "Lot quantity in quintals",
    "storage_inr_per_q_month": "Monthly storage in INR per quintal",
    "storage_loss_pct": "Explicit storage loss percentage",
    "now_transport_inr": "Transport for the original sale in INR per lot",
    "future_transport_inr": "Future transportation in INR per lot",
    "transport_inr": "Transport to the selected market in INR per lot",
    "other_transport_inr": "Transport to the other market in INR per lot",
    "hypothetical_price": "User-specified hypothetical selling price in INR per quintal",
}


def definition(name, schema, description):
    parameters = schema.model_json_schema()
    parameters.pop("title", None)
    # Omission represents an unknown field. Avoid mixing nullable unions and
    # non-nullable numeric fields in tool calls. Local Decimal checks still apply.
    for key, prop in parameters["properties"].items():
        if key in AMOUNT_DESCRIPTIONS:
            parameters["properties"][key] = {"type": "number", "description": AMOUNT_DESCRIPTIONS[key]}
            continue
        if "anyOf" in prop:
            non_null, = (option for option in prop.pop("anyOf") if option.get("type") != "null")
            prop.update(non_null)
        if "const" in prop:
            prop["enum"] = [prop.pop("const")]
        prop.pop("default", None)
        prop.pop("title", None)
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


DEFINITIONS = [definition(name, *entry) for name, entry in REGISTRY.items()]


def definitions_for(ctx, text):
    """Offer a smaller parameter set on clear follow-ups, keeping all tools selectable."""
    sel = ctx.selection
    if (not sel or re.search(r"\b(mandi|market|state|district|variety|grade|switch|in|at|on|from|to a)\b|\d{4}-", text, re.I)
            or any(mentioned(name, text) for name in (*CROPS, *MARKETS))):
        return DEFINITIONS
    days = re.search(r"\b\d+[ -]?days?\b", text, re.I)
    forecast = (sel.mode == "historical" and sel.origin and
                re.search(r"\b(forecast|prediction|estimate)\b", text, re.I) and
                re.search(r"\b(that|this|same|previous|selected|it)\b", text, re.I))
    expense = (sel.quantity_q and sel.horizon_days and not days and
               re.search(r"\b(storage|transportation|transport|expenses|costs|losses)\b", text, re.I))
    if not (forecast or expense):
        return DEFINITIONS
    choices = []
    for tool in DEFINITIONS:
        fn = tool["function"]
        params = fn["parameters"]
        if forecast and fn["name"] == "get_price_forecast":
            # Source, date and identity are already bound by the server. No
            # optional placeholder values belong in a duration-only request.
            horizon = {**params["properties"]["horizon_days"], "description": "Whole days as a JSON integer"}
            params = {**params, "properties": {"horizon_days": horizon}}
            if days:
                params["required"] = ["horizon_days"]
            tool = {**tool, "function": {**fn, "parameters": params}}
        elif expense and fn["name"] in ("simulate_selling_options", "calculate_break_even_price"):
            fields = {k: v for k, v in params["properties"].items()
                      if k in AMOUNT_DESCRIPTIONS or k == "zero_other_costs"}
            tool = {**tool, "function": {**fn, "parameters": {**params, "properties": fields}}}
        choices.append(tool)
    return choices


def parse_arguments(name, raw):
    """Reject duplicate keys and type coercions before validating the domain contract."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate argument")
        return obj

    fields = json.loads(raw, object_pairs_hook=unique, parse_float=Decimal)
    if not isinstance(fields, dict):
        raise ValueError("Expected an argument object")
    for key, value in fields.items():
        if value is None or (key in AMOUNT_DESCRIPTIONS and type(value) not in (int, Decimal)):
            raise ValueError("Invalid argument type")
        if key == "horizon_days" and type(value) is not int:
            raise ValueError("Invalid horizon")
        if key in {"origin", "start"} and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value)):
            raise ValueError("Invalid date")
    return REGISTRY[name][0].model_validate(fields)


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
