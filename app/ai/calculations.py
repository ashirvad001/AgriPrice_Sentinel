"""Bind financial inputs to explicit assumptions before calling Phase 5."""
from datetime import timedelta
from decimal import Decimal
import re

from app.ml.scenarios import (
    Comparison, Costs, Hypothesis, Quote, Scenario, calculate_break_even_price, money, sale,
)
from app.services import decision_service as service
from .grounding import mentioned, normal
from .markets import Need, card, field, identity, price, rupees

ZERO_CONFIRM = re.compile(
    r"\b(?:zero|no|0) (?:other |all )?(?:costs|expenses)(?: and | or |,? |/)(?:zero |no )?loss"
    r"|\b(?:all costs and loss|other costs and loss|baaki kharch aur loss) (?:are )?(?:zero|0)"
    r"|\b(?:other|all) (?:expenses|costs) and loss(?:es)? (?:are|is) (?:zero|0)\b"
    r"|बाकी खर्च और नुकसान शून्य", re.I)


NUMBER = r"(?<![-\d.])(\d+(?:\.\d+)?)(?!\d|\.\d)"
JOIN = r"(?:\s*(?:is|of|to|at|per lot|increases to|expense|cost|=|:|₹|inr|rs\.?)){0,4}\s*"
STORAGE = r"storage|भंडारण|bhandaran"
TRANSPORT = {"now": r"now transport|origin transport|पहली ढुलाई",
             "future": r"future transport|later transport|बाद की ढुलाई"}


def amounts(text, label, reverse=False):
    pattern = rf"{NUMBER}\s*(?:{label})" if reverse else rf"(?:{label}){JOIN}{NUMBER}"
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return [Decimal(value) for value in re.findall(pattern, text, re.I)]


def amount_in(text, label, amount, reverse=False):
    return amounts(text, label, reverse) == [amount]


def validate_units(text):
    # No implicit currency, weight or time conversions. Bare amounts use the
    # units from the clarification question and the labeled dashboard fields.
    if re.search(r"[$€£]|\b(?:usd|eur|dollars?|kg|kilograms?|tons?|tonnes?|bags?|quintals? per day)\b", text, re.I):
        raise Need("invalid")
    if amounts(text, "loading|unloading|tax|insurance|other expenses|other costs"):
        raise Need("expenses")
    for part in re.split(r"[,;]|\band\b|और", text, flags=re.I):
        if re.search(STORAGE, part, re.I) and re.search(
                r"(?:per\s+|/)\s*(?!q\b|quintals?\b|month\b|क्विंटल|माह)\w+|\b(?:daily|weekly|yearly|annually)\b", part, re.I):
            raise Need("invalid")
        if re.search(r"transport|ढुलाई", part, re.I) and re.search(
                r"(?:per\s+|/)\s*(?!lot\b)\w+", part, re.I):
            raise Need("invalid")
        if re.search(r"storage|transport", part, re.I) and re.search(r"(?<!\d)-\s*₹?\s*\d", part):
            raise Need("invalid")


def validated_inputs(sel, a, text):
    validate_units(text)
    supplied = set(amounts(text, r"quintals?\b|q\b|क्विंटल", True) + amounts(text, "quantity|मात्रा"))
    if supplied and supplied != {a.quantity_q}:
        raise Need("quantity")
    if a.quantity_q is not None and not supplied and a.quantity_q != sel.quantity_q:
        raise Need("quantity")
    if a.zero_other_costs and (not ZERO_CONFIRM.search(text) or
            re.search(r"\b(?:not|never|don't)\s+(?:assume\s+)?(?:zero|no|0)\b", text, re.I)):
        raise Need("expenses")
    if supplied:
        sel.quantity_q = a.quantity_q
    if not sel.quantity_q:
        raise Need("quantity")


def charges(transport):
    return Costs(transport_inr=transport, loading_inr=0, unloading_inr=0, commission_pct=0)


def scenario(sel, a, text, manual):
    text = re.sub(r"\btransportation\b", "transport", text, flags=re.I)
    validated_inputs(sel, a, text)
    if not sel.horizon_days:
        raise Need("horizon")
    commission = amounts(text, "commission")
    if commission or a.commission_pct is not None:
        if (commission != [a.commission_pct] or not re.search(
                r"commission\s*(?:is|of|to|at|=|:)?\s*\d+(?:\.\d+)?\s*(?:%|percent\b)", text, re.I)
                or re.search(r"\b(now|future|later|origin) commission\b", text, re.I)):
            raise Need("invalid")
        if not a.zero_other_costs and (sel.now is None or sel.future is None):
            raise Need("expenses")
    for key, label in [
        ("storage_inr_per_q_month", STORAGE),
        ("storage_loss_pct", "loss|नुकसान"),
        ("hypothetical_price", "what if|hypothetical price|assume|assumed price|future price|मान लें|maan lo"),
    ]:
        value = getattr(a, key, None)
        supplied = amounts(text, label)
        if supplied and supplied != [value]:
            raise Need("invalid")
        if value is not None and not supplied and value != getattr(sel, key):
            if not (a.zero_other_costs and value == 0 and key == "storage_loss_pct"
                    and sel.storage_loss_pct is None):
                raise Need("invalid")
        if value is not None:
            setattr(sel, key, value)
    if len(amounts(text, r"\btransport")) > sum(len(amounts(text, label)) for label in TRANSPORT.values()):
        raise Need("expenses")
    for key, label in TRANSPORT.items():
        value = getattr(a, key + "_transport_inr")
        previous = getattr(sel, key)
        saved = previous.transport_inr if previous else sel._pending_transport.get(key)
        supplied = amounts(text, label)
        if supplied and supplied != [value]:
            raise Need("invalid")
        if value is not None and value != saved:
            if not supplied and not (a.zero_other_costs and value == 0 and saved is None):
                raise Need("invalid")
            if previous:
                setattr(sel, key, previous.model_copy(update={"transport_inr": value}))
            else:
                sel._pending_transport[key] = value
    if a.zero_other_costs:
        sel.now = sel.now or charges(sel._pending_transport.pop("now", 0))
        sel.future = sel.future or charges(sel._pending_transport.pop("future", 0))
        if sel.storage_loss_pct is None:
            sel.storage_loss_pct = Decimal(0)
        if sel.storage_inr_per_q_month is None:
            sel.storage_inr_per_q_month = Decimal(0)
    if any(getattr(sel, k) is None for k in ("now", "future", "storage_loss_pct", "storage_inr_per_q_month")):
        raise Need("expenses")
    if commission:
        for when in ("now", "future"):
            costs = getattr(sel, when)
            setattr(sel, when, costs.model_copy(update={"commission_pct": a.commission_pct}))
    cls = Hypothesis if manual and sel.hypothetical_price else Scenario
    return cls.model_validate(sel.model_dump(include=set(cls.model_fields), exclude_none=True))


async def calculate(db, m, sel, a, text, settings, t, threshold):
    inp = scenario(sel, a, text, not threshold)
    current = sale(m.modal_price, inp.quantity_q, inp.now)
    remaining = inp.quantity_q * (1 - inp.storage_loss_pct / 100)
    storage = money(inp.storage_inr_per_q_month * inp.quantity_q * (inp.horizon_days // 30))
    target = m.date + timedelta(days=inp.horizon_days)
    fields = [
        field(t("Origin net", "मूल शुद्ध राशि", "Pehla net"), rupees(current.net_inr)),
        field(t("User quantity → after loss", "मात्रा → नुकसान के बाद", "Quantity → loss ke baad"),
              f"{inp.quantity_q} q → {remaining:f} q"),
        field(t("Storage · user rate", "भंडारण · आपकी दर", "Storage · aapka rate"),
              f"{rupees(storage)} · {rupees(inp.storage_inr_per_q_month)}/q/month"),
        field(t("User transport · origin → later", "आपकी ढुलाई · पहले → बाद", "Aapka transport · pehle → baad"),
              f"{rupees(inp.now.transport_inr)} → {rupees(inp.future.transport_inr)}"),
    ]
    label = t("Break-even", "बराबरी का भाव", "Break-even bhav")
    if threshold:
        required = calculate_break_even_price(current.net_inr, remaining, inp.future, storage)
        return card("break_even", t("Historical cost scenario", "पुराने भाव पर लागत गणना", "Purane bhav par hisaab"),
                    m, fields=[field(label, price(required)), *fields], target=target, inference_mode="hypothetical")
    if sel.replay and not isinstance(inp, Hypothesis):
        raise Need("window")  # Never switch from the selected frozen replay to a research model.
    result = await service.simulate_selling_options(db, inp, settings.DECISION_REPLAY_BUNDLE)
    e = result.estimate
    if e is None:
        raise Need("window")
    title = (t("User hypothetical", "आपकी कल्पित स्थिति", "Aapka what-if") if isinstance(inp, Hypothesis)
             else t("Historical research simulation", "ऐतिहासिक शोध गणना", "Purana research simulation"))
    fields.insert(0, field(t("Later net", "बाद की शुद्ध राशि", "Baad ka net"), rupees(e.future.net_inr)))
    fields.extend([
        field(t("Later price", "बाद का भाव", "Baad ka bhav"), price(e.future.price_per_q)),
        field(t("Difference", "अंतर", "Antar"), rupees(e.difference_inr)),
        field(label, price(e.break_even_per_q)),
        field(t("Expenses · origin → later", "खर्च · पहले → बाद", "Kharch · pehle → baad"),
              f"{rupees(current.expenses_inr)} → {rupees(e.future.expenses_inr)}"),
    ])
    if result.subsequent:
        fields.append(field(t("Later observed → recalculated net", "बाद का वास्तविक भाव → शुद्ध राशि", "Baad ka actual → net"),
                            f"{price(result.subsequent.observed.modal_price)} → {rupees(result.subsequent.sale.net_inr)}"))
    gross, costs, net = map(rupees, (e.future.gross_inr, e.future.expenses_inr, e.future.net_inr))
    explanation = t(f"From {gross} in sales, subtract {costs} in expenses, including {rupees(storage)} for storage. That leaves {net}.",
                    f"{gross} की बिक्री से {costs} खर्च घटाने पर {net} बचते हैं। इसमें {rupees(storage)} भंडारण का खर्च है।",
                    f"{gross} ki bikri se {costs} kharch ghata kar {net} bachte hain. Ismein {rupees(storage)} storage ka hai.")
    return card("simulation", title, m, explanation=explanation,
                inference_mode=result.inference_mode, model_version=result.model_version,
                target=result.target_date, fields=fields)


async def compare(db, m, sel, a, text, t):
    validated_inputs(sel, a, text)
    if amounts(text, "commission"):
        raise Need("expenses")
    if (a.transport_inr is not None or a.other_transport_inr is not None or
            amounts(text, "transport")) and not (a.other_mandi and a.zero_other_costs):
        raise Need("expenses")
    request = Comparison(series_id=m.series_id, origin=sel.origin, quantity_q=sel.quantity_q,
                         mode=sel.mode, offset=sel.offset, quotes=sel.quotes)
    ranking = await service.compare_mandis(db, request)
    ids = None
    if a.other_mandi:
        if not mentioned(a.other_mandi, text):
            raise Need("invalid")
        peers = [r.market for r in ranking.rows if not r.reference and normal(r.market.mandi) == normal(a.other_mandi)]
        if len(peers) != 1:
            raise Need("ambiguous" if peers else "missing")
        ids = {m.series_id, peers[0].series_id}
        if a.zero_other_costs:
            quotes = []
            for market, amount in [(m, a.transport_inr), (peers[0], a.other_transport_inr)]:
                if amount is None or not amount_in(text, re.escape(market.mandi) + r"\s+transport", amount):
                    raise Need("expenses")
                quotes.append(Quote(series_id=market.series_id, costs=charges(amount)))
            request.quotes = quotes
            ranking = await service.compare_mandis(db, request)
            sel.quotes = quotes
    if len(ranking.rows) < 2:
        raise Need("missing")
    if ids is None and len(sel.quotes) >= 2:
        ids = {q.series_id for q in sel.quotes} | {m.series_id}
    rows = []
    net = t("net", "शुद्ध", "net")
    for row in ranking.rows:
        if ids and row.market.series_id not in ids:
            continue
        value = price(row.market.modal_price)
        if row.sale:
            value += f" · {net} {rupees(row.sale.net_inr)}"
        rows.append(field(identity(row.market), value))
    result = card("comparison", t("Same-day comparison", "एक दिन की तुलना", "Ek din ka comparison"), m,
                  fields=[field(t("User quantity", "आपकी मात्रा", "Aapki quantity"), f"{sel.quantity_q} q")],
                  rows=rows[:2] if not ids and re.search(r"\btwo\b", text, re.I) else rows[:12])
    if ranking.status == "missing_costs":
        raise Need("expenses", result)
    return result
