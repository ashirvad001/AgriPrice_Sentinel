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


def amount_in(text, label, amount, reverse=False):
    number = r"(?<![-\d.])(\d+(?:\.\d+)?)(?![\d.])"
    join = r"(?:\s*(?:is|of|to|at|per lot|increases to|expense|cost|=|:|₹|rs\.?)){0,4}\s*"
    pattern = f"{number}\\s*{label}" if reverse else f"(?:{label}){join}{number}"
    values = re.findall(pattern, text.replace(",", ""), re.I)
    return len(values) == 1 and Decimal(values[0]) == amount


def validated_inputs(sel, a, text):
    explicit = re.search(r"\d\s*(?:q\b|quintals?\b|क्विंटल)", text, re.I)
    if explicit and a.quantity_q is None:
        raise Need("quantity")
    if a.quantity_q is not None and (explicit or a.quantity_q != sel.quantity_q):
        if not (amount_in(text, r"(?:quintals?\b|q\b|क्विंटल)", a.quantity_q, True)
                or amount_in(text, "quantity|मात्रा", a.quantity_q)):
            raise Need("quantity")
        sel.quantity_q = a.quantity_q
    if not sel.quantity_q:
        raise Need("quantity")
    if a.zero_other_costs and not ZERO_CONFIRM.search(text):
        raise Need("expenses")


def charges(transport):
    return Costs(transport_inr=transport, loading_inr=0, unloading_inr=0, commission_pct=0)


def scenario(sel, a, text, manual):
    text = re.sub(r"\btransportation\b", "transport", text, flags=re.I)
    validated_inputs(sel, a, text)
    if not sel.horizon_days:
        raise Need("horizon")
    for key, label in [
        ("storage_inr_per_q_month", "storage|भंडारण|bhandaran"),
        ("storage_loss_pct", "loss|नुकसान"),
        ("hypothetical_price", "what if|hypothetical price|assume|assumed price|future price|मान लें|maan lo"),
    ]:
        value = getattr(a, key, None)
        if value is None and re.search(rf"(?:{label})\s*(?:increases to|is|to|at|of|:|=)?\s*₹?\s*\d", text, re.I):
            raise Need("invalid")
        if value is not None and value != getattr(sel, key):
            if not amount_in(text, label, value) and not (a.zero_other_costs and value == 0 and key == "storage_loss_pct"):
                raise Need("invalid")
            setattr(sel, key, value)
    for key, label in [("now", "now transport|origin transport|पहली ढुलाई"),
                       ("future", "future transport|later transport|बाद की ढुलाई")]:
        value = getattr(a, key + "_transport_inr")
        previous = getattr(sel, key)
        if value is not None and (not previous or value != previous.transport_inr):
            if not (amount_in(text, label, value) or (a.zero_other_costs and value == 0)) or not (previous or a.zero_other_costs):
                raise Need("expenses")
            setattr(sel, key, previous.model_copy(update={"transport_inr": value}) if previous else charges(value))
    if re.search(r"\btransport\s*(?:is|to|at|:|=)?\s*₹?\s*\d", text, re.I) and not any(
            value is not None and amount_in(text, label, value) for value, label in (
                (a.future_transport_inr, "future transport|later transport"),
                (a.now_transport_inr, "now transport|origin transport"))):
        raise Need("expenses")
    if a.zero_other_costs:
        sel.now = sel.now or charges(0)
        sel.future = sel.future or charges(0)
        if sel.storage_loss_pct is None:
            sel.storage_loss_pct = Decimal(0)
        if sel.storage_inr_per_q_month is None:
            sel.storage_inr_per_q_month = Decimal(0)
    if any(getattr(sel, k) is None for k in ("now", "future", "storage_loss_pct", "storage_inr_per_q_month")):
        raise Need("expenses")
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
