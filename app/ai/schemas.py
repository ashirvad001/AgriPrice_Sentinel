"""Closed contracts for dashboard selections, provider calls and evidence cards."""
from datetime import date
from decimal import Decimal
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, PrivateAttr, StrictBool, StringConstraints, model_validator

from app.ml.scenarios import (
    Amount, Contract, Costs, Horizon, Mode, Percent, Quantity, Quote, SeriesID,
)
from app.rag.schemas import Citation

Language = Literal["en", "hi", "hinglish"]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
ToolName = Literal["lookup_catalog", "get_market_price", "get_price_history", "get_price_forecast",
                   "compare_mandis", "simulate_selling_options", "calculate_break_even_price",
                   "search_agricultural_knowledge"]
Kind = Literal["catalog", "price", "history", "forecast", "comparison", "simulation", "break_even"]
Inference = Literal["historical", "live", "historical_research", "replay", "hypothetical", "unavailable"]
Reason = Literal["ok", "market", "ambiguous", "date", "horizon", "expenses", "quantity",
                 "missing", "live_missing", "invalid", "tool_error", "window", "limit",
                 "insufficient_evidence", "current_unverified", "retrieval_unavailable", "role"]


class Selection(Contract):
    """Identifiers and explicit user assumptions only. Prices always come from tools."""
    # A transport amount alone is not a fully specified Costs object. It must
    # survive a clarification without defaulting other charges to zero.
    _pending_transport: dict[str, Decimal] = PrivateAttr(default_factory=dict)
    series_id: SeriesID
    origin: date | None = None
    mode: Mode = "historical"
    horizon_days: Horizon | None = None
    replay: bool = False
    quantity_q: Quantity | None = None
    now: Costs | None = None
    future: Costs | None = None
    storage_inr_per_q_month: Amount | None = None
    storage_loss_pct: Percent | None = None
    tolerance_inr: Amount | None = None
    hypothetical_price: Annotated[Amount, Field(gt=0)] | None = None
    quotes: list[Quote] = Field(default_factory=list, max_length=50)
    offset: int = Field(default=0, ge=0, le=100000)

    @model_validator(mode="after")
    def coherent(self):
        if self.mode == "live" and (self.origin or self.replay):
            raise ValueError("Invalid mode")
        if self.replay and (not self.origin or self.hypothetical_price):
            raise ValueError("Select a historical replay")
        return self


class ChatInput(Contract):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    conversation_id: UUID | None = None
    language: Literal["auto", "en", "hi", "hinglish"] = "auto"
    selection: Selection | None = None


class Lookup(Contract):
    crop: Name | None = None
    mandi: Name | None = None
    state: Name | None = None
    district: Name | None = None
    variety: Name | None = None
    grade: Name | None = None
    origin: date | None = Field(None, description="Exact user-specified ISO observation date")
    mode: Mode | None = None


class History(Lookup):
    start: date | None = Field(None, description="Optional first date, inclusive. origin is the end date.")
    mode: Literal["historical"] | None = None


class Forecast(Lookup):
    horizon_days: Horizon | None = None
    mode: Literal["historical"] | None = None


class Compare(Lookup):
    quantity_q: Quantity | None = None
    other_mandi: Name | None = None
    transport_inr: Amount | None = None
    other_transport_inr: Amount | None = None
    zero_other_costs: StrictBool = False


class Calculate(Forecast):
    quantity_q: Quantity | None = None
    commission_pct: Percent | None = None
    storage_inr_per_q_month: Amount | None = None
    storage_loss_pct: Percent | None = None
    now_transport_inr: Amount | None = None
    future_transport_inr: Amount | None = None
    zero_other_costs: StrictBool = Field(False, description="True only for explicit zero other expenses AND losses")


class Simulate(Calculate):
    hypothetical_price: Annotated[Amount, Field(gt=0)] | None = None


class Datum(Contract):
    label: str
    value: str


class Point(Contract):
    date: date
    price: float = Field(gt=0)


class Card(Contract):
    kind: Kind
    title: str
    identity: str
    crop: str | None = None
    mandi: str | None = None
    explanation: str | None = None
    source: str
    observed: date | None = None
    freshness: Literal["today", "recent", "stale"] | None = None
    inference_mode: Inference
    model_version: str | None = None
    target: date | None = None
    fields: list[Datum] = Field(default_factory=list)
    points: list[Point] = Field(default_factory=list)
    rows: list[Datum] = Field(default_factory=list)


class SupportedClaim(Contract):
    statement: str
    citation: Citation


class Result(Contract):
    tool: ToolName
    status: Reason
    card: Card | None = None
    claims: list[SupportedClaim] = Field(default_factory=list, max_length=2)


class Answer(Contract):
    conversation_id: UUID
    language: Language
    text: str
    results: list[Result]
    active_advice: Literal[False] = False


class Plan(Contract):
    sections: list[Literal["results", "app", "costs", "forecast", "clarify", "unavailable"]] = Field(
        min_length=1, max_length=4
    )
