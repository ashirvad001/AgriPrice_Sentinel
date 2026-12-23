"""Typed contracts shared by the decision engines, HTTP routes and future tools."""
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, BeforeValidator, model_validator


def numeric(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError("A finite decimal number is required")
    if isinstance(value, str) and (len(value) > 32 or not value.replace(".", "", 1).isdigit()):
        raise ValueError("Use plain positive decimal numbers")
    return value


Amount = Annotated[Decimal, BeforeValidator(numeric), Field(ge=0, le=1_000_000_000, decimal_places=2)]
Percent = Annotated[Decimal, BeforeValidator(numeric), Field(ge=0, lt=100, decimal_places=2)]
Quantity = Annotated[Decimal, BeforeValidator(numeric), Field(gt=0, le=1_000_000, decimal_places=3)]
SeriesID = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Horizon = Literal[30, 60, 90]
Mode = Literal["historical", "live"]
PAISA = Decimal("0.01")
ZERO = Decimal("0.00")


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Costs(Contract):
    """Per-lot rupee totals except commission, calculated on that sale's gross."""
    transport_inr: Amount
    loading_inr: Amount
    unloading_inr: Amount
    commission_pct: Percent
    other_inr: Amount = ZERO

    @property
    def fixed(self) -> Decimal:
        return self.transport_inr + self.loading_inr + self.unloading_inr + self.other_inr


class Scenario(Contract):
    series_id: SeriesID
    origin: date
    horizon_days: Horizon
    quantity_q: Quantity
    storage_inr_per_q_month: Amount
    storage_loss_pct: Percent
    now: Costs
    future: Costs
    tolerance_inr: Amount = ZERO
    unit: Literal["INR/quintal"] = "INR/quintal"


class Hypothesis(Scenario):
    hypothetical_price: Annotated[Amount, Field(gt=0)]


class Quote(Contract):
    series_id: SeriesID
    costs: Costs


class Comparison(Contract):
    series_id: SeriesID
    quantity_q: Quantity
    mode: Mode
    origin: date | None = None
    quotes: list[Quote] = Field(default_factory=list, max_length=50)
    offset: int = Field(default=0, ge=0, le=100000)

    @model_validator(mode="after")
    def validate_scope(self):
        if (self.mode == "historical") != (self.origin is not None):
            raise ValueError("Supply an origin only in historical mode")
        if len({q.series_id for q in self.quotes}) != len(self.quotes):
            raise ValueError("Submit one cost schedule per market")
        return self


class Observation(Contract):
    series_id: SeriesID
    crop: str
    state: str
    district: str
    mandi: str
    variety: str
    grade: str
    date: date
    modal_price: Decimal = Field(gt=0)
    source: str
    freshness: Literal["today", "recent", "stale"]
    unit: Literal["INR/quintal"] = "INR/quintal"


class Window(Contract):
    market: Observation
    origins: list[date]


class WindowPage(Contract):
    windows: list[Window]
    has_more: bool


class Sale(Contract):
    price_per_q: Decimal
    quantity_q: Decimal
    gross_inr: Decimal
    costs: Costs
    commission_inr: Decimal
    storage_inr: Decimal
    expenses_inr: Decimal
    net_inr: Decimal


class Reason(Contract):
    code: str
    text: str


class Sensitivity(Contract):
    hypothetical_price: Decimal
    net_inr: Decimal
    difference_inr: Decimal


class Estimate(Contract):
    now: Sale
    future: Sale
    difference_inr: Decimal
    change_pct: Decimal | None
    break_even_per_q: Decimal
    higher_net: Literal["now", "future", "no_preference"]
    reasons: list[Reason]
    sensitivity: list[Sensitivity] = Field(default_factory=list)


class Outcome(Contract):
    observed: Observation
    sale: Sale
    difference_inr: Decimal


class Simulation(Contract):
    status: Literal["historical_only", "hypothetical", "forecast_unavailable", "insufficient_history", "data_stale"]
    inference_mode: Literal["historical_research", "hypothetical", "unavailable"]
    active_advice: Literal[False] = False
    model_version: str | None = None
    market: Observation
    assumptions: Scenario | Hypothesis
    target_date: date
    billing_months: int
    message: str
    estimate: Estimate | None = None
    subsequent: Outcome | None = None


class RankedMarket(Contract):
    market: Observation
    reference: bool
    sale: Sale | None = None
    rank: int | None = None
    difference_inr: Decimal | None = None
    reason: Reason


class Ranking(Contract):
    mode: Mode
    active_advice: Literal[False] = False
    status: Literal["ranked", "no_comparable_markets", "missing_costs", "data_stale", "unavailable"]
    message: str
    rows: list[RankedMarket]
    has_more: bool = False


def money(value: Decimal) -> Decimal:
    if not value.is_finite():
        raise ValueError("Nonfinite amount")
    return value.quantize(PAISA, rounding=ROUND_HALF_UP)


def sale(price: Decimal, quantity: Decimal, costs: Costs, storage: Decimal = ZERO) -> Sale:
    if not price.is_finite() or price <= 0 or not quantity.is_finite() or quantity <= 0 or storage < 0:
        raise ValueError("Invalid sale inputs")
    gross = money(price * quantity)
    commission = money(gross * costs.commission_pct / 100)
    expenses = money(costs.fixed + commission + storage)
    return Sale(price_per_q=price, quantity_q=quantity, gross_inr=gross, costs=costs,
                commission_inr=commission, storage_inr=storage, expenses_inr=expenses,
                net_inr=money(gross - expenses))


def calculate_break_even_price(current_net: Decimal, quantity: Decimal, costs: Costs, storage: Decimal) -> Decimal:
    """Smallest nonnegative paise quote matching current net after line-item rounding."""
    if quantity <= 0 or storage < 0 or costs.commission_pct >= 100:
        raise ValueError("Invalid break-even inputs")
    required = current_net + costs.fixed + storage
    if required <= 0:
        return ZERO
    # Search integer paise. The rounded net is monotone even with fractional quantities.
    low, high = 0, int((required + 1) * 100 / (quantity * (1 - costs.commission_pct / 100))) + 1
    while low < high:
        mid = (low + high) // 2
        gross = money(mid * PAISA * quantity)
        if gross - money(gross * costs.commission_pct / 100) >= required:
            high = mid
        else:
            low = mid + 1
    return low * PAISA
