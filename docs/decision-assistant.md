# Decision Assistant

Open **Decision Assistant** in the market dashboard or visit `/dashboard/decisions`. All new endpoints are read-only. The assistant supports scenario analysis only.

## Local research setup

1. Use an isolated, migrated database containing canonical Agmarknet history. Ingestion must preserve the exact commodity, state, district, market, variety, grade, source, date, price envelope, units and commodity code. Manual uploads remain unverified.
2. Set `DECISION_REPLAY_BUNDLE` in the API process to the reviewed `data/models/candidates/causal-41-v1` directory. Prefer an absolute path. Its SHA-256 pin is in `app/services/decision_service.py`. The path is optional. Without it, a simulation reports forecast unavailability and manual price analysis remains separate. Leave the legacy provider and frozen bundle unchanged.
3. Point `NEXT_PUBLIC_API_URL` at the local API before building the existing dashboard. For a same-origin installation keep the normal default. The pilot browser suite expects a loopback API, an allowed origin of `http://127.0.0.1:3101` and the matching `PILOT_API_URL`.
4. For the genuine browser regression, use a copy of the migrated Phase 4 replay database with Agra, Achalda and Ajuha wheat, including the April 1, 2025 peers. In the dashboard directory run `npm run test:e2e -- decisions.spec.ts forecast.spec.ts`. Use `PLAYWRIGHT_PRODUCTION=1` for the built app. The separate `market.spec.ts` expects the smaller Phase 3 catalog. Never point test writes at a populated production database.

## Evidence boundaries

- `GET /api/v1/decisions/origins` returns `windows` with observed origin dates and `has_more`. Advance `offset` by 30 source series while true, including when an entire page lacks eligible histories.
- `POST /api/v1/decisions/simulate` accepts the exact series ID, origin, horizon, quantity, storage rate, storage loss, two cost schedules and an optional tolerance. Clients cannot set observed prices, model labels or actuals. Only the pinned relative point models may run. Origin must be on or after April 26, 2023 with all 90 days completed before October 1, 2025 and today. History is read through the origin. Subsequently observed prices are queried only after the simulation and can be absent.
- `POST /api/v1/decisions/what-if` adds a positive `hypothetical_price`. The backend calculates up to nine distinct price points in five percentage point steps between 80% and 120% of the manual input. No model, interval, distribution or actual outcome enters this path.
- `GET /api/v1/markets/compare` accepts `series_id`, `mode`, `quantity_q`, optional `offset`, historical `origin` and optional repeated JSON `quote` objects. Prefer the POST form with a `quotes` array for private cost inputs. Only complete submitted quotes on the displayed page are ranked. Reference plus up to 49 alternatives are returned. Advance offset by 49. Rankings do not span pages.
- All quotes in a comparison must match the reference commodity, variety, grade and exact observation date. Unknown variety and grade match only the same canonical blank. Location uses state, district and mandi. Live mode accepts only recent verified data.gov.in observations with a maximum age of 14 days in India and never backdates the freshness clock. A live ranking compares observed prices only.
- `POST /api/v1/mandi/recommend` is retained for older clients and labelled user-supplied. New decision flows use the database-backed endpoints. No response from the new routes authorizes selling or sending an alert.

## Calculation contract

Let Q be the original lot in quintals, P₀ the observed origin price and P₁ the price in the later scenario, both in INR per quintal. H is 30, 60 or 90 calendar days. Each 30 days is one billing month. Let S be monthly storage per initial quintal and L the percentage lost over the entire holding period. Each sale has its own transport, loading, unloading and other fixed lot expenses F and its own commission percentage C.

| Value | Calculation |
| --- | --- |
| Months M | H ÷ 30 |
| Saleable quantity Q₁ | Q × (1 − L ÷ 100), retaining fractional quintals |
| Gross at origin G₀ | round(Q × P₀) |
| Origin expenses E₀ | F₀ + round(G₀ × C₀ ÷ 100) |
| Origin net N₀ | G₀ − E₀ |
| Storage T | round(Q × S × M) |
| Later gross G₁ | round(Q₁ × P₁) |
| Later expenses E₁ | F₁ + round(G₁ × C₁ ÷ 100) + T |
| Later net N₁ | G₁ − E₁ |
| Additional proceeds Δ | N₁ − N₀ |
| Percentage change | round(100 × Δ ÷ N₀) when N₀ is positive, otherwise null |
| Continuous break-even | max(0, (N₀ + F₁ + T) ÷ (Q₁ × (1 − C₁ ÷ 100))) |
| Reported break-even | Lowest nonnegative price in integer paise for which the rounded later net is at least N₀. A monotone binary search accounts for gross and commission rounding. |
| Retrospective outcome | Substitute the exact target-day modal price for P₁ and retain the same hypothetical loss and costs. The calculated proceeds are not evidence of an executed trade. |
| Market difference | Each same-day market net minus reference net, using the same initial lot and no storage. Equal nets share a rank. |

Rounding is decimal half-up to two places. A model price is rounded to paise before calculating the lot. Unit price and gross are distinct. Every sale deducts each applicable expense once. Production costs, acquisition cost, financing, price slippage and any costs omitted by the user are outside the calculation. Net proceeds do not establish profitability. A user-selected rupee tolerance gives no preference when |Δ| is at most that amount. It defaults to zero. This is an arithmetic comparison without a statistical confidence threshold.

Enter up to three decimal places for quantity and two for money and percentages. Quantity must be positive and at most 1,000,000 q. Each input amount is capped at ₹1,000,000,000. Each percentage must be at least zero and below 100. Negative costs, nonfinite numbers, future origins, unknown units, duplicate quotes and unsupported horizons fail validation. A sale requires explicit transport, loading, unloading and commission. Other costs default to zero. The simulator starts at 20 q and zero costs as editable assumptions. In mandi comparison transport begins blank for each lot. Enter zero explicitly for a zero charge.

## Request example

Obtain the series ID and date from the origin catalog. Supply the same shape for the simulator without the final hypothetical-price field.

```json
{
  "series_id": "369483fa9df0d91a2913c0b0685c5e6472e948973d3dbc8db221d556fcaafaaf",
  "origin": "2025-04-01",
  "horizon_days": 30,
  "quantity_q": "20",
  "storage_inr_per_q_month": "50",
  "storage_loss_pct": "0",
  "now": {"transport_inr": "0", "loading_inr": "0", "unloading_inr": "0", "commission_pct": "0"},
  "future": {"transport_inr": "500", "loading_inr": "0", "unloading_inr": "0", "commission_pct": "0"},
  "hypothetical_price": "2600"
}
```

Read `status`, `inference_mode`, `active_advice`, `market`, `assumptions`, `estimate` and `subsequent` separately. Decimal amounts are serialized as strings. A missing estimate must remain unavailable. Never interpret unavailable data as a price of zero.
