# AgriAI Copilot

The dashboard at `/dashboard/assistant` sends authenticated questions to FastAPI. Copilot is optional. It does not activate WhatsApp, schedule actions, retrain models or issue selling instructions.

## Local setup

Use Python 3.12 or 3.13, the existing `requirements.txt` and the dashboard lockfile. Configure the API's private environment with `SECRET_KEY`, `DATABASE_URL` and `CORS_ORIGINS` (include the dashboard origin, normally `http://localhost:3001`). Use an existing migrated database with genuine observations. See [market setup](market-data.md), [frozen replay](xgboost-replay.md) and [decision scenarios](decision-assistant.md). No Copilot migration or new dependency is needed.

For the existing historical pilot set `FORECAST_PROVIDER=xgboost`, `XGBOOST_BUNDLE` to the reviewed frozen package and `DECISION_REPLAY_BUNDLE` to the pinned research package. Keep these separate. A missing or incompatible package makes its estimates unavailable. Copilot never trains a replacement.

From the repository root run `python -m uvicorn app.app:app --host 127.0.0.1 --port 8000`. In another terminal enter `dashboard`, set `NEXT_PUBLIC_API_URL` to the API origin if cross-origin, then run `npm ci` and `npm run dev`. Sign in with a registered user. Demo mode cannot send requests. Opening an Ask AgriAI draft makes no model request.

## One backend provider

Copy the variable names in [.env.example](../.env.example) into private backend configuration. Keep all keys out of browser builds, source control and logs. Check the selected account's supported tool models and pricing before enabling.

| Setting | Behavior |
| --- | --- |
| `AI_ENABLED` | Defaults to `false`. Enable only with approval for provider usage. |
| `AI_PROVIDER` | `groq` or `openai`. No fallback or redirects. |
| `AI_MODEL` | Required tool-capable Chat Completions model ID from the selected account. No default model. |
| `GROQ_API_KEY` | Set only for Groq with `AI_PROVIDER=groq`. |
| `OPENAI_API_KEY` | Set only for OpenAI with `AI_PROVIDER=openai`. |
| `AI_TEMPERATURE` | Defaults to 0.1. Leave empty to omit for incompatible models. |
| `AI_MAX_OUTPUT_TOKENS` | 600 completion tokens per call by default. At most four model rounds, including the final plan. |
| `AI_REQUEST_TIMEOUT` | 35 seconds per turn by default. Individual tools are capped at 15 seconds. |
| `AI_MAX_TOOL_CALLS` | Five total by default. Repeated call IDs or arguments are rejected. |
| `AI_MAX_HISTORY_MESSAGES` | Retain up to eight recent tool/status entries by default. |
| `AI_REQUESTS_PER_MINUTE` | Ten turns per user by default across all conversations in this process. |

Restart FastAPI after configuration changes. Status reports local configuration only. A configured provider may still reject credentials, quotas, the model or sampling options. No automatic retries or other-provider transmission occur. A manual retry starts a new turn and may incur another charge.

The adapter uses pinned HTTPX with the [OpenAI Chat Completions interface](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) and [function calling](https://developers.openai.com/api/docs/guides/function-calling), or [Groq's compatible endpoint](https://console.groq.com/docs/openai), [local tool calling](https://console.groq.com/docs/tool-use/local-tool-calling) and [request parameters](https://console.groq.com/docs/api-reference). It passes the question, limited structured context and compact evidence to that provider. Keep sensitive information out of questions. Input screening can miss personal data.

## Execution and evidence

1. `app/api/routes_assistant.py` checks JWT ownership, validates requests and applies private no-store responses. The application accepts at most 32 KiB for the request and 2,000 characters for the question.
2. `app/ai/orchestrator.py` sends typed function definitions. Only names in `tools.py` can execute. Calls have closed Pydantic schemas and execute serially. Tool responses refer to the provider's call ID. Hostnames and database operations are fixed in code.
3. `markets.py` and `calculations.py` reuse the existing services. Dashboard handoffs carry identifiers and user assumptions in a short-lived tab-local draft. The API re-fetches observations and estimates. It rejects client price and model result fields.
4. The provider generates a constrained JSON section plan. `grounding.py` renders localized, approved text and evidence from validated records. Free-form output, unsupported claims and hidden reasoning never reach the dashboard. An invalid plan falls back to evidence or an unavailable response. There is no offline pretend assistant.

| Tool | Scope |
| --- | --- |
| `lookup_catalog` | Up to 12 exact series with latest qualifying dates. Narrow the crop, market, district, variety or grade when ambiguous. |
| `get_market_price` | Verified archive quote or today's verified data.gov.in quote in IST. No archival fallback for live requests. |
| `get_price_history` | Observed points within the 120-day lookback, minimum, maximum, mean and count. Use ISO dates. |
| `get_price_forecast` | 30/60/90-day historical estimates. Dashboard replay reuses the fingerprint-checked frozen XGBoost path. Other historical estimates use the pinned research candidate. |
| `compare_mandis` | Phase 5 same-day matching by product, variety and grade. Net proceeds require user-entered expense schedules. |
| `simulate_selling_options` | Historical research scenario or a labelled user hypothetical. Any subsequent observed result is separate. |
| `calculate_break_even_price` | Phase 5 paise-rounded threshold after loss and costs, independent of forecast availability. |

English, Hindi and Hinglish are supported through language selection, common aliases and localized response templates. Database identities, units, dates and model IDs stay intact. For precise inputs use the simulator and comparison forms. Simple text inputs can use “Wheat Agra 2025-04-01, 30 days 20 q storage 50 future transport 500 zero other costs and loss”. Storage is per quintal per 30-day block. Transport is per lot. Use “Agra transport 200, Ajuha transport 600” for pair quotes and explicitly state if other costs and loss are zero. Ambiguous or unverified inputs may require clarification.

## API and memory

- Public `GET /api/v1/assistant/status` returns disabled, unconfigured or configured.
- Authenticated `POST /api/v1/assistant/chat` accepts `{"message":"Show historical wheat markets","language":"auto"}`. Reuse the returned `conversation_id` on follow-ups. The optional `selection` schema is in `app/ai/schemas.py`.
- `POST /api/v1/assistant/chat/stream` uses the same bearer-authenticated body. SSE emits `response_started`, `tool_started`, `tool_completed`, then validated `text_delta`, `structured_result` and `response_completed`, or a terminal `error`. Activity is immediate. Text is chunked after validation. Disable proxy buffering and allow time for the configured turn deadline. Abort the fetch to stop generation. Server cancellation cannot retract an already submitted provider request.
- `DELETE /api/v1/assistant/conversations/{conversation_id}` clears the owner's context. Expired or foreign sessions return 404. Concurrent turns on one session are rejected.

The backend retains canonical selections, user assumptions, language, mode and bounded tool statuses in memory. Market changes reset incompatible state. There are at most eight sessions per user and 512 total, with 30-minute lazy expiry. The UI keeps up to 24 turns in page memory. Reloads, restarts and process changes can lose context. Use a single API worker for the pilot. For replicas, move owner-scoped state, leases and rate counters to shared Redis with atomic operations, expiry, protected transport and a deletion policy. Avoid retaining raw transcripts. Structured log messages record timings, fixed tool names, outcomes, rejected plans and reported token totals.

## Offline verification

- Run `python -m pytest tests/test_copilot.py -q` from the root with test database settings. Provider HTTP tests use HTTPX MockTransport. Unit database rows are synthetic fixtures.
- Run `python -m tests.evaluate_copilot` against a disposable copy of the Phase 5 archive with Agra, Ajuha, Achalda, same-day peers and the pinned research bundle. Use the default rate and tool limits. The 56 JSONL cases specify **scripted calls** and assertions. This measures validation, calculation, localization, evidence and event handling. It cannot establish LLM tool selection, extraction accuracy, provider latency or general translation quality.
- For a real local dashboard round trip use a disposable migrated SQLite copy, `AI_ENABLED=false`, `DISPOSABLE_PILOT=1`, and include `http://127.0.0.1:3101` in CORS. Start `python -m tests.run_copilot_pilot` from the root. This test-only process overrides the provider and its status. Browser tests register temporary accounts in the copy. In `dashboard` set both `PILOT_API_URL` and `NEXT_PUBLIC_API_URL` to `http://127.0.0.1:8155`, set `COPILOT_TEST=1` and run `npm run test:e2e`. For production run `npm run build`, then set `PLAYWRIGHT_PRODUCTION=1` and repeat. Select an installed browser using `PLAYWRIGHT_CHANNEL` if necessary. Remove pilot variables before a standard build.
- Against the normal API with AI disabled, use the decision and frozen replay pilots plus `copilot-disabled.spec.ts`. The original `market.spec.ts` uses the smaller market pilot. Without pilot variables, run `npm run typecheck`, `npm run lint`, `npm run build` and the standard Playwright suite.

Real-provider verification requires separate approval and a chosen account/model. Compare actual function names and arguments against the case expectations. Keep provider errors, tokens and cost separate from offline results. Government schemes, MSP, documents, weather and model accuracy lack a verified tool here. Phase 7 can add a separately authorized read-only retrieval tool, typed evidence with verified document IDs and source locations, and citation checks at the rendering boundary. No document retrieval is enabled in this phase.
