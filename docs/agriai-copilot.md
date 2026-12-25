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
| `AI_ROUTING_MODE` | `native` by default, or `structured` for the Groq 20B pilot. See [the routing and retrieval guide](structured-routing-rag.md). |
| `AI_MODEL` | Required tool-capable Chat Completions model ID from the selected account. No default model. |
| `GROQ_API_KEY` | Set only for Groq with `AI_PROVIDER=groq`. |
| `OPENAI_API_KEY` | Set only for OpenAI with `AI_PROVIDER=openai`. |
| `AI_TEMPERATURE` | Defaults to 0.1. Leave empty to omit for incompatible models. |
| `AI_MAX_OUTPUT_TOKENS` | 600 completion tokens per call by default. At most four model rounds, including the final plan. |
| `AI_REQUEST_TIMEOUT` | 35 seconds per turn by default. Individual tools are capped at 15 seconds. |
| `AI_MAX_TOOL_CALLS` | Five total by default. Repeated call IDs or arguments are rejected. |
| `AI_MAX_HISTORY_MESSAGES` | Retain up to eight recent tool/status entries by default. |
| `AI_REQUESTS_PER_MINUTE` | Ten turns per user by default across all conversations in this process. |

Restart FastAPI after changing settings. Configured means that local settings are present. The API records connectivity only after a successful provider reply in that process. A command-line check is independent of this signal. No automatic retries or other-provider transmission occur. A manual retry starts a new turn and may incur another charge.

The adapter uses pinned HTTPX with the [OpenAI Chat Completions interface](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) and [function calling](https://developers.openai.com/api/docs/guides/function-calling), or [Groq's compatible endpoint](https://console.groq.com/docs/openai), [local tool calling](https://console.groq.com/docs/tool-use/local-tool-calling) and [request parameters](https://console.groq.com/docs/api-reference). It passes the question, limited structured context and compact evidence to that provider. Keep sensitive information out of questions. Input screening can miss personal data.

## Groq verification

Groq lists [openai/gpt-oss-20b](https://console.groq.com/docs/model/openai/gpt-oss-20b) as a multilingual model with a 131,072-token context and a maximum output of 65,536 tokens. It costs less per input and output token than the larger GPT-OSS variant in the [production catalog](https://console.groq.com/docs/models). Hindi and Hinglish quality require real model and human evaluation. Groq's [tool support table](https://console.groq.com/docs/tool-use/overview) lists native function calls and JSON mode, with sequential calls for GPT-OSS. The adapter requests [low reasoning effort](https://console.groq.com/docs/reasoning) with reasoning omitted. [Strict JSON schemas](https://console.groq.com/docs/structured-outputs) are used for tool-free finalization in native mode and for one separate, non-streaming extraction in structured mode. Tool-enabled rounds can still return a plan, validated locally. The browser receives buffered, validated text via the application's own stream.

Use the following backend settings **only when prepared for provider usage**. Edit just these entries in the existing root `.env`. Keep other entries intact. Replace the placeholder privately with a key from [Groq Console](https://console.groq.com/keys). Never place keys in the Next.js environment. Keep `AI_ENABLED=false` to disable chat.

```dotenv
AI_ENABLED=true
AI_PROVIDER=groq
AI_MODEL=openai/gpt-oss-20b
GROQ_API_KEY=REPLACE_WITH_YOUR_PRIVATE_GROQ_KEY
AI_TEMPERATURE=0.1
AI_MAX_OUTPUT_TOKENS=768
AI_REQUEST_TIMEOUT=35
AI_MAX_TOOL_CALLS=3
AI_MAX_HISTORY_MESSAGES=8
AI_REQUESTS_PER_MINUTE=10
```

Replace the entire placeholder with the key. Do not add angle brackets. The first command performs **no network requests** and returns a nonzero status when setup is incomplete. Run from the repository root using the project Python environment. It exercises timeout and rate-limit handling with local failure simulations.

```bash
python scripts/verify_ai_provider.py
```

The following commands can generate billable tokens. For free-only verification first check that [Groq Billing](https://console.groq.com/settings/billing) shows Free for the organization owning the key. A valid key and model listing alone cannot confirm this. Run the verifier only within the authorized plan and scope. It checks the configured account's model list, then makes at most three completions for simple generation, a single function request and validated JSON. It never invokes the requested catalog function in this protocol check. A missing catalog entry or failure ends the check. No prompts, responses, headers or keys are printed.

```bash
python scripts/verify_ai_provider.py --live --approve-usage
python -m tests.evaluate_copilot --live --approve-usage --suite smoke --limit 1
```

The second command tests actual model selection among all seven tools with local services. Use the migrated pilot database and the reviewed bundles described above. After reviewing the one-turn result and approving the additional cost, use `--limit 5` for the conversation through the storage update, or `--limit 10` for all ten questions. Each invocation starts over. Up to four model calls per turn are possible. Live runs check the catalog once, wait 65 seconds between turns, abort on request errors, and never substitute scripts. The live limit is ten questions per invocation. `--suite archive` selects a prefix of the original cases. Application limits and the provider's organization limits are independent.

Consult [account limits](https://console.groq.com/settings/limits) before testing. Groq's [public limit table](https://console.groq.com/docs/rate-limits) lists 10 RPM, 100 RPD, 8K TPM and 200K TPD on the free plan for this model. The [production catalog](https://console.groq.com/docs/models) lists 1,000 RPM and 250K TPM on the developer plan. Actual entitlements can differ. The adapter honors numeric retry delays, with a 60-second local cooldown by default. A CLI success does not authorize more calls. No live evaluation is launched on startup.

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

- Public `GET /api/v1/assistant/status` returns disabled, unconfigured, configured, verified, unavailable, auth_failed or rate_limited. The API caches a positive signal for five minutes. Failure states are temporary. Checking status never contacts the provider. The dashboard polls this passive signal and refreshes after a turn.
- Authenticated `POST /api/v1/assistant/chat` accepts `{"message":"Show historical wheat markets","language":"auto"}`. Reuse the returned `conversation_id` on follow-ups. The optional `selection` schema is in `app/ai/schemas.py`.
- `POST /api/v1/assistant/chat/stream` uses the same bearer-authenticated body. SSE emits `response_started`, `tool_started`, `tool_completed`, then validated `text_delta`, `structured_result` and `response_completed`, or a terminal `error`. Activity is immediate. Text is chunked after validation. Disable proxy buffering and allow time for the configured turn deadline. Abort the fetch to stop generation. Server cancellation cannot retract an already submitted provider request.
- `DELETE /api/v1/assistant/conversations/{conversation_id}` clears the owner's context. Expired or foreign sessions return 404. Concurrent turns on one session are rejected.

The backend retains canonical selections, user assumptions, language, mode and bounded tool statuses in memory. Market changes reset incompatible state. There are at most eight sessions per user and 512 total, with 30-minute lazy expiry. The UI keeps up to 24 turns in page memory. Reloads, restarts and process changes can lose context. Use a single API worker for the pilot. For replicas, move owner-scoped state, leases and rate counters to shared Redis with atomic operations, expiry, protected transport and a deletion policy. Avoid retaining raw transcripts. Structured log messages record timings, fixed tool names, outcomes, rejected plans and reported token totals.

### Interpreting live verification

The initial planning request contains names of saved market fields and assumptions.
The backend resolves their values. The current question and compact evidence from
tool results still go to the configured provider. A single price on a specified date
uses `get_market_price`. A range or trend uses `get_price_history`. Optional inputs
are omitted when unknown. Monetary amounts use JSON numbers in the stated units.

Live evaluations print one sanitized row after each question and pause 65 seconds
between questions. Groq's numeric request and token counters, when present, refer
to the last completion request in that turn. They do not establish a billing plan.
An error or a zero remaining daily request count stops the run. Count attempted
questions separately from requested questions. Missing token usage stays unknown.

Extra arguments fail strict grading even if they describe the right market.
`argument_extraction` keeps the existing exact comparison after normalization.
`semantic_arguments` separately checks that the same tools and all current inputs
were supplied. It accepts redundant fields only when they match an owner-scoped
snapshot taken before the turn. A later result cannot justify an earlier argument.
Market and date changes invalidate the previous scenario. The overall pass count
still uses the strict checks. Both extraction metrics are null in scripted runs.

The planner can select any registered tool. A forecast referencing a saved
observation needs only the duration. A cost-only follow-up can edit the stored
scenario without restating its market. Use a JSON integer for days, numbers for
amounts and a boolean for an explicit confirmation of zero remaining costs and
losses. Omit unknown values. The backend validates each edit in the current
message, including repeated values. A partially specified transport charge stays
in private session state until the user supplies or confirms the remaining costs.

`mismatched_fields` contains schema names only. For `provider_function`, the optional
`tool_rejection` category summarizes recognized validation messages. `rejected_fields`
only lists known field names found in validation paths. An unspecified
category means the provider supplied no recognized reason. Keep raw provider errors,
failed generations, argument values and authorization headers out of reports.

## Offline verification

- Run `python -m pytest tests/test_copilot.py tests/test_provider_verification.py -q` from the root with test database settings. Provider HTTP tests use HTTPX MockTransport. Unit database rows are synthetic fixtures.
- Run `python -m tests.evaluate_copilot` against a disposable copy of the Phase 5 archive with Agra, Ajuha, Achalda, same-day peers and the pinned research bundle. Use the default rate and tool limits. The 56 JSONL cases specify **scripted calls** and assertions. This measures validation, calculation, localization, evidence and event handling. It cannot establish LLM tool selection, extraction accuracy, provider latency or general translation quality.
- Run `python -m tests.evaluate_copilot --suite smoke` for the ten-turn **scripted** conversation. The evaluator saves JSON under `~/.agriprice/evaluations` by default. Use `--output-dir` for another directory outside the repository. Outputs contain case numbers, expected and observed status codes, approved tool names, timings and check results. Live-only tool selection compares the ordered function names. Argument scoring compares validated fields after alias, date and default normalization. Extra arguments count as mismatches. Scripted scores for both are null.
- Numerical checks compare selected amounts with archived expectations. Grounding checks verify provenance, deterministic rendering and monetary values in evidence. Clarification and abstention check expected behavior. Language scores check the selected language and script or common words, without measuring fluency. Timing includes model loading on the first forecast and excludes deliberate pacing. Usage is reported only when returned by the provider. The optional standard-price estimate uses the [Groq model page](https://console.groq.com/docs/model/openai/gpt-oss-20b) rates of USD 0.17 input, 0.09 cached input and 0.36 output per million tokens. Without reported cache hits, the estimate treats input as uncached. Verify prices before relying on estimates. Bills can differ with free allowances, tier and discounts.
- For a real local dashboard round trip use a disposable migrated SQLite copy, `AI_ENABLED=false`, `DISPOSABLE_PILOT=1`, and include `http://127.0.0.1:3101` in CORS. Start `python -m tests.run_copilot_pilot` from the root. This test-only process overrides the provider and its status. Browser tests register temporary accounts in the copy. In `dashboard` set both `PILOT_API_URL` and `NEXT_PUBLIC_API_URL` to `http://127.0.0.1:8155`, set `COPILOT_TEST=1` and run `npm run test:e2e`. For production run `npm run build`, then set `PLAYWRIGHT_PRODUCTION=1` and repeat. Select an installed browser using `PLAYWRIGHT_CHANNEL` if necessary. Remove pilot variables before a standard build.
- Against the normal API with AI disabled, use the decision and frozen replay pilots plus `copilot-disabled.spec.ts`. The original `market.spec.ts` uses the smaller market pilot. Without pilot variables, run `npm run typecheck`, `npm run lint`, `npm run build` and the standard Playwright suite.

Real-provider verification requires separate approval and a chosen account/model. Compare actual function names and arguments against the case expectations. Keep provider errors and token usage separate from offline results. With structured routing, [optional document search](structured-routing-rag.md#phase-7b-document-answers) supports historical background on MSP, eNAM and PM-Kisan. The seven native tools remain unchanged. Weather, current policy, personal eligibility and model accuracy are outside this pilot.
