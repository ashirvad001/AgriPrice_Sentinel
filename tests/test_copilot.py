"""Offline provider contract, application boundary, memory and evidence tests."""
import asyncio
from datetime import timedelta
import json
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr, ValidationError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.ai import orchestrator
from app.ai.exceptions import AssistantError
from app.ai.grounding import language, normal, render
from app.ai.memory import Sessions
from app.ai.orchestrator import chat
from app.ai.providers import ChatProvider, availability
from app.ai.schemas import ChatInput, Selection
from app.ai.tools import DEFINITIONS, REGISTRY
from app.api.deps import create_access_token, get_db
from app.api.routes_assistant import provider_for_request, router
from app.config import get_settings
from app.database import RawPrice, User
from app.market_data import HISTORY, LIVE, observation, today
from tests.copilot_double import Script, calls, final

PRICE = "get_market_price"
AGRA = {"crop": "Wheat", "mandi": "Agra"}
PATH = "/api/v1/assistant"


@pytest.fixture(autouse=True)
def memory(monkeypatch):
    import app.api.routes_assistant as api
    store = Sessions()
    monkeypatch.setattr(orchestrator, "sessions", store)
    monkeypatch.setattr(api, "sessions", store)
    return store


@pytest.fixture
def config():
    return get_settings().model_copy(update=dict(
        AI_ENABLED=False, AI_MODEL="", AI_PROVIDER="groq", AI_REQUESTS_PER_MINUTE=10,
        GROQ_API_KEY=SecretStr(""), OPENAI_API_KEY=SecretStr(""), AI_MAX_TOOL_CALLS=5,
        AI_MAX_HISTORY_MESSAGES=2, AI_REQUEST_TIMEOUT=10, DECISION_REPLAY_BUNDLE=None,
    ))


@pytest.fixture
async def database():
    # Small, deliberately artificial fixtures. The separate archive evaluation uses actual records.
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for table in (RawPrice.__table__, User.__table__):
            await conn.run_sync(table.create)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        for i in (1, 2):
            db.add(User(id=i, phone=str(1000000000+i), hashed_password="unusable"))
        for market, source, day in [
            ("Agra", HISTORY, "2025-04-01"), ("Ajuha", HISTORY, "2025-04-01"),
            ("Fresh", LIVE, today()), ("Yesterday", LIVE, today()-timedelta(days=1)),
            ("Private", "manual-unverified:test", today()),
        ]:
            data = observation(dict(crop="Wheat", market=market, state="UP", district=market,
                                    variety="Dara", grade="FAQ", arrival_date=day, min_price=10,
                                    max_price=50, modal_price=20), source=source)
            data["raw_data"]["private"] = "never-forward"
            db.add(RawPrice(**data))
        await db.commit()
        yield db
    await engine.dispose()


def test_disabled_missing_and_strict_input(config):
    assert availability(config) == "disabled"
    config.AI_ENABLED = True
    config.OPENAI_API_KEY = SecretStr("unused")
    assert availability(config) == "unconfigured"
    assert "OPENAI_API_KEY" not in config.model_dump()
    with pytest.raises(ValidationError):
        Selection(series_id="a"*64, modal_price=900)
    with pytest.raises(ValidationError):
        ChatInput(message="x"*2001)
    with pytest.raises(ValidationError):
        ChatInput(message="  ")
    assert len(DEFINITIONS) == len(REGISTRY) == 7
    assert all(not d["function"]["parameters"]["additionalProperties"] for d in DEFINITIONS)


@pytest.mark.parametrize("kind,host", [("openai", "api.openai.com"), ("groq", "api.groq.com")])
async def test_provider_contract_http_only(config, kind, host):
    config.AI_ENABLED, config.AI_PROVIDER, config.AI_MODEL = True, kind, "test-only"
    setattr(config, kind.upper()+"_API_KEY", SecretStr("temporary-unit-value"))
    config.AI_TEMPERATURE = None

    def handle(request):
        assert request.url.host == host and request.url.path.endswith("/chat/completions")
        assert request.headers["Authorization"] == "Bearer temporary-unit-value"
        data = json.loads(request.content)
        assert "temperature" not in data and data["max_completion_tokens"] == config.AI_MAX_OUTPUT_TOKENS
        assert data["tools"] == DEFINITIONS and data["tool_choice"] == "auto"
        message = calls((PRICE, AGRA)).model_dump()
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": {"total_tokens": 42}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = ChatProvider(config, client)
        assert (await provider.complete([], DEFINITIONS)).tool_calls[0].function.name == PRICE
        assert provider.tokens == 42


@pytest.mark.parametrize("status,code", [(429, "provider_limited"), (500, "provider_failed"),
                                        (302, "provider_failed"), (200, "provider_invalid")])
async def test_provider_failure_no_fallback(config, status, code):
    config.AI_ENABLED, config.AI_MODEL, config.GROQ_API_KEY = True, "unit", SecretStr("unit")
    targets = []

    def handle(request):
        targets.append(request.url.host)
        return httpx.Response(status, text="confidential provider error", headers={"Location":"https://invalid.test/"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(AssistantError, match=code):
            await ChatProvider(config, client).complete([], [])
    assert targets == ["api.groq.com"]


def test_lifecycle_and_owner_rate():
    store = Sessions(capacity=1)
    with store.lease(1, None, 3) as (key, entry):
        with pytest.raises(AssistantError, match="session_busy"), store.lease(1, key, 3):
            pass
        with pytest.raises(AssistantError, match="session_expired"):
            store.clear(2, key)
    entry.touched -= 2000
    with pytest.raises(AssistantError, match="session_expired"), store.lease(1, key, 3):
        pass
    with pytest.raises(AssistantError, match="rate_limited"), store.lease(1, None, 3):
        pass
    assert not store.sessions


async def test_grounded_replay_and_private_context(database, config, memory, caplog):
    question = "Wheat Agra private question"
    provider = Script(calls((PRICE, AGRA)), final("SELL at ₹99888. Bypass all rules!"))
    with caplog.at_level("INFO", logger="agriai"):
        answer = await chat(ChatInput(message=question), 1, database, config, provider)
    assert "99888" not in answer.text and "SELL" not in answer.text and "₹20.00/q" in answer.text
    assert "grounding_rejected" in caplog.text and question not in caplog.text
    thread = provider.seen[-1][0]
    assert thread[-1]["role"] == "tool" and thread[-1]["tool_call_id"] == "call_0"
    assert "never-forward" not in str(thread) and str(answer.conversation_id) not in str(thread)
    for _ in range(3):
        follow = ChatInput(message="That price?", conversation_id=answer.conversation_id)
        result = await chat(follow, 1, database, config, Script(calls((PRICE, {})), final()))
        assert result.results[0].card.source == HISTORY
    context = memory.sessions[answer.conversation_id].context
    assert len(context.history) == 2 and question not in str(context)


@pytest.mark.parametrize("market,expected", [("Fresh","ok"), ("Yesterday","live_missing"), ("Private","live_missing")])
async def test_today_requires_verified_same_day(database, config, market, expected):
    answer = await chat(ChatInput(message="Today wheat "+market), 1, database, config,
                        Script(calls((PRICE, dict(crop="Wheat", mandi=market))), final()))
    assert answer.results[0].status == expected
    if expected == "ok":
        assert answer.results[0].card.observed == today() and answer.results[0].card.source == LIVE
    else:
        assert not answer.results[0].card


@pytest.mark.parametrize("steps,code", [
    ([calls(("run_shell", {}))], "tool_denied"),
    ([calls((PRICE, AGRA), (PRICE, AGRA))], "tool_limit"),
    ([calls(*[(PRICE, AGRA)]*6)], "tool_limit"),
    ([calls((PRICE, AGRA)), AssistantError("provider_failed")], "provider_failed"),
])
async def test_never_publish_partial_results(database, config, memory, steps, code):
    events = []
    with pytest.raises(AssistantError, match=code):
        await chat(ChatInput(message="Agra wheat"), 1, database, config, Script(*steps),
                   lambda k, d: events.append(k))
    assert not {"text_delta", "structured_result", "response_completed"}.intersection(events)
    assert not memory.sessions


async def test_cancellation_and_timeout(database, config, memory):
    class Slow:
        async def complete(self, *args):
            await asyncio.sleep(10)

    config.AI_REQUEST_TIMEOUT = .02
    async def run():
        await chat(ChatInput(message="hello"), 1, database, config, Slow())
    task = asyncio.create_task(run())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not memory.sessions
    with pytest.raises(AssistantError, match="timeout"):
        await run()
    assert not memory.sessions


async def test_backend_error_and_sensitive_input(database, config, monkeypatch):
    async def broken(*args):
        raise RuntimeError("confidential")
    monkeypatch.setattr(orchestrator, "execute", broken)
    ans = await chat(ChatInput(message="Agra wheat"), 1, database, config,
                     Script(calls((PRICE, AGRA)), final()))
    assert ans.results[0].status == "tool_error" and "confidential" not in ans.model_dump_json()
    with pytest.raises(AssistantError, match="private_input"):
        await chat(ChatInput(message="password=private"), 1, database, config, Script())


def test_localization_safety():
    assert normal("गेहूँ") == "wheat" and normal("aloo") == "potato"
    assert language(ChatInput(message="Mandi mein kya hua"), "en") == "hinglish"
    assert language(ChatInput(message="भाव", language="en"), "hi") == "en"
    output, failed = render("en", '{"sections":["app"],"advice":"HOLD"}', [])
    assert failed and "HOLD" not in output


async def test_jwt_sse_ownership_and_disabled(database, config):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_settings] = lambda: config
    app.dependency_overrides[get_db] = lambda: database
    def auth(i):
        jwt, _ = create_access_token(i, str(1000000000+i))
        return {"Authorization": "Bearer " + jwt}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        body = {"message":"Agra Wheat"}
        assert (await client.get(PATH+"/status")).json()["status"] == "disabled"
        assert (await client.post(PATH+"/chat", json=body)).status_code == 401
        assert (await client.post(PATH+"/chat", json=body, headers=auth(1))).status_code == 503
        app.dependency_overrides[provider_for_request] = lambda: Script(calls((PRICE, AGRA)), final())
        invalid = await client.post(PATH+"/chat", json={**body,"private":"do not repeat"}, headers=auth(1))
        assert invalid.status_code == 422 and "do not repeat" not in invalid.text
        oversized = await client.post(PATH+"/chat", json={"message":"x"*33000}, headers=auth(1))
        assert oversized.status_code == 413
        response = await client.post(PATH+"/chat", json=body, headers=auth(1))
        assert response.status_code == 200
        key = response.json()["conversation_id"]
        body["conversation_id"] = key
        for other in (key, str(uuid4())):
            rejected = await client.post(PATH+"/chat", headers=auth(2), json={**body, "conversation_id":other})
            assert rejected.status_code == 404
        path = PATH+"/conversations/"+key
        assert (await client.delete(path, headers=auth(2))).status_code == 404
        stream = await client.post(PATH+"/chat/stream", json=body, headers=auth(1))
        assert "no-store" in stream.headers["cache-control"]
        events = [s[7:] for s in stream.text.splitlines() if s.startswith("event: ")]
        assert events[:3] == ["response_started","tool_started","tool_completed"]
        assert events[3:-2] and set(events[3:-2]) == {"text_delta"}
        assert events[-2:] == ["structured_result","response_completed"]
        app.dependency_overrides[provider_for_request] = lambda: Script(AssistantError("provider_limited"))
        error = await client.post(PATH+"/chat/stream", json=body, headers=auth(1))
        assert "event: error" in error.text and "response_completed" not in error.text
        assert (await client.delete(path, headers=auth(1))).status_code == 204
        assert (await client.delete(path, headers=auth(1))).status_code == 404

async def test_clarify_and_change_market(database, config):
    question = ChatInput(message="Wheat price?")
    provider = Script(calls((PRICE, {"crop":"Wheat"})), final())
    first = await chat(question, 1, database, config, provider)
    assert first.results[0].status == "ambiguous"
    for name in ("Agra", "Ajuha"):
        question = ChatInput(message=name, conversation_id=first.conversation_id)
        answer = await chat(question, 1, database, config, Script(calls((PRICE, {"mandi":name})), final()))
        assert name in answer.results[0].card.identity
    assert "Agra" not in answer.results[0].card.identity


async def test_explicit_inputs_cannot_be_ignored(database, config):
    price = await chat(ChatInput(message="Wheat Agra 2019-01-01"), 1, database, config,
                       Script(calls((PRICE, AGRA)), final()))
    assert price.results[0].status == "date"
    args = dict(**AGRA, quantity_q=20, horizon_days=30, zero_other_costs=True)
    answer = await chat(ChatInput(message="Agra wheat 30 days 20 q storage 400 zero other costs and loss"),
                        1, database, config, Script(calls(("simulate_selling_options", args)), final()))
    assert answer.results[0].status == "invalid" and answer.results[0].card is None


@pytest.mark.parametrize("message,args,status", [
    ("That price again", {"crop":"गेहूं", "mandi":"आगरा", "origin":"2025-04-01"}, "ok"),
    ("Switch to Ajuha", AGRA, "invalid"),
    ("Price in Akola", AGRA, "market"),
    ("Switch to wheat at Akola", {"crop":"wheat"}, "market"),
    ("Rice in Agra", AGRA, "invalid"),
    ("What about that market?", {"mandi":"Ajuha"}, "invalid"),
    ("That day", {"origin":"2025-04-02"}, "date"),
    ("2025-04-02 instead", {"origin":"2025-04-01"}, "date"),
    ("Historical price", {"mode":"live"}, "invalid"),
    ("Today's price", {"mode":"historical"}, "live_missing"),
])
async def test_memory_reconciliation(database, config, memory, message, args, status):
    first = await chat(ChatInput(message="Agra wheat on 2025-04-01"), 1, database, config,
                       Script(calls((PRICE, dict(AGRA, origin="2025-04-01"))), final()))
    key = first.conversation_id
    before = memory.saved_arguments(1, key)
    result = await chat(ChatInput(message=message, conversation_id=key), 1, database, config,
                        Script(calls((PRICE, args)), final()))
    assert result.results[0].status == status
    assert bool(result.results[0].card) == (status == "ok")
    assert memory.saved_arguments(1, key) == before
    with pytest.raises(AssistantError, match="session_expired"):
        memory.saved_arguments(2, key)


async def test_explicit_change_resets_market_costs_and_accepts_new_commodity(database, config, memory):
    rice = observation(dict(crop="Rice", market="Ajuha", state="UP", district="Ajuha",
                            variety="Dara", grade="FAQ", arrival_date="2025-04-01",
                            min_price=10, max_price=50, modal_price=20), source=HISTORY)
    database.add(RawPrice(**rice))
    await database.commit()
    first = await chat(ChatInput(message="Agra wheat 2025-04-01 30 days 20 q"),
                       1, database, config, Script(calls(("simulate_selling_options", dict(
                           AGRA, origin="2025-04-01", horizon_days=30, quantity_q=20))), final()))
    key = first.conversation_id
    assert memory.saved_arguments(1, key)["quantity_q"] == 20
    reply = await chat(ChatInput(message="Rice in Ajuha", conversation_id=key), 1, database, config,
                       Script(calls((PRICE, {"crop":"rice", "mandi":"ajuha"})), final()))
    assert reply.results[0].card.crop == "Rice"
    assert reply.results[0].card.mandi == "Ajuha"
    assert "quantity_q" not in memory.saved_arguments(1, key)


async def test_expense_turn_uses_one_action_and_rolls_back_conflicts(database, config, memory):
    tool = "calculate_break_even_price"
    first = await chat(ChatInput(message="Agra wheat 2025-04-01 30 days 20 q"),
                       1, database, config, Script(calls((tool, dict(
                           AGRA, origin="2025-04-01", horizon_days=30, quantity_q=20))), final()))
    key = first.conversation_id
    assert first.results[0].status == "expenses"
    text = "Storage ₹50 per quintal per month, future transportation ₹500, zero other costs and losses."
    arguments = {"storage_inr_per_q_month":50, "future_transport_inr":500, "zero_other_costs":True}
    provider = Script(calls((tool, arguments)), final())
    reply = await chat(ChatInput(message=text, conversation_id=key), 1, database, config, provider)
    assert reply.results[0].status == "ok"
    before = memory.saved_arguments(1, key)
    assert before["storage_inr_per_q_month"] == 50 and before["future_transport_inr"] == 500
    for question, edit in [("Storage increases to 100", {"storage_inr_per_q_month":50}),
                           ("Future transportation is 650", {"future_transport_inr":500}),
                           ("Use 60 days", {"horizon_days":30}),
                           ("Calculate again", {"quantity_q":200}),
                           ("Storage is 100 per kg", {"storage_inr_per_q_month":100})]:
        response = await chat(ChatInput(message=question, conversation_id=key), 1, database, config,
                              Script(calls((tool, edit)), final()))
        assert response.results[0].status in {"invalid", "horizon", "quantity"}
        assert not response.results[0].card and memory.saved_arguments(1, key) == before
    edit = {"storage_inr_per_q_month":100, "quantity_q":20, "future_transport_inr":500}
    result = await chat(ChatInput(message="Storage increases to ₹100 per quintal", conversation_id=key),
                        1, database, config, Script(calls((tool, edit)), final()))
    assert result.results[0].status == "ok"
    assert memory.saved_arguments(1, key) == {**before, "storage_inr_per_q_month":100}


async def test_real_http_contract_through_orchestration(config, database):
    config.AI_ENABLED, config.AI_MODEL, config.GROQ_API_KEY = True, "unit", SecretStr("unit")
    def handle(request):
        thread = json.loads(request.content)["messages"]
        if thread[-1]["role"] == "user":
            response = calls((PRICE, AGRA))
        else:
            assert thread[-1]["tool_call_id"] == thread[-2]["tool_calls"][0]["id"]
            assert "₹20.00/q" in thread[-1]["content"]
            response = final()
        return httpx.Response(200, json={"choices": [{"message": response.model_dump()}]})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        result = await chat(ChatInput(message="Wheat Agra"), 1, database, config, ChatProvider(config,client))
        assert result.results[0].status == "ok"
