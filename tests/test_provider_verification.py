"""Contract checks use isolated HTTPX transports and never call an external provider."""
import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from app.ai.calculations import scenario
from app.ai.exceptions import AssistantError
from app.ai.grounding import normalize_dates
from app.ai.markets import Need
from app.ai.memory import Context
from app.ai.prompts import messages
from app.ai.providers import ChatProvider, configuration_error
from app.ai.providers.diagnostics import GROQ_MODEL, Health
from app.ai.schemas import Selection, Simulate
from app.ai.tools import DEFINITIONS, REGISTRY
from app.config import get_settings
from scripts.verify_ai_provider import verify
from tests.copilot_double import calls, final
from tests.evaluate_copilot import cases_for, compare_calls, evaluate, groq_limits, mismatched_fields


@pytest.fixture
def config():
    return get_settings().model_copy(update=dict(AI_ENABLED=True, AI_MODEL=GROQ_MODEL, AI_PROVIDER="groq",
        GROQ_API_KEY=SecretStr("test-only-value"), OPENAI_API_KEY=SecretStr("alternative-test-only"),
        AI_MAX_OUTPUT_TOKENS=768, AI_REQUEST_TIMEOUT=5))


def response(message):
    return httpx.Response(200, json={
        "choices":[{"message":message.model_dump(), "finish_reason":"tool_calls" if message.tool_calls else "stop"}],
        "usage":{"prompt_tokens":100, "completion_tokens":20,
                 "prompt_tokens_details":{"cached_tokens":40}, "total_tokens":120},
    })


@pytest.mark.parametrize("live,approved", [(False, False), (False, True), (True, False)])
async def test_preflight_never_sends_without_both_flags(config, live, approved):
    def forbidden(request):
        pytest.fail("Unexpected network attempt")
    result = await verify(config, live=live, approve_usage=approved, transport=httpx.MockTransport(forbidden))
    assert result["configuration"] == "ready" and result["network_requests"] == 0
    assert result["connectivity"] == "unverified"
    assert result["offline_failure_checks"] == {"provider_limited":True, "timeout":True}
    assert "test-only" not in str(result)


@pytest.mark.parametrize("value", ["", "  ", "<YOUR_GROQ_API_KEY>", "REPLACE_WITH_PRIVATE_KEY", "bad\nheader"])
async def test_placeholder_is_never_used(config, value):
    config.GROQ_API_KEY = SecretStr(value)
    assert configuration_error(config) == "missing_key"
    report = await verify(config, live=True, approve_usage=True,
                          transport=httpx.MockTransport(lambda _: pytest.fail("Network attempt")))
    assert report["configuration"] == "missing_key" and report["network_requests"] == 0
    if value.startswith("<"):
        assert "angle brackets" in report["diagnostic"] and value not in str(report)


async def test_sequential_groq_contract_and_cost(config):
    requests = []
    def handle(request):
        requests.append(request.method)
        assert request.url.host == "api.groq.com"
        if request.method == "GET":
            assert request.url.path == "/openai/v1/models"
            return httpx.Response(200, json={"data":[{"id":GROQ_MODEL,"active":True}]})
        body = json.loads(request.content)
        assert body["include_reasoning"] is False and body["reasoning_effort"] == "low"
        assert 0 < body["max_completion_tokens"] <= 384
        if len(requests) == 2:
            assert "tools" not in body and "response_format" not in body
            return response(final("READY"))
        if len(requests) == 3:
            assert body["parallel_tool_calls"] is False and "response_format" not in body
            assert body["tools"] == DEFINITIONS[:1] and body["tool_choice"] == "auto"
            return response(calls(("lookup_catalog", {"crop":"Wheat"})))
        assert "tools" not in body
        schema = body["response_format"]["json_schema"]
        assert schema["strict"] and schema["schema"]["additionalProperties"] is False
        return response(final('{"sections":["app"]}'))
    result = await verify(config, live=True, approve_usage=True, transport=httpx.MockTransport(handle))
    assert requests == ["GET","POST","POST","POST"]
    assert result["structured_response"] == "passed" and result["authentication"] == "verified"
    assert result["usage"]["input_tokens"] == 300 and result["usage"]["output_tokens"] == 60
    assert result["usage"]["estimated_usd"] == pytest.approx((180*.17+120*.09+60*.36)/1e6)
    assert "test-only" not in str(result)


@pytest.mark.parametrize("status,code,expected", [
    (401,"invalid_api_key","provider_auth"), (403,"forbidden","provider_access"),
    (404,"missing","provider_model"), (429,"rate_limit_exceeded","provider_limited"),
    (429,"insufficient_quota","provider_quota"), (400,"model_decommissioned","provider_model"),
    (400,"invalid_tool_schema","provider_schema"), (400,"tool_use_failed","provider_function"),
    (400,"json_validate_failed","provider_structured"), (504,"timeout","timeout"),
])
async def test_redaction_and_no_retry(config, status, code, expected):
    requests = []
    def handle(request):
        requests.append(request.url.host)
        return httpx.Response(status, json={"error":{"code":code,"message":"test-only-value confidential"}})
    report = await verify(config, live=True, approve_usage=True, transport=httpx.MockTransport(handle))
    assert report["error"] == expected and requests == ["api.groq.com"]
    if expected == "provider_auth":
        assert report["authentication"] == "failed" and report["connectivity"] == "verified"
    assert "confidential" not in str(report) and "test-only" not in str(report)


async def test_bad_output_stays_a_failure(config):
    sequence = iter([
        httpx.Response(200,json={"data":[{"id":GROQ_MODEL}]}),
        response(final("READY")), response(calls(("lookup_catalog", {"crop":"Wheat"}))),
        response(final('{"sections":["app"],"claim":"unverified"}')),
    ])
    report = await verify(config, live=True, approve_usage=True, transport=httpx.MockTransport(lambda _:next(sequence)))
    assert report["error"] == "provider_structured" and "structured_response" not in report


async def test_absent_model_stops_before_generation(config):
    def handle(request):
        assert request.method == "GET"
        return httpx.Response(200,json={"data":[{"id":GROQ_MODEL,"active":False}]})
    report = await verify(config, live=True, approve_usage=True, transport=httpx.MockTransport(handle))
    assert report["authentication"] == report["connectivity"] == "verified"
    assert report["model_available"] is False and report["error"] == "provider_model"
    assert report["usage"]["requests"] == 0


async def test_passive_health_and_rate_limit(config, monkeypatch):
    now = [0.]
    monkeypatch.setattr("app.ai.providers.diagnostics.time", SimpleNamespace(monotonic=lambda:now[0]))
    health = Health()
    counts = []
    def handle(request):
        counts.append(1)
        if len(counts) == 1:
            return response(final())
        return httpx.Response(429,headers={"Retry-After":"75"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = ChatProvider(config,client,health=health)
        assert health.state(config) == "configured"
        await provider.complete([],[])
        assert health.state(config) == "verified" and len(counts) == 1
        for _ in range(2):
            with pytest.raises(AssistantError, match="provider_limited"):
                await provider.complete([],[])
        assert health.state(config) == "rate_limited" and len(counts) == 2
        now[0] = 76
        assert health.state(config) == "configured"
        health.record(config,"provider_auth")
        assert health.state(config) == "auth_failed"
        assert health.state(config.model_copy()) == "configured"


def test_explicit_dates_and_assumptions():
    cases = cases_for("smoke")
    assert len(cases) == 10
    assert "2025-04-01" in normalize_dates(cases[0]["question"])
    assert normalize_dates("1 अप्रैल 2025") == "2025-04-01"
    with pytest.raises(AssistantError, match="invalid_date"):
        normalize_dates("31 April 2025")
    selection = Selection(series_id="a"*64, origin="2025-04-01", horizon_days=30, quantity_q=20)
    assumptions = Simulate.model_validate(cases[3]["calls"][0][1])
    with pytest.raises(Need):
        scenario(selection, assumptions, "Storage is ₹50 and future transportation is ₹500", False)
    result = scenario(selection, assumptions, cases[3]["question"], False)
    assert result.storage_inr_per_q_month == 50 and result.future.transport_inr == 500


async def test_live_budget_and_grading(config):
    for limit, approved in [(11,True),(1,False),(0,True)]:
        with pytest.raises(AssistantError, match="provider_budget"):
            await evaluate(config,"smoke",limit,live=True,approved=approved)
    case = cases_for("smoke")[0]
    def observed(name, params):
        return SimpleNamespace(calls=calls((name,params)).tool_calls)
    args = {"crop":"gehun","mandi":"आगरा","origin":"2025-04-01"}
    assert compare_calls(case, observed("get_market_price",args)) == (True,True)
    assert compare_calls(case, observed("get_price_history",args)) == (False,False)
    assert compare_calls(case, observed("get_market_price",dict(args,origin="2025-04-02"))) == (True,False)
    assert mismatched_fields(case, observed("get_market_price", dict(args, origin="2025-04-02"))) == ["origin"]
    assert mismatched_fields(case, observed("get_market_price", dict(args, untrusted="private"))) == ["invalid_arguments"]


def test_follow_up_keeps_market_and_numeric_values_server_side():
    selection = Selection(series_id="a"*64, origin="2025-04-01", horizon_days=30,
                          quantity_q=20, storage_inr_per_q_month=50)
    ctx = Context(selection=selection, identity={"mandi":"Agra", "crop":"Wheat", "grade":"FAQ"},
                  history=["get_price_forecast/ok", "simulate_selling_options/expenses"])
    query = "What if storage increases to 100 per quintal?"
    body = json.loads(messages(ctx, query)[1]["content"])
    assert body["question"] == query
    previous = body["context"]
    assert previous["selected"] and previous["previous"] == ctx.history
    assert previous["saved_market_fields"] == ["crop", "grade", "mandi"]
    assert set(previous["saved_fields"]) == {"origin", "horizon_days", "quantity_q", "storage_inr_per_q_month"}
    assert all(str(v) not in json.dumps(previous) for v in (
        *ctx.identity.values(), selection.series_id, selection.origin, selection.horizon_days,
        selection.quantity_q, selection.storage_inr_per_q_month))
    assert ctx.selection == selection and ctx.identity["mandi"] == "Agra"


def test_tool_schemas_use_unambiguous_optional_types_and_preserve_cost_checks():
    definitions = {item["function"]["name"]: item["function"]["parameters"] for item in DEFINITIONS}
    assert definitions.keys() == REGISTRY.keys()
    for name, schema in definitions.items():
        assert schema["additionalProperties"] is False
        assert not schema.get("required")
        assert schema["properties"].keys() == REGISTRY[name][0].model_fields.keys()
        for field in schema["properties"].values():
            assert field["type"] in {"number", "string", "integer", "boolean"}
            assert "anyOf" not in field and "default" not in field
    fields = definitions["simulate_selling_options"]["properties"]
    assert fields["mode"]["enum"] == ["historical"]
    assert fields["horizon_days"]["enum"] == [30, 60, 90]
    assert fields["origin"]["format"] == "date"
    assert fields["zero_other_costs"]["type"] == "boolean"
    assert fields["storage_inr_per_q_month"]["type"] == fields["future_transport_inr"]["type"] == "number"
    assert "per quintal" in fields["storage_inr_per_q_month"]["description"]
    assert "per lot" in fields["future_transport_inr"]["description"]
    for rejected in ({"extra": 1}, {"storage_inr_per_q_month": -1}, {"future_transport_inr": True},
                     {"horizon_days": 45}, {"mode": "live"}):
        with pytest.raises(ValueError):
            Simulate.model_validate(rejected)


def test_live_report_only_keeps_numeric_quota_counters():
    headers = httpx.Headers({"X-RateLimit-Limit-Tokens": "8000", "x-ratelimit-remaining-requests": "0",
                             "x-ratelimit-remaining-tokens": "invalid", "x-ratelimit-limit-requests": "-1",
                             "x-ratelimit-untrusted": "private", "Set-Cookie": "private"})
    assert groq_limits(headers) == {"limit-tokens": 8000, "remaining-requests": 0}


async def test_tool_rejection_discards_attempted_arguments_and_does_not_retry(config, monkeypatch, capsys):
    import tests.evaluate_copilot as evaluator
    seen = []

    def handle(request):
        seen.append(request.method)
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": GROQ_MODEL}]})
        return httpx.Response(400, json={"error": {
            "code": "tool_use_failed", "message": "private-message",
            "failed_generation": {"reason": "Tool call arguments are not valid JSON",
                                  "attempted_arguments": "private-argument"},
        }}, headers={"x-ratelimit-remaining-requests": "81", "x-untrusted": "private-header"})

    transport = httpx.MockTransport(handle)
    factory = httpx.AsyncClient
    monkeypatch.setattr(evaluator, "httpx", SimpleNamespace(
        AsyncClient=lambda **kw: factory(transport=transport, **kw)))
    report = await evaluate(config, "smoke", 2, live=True, approved=True, pause=0, progress=True)
    assert seen == ["GET", "POST"] and report["questions"] == 1 and report["passed"] == 0
    row, = report["rows"]
    assert row["actual"] == "provider_function" and row["tool_rejection"] == "invalid_json"
    assert row["rate_limits"] == {"remaining-requests": 81}
    assert row["reported_tokens"] is None and row["checks"]["no_partial"]
    assert "private-" not in json.dumps(report) + capsys.readouterr().out


async def test_live_evaluator_stops_at_provider_failure(config, monkeypatch):
    """No script, success, recovery or automatic retry after a model request fails."""
    import tests.evaluate_copilot as evaluator
    seen = []
    def handle(request):
        seen.append(request.method)
        if request.method == "GET":
            return httpx.Response(200, json={"data":[{"id":GROQ_MODEL}]})
        return httpx.Response(401, json={"error":{"message":"do not print"}})
    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(evaluator, "httpx", SimpleNamespace(AsyncClient=lambda **kw: client))
    monkeypatch.setattr(evaluator, "script", lambda _:pytest.fail("Unexpected scripted fallback"))
    report = await evaluate(config, "smoke", 3, live=True, approved=True, pause=0)
    assert seen == ["GET","POST"] and report["questions"] == 1 and not report["passed"]
    assert report["rows"][0]["actual"] == "provider_auth"
    assert report["metrics"]["tool_selection"]["rate"] == 0
    assert report["usage"]["estimated_usd"] is None and "do not print" not in str(report)
