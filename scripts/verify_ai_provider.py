"""Safe local preflight. Only --live --approve-usage can contact the configured provider."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

import httpx
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from app.ai.exceptions import AssistantError
from app.ai.providers import ChatProvider, configuration_error, credential
from app.ai.providers.diagnostics import MESSAGES
from app.ai.schemas import Lookup, Plan
from app.config import Settings


async def failure_checks(settings):
    """Only exercise local failure paths. Never treat a mock as verified connectivity."""
    from pydantic import SecretStr
    local = settings.model_copy(update=dict(AI_ENABLED=True, AI_MODEL="offline",
                              GROQ_API_KEY=SecretStr("offline"), OPENAI_API_KEY=SecretStr("offline")))
    checks = {}
    for event in ("timeout", "provider_limited"):
        def fail(request):
            if event == "timeout":
                raise httpx.ReadTimeout("offline", request=request)
            return httpx.Response(429)
        async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
            try:
                await ChatProvider(local, client).complete([], [])
            except AssistantError as exc:
                checks[event] = exc.code == event
    return checks


async def probe(provider, report):
    from app.ai.tools import DEFINITIONS

    await provider.check_model()
    report.update(authentication="verified", model_available=True, connectivity="verified")
    reply = await provider.complete([{"role":"user", "content":"Reply with just the word READY."}],
                                    [], output="text", limit=256)
    if (reply.content or "").strip().upper().rstrip(".") != "READY" or reply.tool_calls:
        raise AssistantError("provider_generation")
    report["generation"] = "passed"
    question = "Call lookup_catalog with exactly the crop Wheat. Do not supply any other filters."
    tools = [t for t in DEFINITIONS if t["function"]["name"] == "lookup_catalog"]
    reply = await provider.complete([{"role":"user", "content":question}], tools, limit=384)
    try:
        call, = reply.tool_calls
        args = Lookup.model_validate_json(call.function.arguments)
        if call.function.name != "lookup_catalog" or (args.crop or "").lower() != "wheat" or len(
                args.model_dump(exclude_none=True)) != 1:
            raise ValueError
    except (ValidationError, ValueError):
        raise AssistantError("provider_function") from None
    report["function_call"] = "passed"
    reply = await provider.complete([{"role":"user", "content":'Return only JSON {"sections":["app"]}.'}],
                                    [], output="plan", limit=256)
    try:
        if reply.tool_calls or Plan.model_validate_json(reply.content or "").sections != ["app"]:
            raise ValueError
    except (ValidationError, ValueError):
        raise AssistantError("provider_structured") from None
    report["structured_response"] = "passed"


async def verify(settings, *, live=False, approve_usage=False, transport=None):
    error = configuration_error(settings)
    missing = configuration_error(settings.model_copy(update={"AI_ENABLED": True}))
    report = dict(provider=settings.AI_PROVIDER, configuration=error or "ready",
                  key_configured=missing != 'missing_key',
                  model_configured=bool(settings.AI_MODEL.strip()), connectivity="unverified",
                  authentication="unverified", model_available=None,
                  offline_failure_checks=await failure_checks(settings))
    if error:
        report["diagnostic"] = MESSAGES[error]
        if missing and missing != error:
            report["diagnostic"] += " " + MESSAGES[missing]
        if missing == "missing_key" and credential(settings).startswith("<") and credential(settings).endswith(">"):
            report["diagnostic"] += " Replace the full placeholder and remove the surrounding angle brackets."
    if not live or not approve_usage or error:
        report["network_requests"] = 0
        return report
    # No automatic retries, even on authentication or quota failures.
    async with httpx.AsyncClient(trust_env=False, transport=transport) as client:
        provider = ChatProvider(settings, client, budget=3)
        try:
            async with asyncio.timeout(min(90, 4 * settings.AI_REQUEST_TIMEOUT)):
                await probe(provider, report)
        except (TimeoutError, AssistantError) as exc:
            code = exc.code if isinstance(exc, AssistantError) else "timeout"
            if provider.reached_endpoint:
                report["connectivity"] = "verified"
            if provider.catalog_accessible:
                report["authentication"] = "verified"
            if code == "provider_auth":
                report["authentication"] = "failed"
            if code == "provider_model":
                report["model_available"] = False
            report.update(error=code, diagnostic=MESSAGES.get(code, "Provider check failed."))
        report["usage"] = provider.usage.summary(settings)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", help="Check model listing and make up to 3 completions")
    parser.add_argument("--approve-usage", action="store_true", help="Explicitly authorize this potentially billed check")
    flags = parser.parse_args()
    if flags.live != flags.approve_usage:
        parser.error("Live testing requires both --live and --approve-usage.")
    try:
        settings = Settings(_env_file=ROOT / ".env")
        result = asyncio.run(verify(settings, live=flags.live, approve_usage=flags.approve_usage))
    except ValidationError as exc:
        fields = sorted({str(e["loc"][0]) for e in exc.errors() if e["loc"] and e["loc"][0] in Settings.model_fields})
        result = {"configuration":"invalid", "fields":fields, "diagnostic":"Check backend configuration and SECRET_KEY."}
    except Exception:
        result = {"configuration":"error", "diagnostic":"Check the local backend settings and dependencies."}
    print(json.dumps(result, indent=2))
    return int(result["configuration"] != "ready" or "error" in result or
               not all(result.get("offline_failure_checks", {}).values()))


if __name__ == "__main__":
    raise SystemExit(main())
