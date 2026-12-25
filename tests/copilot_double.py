"""Scripted function requests for offline evaluation. No model or provider credentials."""
import asyncio
import json

from app.ai.providers import Reply
from app.ai.exceptions import AssistantError


def calls(*actions):
    return Reply.model_validate({"role": "assistant", "tool_calls": [
        {"id": f"call_{index}", "type": "function",
         "function": {"name": name, "arguments": json.dumps(args)}} for index, (name, args) in enumerate(actions)
    ]})


def final(content='{"sections":["results"]}'):
    return Reply(role="assistant", content=content)


class Script:
    def __init__(self, *steps):
        self.steps, self.seen = list(steps), []

    async def complete(self, messages, tools, *, output=None):
        self.seen.append((messages.copy(), tools))
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def structured(intents, language="en", **fields):
    """Test-only extraction fixture. No market results or response text."""
    from app.ai.structured import Turn
    body = dict.fromkeys(Turn.model_fields)
    body.update(intents=intents, language=language, **fields)
    return final(json.dumps(body, ensure_ascii=False))


class BrowserProvider:
    failures = set()

    async def complete(self, messages, tools, *, output=None):
        if output == "claims":
            data = json.loads(messages[1]["content"])
            # Script only the selection. No source bytes or citations are fabricated.
            await asyncio.sleep(.6)
            evidence = data["evidence"]
            match = next((e for e in evidence if "Quality Assaying lab" in e["text"]), evidence[0])
            return final(json.dumps({"availability":"supported", "limitation":"archive_only",
                                     "claims":[{"span":match["span"], "passage_id":match["passage_id"]}]}))
        if messages[-1]["role"] == "tool":
            return final()
        question = json.loads(messages[1]["content"])["question"]
        if question == "Slow lookup":
            await asyncio.sleep(12)
            return final()
        if question.startswith("Retry lookup") and question not in self.failures:
            self.failures.add(question)
            raise AssistantError("provider_failed", 502)
        agra = {"crop": "wheat", "mandi": "agra", "origin": "2025-04-01"}
        routes = {
            "Historical wheat prices in Agra on 2025-04-01": [("get_price_history", agra)],
            "Agra mandi mein gehun ka historical price batao.": [
                ("get_price_history", {"crop": "gehun", "mandi": "Agra"})],
            "आगरा में गेहूं का भाव क्या था?": [("get_market_price", {"crop": "गेहूं", "mandi": "आगरा"})],
            "Explain this historical 30-day forecast.": [("get_price_forecast", {})],
            "Explain my historical selling simulation and break-even price.": [
                ("simulate_selling_options", {}), ("calculate_break_even_price", {})],
            "Explain my hypothetical selling scenario.": [("simulate_selling_options", {})],
            "Compare matching mandis for this lot using my entered costs.": [("compare_mandis", {})],
            "What about the 30-day forecast?": [("get_price_forecast", {"horizon_days": 30})],
            "Show this market’s historical prices.": [("get_price_history", {})],
        }
        if output == "intent":
            from app.ai.structured import KNOWLEDGE
            if question.startswith("Explain eNAM assaying and"):
                return structured([KNOWLEDGE, "get_market_price"], **agra)
            if question in routes:
                return structured([n for n, _ in routes[question]], **routes[question][0][1])
            if question.startswith("Retry lookup"):
                return structured(["general_help"])
            return structured([KNOWLEDGE])
        if question in routes:
            return calls(*routes[question])
        return final('{"sections":["app"]}')


def install(app):
    from app.api.routes_assistant import provider_for_request, provider_status
    from app.config import get_settings
    cfg = get_settings()
    app.dependency_overrides[provider_for_request] = BrowserProvider
    app.dependency_overrides[provider_status] = lambda: {
        "status": "configured", "available": True, "provider": "Scripted test double",
        "documents": cfg.AI_RAG_ENABLED and cfg.AI_ROUTING_MODE == "structured",
    }
