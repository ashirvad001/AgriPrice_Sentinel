"""OpenAI and Groq's documented Chat Completions HTTP interfaces."""
import asyncio
import json
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, Field, field_validator

from app.config import Settings
from ..exceptions import AssistantError
from ..schemas import Plan
from .diagnostics import GROQ_MODEL, Usage, reject

ENDPOINTS = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
}


class Function(BaseModel):
    name: str = Field(max_length=64)
    arguments: str = Field(max_length=4096)


class Call(BaseModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,128}$")
    type: Literal["function"]
    function: Function


class Reply(BaseModel):
    role: Literal["assistant"]
    content: str | None = Field(None, max_length=16000)
    tool_calls: list[Call] = Field(default_factory=list, max_length=10)

    @field_validator("tool_calls", mode="before")
    @classmethod
    def optional_calls(cls, value):
        return [] if value is None else value


class Provider(Protocol):
    async def complete(self, messages: list[dict], tools: list[dict], *, output: str | None = None) -> Reply: ...


def credential(settings: Settings):
    key = settings.GROQ_API_KEY if settings.AI_PROVIDER == "groq" else settings.OPENAI_API_KEY
    return key.get_secret_value().strip()


def configuration_error(settings: Settings) -> str | None:
    if not settings.AI_ENABLED:
        return "disabled"
    key = credential(settings)
    if (not key or key.lower().startswith(("your_", "replace_", "<", "placeholder"))
            or not key.isascii() or not key.isprintable()):
        return "missing_key"
    if not settings.AI_MODEL.strip():
        return "missing_model"
    return None


def availability(settings: Settings) -> str:
    error = configuration_error(settings)
    return "disabled" if error == "disabled" else "unconfigured" if error else "configured"


def plan_format():
    # Separate from tool use. Validate again locally, including the number of sections.
    schema = Plan.model_json_schema()
    sections = schema["properties"]["sections"]
    for key in ("minItems", "maxItems"):
        sections.pop(key, None)
    return {"type": "json_schema", "json_schema": {
        "name": "copilot_plan", "strict": True, "schema": schema,
    }}


class ChatProvider:
    def __init__(self, settings: Settings, client: httpx.AsyncClient, *, health=None, usage=None, budget=None):
        self.config, self.client = settings, client
        self.health = health
        self.usage = usage or Usage()
        self.budget = budget
        self.retry_after = 60
        self.catalog_accessible = False
        self.reached_endpoint = False

    @property
    def tokens(self):
        return self.usage.total

    @property
    def groq_oss(self):
        return self.config.AI_PROVIDER == "groq" and self.config.AI_MODEL in (GROQ_MODEL, "openai/gpt-oss-120b")

    async def _request(self, body=None):
        s = self.config
        error = configuration_error(s)
        if error:
            raise AssistantError(error)
        if self.health and self.health.state(s) == "rate_limited":
            raise AssistantError("provider_limited", 429)
        url = ENDPOINTS[s.AI_PROVIDER]
        if body is None:
            url = url.removesuffix("/chat/completions") + "/models"
        else:
            if self.budget is not None and self.usage.requests >= self.budget:
                raise AssistantError("provider_budget")
            self.usage.requests += 1
        try:
            async with asyncio.timeout(s.AI_REQUEST_TIMEOUT), self.client.stream(
                "GET" if body is None else "POST", url, json=body, follow_redirects=False,
                headers={"Authorization": "Bearer " + credential(s)}, timeout=s.AI_REQUEST_TIMEOUT,
            ) as response:
                self.reached_endpoint = True
                data = bytearray()
                async for chunk in response.aiter_bytes(16384):
                    data.extend(chunk)
                    if len(data) > 262144:
                        raise AssistantError("provider_invalid", 502)
                if not response.is_success:
                    delay = response.headers.get("retry-after", "")
                    if delay.isdigit() and len(delay) <= 6:
                        self.retry_after = max(1, int(delay))
                    try:
                        error_body = json.loads(data)
                    except (ValueError, RecursionError):
                        error_body = {}
                    reject(response.status_code, error_body)
            payload = json.loads(data)
            if not isinstance(payload, dict):
                raise ValueError
            return payload
        except (httpx.TimeoutException, TimeoutError):
            raise AssistantError("timeout", 504) from None
        except httpx.HTTPError:
            raise AssistantError("provider_failed", 502) from None
        except (ValueError, TypeError, RecursionError):
            raise AssistantError("provider_invalid", 502) from None

    async def check_model(self):
        data = (await self._request()).get("data")
        if not isinstance(data, list):
            raise AssistantError("provider_invalid", 502)
        self.catalog_accessible = True
        if not any(isinstance(m, dict) and m.get("id") == self.config.AI_MODEL and m.get("active", True)
                   for m in data):
            raise AssistantError("provider_model", 502)

    async def complete(self, messages, tools, *, output=None, limit=None):
        s = self.config
        body = dict(messages=messages, model=s.AI_MODEL,
                    max_completion_tokens=min(limit or s.AI_MAX_OUTPUT_TOKENS, s.AI_MAX_OUTPUT_TOKENS))
        if self.groq_oss:
            body.update(reasoning_effort="low", include_reasoning=False)
        if output in ("intent", "claims"):
            if tools or not self.groq_oss or s.AI_MODEL != GROQ_MODEL:
                raise AssistantError("provider_structured", 502)
            if output == "claims":
                if not (s.AI_RAG_ENABLED and s.AI_RAG_SYNTHESIS and s.AI_ROUTING_MODE == "structured"):
                    raise AssistantError("tool_denied", 422)
                from ..knowledge import claim_format
                schema = claim_format()
            else:
                from ..structured import intent_format
                schema = intent_format(s.AI_RAG_ENABLED)
            body.update(stream=False, response_format=schema)
        elif tools:
            body.update(tools=tools, tool_choice="auto")
            if self.groq_oss:
                body["parallel_tool_calls"] = False
        elif output == "plan" or (output is None and self.groq_oss):
            body["response_format"] = plan_format() if self.groq_oss else {"type": "json_object"}
        if s.AI_TEMPERATURE is not None:
            body["temperature"] = s.AI_TEMPERATURE
        try:
            payload = await self._request(body)
            self.usage.add(payload.get("usage"))
            try:
                choice = payload["choices"][0]
                if choice.get("finish_reason") in ("length", "content_filter"):
                    raise AssistantError("provider_incomplete", 502)
                reply = Reply.model_validate(choice["message"])
            except (KeyError, ValueError, TypeError, AttributeError, IndexError):
                raise AssistantError("provider_invalid", 502) from None
        except AssistantError as exc:
            if self.health and self.health.state(s) != "rate_limited":
                self.health.record(s, exc.code, self.retry_after)
            raise
        if self.health and self.health.state(s) != "rate_limited":
            self.health.record(s)
        return reply
