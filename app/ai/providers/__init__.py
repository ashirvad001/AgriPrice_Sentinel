"""OpenAI and Groq's documented Chat Completions HTTP interfaces."""
import json
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, Field, field_validator

from app.config import Settings
from ..exceptions import AssistantError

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
    async def complete(self, messages: list[dict], tools: list[dict]) -> Reply: ...


def credential(settings: Settings):
    key = settings.GROQ_API_KEY if settings.AI_PROVIDER == "groq" else settings.OPENAI_API_KEY
    return key.get_secret_value().strip()


def availability(settings: Settings) -> str:
    if not settings.AI_ENABLED:
        return "disabled"
    return "configured" if settings.AI_MODEL.strip() and credential(settings) else "unconfigured"


class ChatProvider:
    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.config, self.client = settings, client
        self.tokens = 0

    async def complete(self, messages, tools):
        s = self.config
        if availability(s) != "configured":
            raise AssistantError("unavailable")
        body = dict(messages=messages, model=s.AI_MODEL, max_completion_tokens=s.AI_MAX_OUTPUT_TOKENS)
        if tools:
            body.update(tools=tools, tool_choice="auto")
        if s.AI_TEMPERATURE is not None:
            body["temperature"] = s.AI_TEMPERATURE
        try:
            async with self.client.stream(
                "POST", ENDPOINTS[s.AI_PROVIDER], json=body, follow_redirects=False,
                headers={"Authorization": "Bearer " + credential(s)}, timeout=s.AI_REQUEST_TIMEOUT,
            ) as response:
                if response.status_code == 429:
                    raise AssistantError("provider_limited", 429)
                if not response.is_success:
                    raise AssistantError("provider_failed", 502)
                data = bytearray()
                async for chunk in response.aiter_bytes(16384):
                    data.extend(chunk)
                    if len(data) > 131072:
                        raise AssistantError("provider_invalid", 502)
            payload = json.loads(data)
            usage = (payload.get("usage") or {}).get("total_tokens")
            if type(usage) is int and 0 <= usage <= 10_000_000:
                self.tokens += usage
            choice = payload["choices"][0]
            if choice.get("finish_reason") in ("length", "content_filter"):
                raise AssistantError("provider_incomplete", 502)
            return Reply.model_validate(choice["message"])
        except httpx.TimeoutException:
            raise AssistantError("timeout", 504) from None
        except httpx.HTTPError:
            raise AssistantError("provider_failed", 502) from None
        except (KeyError, ValueError, TypeError, AttributeError, IndexError, RecursionError):
            raise AssistantError("provider_invalid", 502) from None
