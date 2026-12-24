"""Fixed public diagnostics. Neither provider error bodies nor auth details leave the adapter."""
from dataclasses import dataclass
import re
import time

from ..exceptions import AssistantError
from ..schemas import Compare, History, Simulate

GROQ_MODEL = "openai/gpt-oss-20b"
MESSAGES = {
    "disabled": "AI_ENABLED is off.",
    "missing_key": "Missing or placeholder API key for the selected provider.",
    "missing_model": "AI_MODEL is missing.",
    "provider_auth": "Authentication failed. Check the selected provider key.",
    "provider_access": "Access denied. Check account permissions for this model.",
    "provider_model": "Model is unavailable, unsupported or absent from this account.",
    "provider_quota": "Insufficient quota or billing allowance.",
    "provider_limited": "Rate limit reached. Wait for the provider limit to reset.",
    "provider_schema": "Provider rejected the function schema.",
    "provider_function": "The tool request could not be verified. Try one change at a time with explicit units.",
    "provider_structured": "Invalid or unsupported structured response.",
    "provider_incomplete": "Incomplete reply. Check the output token budget.",
    "provider_invalid": "Unexpected provider response format.",
    "provider_failed": "Provider unavailable or network request failed.",
    "timeout": "Provider request timed out.",
    "provider_generation": "Simple response check failed.",
    "provider_budget": "Bounded request limit reached.",
}


class ToolCallRejected(AssistantError):
    """Preserve a fixed diagnostic for evaluations. Never keep the attempted call."""

    def __init__(self, error):
        super().__init__("provider_function", 502)
        failed = error.get("failed_generation")
        reason = failed.get("reason", "") if isinstance(failed, dict) else ""
        hint = f"{error.get('message', '')} {reason}".lower()
        # Keep only schema-defined field names from validation paths, never
        # attempted values, model prose or the provider's failed generation.
        known = set(Compare.model_fields) | set(History.model_fields) | set(Simulate.model_fields)
        self.fields = sorted(known.intersection(re.findall(r"/([a-z_]+)(?=:|\s|$)", hint)))
        self.category = "unspecified"
        for category, patterns in (
            ("invalid_json", ("not valid json", "invalid json", "malformed json")),
            ("unknown_tool", ("not in request.tools", "unknown tool", "unknown function")),
            ("extra_field", ("additional properties", "additionalproperties", "unexpected property")),
            ("argument_schema", ("did not match schema", "failed to validate", "expected type")),
        ):
            if any(pattern in hint for pattern in patterns):
                self.category = category
                break


def reject(status, payload):
    error = payload.get("error") if isinstance(payload, dict) else None
    error = error if isinstance(error, dict) else {}
    code = str(error.get("code", "")).lower()
    hint = " ".join(str(error.get(k, "")) for k in ("code", "type", "message", "param")).lower()
    if status == 401 or code == "invalid_api_key":
        raise AssistantError("provider_auth", 502)
    if status == 402 or any(k in hint for k in ("insufficient_quota", "insufficient balance",
                                                "insufficient credits", "billing_hard_limit", "spend_limit")):
        raise AssistantError("provider_quota", 503)
    if status == 429:
        raise AssistantError("provider_limited", 429)
    if status == 404 or code in ("model_not_found", "model_decommissioned", "model_permission_blocked"):
        raise AssistantError("provider_model", 502)
    if status == 403:
        raise AssistantError("provider_access", 502)
    if status in (408, 504):
        raise AssistantError("timeout", 504)
    if status in (400, 422):
        if code == "tool_use_failed":
            raise ToolCallRejected(error)
        if "response_format" in hint or "json" in code:
            raise AssistantError("provider_structured", 502)
        if "tool" in hint or "function" in hint:
            raise AssistantError("provider_schema", 502)
        if "model" in hint:
            raise AssistantError("provider_model", 502)
    raise AssistantError("provider_failed", 502)


@dataclass
class Usage:
    requests: int = 0
    reported: int = 0
    prompt: int = 0
    cached: int = 0
    completion: int = 0
    total: int = 0

    def add(self, data):
        if not isinstance(data, dict):
            return
        def valid(n):
            return type(n) is int and 0 <= n <= 10_000_000
        prompt, output, total = (data.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
        if valid(total):
            self.total += total
        if valid(prompt) and valid(output):
            self.reported += 1
            self.prompt += prompt
            self.completion += output
            details = data.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else 0
            if valid(cached) and cached <= prompt:
                self.cached += cached
            if not valid(total):
                self.total += prompt + output

    def summary(self, settings):
        known = self.reported > 0
        cost = None
        if (known and self.reported == self.requests and settings.AI_PROVIDER == "groq"
                and settings.AI_MODEL == GROQ_MODEL):
            # Standard USD per million tokens, https://console.groq.com/docs/model/openai/gpt-oss-20b
            cost = round(((self.prompt-self.cached)*.17 + self.cached*.09 + self.completion*.36)/1e6, 10)
        return dict(requests=self.requests, reported=self.reported, input_tokens=self.prompt if known else None,
                    output_tokens=self.completion if known else None, cached_tokens=self.cached if known else None,
                    estimated_usd=cost)


class Health:
    """Process-local passive signal. Reading status never initiates inference."""
    def __init__(self):
        self.last = None

    def record(self, settings, code="verified", seconds=300):
        state = {"verified": "verified", "provider_limited": "rate_limited",
                 "provider_auth": "auth_failed"}.get(code, "unavailable")
        self.last = (id(settings), state, time.monotonic() + seconds)

    def state(self, settings):
        if self.last:
            config, state, expiry = self.last
            if id(settings) == config and expiry > time.monotonic():
                return state
        return "configured"


health = Health()
