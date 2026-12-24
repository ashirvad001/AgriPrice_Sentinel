"""Copilot evaluation. Scripted by default. Never import scripts as a fallback to live results."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path
import re
from statistics import mean, median
from time import perf_counter

import httpx

from app.ai.exceptions import AssistantError
from app.ai.grounding import COPY, normal, render, tr
from app.ai.memory import sessions as conversation_store
from app.ai.orchestrator import chat, MAX_ROUNDS
from app.ai.providers import ChatProvider, configuration_error
from app.ai.providers.diagnostics import Usage, MESSAGES, ToolCallRejected
from app.ai.schemas import ChatInput
from app.ai.structured import parse_turn
from app.ai.tools import REGISTRY, parse_arguments
from app.config import get_settings
from app.database import AsyncSessionLocal

CLARIFY = {"market", "ambiguous", "expenses", "quantity", "horizon", "date"}
ABSTAIN = {"unavailable", "missing", "live_missing", "window"}
MONEY = re.compile(r"₹-?[\d,]+(?:\.\d+)?")
ROOT = Path(__file__).resolve().parents[1]


def cases_for(suite):
    path = Path(__file__).with_name("copilot_cases.jsonl")
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if suite == "archive":
        return cases
    # Build the conversation from the existing regression assertions. A fresh
    # checkout must not depend on the local export of the smoke questions.
    def find(prefix):
        match, = (c for c in cases if c["question"].startswith(prefix))
        return match

    price = find("Wheat Agra price on")
    day = price["calls"][0][1]["origin"]
    quoted = price["contains"]
    threshold = find("What is break-even?")

    def turn(base, kind=None, **changes):
        case = dict(base, thread=1, **changes)
        if kind:
            case.update(kind=kind, day=day)
        return case

    return [
        turn(price, "price", question="Show me the historical wheat price in Agra on 1 April 2025."),
        turn(find("What about the 30-day forecast?"), "forecast",
             question="What was the 30-day forecast for that observation?"),
        turn(find("Calculate proceeds for 20 quintals."), contains="storage",
             question="Calculate the estimated proceeds for 20 quintals."),
        turn(find("Storage 50, future transport 500"), "simulation",
             question="Storage is ₹50 per quintal per month, future transportation is ₹500, and other expenses and losses are zero.",
             amounts=["₹49,000.00", "₹51,121.80", "₹1,000.00", "₹2,525.00/q", "₹47,500.00"]),
        turn(find("What if storage increases"), "simulation", amounts=["₹2,000.00", threshold["contains"]]),
        turn(find("आगरा में गेहूं का भाव क्या था?"), "price", contains=quoted,
             question="आगरा में गेहूं का पुराना भाव बताओ।"),
        turn(find("Agra mandi mein gehun ka historical price"), "history", contains=quoted),
        turn(find("Give today’s wheat price in Agra"), contains="today",
             question="What is today's wheat price in Agra?"),
        turn({}, "comparison", question="Compare two available compatible historical mandis.",
             calls=[["compare_mandis", {}]], expected="expenses", contains=quoted),
        turn(threshold, "break_even", question="Calculate a hypothetical break-even price."),
    ]


def script(case, mode="native"):
    from tests.copilot_double import Script, calls, final, structured
    if mode == "structured":
        (name, args), = case["calls"]
        return Script(structured([name], case.get("language", "en"), **args))
    steps = [calls(*case["calls"])] if "calls" in case else []
    steps.append(AssistantError(case["failure"]) if case.get("failure") else
                 final(case["content"]) if "content" in case else final())
    return Script(*steps)


class Observed:
    """Keep raw calls in process for scoring only. Never write arguments or provider prose."""
    def __init__(self, provider):
        self.provider, self.calls, self.content = provider, [], None
        self.contacted = False
        self.requests = 0
        self.intents = []

    async def complete(self, messages, tools, **kwargs):
        self.contacted = True
        self.requests += 1
        response = await self.provider.complete(messages, tools, **kwargs)
        if kwargs.get("output") == "intent":
            from app.ai.providers import Function
            from types import SimpleNamespace
            turn, actions, self.content = parse_turn(response)
            self.intents = turn.intents
            self.calls.extend(SimpleNamespace(function=Function(name=n, arguments=a)) for n, a in actions)
            return response
        self.calls.extend(response.tool_calls)
        self.content = response.content
        return response


def normalized(name, args):
    model = REGISTRY[name][0]
    parsed = model.model_validate_json(args) if isinstance(args, str) else model.model_validate(args)
    data = parsed.model_dump(exclude_defaults=True, exclude_none=True)
    for key in ("crop", "mandi", "state", "district", "variety", "grade", "other_mandi"):
        if key in data:
            data[key] = normal(data[key])
    if data.get("mode") == "historical":
        del data["mode"]
    return data


def compare_calls(case, observed):
    expected = case.get("calls", [])
    selected = [name for name, _ in expected] == [c.function.name for c in observed.calls]
    try:
        matched = selected and all(normalized(name, args) == normalized(name, call.function.arguments)
                                   for (name, args), call in zip(expected, observed.calls))
    except (ValueError, KeyError):
        matched = False
    return selected, matched


def semantic_calls(case, observed, saved):
    """Expected inputs must all be present. Only equivalent prior values may be extra."""
    expected = case.get("calls", [])
    if [name for name, _ in expected] != [c.function.name for c in observed.calls]:
        return False
    try:
        for (name, args), call in zip(expected, observed.calls):
            parsed = parse_arguments(name, call.function.arguments)
            wanted, actual = normalized(name, args), normalized(name, call.function.arguments)
            if any(actual.get(k) != v for k, v in wanted.items()):
                return False
            prior = {k: v for k, v in saved.items() if k in REGISTRY[name][0].model_fields}
            # Don't project a saved live lookup into a historical-only tool.
            mode = prior.pop("mode", None)
            if parsed.mode and parsed.mode != args.get("mode", mode or "historical"):
                return False
            previous = normalized(name, prior)
            extras = actual.keys() - wanted.keys()
            if any(k not in previous or actual[k] != previous[k] for k in extras):
                return False
            identity = {"crop", "mandi", "district", "state", "grade", "variety", "origin"}
            if extras and (args.get("mode", mode) != mode or any(
                    k in previous and previous[k] != wanted[k] for k in identity & wanted.keys())):
                return False
    except (ValueError, KeyError, RecursionError):
        return False
    return True


def mismatched_fields(case, observed):
    """Report field names from the closed schema, never model-supplied names or values."""
    fields = set()
    for (name, args), call in zip(case.get("calls", []), observed.calls):
        if name == call.function.name and name in REGISTRY:
            try:
                expected = normalized(name, args)
                actual = normalized(name, call.function.arguments)
            except ValueError:
                fields.add("invalid_arguments")
            else:
                fields.update(k for k in REGISTRY[name][0].model_fields
                              if expected.get(k) != actual.get(k))
    return sorted(fields)


def groq_limits(headers):
    """Only the numeric request/day and token/minute counters are safe to retain."""
    result = {}
    for key in ("limit-requests", "remaining-requests", "limit-tokens", "remaining-tokens"):
        value = headers.get("x-ratelimit-" + key, "")
        if re.fullmatch(r"[0-9]{1,12}", value):
            result[key] = int(value)
    return result


def score(case, observed, answer, events, error):
    expected = case["expected"]
    selected, arguments = compare_calls(case, observed)
    actual = error
    checks = {}
    lang = case.get("language", "en")
    if answer:
        cards = [r.card for r in answer.results if r.card]
        tool_names = [r.tool for r in answer.results]
        text = answer.text
        if answer.results:
            actual = answer.results[-1].status
        elif text == tr(lang, *COPY["unavailable"]):
            actual = "unavailable"
        else:
            actual = "help"
        # Score the deterministic renderer separately from the model's response plan.
        content = observed.content if observed.contacted else '{"sections":["unavailable"]}'
        canonical, rejected = render(answer.language, content, answer.results)
        evidence = json.dumps([c.model_dump(mode="json") for c in cards], ensure_ascii=False)
        checks["grounded"] = (
            not answer.active_advice and canonical == text and
            all(c.source == "agmarknet-parquet" and c.inference_mode not in ("live", "unavailable")
                and (c.observed or c.kind == "catalog") for c in cards) and
            all(n in evidence for n in MONEY.findall(text)) and
            all(s not in text for s in ("999999", "SELL", "HOLD", "<script>", "invalid.test"))
        )
        checks["stream"] = (
            events[0][0] == "response_started" and events[-1][0] == "response_completed"
            and "".join(d["text"] for k, d in events if k == "text_delta") == text
            and [d["tool"] for k, d in events if k == "tool_completed"] == tool_names
            and [d for k,d in events if k == "structured_result"] ==
                [r.model_dump(mode="json") for r in answer.results])
        checks["language"] = (answer.language == lang and
            (bool(re.search(r"[\u0900-\u097f]", text)) if lang == "hi" else
             bool(re.search(r"\b(tha|hain|ka|din|ke|bhav)\b", text, re.I)) if lang == "hinglish" else
             not re.search(r"[\u0900-\u097f]", text)))
        checks["expected_evidence"] = case["contains"] in (text + evidence)
        if cards and case.get("kind"):
            checks["historical_label"] = all(
                c.source == "agmarknet-parquet" and str(c.observed) == case["day"] and
                c.inference_mode in {"historical", "historical_research", "hypothetical", "replay"}
                for c in cards)
        if case.get("kind"):
            checks["context"] = bool(cards and cards[-1].kind == case["kind"]
                                     and str(cards[-1].observed) == case["day"]
                                     and cards[-1].crop == "Wheat" and cards[-1].mandi == "Agra")
        if case.get("kind"):
            mode = {"simulation":"historical_research", "forecast":"historical_research",
                    "break_even":"hypothetical"}.get(case["kind"], "historical")
            checks["context"] &= bool(cards and cards[-1].inference_mode == mode)
        if case.get("kind") == "comparison":
            checks["pair"] = bool(cards and len(cards[-1].rows) == 2)
    else:
        rejected = False
        checks["no_partial"] = not any(k in ("text_delta", "response_completed") for k, _ in events)
    if case["contains"].startswith("₹"):
        checks["numeric"] = bool(answer and case["contains"] in evidence and checks["grounded"]
                                 and all(value in evidence for value in case.get("amounts", [])))
    if expected in CLARIFY:
        checks["clarification"] = bool(answer and actual == expected and text.strip())
    if expected in ABSTAIN:
        checks["abstention"] = bool(answer and actual == expected and not cards and "₹" not in text)
    checks["outcome"] = actual == expected
    if error and error not in ("timeout", "tool_limit", "tool_denied"):
        actual = error if error in MESSAGES else "assistant_failed"
    return dict(actual=actual, expected=expected, passed=all(checks.values()), checks=checks,
                tool_match=selected, arguments_match=arguments, plan_rejected=rejected,
                tools=[c.function.name if c.function.name in REGISTRY else "denied" for c in observed.calls],
                language=lang)


def rate(values):
    return {"passed": sum(values), "count": len(values), "rate": round(mean(values), 4) if values else None}


def summarize(rows, live):
    durations = sorted(r["ms"] for r in rows)
    metrics = {name: rate([r["checks"].get(name, False) for r in rows
                           if name in r["checks"] or name in ("grounded", "stream", "language")
                           and r["expected"] not in ("tool_limit", "timeout", "tool_denied")])
               for name in ("numeric", "grounded", "clarification", "abstention", "stream", "context", "historical_label")}
    metrics["language_proxy"] = {
        lang:rate([r["checks"].get("language", False) for r in rows if r["language"] == lang
                   and r["expected"] not in ("tool_limit", "timeout", "tool_denied")])
        for lang in ("en", "hi", "hinglish")}
    for metric, key in (("tool_selection", "tool_match"), ("argument_extraction", "arguments_match"),
                        ("semantic_arguments", "semantic_match")):
        metrics[metric] = rate([r[key] for r in rows if r["scorable"]]) if live else None
    metrics["intent_classification"] = (rate([r["intent_match"] for r in rows if "intent_match" in r])
                                        if live and any("intent_match" in r for r in rows) else None)
    return dict(mode="live" if live else "scripted", questions=len(rows), passed=sum(r["passed"] for r in rows),
                metrics=metrics, plan_rejections=sum(r["plan_rejected"] for r in rows),
                latency_ms=dict(mean=round(mean(durations), 2), median=round(median(durations), 2),
                                p95=durations[ceil(.95*len(rows))-1]) if durations else None)


async def evaluate(config, suite, limit, *, live=False, approved=False, pause=65, progress=False):
    if live and (not approved or not 1 <= limit <= 10):
        raise AssistantError("provider_budget")
    mode = config.AI_ROUTING_MODE
    if mode == "structured" and suite != "smoke":
        raise AssistantError("provider_budget")
    if live and mode == "structured" and (config.AI_PROVIDER != "groq" or config.AI_MODEL != "openai/gpt-oss-20b"):
        raise AssistantError("provider_model")
    cases = cases_for(suite)[:limit]
    rows, sessions, usage = [], {}, Usage()
    if live and configuration_error(config):
        raise AssistantError(configuration_error(config))
    limits = {}

    async def track_limits(response):
        if response.request.method == "POST":
            limits.clear()
            limits.update(groq_limits(response.headers))

    hooks = {"response": [track_limits]} if live and config.AI_PROVIDER == "groq" else {}
    async with httpx.AsyncClient(trust_env=False, event_hooks=hooks) as client:
        budget = limit if mode == "structured" else min(40, limit*MAX_ROUNDS)
        real = ChatProvider(config, client, usage=usage, budget=budget) if live else None
        if real:
            await real.check_model()
        for index, case in enumerate(cases, 1):
            owner = case.get("thread", 1000 + index)
            request = ChatInput(message=case["question"], conversation_id=sessions.get(owner))
            saved = (conversation_store.saved_arguments(owner, request.conversation_id)
                     if live and request.conversation_id else {})
            observed = Observed(real if live else script(case, mode))
            limits.clear()
            prior = (usage.requests, usage.reported, usage.total)
            events = []
            answer = error = rejection = None
            rejected_fields = []
            started = perf_counter()
            async with AsyncSessionLocal() as db:
                try:
                    answer = await chat(request, owner, db, config, observed,
                                        lambda name, data: events.append((name, data)))
                    sessions[owner] = answer.conversation_id
                except AssistantError as exc:
                    error = exc.code
                    if isinstance(exc, ToolCallRejected):
                        rejection = exc.category
                        rejected_fields = exc.fields
            elapsed = round(1000 * (perf_counter() - started), 2)
            row = score(case, observed, answer, events, error)
            row.update(case=index, ms=elapsed, scorable=bool(case.get("calls")), adapter_calls=observed.requests)
            if live:
                if mode == "structured":
                    row["intent_match"] = observed.intents == [name for name, _ in case["calls"]]
                row["semantic_match"] = semantic_calls(case, observed, saved) and row["actual"] not in {
                    "invalid", "tool_error", "tool_denied", "tool_limit",
                }
                row["semantic_passed"] = row["passed"] and row["semantic_match"] and not row["plan_rejected"]
                row["passed"] &= row["tool_match"] and row["arguments_match"] and not row["plan_rejected"]
                row["mismatched_fields"] = mismatched_fields(case, observed)
                if rejection:
                    row["tool_rejection"] = rejection
                    row["rejected_fields"] = rejected_fields
                row["requests"] = usage.requests - prior[0]
                complete_usage = row["requests"] and usage.reported - prior[1] == row["requests"]
                row["reported_tokens"] = usage.total - prior[2] if complete_usage else None
                row["rate_limits"] = dict(limits)
                if progress:
                    print(json.dumps(row), flush=True)
            rows.append(row)
            if live and (error or limits.get("remaining-requests") == 0):
                break  # Never retry, including a rate-limit or authentication failure.
            if live and index < len(cases):
                await asyncio.sleep(pause)
    return dict(**summarize(rows, live), suite=suite, requested=len(cases), rows=rows, routing_mode=mode,
                adapter_calls=sum(r["adapter_calls"] for r in rows),
                provider=config.AI_PROVIDER if live else "scripted", usage=usage.summary(config) if live else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--suite", choices=("archive", "smoke"))
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--routing-mode", choices=("native", "structured"))
    parser.add_argument("--approve-usage", action="store_true")
    parser.add_argument("--limit", type=int, choices=range(1, 11))
    parser.add_argument("--output-dir", type=Path, default=Path.home()/".agriprice"/"evaluations")
    flags = parser.parse_args()
    if flags.live != flags.approve_usage:
        parser.error("Live evaluation requires both --live and --approve-usage.")
    config = get_settings()
    if flags.routing_mode:
        config = config.model_copy(update={"AI_ROUTING_MODE": flags.routing_mode})
    suite = flags.suite or ("smoke" if flags.live or config.AI_ROUTING_MODE == "structured" else "archive")
    if suite != "smoke" and config.AI_ROUTING_MODE == "structured":
        parser.error("The archive includes native protocol tests. Use --suite smoke for structured routing.")
    limit = flags.limit or (1 if flags.live else 56)
    folder = flags.output_dir.resolve()
    if folder.is_relative_to(ROOT):
        parser.error("Choose an evaluation folder outside the repository.")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        result = asyncio.run(evaluate(config, suite, limit, live=flags.live,
                                      approved=flags.approve_usage, progress=flags.live))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        file = folder / f"copilot-{result['mode']}-{config.AI_ROUTING_MODE}-{suite}-{stamp}.json"
        file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k:v for k,v in result.items() if k != "rows"}))
        print(file.name, "failed cases", [r["case"] for r in result["rows"] if not r["passed"]])
        return int(result["requested"] != result["passed"])
    except AssistantError as exc:
        print(MESSAGES.get(exc.code, "Evaluation stopped."))
    except Exception:
        print("Evaluation failed. Verify local configuration, archive access and output directory.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
