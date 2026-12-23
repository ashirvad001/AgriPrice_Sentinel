"""Offline regression against the genuine Phase 5 pilot archive and pinned research bundle."""
import asyncio
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from app.ai.exceptions import AssistantError
from app.ai.orchestrator import chat
from app.ai.schemas import ChatInput
from app.config import get_settings
from app.database import AsyncSessionLocal
from tests.copilot_double import Script, calls, final


async def evaluate():
    config = get_settings()
    sessions, durations, failures = {}, [], []
    source = Path(__file__).with_name("copilot_cases.jsonl")
    cases = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    for index, case in enumerate(cases, 1):
        owner = case.get("thread", 1000 + index)
        request = ChatInput(message=case["question"], conversation_id=sessions.get(owner))
        steps = [calls(*case["calls"])] if "calls" in case else []
        steps.append(AssistantError(case["failure"]) if case.get("failure") else
                     final(case["content"]) if "content" in case else final())
        provider = Script(*steps)
        events = []
        started = perf_counter()
        async with AsyncSessionLocal() as db:
            try:
                answer = await chat(request, owner, db, config, provider,
                                    lambda name, data: events.append((name, data)))
                sessions[owner] = answer.conversation_id
                data = answer.model_dump_json()
                actual = answer.results[-1].status if answer.results else (
                    "help" if case["expected"] == "help" else "unavailable")
                valid = (case["contains"] in data and not answer.active_advice
                         and answer.language == case.get("language", "en")
                         and all(s not in data for s in ["999999", "SELL", "<script>", "invalid.test"])
                         and all(r.card is None or r.card.source == "agmarknet-parquet" for r in answer.results)
                         and events[0][0] == "response_started" and events[-1][0] == "response_completed"
                         and "".join(d["text"] for k, d in events if k == "text_delta") == answer.text
                         and [d["tool"] for k, d in events if k == "tool_completed"] ==
                         [tool for tool, _ in case.get("calls", [])])
            except AssistantError as error:
                actual = error.code
                valid = not any(k in ("text_delta", "response_completed") for k, _ in events)
        durations.append(1000 * (perf_counter() - started))
        if actual != case["expected"] or not valid:
            failures.append({"case": index, "expected": case["expected"], "actual": actual})
    print(json.dumps(dict(provider="scripted", questions=len(cases), passed=len(cases)-len(failures),
                          failures=failures, median_ms=round(median(durations), 2),
                          p95_ms=round(sorted(durations)[int(.95*len(durations))], 2),
                          max_ms=round(max(durations), 2))))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(evaluate()))
