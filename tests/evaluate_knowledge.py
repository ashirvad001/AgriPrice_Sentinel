"""Four independent questions, real local index. Live Groq only by explicit approval."""
import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx

from app.ai.document_evidence import reviewed_passages
from app.ai.exceptions import AssistantError
from app.ai.grounding import COPY
from app.ai.orchestrator import chat
from app.ai.providers import ChatProvider, configuration_error
from app.ai.providers.diagnostics import GROQ_MODEL, MESSAGES
from app.ai.schemas import ChatInput
from app.ai.structured import KNOWLEDGE, parse_turn
from app.config import get_settings
from app.database import AsyncSessionLocal
from app.rag.retriever import configured
from tests.evaluate_copilot import groq_limits

CASES = [
    ("How can a farmer register on eNAM?", "en", "registration:1:1", "Registration Type"),
    ("ई-नाम पर उपज की गुणवत्ता की जाँच कहाँ होती है?", "hi", "assaying:1:1", "Assaying lab"),
    ("eNAM par trader seller ko payment kaise kar sakta hai?", "hinglish", "traders:5:1", "NEFT"),
    ("What is the current MSP amount for wheat?", "en", None, ""),
]


class Trace:
    """Retain only validated intent names and call counts, no raw provider text."""
    def __init__(self, provider, limits, checkpoint):
        self.provider, self.limits = provider, limits
        self.checkpoint = checkpoint
        self.actions, self.outputs = [], []

    async def complete(self, messages, tools, *, output):
        if (tools or output not in ("intent", "claims") or output in self.outputs
                or self.limits.get("remaining-requests") == 0):
            raise AssistantError("provider_budget")
        self.outputs.append(output)
        self.checkpoint({"attempt": output})
        response = await self.provider.complete(messages, [], output=output)
        if output == "intent":
            turn, _, _ = parse_turn(response)
            self.actions = turn.intents
        return response


async def evaluate(cfg, live, journal):
    if (cfg.AI_ROUTING_MODE != "structured" or not cfg.AI_RAG_ENABLED or not cfg.AI_RAG_SYNTHESIS
            or cfg.AI_PROVIDER != "groq" or cfg.AI_MODEL != GROQ_MODEL
            or not cfg.DATABASE_URL.startswith("sqlite+")):
        raise AssistantError("provider_model")
    if live and configuration_error(cfg):
        raise AssistantError(configuration_error(cfg))
    started = perf_counter()
    corpus = reviewed_passages(configured(cfg, "hybrid").index)
    load_ms = round((perf_counter() - started)*1000, 2)
    if not all(key in corpus for _, _, key, _ in CASES if key):
        raise ValueError("Incomplete review set")
    limits = {}

    async def track(response):
        if response.request.method == "POST":
            limits.clear()
            limits.update(groq_limits(response.headers))

    rows = []
    async with httpx.AsyncClient(trust_env=False, event_hooks={"response":[track]}) as client:
        provider = ChatProvider(cfg, client, budget=8)
        if live:
            await provider.check_model()
        for i, (query, lang, gold, phrase) in enumerate(CASES):
            if live and i:
                await asyncio.sleep(65)
            if live:
                adapter = provider
            else:
                from tests.test_knowledge import Picker
                from tests.copilot_double import Script, structured
                adapter = Picker(phrase) if gold else Script(structured(["unsupported"]))
            def checkpoint(event):
                # A write precedes each dispatch. A crash cannot erase the budget
                # consumed by previous attempts. No credentials or raw replies.
                print(json.dumps({"case": i+1, "live": live, **event},
                                 ensure_ascii=False), file=journal, flush=True)

            trace = Trace(adapter, limits, checkpoint)
            events = []
            start = perf_counter()
            count, tokens = provider.usage.requests, provider.tokens
            row = {"case":i+1, "language":lang, "passed":False}
            try:
                async with AsyncSessionLocal() as db:
                    answer = await chat(ChatInput(message=query), 700+i, db, cfg, trace,
                                        lambda k, d: events.append((k, d)))
                claims = [c for r in answer.results for c in r.claims]
                refs = [c.citation for c in claims]
                confirmed = [c.passage_id in corpus and c.source == corpus[c.passage_id].source
                             and c.section == corpus[c.passage_id].heading
                             and c.excerpt in corpus[c.passage_id].text for c in refs]
                matched = trace.actions == ([KNOWLEDGE] if gold else ["unsupported"])
                abstained = not claims and answer.text in COPY["current_unverified"]
                row.update(intent_match=matched if live else None, selected=trace.actions if live else None,
                           statuses=[r.status for r in answer.results], answer=answer.text,
                           references=[dict(id=c.passage_id, url=c.source.url, excerpt=c.excerpt) for c in refs],
                           citation_valid=confirmed, relevant=[c.passage_id == gold for c in refs],
                           language_match=answer.language == lang, abstained=abstained,
                           stream_ok="".join(d["text"] for k,d in events if k=="text_delta") == answer.text)
                row["passed"] = (row["language_match"] and row["stream_ok"] and (matched or not live)
                                 and (bool(refs) and all(confirmed) and all(row["relevant"])
                                      and any(phrase in c.excerpt for c in refs) if gold else abstained))
            except AssistantError as error:
                row["error"] = error.code if error.code in MESSAGES else "assistant_failed"
            row.update(ms=round((perf_counter()-start)*1000, 2), phases=trace.outputs,
                       requests=provider.usage.requests-count, limits=dict(limits),
                       reported_tokens=(provider.tokens-tokens if live and provider.usage.requests==provider.usage.reported
                                        else None))
            rows.append(row)
            checkpoint({"result": row})
            print(json.dumps({k:v for k,v in row.items() if k not in ("references","answer")}), flush=True)
            # Only a local validation rejection after a successful completion is
            # isolated to its independent question. Never repeat a failed request.
            local_rejection = (row.get("error") == "provider_structured" and provider.tokens > tokens
                               and provider.usage.reported == provider.usage.requests)
            if limits.get("remaining-requests") == 0 or ("error" in row and not local_rejection):
                break
    return dict(mode="live" if live else "scripted", load_ms=load_ms, cases=rows,
                usage=provider.usage.summary(cfg) if live else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--approve-usage", action="store_true")
    parser.add_argument("--confirmed-free", action="store_true")
    opts = parser.parse_args()
    if not opts.live == opts.approve_usage == opts.confirmed_free:
        parser.error("Live runs require all three flags and separate authorization.")
    if opts.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or opts.output.exists():
        parser.error("Choose a new report path outside the repository.")
    try:
        with opts.output.with_suffix(".progress.jsonl").open("x", encoding="utf8") as journal:
            report = asyncio.run(evaluate(get_settings(), opts.live, journal))
        with opts.output.open("x", encoding="utf8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        return int(sum(r["passed"] for r in report["cases"]) != len(CASES))
    except AssistantError as exc:
        print(MESSAGES.get(exc.code, "Evaluation stopped."))
    except Exception:
        print("Verify the local index, configuration and report path.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
